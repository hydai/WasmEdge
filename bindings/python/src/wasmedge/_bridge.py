# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Private, scalar-only ABI between ctypes and the bundled native adapter."""

import ctypes as ct
import operator
import sys
from dataclasses import dataclass
from enum import Enum
from functools import cache

from ._capi import Result, WasmEdgeError


class ValType(Enum):
    """A WebAssembly value type as reported by a module or function signature."""

    UNKNOWN = "unknown"
    I32 = "i32"
    I64 = "i64"
    F32 = "f32"
    F64 = "f64"
    V128 = "v128"
    FUNCREF = "funcref"
    EXTERNREF = "externref"


@dataclass(frozen=True, slots=True)
class FuncType:
    """An immutable snapshot of the parameter and result types of a function."""

    params: tuple[ValType, ...]
    results: tuple[ValType, ...]

    def __post_init__(self):
        object.__setattr__(self, "params", tuple(ValType(kind) for kind in self.params))
        object.__setattr__(
            self, "results", tuple(ValType(kind) for kind in self.results)
        )


_KINDS = tuple(ValType)
_SUPPORTED = frozenset(
    (ValType.I32, ValType.I64, ValType.F32, ValType.F64, ValType.V128)
)


class _Payload(ct.Union):
    _fields_ = [
        ("i32", ct.c_int32),
        ("i64", ct.c_int64),
        ("f32", ct.c_float),
        ("f64", ct.c_double),
        ("v128", ct.c_uint8 * 16),
    ]


class _Slot(ct.Structure):
    _fields_ = [("data", _Payload), ("kind", ct.c_uint8)]


_Slots = ct.POINTER(_Slot)
_Kinds = ct.POINTER(ct.c_uint8)
_Callback = ct.CFUNCTYPE(
    None, ct.c_void_p, _Slots, ct.c_uint32, _Slots, ct.c_uint32, ct.POINTER(ct.c_uint8)
)


def _check_signature(signature):
    for kind in (*signature.params, *signature.results):
        if kind not in _SUPPORTED:
            raise NotImplementedError(f"unsupported function value type: {kind.value}")


def _encode(kind, value):
    slot = _Slot()
    slot.kind = _KINDS.index(kind)
    if kind in (ValType.I32, ValType.I64):
        width = 32 if kind == ValType.I32 else 64
        integer = operator.index(value)
        if not -(1 << (width - 1)) <= integer < 1 << (width - 1):
            raise OverflowError(f"{integer} is outside the signed {kind.value} range")
        setattr(slot.data, kind.value, integer)
    elif kind in (ValType.F32, ValType.F64):
        if not isinstance(value, (int, float)):
            raise TypeError(f"{kind.value} requires an int or float")
        setattr(slot.data, kind.value, float(value))
    elif kind == ValType.V128:
        with memoryview(value) as view:
            if view.nbytes != 16:
                raise ValueError("v128 requires exactly 16 bytes")
            slot.data.v128[:] = view.tobytes()
    else:
        raise NotImplementedError(f"unsupported value type: {kind.value}")
    return slot


def _decode(slot):
    kind = _KINDS[slot.kind]
    if kind == ValType.V128:
        return bytes(slot.data.v128)
    if kind not in _SUPPORTED:
        raise NotImplementedError(f"unsupported value type: {kind.value}")
    return getattr(slot.data, kind.value)


def _index(value, width):
    index = operator.index(value)
    if not 0 <= index < 1 << width:
        raise IndexError(f"index outside the unsigned {width}-bit range")
    return index


def _owned(pointer, kind: str) -> int:
    if not pointer:
        raise WasmEdgeError("create host " + kind, "native allocation failed")
    return pointer


class Bridge:
    def __init__(self, runtime):
        self.runtime = runtime
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        path = runtime.root / "lib" / f"libwasmedge_python_adapter{suffix}"
        try:
            adapter = ct.CDLL(str(path))
        except OSError as exc:
            raise WasmEdgeError("load embedding adapter", str(exc)) from exc
        self.lib = adapter

        def declare(library, name, restype, *argtypes):
            function = getattr(library, name)
            function.argtypes = argtypes
            function.restype = restype
            return function

        ptr = ct.c_void_p
        u32 = ct.c_uint32
        u64 = ct.c_uint64
        self._signature = declare(
            adapter, "wepy_signature", ct.c_bool, ptr, ct.c_bool, _Kinds, u32
        )
        self._invoke = declare(
            adapter, "wepy_invoke", u32, ptr, ptr, _Slots, u32, _Slots, u32
        )
        self._host = declare(
            adapter,
            "wepy_host_function",
            ptr,
            _Kinds,
            u32,
            _Kinds,
            u32,
            ct.POINTER(_Callback),
        )
        self._create_memory = declare(
            adapter, "wepy_create_memory", ptr, u64, u64, ct.c_bool
        )
        self._create_table = declare(
            adapter, "wepy_create_table", ptr, u64, u64, ct.c_bool
        )
        self._create_global = declare(
            adapter, "wepy_create_global", ptr, _Slots, ct.c_bool
        )
        self._global_kind = declare(adapter, "wepy_global_kind", ct.c_uint8, ptr)
        self._global_get = declare(adapter, "wepy_global_get", ct.c_bool, ptr, _Slots)
        self._global_set = declare(adapter, "wepy_global_set", u32, ptr, _Slots)
        self._table_kind = declare(adapter, "wepy_table_kind", ct.c_uint8, ptr)
        self._table_get = declare(
            adapter, "wepy_table_get", u32, ptr, u64, ct.POINTER(ptr)
        )
        self._table_set = declare(adapter, "wepy_table_set", u32, ptr, u64, ptr)
        self._mutability = declare(
            runtime.lib, "WasmEdge_GlobalTypeGetMutability", ct.c_int, ptr
        )
        self._frame_memory = declare(
            runtime.lib, "WasmEdge_CallingFrameGetMemoryInstance", ptr, ptr, u32
        )

    def signature(self, type_ptr):
        def get_kinds(returns, length):
            kinds = (ct.c_uint8 * length)()
            if not self._signature(type_ptr, returns, kinds, length):
                raise MemoryError("could not read function signature")
            return tuple(_KINDS[kind] for kind in kinds)

        return FuncType(
            get_kinds(False, self.runtime.arity(type_ptr)),
            get_kinds(True, self.runtime.results(type_ptr)),
        )

    def invoke(self, executor, function, signature, args):
        _check_signature(signature)
        if len(args) != len(signature.params):
            raise TypeError(
                f"expected {len(signature.params)} arguments, got {len(args)}"
            )
        params = (_Slot * len(args))(
            *(_encode(kind, value) for kind, value in zip(signature.params, args))
        )
        outputs = (_Slot * len(signature.results))()
        status = Result(
            self._invoke(executor, function, params, len(params), outputs, len(outputs))
        )
        if status.code == 1:
            from ._embedding import WasmTerminationError

            raise WasmTerminationError(
                "invoke",
                "guest terminated",
                code=1,
                category=self.runtime.category(status),
            )
        self.runtime.check("invoke", status)
        if not outputs:
            return None
        if len(outputs) == 1:
            return _decode(outputs[0])
        return tuple(_decode(slot) for slot in outputs)

    def host_function(self, signature, dispatch, save_exception):
        _check_signature(signature)

        def callback(frame, params, param_len, outputs, output_len, success):
            try:
                if param_len != len(signature.params) or output_len != len(
                    signature.results
                ):
                    raise TypeError(
                        "host callback signature does not match native call"
                    )
                value = dispatch(
                    frame, tuple(_decode(params[i]) for i in range(param_len))
                )
                if output_len == 0:
                    if value is not None:
                        raise TypeError(
                            "a host function with no results must return None"
                        )
                    values = ()
                elif output_len == 1:
                    values = (value,)
                elif isinstance(value, tuple) and len(value) == output_len:
                    values = value
                else:
                    raise TypeError(
                        f"host function must return a tuple of {output_len} values"
                    )
                encoded = [
                    _encode(kind, item) for kind, item in zip(signature.results, values)
                ]
                for i, slot in enumerate(encoded):
                    outputs[i] = slot
                success[0] = 1
            except BaseException as exc:
                save_exception(exc)

        keepalive = ct.pointer(_Callback(callback))
        params = (ct.c_uint8 * len(signature.params))(
            *map(_KINDS.index, signature.params)
        )
        results = (ct.c_uint8 * len(signature.results))(
            *map(_KINDS.index, signature.results)
        )
        pointer = self._host(params, len(params), results, len(results), keepalive)
        return _owned(pointer, "function"), keepalive

    def create_memory(self, minimum: int, maximum: int | None) -> int:
        return _owned(
            self._create_memory(minimum, maximum or 0, maximum is not None), "memory"
        )

    def create_table(self, minimum: int, maximum: int | None) -> int:
        return _owned(
            self._create_table(minimum, maximum or 0, maximum is not None), "table"
        )

    def create_global(self, kind: ValType, value, mutable: bool) -> int:
        slot = _encode(kind, value)
        return _owned(self._create_global(ct.byref(slot), mutable), "global")

    def global_type(self, type_ptr):
        return _KINDS[self._global_kind(type_ptr)], bool(self._mutability(type_ptr))

    def global_get(self, pointer):
        slot = _Slot()
        if not self._global_get(pointer, ct.byref(slot)):
            raise NotImplementedError("unsupported global value type")
        return _decode(slot)

    def global_set(self, pointer, kind, value):
        slot = _encode(kind, value)
        self.runtime.check(
            "set global", Result(self._global_set(pointer, ct.byref(slot)))
        )

    def table_kind(self, type_ptr):
        return _KINDS[self._table_kind(type_ptr)]

    def table_get(self, pointer, index):
        function = ct.c_void_p()
        self.runtime.check(
            "get table element",
            Result(self._table_get(pointer, _index(index, 64), ct.byref(function))),
        )
        return function.value

    def table_set(self, pointer, index, function):
        self.runtime.check(
            "set table element",
            Result(self._table_set(pointer, _index(index, 64), function)),
        )

    def frame_memory(self, pointer, index):
        return self._frame_memory(pointer, _index(index, 32))


@cache
def get_bridge(runtime) -> Bridge:
    return Bridge(runtime)
