# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Store-owned views of core WebAssembly exports."""

from __future__ import annotations

import ctypes as ct
import sys
from dataclasses import dataclass
from functools import cache

from . import _embedding
from ._bridge import FuncType, ValType
from ._capi import Result, String, WasmEdgeError, unsigned


@dataclass(frozen=True, slots=True)
class Limits:
    minimum: int
    maximum: int | None = None
    shared: bool = False
    is_64_bit: bool = False


@dataclass(frozen=True, slots=True)
class MemoryType:
    limits: Limits


@dataclass(frozen=True, slots=True)
class GlobalType:
    value_type: ValType
    mutable: bool


@dataclass(frozen=True, slots=True)
class TableType:
    element_type: ValType
    limits: Limits


@dataclass(frozen=True, slots=True)
class TagType:
    signature: FuncType


def host_bounds(limits: Limits, largest: int) -> tuple[int, int | None]:
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits descriptor")
    if not isinstance(limits.shared, bool) or not isinstance(limits.is_64_bit, bool):
        raise TypeError("shared and is_64_bit must be bools")
    if limits.shared or limits.is_64_bit:
        raise NotImplementedError("host exports require unshared 32-bit limits")
    minimum = unsigned(limits.minimum, 32)
    maximum = None if limits.maximum is None else unsigned(limits.maximum, 32)
    if minimum > largest or (maximum is not None and maximum > largest):
        raise OverflowError(f"limits exceed the supported maximum of {largest}")
    if maximum is not None and minimum > maximum:
        raise ValueError("minimum exceeds maximum")
    return minimum, maximum


class _ExternAPI:
    def __init__(self, runtime):
        declare = runtime.declare
        ptr = ct.c_void_p
        u64 = ct.c_uint64
        self.find = {}
        self.type_of = {}
        for kind in ("Memory", "Global", "Table", "Tag"):
            self.find[kind] = declare("ModuleInstanceFind" + kind, ptr, ptr, String)
            self.type_of[kind] = declare(kind + "InstanceGet" + kind + "Type", ptr, ptr)
        self.limit = {
            kind: declare(kind.title() + "TypeGetLimit", ptr, ptr)
            for kind in ("memory", "table")
        }
        self.minimum = declare("LimitGetMin", u64, ptr)
        self.maximum = declare("LimitGetMax", u64, ptr)
        self.has_max = declare("LimitHasMax", ct.c_bool, ptr)
        self.shared = declare("LimitIsShared", ct.c_bool, ptr)
        self.is_64 = declare("LimitIs64Bit", ct.c_bool, ptr)
        self.tag_signature = declare("TagTypeGetFunctionType", ptr, ptr)
        self.pages = declare("MemoryInstanceGetPageSize", u64, ptr)
        self.read = declare("MemoryInstanceGetData", Result, ptr, ptr, u64, u64)
        self.write = declare("MemoryInstanceSetData", Result, ptr, ptr, u64, u64)
        self.grow_memory = declare("MemoryInstanceGrowPage", Result, ptr, u64)
        self.elements = declare("TableInstanceGetSize", u64, ptr)
        self.grow_table = declare("TableInstanceGrow", Result, ptr, u64)


_extern_api = cache(_ExternAPI)


def describe_type(store, kind: str, handle: int):
    if not handle:
        raise WasmEdgeError("inspect " + kind, "native type unavailable")
    bridge = store._bridge
    if kind == "global":
        return GlobalType(*bridge.global_type(handle))
    api = _extern_api(store._runtime)
    if kind == "tag":
        return TagType(bridge.signature(api.tag_signature(handle)))
    limit = api.limit[kind](handle)
    if not limit:
        raise WasmEdgeError("inspect " + kind, "native limits unavailable")
    limits = Limits(
        api.minimum(limit),
        api.maximum(limit) if api.has_max(limit) else None,
        api.shared(limit),
        api.is_64(limit),
    )
    if kind == "table":
        return TableType(bridge.table_kind(handle), limits)
    return MemoryType(limits)


class _Extern:
    def __init__(self):
        raise TypeError("obtain this object from an instance or calling frame")

    @classmethod
    def _borrow(cls, store, handle, access):
        obj = cls.__new__(cls)
        obj._store = store
        obj._handle = handle
        obj._access = access
        obj._api = _extern_api(store._runtime)
        return obj

    def _type(self):
        kind = type(self).__name__
        return describe_type(
            self._store, kind.lower(), self._api.type_of[kind](self._handle)
        )


class Memory(_Extern):
    @property
    def type(self) -> MemoryType:
        with self._access():
            return self._type()

    @property
    def size(self) -> int:
        """Current size in 64 KiB pages."""
        with self._access():
            return self._api.pages(self._handle)

    def _range(self, offset, length):
        offset = unsigned(offset, 64)
        length = unsigned(length, 64)
        if offset + length > self._api.pages(self._handle) * 65536:
            raise IndexError("range outside linear memory")
        if length > sys.maxsize:
            raise OverflowError("memory range exceeds Python buffer size")
        return offset, length

    def read(self, offset: int, length: int) -> bytes:
        with self._access():
            offset, length = self._range(offset, length)
            if not length:
                return b""
            buffer = (ct.c_ubyte * length)()
            self._store._runtime.check(
                "read memory", self._api.read(self._handle, buffer, offset, length)
            )
            return bytes(buffer)

    def write(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        with self._access(), memoryview(data) as view:
            offset, length = self._range(offset, view.nbytes)
            if length:
                buffer = view.tobytes()
                self._store._runtime.check(
                    "write memory",
                    self._api.write(self._handle, buffer, offset, length),
                )

    def grow(self, pages: int) -> int:
        """Grow by pages and return the previous size."""
        with self._access():
            pages = unsigned(pages, 64)
            previous = self._api.pages(self._handle)
            if pages > (1 << 64) - 1 - previous:
                raise OverflowError("memory page count overflow")
            self._store._runtime.check(
                "grow memory", self._api.grow_memory(self._handle, pages)
            )
            return previous


class Global(_Extern):
    @property
    def type(self) -> GlobalType:
        with self._access():
            return self._type()

    @property
    def value(self) -> int | float | bytes:
        with self._access():
            return self._store._bridge.global_get(self._handle)

    @value.setter
    def value(self, value: int | float | bytes | bytearray | memoryview) -> None:
        with self._access():
            info = self._type()
            if not info.mutable:
                raise TypeError("cannot update an immutable global")
            self._store._bridge.global_set(self._handle, info.value_type, value)


class Table(_Extern):
    @property
    def type(self) -> TableType:
        with self._access():
            return self._type()

    @property
    def size(self) -> int:
        with self._access():
            return self._api.elements(self._handle)

    def _index(self, index):
        if self._type().element_type != ValType.FUNCREF:
            raise NotImplementedError("table element access requires funcref")
        index = unsigned(index, 64)
        if index >= self._api.elements(self._handle):
            raise IndexError("index outside table")
        return index

    def __getitem__(self, index: int) -> _embedding.Function | None:
        with self._access():
            target = self._store._bridge.table_get(self._handle, self._index(index))
            return (
                _embedding.Function._from_handle(self._store, target)
                if target
                else None
            )

    def __setitem__(self, index: int, function: _embedding.Function | None) -> None:
        with self._access():
            index = self._index(index)
            if function is not None:
                if not isinstance(function, _embedding.Function):
                    raise TypeError("a funcref table accepts a Function or None")
                if function._store is not self._store:
                    raise ValueError("function belongs to another store")
            self._store._bridge.table_set(
                self._handle, index, function._handle if function is not None else None
            )

    def grow(self, elements: int) -> int:
        with self._access():
            if self._type().element_type not in (ValType.FUNCREF, ValType.EXTERNREF):
                raise NotImplementedError(
                    "growing tables requires a nullable funcref or externref table"
                )
            elements = unsigned(elements, 64)
            previous = self._api.elements(self._handle)
            if elements > (1 << 64) - 1 - previous:
                raise OverflowError("table size overflow")
            self._store._runtime.check(
                "grow table", self._api.grow_table(self._handle, elements)
            )
            return previous


class Tag(_Extern):
    @property
    def type(self) -> TagType:
        with self._access():
            return self._type()


def resolve_export(store, module, name: str):
    api = _extern_api(store._runtime)
    key = String.wrap(name.encode("utf-8"))
    for cls in (Memory, Global, Table, Tag):
        handle = api.find[cls.__name__](module, key)
        if handle:
            return cls._borrow(store, handle, store._operation)
    raise KeyError(name)


def caller_memory(store, frame, index, access):
    handle = store._bridge.frame_memory(frame, unsigned(index, 32))
    if not handle:
        raise IndexError("calling frame has no memory at this index")
    return Memory._borrow(store, handle, access)
