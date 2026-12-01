# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Store-owned views of core WebAssembly exports."""

from __future__ import annotations

import ctypes as ct
import sys
import weakref
from dataclasses import dataclass
from functools import cache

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


def host_bounds(limits: Limits, memory: bool) -> tuple[int, int | None]:
    if not isinstance(limits, Limits):
        raise TypeError("limits must be a Limits descriptor")
    if not isinstance(limits.shared, bool) or not isinstance(limits.is_64_bit, bool):
        raise TypeError("shared and is_64_bit must be bools")
    if limits.shared:
        if not memory:
            raise NotImplementedError("shared tables are unsupported")
        if limits.maximum is None:
            raise ValueError("shared memory requires a maximum")
    width = 64 if limits.is_64_bit else 32
    minimum = unsigned(limits.minimum, width)
    maximum = None if limits.maximum is None else unsigned(limits.maximum, width)
    largest = (2**48 if limits.is_64_bit else 65536) if memory else (2**width - 1)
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
        self.pointer = declare("MemoryInstanceGetPointer", ptr, ptr, u64, u64)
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

    def view(self, offset: int, length: int, *, readonly: bool = False) -> memoryview:
        """Borrow a byte range until its last view or buffer consumer is released.

        Use as a context manager for a bounded borrow. The store is busy while
        the backing buffer is referenced. Host callbacks use read() and write().
        """
        with self._access():
            store = self._store
            if store._in_callback():
                raise BufferError("use memory.read() or write() in a host callback")
            if not isinstance(readonly, bool):
                raise TypeError("readonly must be a bool")
            offset, length = self._range(offset, length)
            array_type = ct.c_ubyte * length
            if length:
                pointer = self._api.pointer(self._handle, offset, length)
                if not pointer:
                    raise WasmEdgeError("view memory", "native pointer unavailable")
                buffer = array_type.from_address(pointer)
            else:
                buffer = array_type()
            weakref.finalize(buffer, store._release_memory_view).atexit = False
            with store._lock:
                store._memory_exported = True
            view = memoryview(buffer).cast("B")
            return view.toreadonly() if readonly else view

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
    def value(self) -> object:
        with self._access():
            return self._store._bridge.global_get(self._store, self._handle)

    @value.setter
    def value(self, value: object) -> None:
        with self._access():
            info = self._type()
            if not info.mutable:
                raise TypeError("cannot update an immutable global")
            self._store._bridge.global_set(
                self._store, self._handle, info.value_type, value
            )


class Table(_Extern):
    @property
    def type(self) -> TableType:
        with self._access():
            return self._type()

    @property
    def size(self) -> int:
        with self._access():
            return self._api.elements(self._handle)

    def _element_kind(self):
        kind = self._type().element_type
        if kind not in (ValType.FUNCREF, ValType.EXTERNREF):
            raise NotImplementedError(f"unsupported table element type: {kind.value}")
        return kind

    def _index(self, index):
        index = unsigned(index, 64)
        if index >= self._api.elements(self._handle):
            raise IndexError("index outside table")
        return index

    def __getitem__(self, index: int) -> object:
        with self._access():
            self._element_kind()
            return self._store._bridge.table_get(
                self._store, self._handle, self._index(index)
            )

    def __setitem__(self, index: int, value: object) -> None:
        with self._access():
            self._store._bridge.table_set(
                self._store,
                self._handle,
                self._index(index),
                self._element_kind(),
                value,
            )

    def grow(self, elements: int) -> int:
        with self._access():
            self._element_kind()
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


def resolve_export(store, module, key, name: str, access):
    api = _extern_api(store._runtime)
    for cls in (Memory, Global, Table, Tag):
        handle = api.find[cls.__name__](module, key)
        if handle:
            return cls._borrow(store, handle, access)
    raise KeyError(name)


def caller_memory(store, frame, index, access):
    handle = store._bridge.frame_memory(frame, unsigned(index, 32))
    if not handle:
        raise IndexError("calling frame has no memory at this index")
    return Memory._borrow(store, handle, access)
