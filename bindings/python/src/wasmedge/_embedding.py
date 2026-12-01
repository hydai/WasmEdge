# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Typed, synchronous embedding of core WebAssembly modules."""

from __future__ import annotations

import ctypes as ct
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import count
from threading import Lock, RLock, get_ident, local
from typing import Never, Self, TypeVar
from weakref import WeakSet, finalize

from . import _config, _externs, _wasi
from ._async import AsyncCall, _async_api
from ._bridge import FuncType, ValType, get_bridge
from ._capi import (
    TERMINATED,
    String,
    WasmEdgeError,
    _ExecutionInterrupted,
    get_runtime,
    new_vm,
    new_wasi_nn,
    unsigned,
)
from ._logging import native_activity
from ._plugins import Plugin, create_plugin_module
from ._embedding_capi import KINDS, Bytes, embedding_api
from ._wasi_nn import Model, _Accelerator, _preloads

_active_executors: dict[int, tuple[Store, list[BaseException], int]] = {}

_ExternType = (
    FuncType
    | _externs.MemoryType
    | _externs.TableType
    | _externs.GlobalType
    | _externs.TagType
)
_Buffer = bytes | bytearray | memoryview
_Callback = TypeVar("_Callback", bound=Callable[..., object])


class StoreClosedError(WasmEdgeError):
    """An operation used an expired store or callback frame."""


class StoreBusyError(WasmEdgeError):
    """Another native operation is in progress on this store."""


class WasmTerminationError(WasmEdgeError):
    """Execution terminated before it could produce an embedding result."""


def _name(value: str) -> String:
    if not isinstance(value, str):
        raise TypeError("a WebAssembly name must be a string")
    encoded = value.encode("utf-8")
    if len(encoded) > 0xFFFFFFFF:
        raise OverflowError("WebAssembly name exceeds uint32 length")
    return String.wrap(encoded)


def _text(value: String) -> str:
    return ct.string_at(value.buf, value.length).decode("utf-8")


def _raise_callback_error(error: BaseException):
    """Restore Python's original chain when unwinding a native call failure."""
    context = error.__context__
    try:
        raise error
    finally:
        BaseException.__setattr__(error, "__context__", context)


@dataclass(frozen=True, slots=True)
class ImportType:
    module: str
    name: str
    kind: str
    type: _ExternType


@dataclass(frozen=True, slots=True)
class ExportType:
    name: str
    kind: str
    type: _ExternType


_store_lock = RLock()
_acquisitions = count()


class _StoreGroup:
    """Keep native dependencies and reference tokens alive across linked registries."""

    def __init__(self, store):
        self.stores = WeakSet([store])
        self.resources = []
        self.host_callbacks = {}
        self.modules = set()
        self.externrefs = {}

    def callback(self, release, *args):
        self.resources.append((next(_acquisitions), partial(release, *args)))

    def enter_context(self, context):
        with ExitStack() as owned:
            value = owned.enter_context(context)
            self.callback(owned.pop_all().close)
            return value

    def join(self, other):
        self.resources.extend(other.resources)
        self.host_callbacks.update(other.host_callbacks)
        self.modules.update(other.modules)
        self.externrefs.update(other.externrefs)
        for store in tuple(other.stores):
            store._group = self
            self.stores.add(store)
        other.stores.clear()

    def close(self):
        with ExitStack() as cleanup:
            for _, release in sorted(self.resources):
                cleanup.callback(release)
            self.resources.clear()
        self.host_callbacks.clear()
        self.modules.clear()
        self.externrefs.clear()


class _NativeObject:
    def __copy__(self) -> Never:
        raise TypeError(f"{type(self).__name__} cannot be copied")

    def __deepcopy__(self, memo: dict[int, object]) -> Never:
        return self.__copy__()


class _Handle(_NativeObject):
    _store: Store
    _handle: int | ct.c_void_p

    def __init__(self) -> None:
        raise TypeError(f"create {type(self).__name__} through its owning store")

    @classmethod
    def _from_handle(cls, store: Store, handle: int | ct.c_void_p) -> Self:
        if not handle:
            raise WasmEdgeError("create " + cls.__name__, "native handle is missing")
        obj = object.__new__(cls)
        obj._store = store
        obj._handle = handle
        return obj


class _ExecutorPool:
    """Independently stoppable native executors sharing one VM's cost meter."""

    def __init__(self, primary):
        self.available = [primary]
        self.prepared = False

    def reserve(self, store, execution, count):
        stats = execution.statistics if execution else store._statistics
        if stats is None:
            return
        config = execution.native_config if execution else store._native_config
        # 0.18.1 resets the shared, non-atomic cost limit on ExecutorCreate.
        # Grow only before the first guest enters or under an exclusive VM lease.
        try:
            while len(self.available) < max(2, count):
                executor = store._own(
                    store._api.executor_create(config, stats),
                    store._api.executor_delete,
                    "VM executor",
                )
                self.available.append(executor)
        finally:
            if execution is None:
                store._restore_cost_limit()
            else:
                execution.restore_cost_limit(store)
        self.prepared = True


@dataclass(eq=False, slots=True)
class _VMExecution:
    config: _config.Config
    native_config: int
    executor: int
    statistics: int | None
    module_context: _ModuleContext
    cost_limit: int | None
    cost_table: tuple[int, ...] | None
    run_totals: _config.Statistics | None = None

    def snapshot(self, store):
        return _config.combine_statistics(
            self.run_totals, _config.snapshot(store._runtime, self.statistics, self.config)
        )

    def restore_cost_limit(self, store):
        if self.statistics is not None:
            spent = self.run_totals.total_cost if self.run_totals else 0
            remaining = (
                None if self.cost_limit is None else max(0, self.cost_limit - spent)
            )
            _config.set_limit(store._runtime, self.statistics, remaining)

    def finish_run(self, store, stats):
        self.run_totals = _config.combine_statistics(
            self.run_totals, _config.snapshot(store._runtime, stats, self.config)
        )
        self.restore_cost_limit(store)


def _module_profile(runtime, conf, mode):
    has = _config._config_api(runtime).has
    proposals = frozenset(p for p in _config.Proposal if has(conf, p.value))
    return proposals, mode is _config.RunMode.AOT


class _ModuleContext:
    def __init__(self, store, conf, mode):
        self._runtime = store._runtime
        self._api = store._api
        self._bridge = store._bridge
        self.lock = Lock()
        self.profile = _module_profile(self._runtime, conf, mode)
        with ExitStack() as resources:
            self.loader = self._runtime.loader_create(conf)
            if not self.loader:
                raise WasmEdgeError("create loader", "native allocation failed")
            resources.callback(self._runtime.loader_delete, self.loader)
            self.validator = self._api.validator_create(conf)
            if not self.validator:
                raise WasmEdgeError("create validator", "native allocation failed")
            resources.callback(self._api.validator_delete, self.validator)
            finalize(self, resources.pop_all().close).atexit = False

    def validate(self, module):
        with self.lock:
            if not module._validated:
                self._runtime.check(
                    "validate module",
                    self._api.validate(self.validator, module._handle),
                )
                module._validated = True


class Module(_NativeObject):
    """A parsed core module reusable by stores with compatible loader settings."""

    _validated = False

    def __init__(self) -> None:
        raise TypeError(
            "parse a Module using Store.module_from_file or module_from_bytes"
        )

    @classmethod
    def _from_ast(cls, context, handle):
        if not handle:
            raise WasmEdgeError("create module", "native handle is missing")
        obj = object.__new__(cls)
        obj._context = context
        obj._handle = handle
        finalize(obj, context._runtime.ast_delete, handle).atexit = False
        return obj

    @native_activity()
    def _describe(self, role):
        context = self._context
        context.validate(self)
        count, listing, get_name, get_kind, getters = context._api.module_descriptors[
            role
        ]
        descriptors = (ct.c_void_p * count(self._handle))()
        listing(self._handle, descriptors, len(descriptors))
        result = []
        for item in descriptors:
            kind = KINDS[get_kind(item)]
            handle = getters[kind](self._handle, item)
            if not handle:
                raise WasmEdgeError("reflect " + kind, "native type is unavailable")
            if kind == "function":
                value_type = context._bridge.signature(handle)
            else:
                value_type = _externs.describe_type(context, kind, handle)
            name = _text(get_name(item))
            if role == "Import":
                module = _text(context._api.import_module_name(item))
                result.append(ImportType(module, name, kind, value_type))
            else:
                result.append(ExportType(name, kind, value_type))
        return tuple(result)

    @property
    def imports(self) -> tuple[ImportType, ...]:
        return self._describe("Import")

    @property
    def exports(self) -> tuple[ExportType, ...]:
        return self._describe("Export")

    @native_activity()
    def serialize(self) -> bytes:
        context = self._context
        with context.lock:
            output = Bytes()
            try:
                result = context._api.serialize(
                    context.loader, self._handle, ct.byref(output)
                )
                context._runtime.check("serialize module", result)
                return ct.string_at(output.buf, output.length)
            finally:
                context._api.bytes_delete(output)


class Function(_Handle):
    """A typed callable backed by the owning instance."""

    _explicit_execution = False

    _execution: _VMExecution | None = None

    def _signature(self):
        return self._store._bridge.signature(
            self._store._api.function_type(self._handle)
        )

    @property
    def type(self) -> FuncType:
        if self._store._in_callback():
            return self._signature()
        with self._store._lookup():
            return self._signature()

    def __call__(self, *args: object) -> object:
        store = self._store
        with store._invocation(self._execution, self._explicit_execution) as executor:
            return store._bridge.invoke(
                store, executor, self._handle, self._signature(), args
            )

    def call_async(self, *args: object) -> AsyncCall[object]:
        """Start a native invocation and retain the store until it finishes."""
        return AsyncCall._start(self, args)


_Export = Function | _externs.Memory | _externs.Global | _externs.Table | _externs.Tag


def _export_names(api, module):
    result = []
    for count, listing in api.instance_names:
        names = (String * count(module))()
        listing(module, names, len(names))
        result.extend(_text(name) for name in names)
    return result


class _Exports(Mapping[str, _Export]):
    def __init__(self, store, module, access, execution=None, *, lookup=None):
        self._store = store
        self._module = module
        self._lookup = lookup or access
        self._access = access
        self._execution = execution

    def __getitem__(self, name: str) -> _Export:
        with self._lookup():
            key = _name(name)
            native = self._store._api.find_function(self._module, key)
            if native:
                function = Function._from_handle(self._store, native)
                function._execution = self._execution
                return function
            return _externs.resolve_export(
                self._store, self._module, key, name, self._access
            )

    def __iter__(self) -> Iterator[str]:
        with self._lookup():
            return iter(_export_names(self._store._api, self._module))

    def __len__(self) -> int:
        with self._lookup():
            return sum(
                count(self._module) for count, _ in self._store._api.instance_names
            )


class Instance(_Handle):
    """An independent core module instance with a lazy mapping of its exports."""

    _execution: _VMExecution | None = None

    @property
    def config(self) -> _config.Config:
        """Configuration used for direct calls to this instance's exports."""
        return self._execution.config if self._execution else self._store.config

    @property
    def statistics(self) -> _config.Statistics | None:
        """Snapshot of the counters on this instance's VM or owning executor."""
        if self._execution is None:
            return self._store.statistics
        with self._store._execution_operation(self._execution):
            return self._execution.snapshot(self._store)

    @property
    def name(self) -> str:
        """The native module name, which can differ from its import alias."""
        with self._store._lookup():
            return _text(self._store._api.module_name(self._handle))

    @property
    def exports(self) -> Mapping[str, _Export]:
        with self._store._lookup():
            return _Exports(
                self._store,
                self._handle,
                self._store._operation,
                self._execution,
                lookup=self._store._lookup,
            )


@dataclass(slots=True)
class _WasiState:
    stream_fds: set[int]
    reserved_count: int


class WasiInstance(Instance):
    """The Preview 1 environment shared by guests in its store."""

    _wasi_state: _WasiState

    @property
    def exit_code(self) -> int:
        """Most recent proc_exit status, initially zero."""
        with self._store._operation():
            return self._store._runtime.exit_code(self._handle)

    def duplicate_fd(self, guest_fd: int) -> int:
        """Return a caller-owned POSIX descriptor for an open WASI guest descriptor."""
        with self._store._operation():
            number = unsigned(guest_fd, 32)
            handle = _wasi.native_fd(self._store._runtime, self._handle, number)
            if handle is None:
                raise KeyError(number)
            return os.dup(handle)

    def reinitialize(
        self,
        *,
        argv: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        preopens: Mapping[str, _wasi.PathLike | _wasi.Preopen] | None = None,
        stdin: _wasi.Stream = 0,
        stdout: _wasi.Stream = 1,
        stderr: _wasi.Stream = 2,
    ) -> None:
        """Replace this instance's environment for every guest linked to it.

        Rebind standard streams and preopen slots and reset exit_code to zero.
        Open guest descriptors outside those slots keep their previous rights.
        """
        store = self._store
        runtime = store._runtime
        with store._operation(), ExitStack() as scratch, ExitStack() as pending:
            args, environ, dirs = _wasi.wasi_parameters(argv, env, preopens)
            fds = _wasi.duplicate_streams(pending, stdin, stdout, stderr)
            arguments = (args, len(args), environ, len(environ))
            options = (*arguments, dirs, len(dirs), *fds)
            probe = runtime.create_wasi(*options)
            if not probe:
                raise WasmEdgeError(
                    "reinitialize WASI", "could not prepare environment"
                )
            try:
                _wasi.check_fds(runtime, probe, dirs, fds)
            finally:
                store._api.module_delete(probe)

            count = 3 + len(dirs)
            for number in range(self._wasi_state.reserved_count, count):
                if _wasi.native_fd(runtime, self._handle, number) is not None:
                    raise WasmEdgeError(
                        "reinitialize WASI",
                        f"guest fd {number} occupies a new preopen slot",
                    )

            executor = store._api.executor_create(None, None)
            if not executor:
                raise WasmEdgeError("reinitialize WASI", "could not prepare executor")
            scratch.callback(store._api.executor_delete, executor)
            close_fd = store._api.find_function(self._handle, _name("fd_close"))
            signature = FuncType((ValType.I32,), (ValType.I32,))

            def clear_slots(end):
                for number in range(end):
                    handle = _wasi.native_fd(runtime, self._handle, number)
                    if handle is None:
                        continue
                    errno = store._bridge.invoke(
                        store, executor, close_fd, signature, (number,)
                    )
                    if errno:
                        raise WasmEdgeError(
                            "reinitialize WASI", f"fd_close({number}) returned {errno}"
                        )
                    if handle in self._wasi_state.stream_fds and handle not in fds:
                        os.close(handle)
                        self._wasi_state.stream_fds.remove(handle)

            self._wasi_state.stream_fds.update(fds)
            pending.pop_all()
            try:
                clear_slots(self._wasi_state.reserved_count)
                runtime.init_wasi(self._handle, *options)
                _wasi.check_fds(runtime, self._handle, dirs, fds)
            except BaseException as error:
                clear_slots(max(self._wasi_state.reserved_count, count))
                runtime.init_wasi(self._handle, *arguments, None, 0, *fds)
                self._wasi_state.reserved_count = 3
                _wasi.check_fds(runtime, self._handle, (), fds)
                error.add_note(
                    "WASI adopted the new arguments, environment and streams with no preopens."
                )
                raise
            self._wasi_state.reserved_count = count


class Caller(_NativeObject):
    """Access to the calling module on the thread running the host callback."""

    def __init__(self) -> None:
        raise TypeError("a Caller is supplied to a host function")

    @classmethod
    def _for_callback(cls, store, frame):
        caller = object.__new__(cls)
        caller._store = store
        caller._frame = frame
        caller._thread = get_ident()
        return caller

    @contextmanager
    def _access(self):
        if not self._frame:
            raise StoreClosedError("access caller", "the host callback has returned")
        if get_ident() != self._thread:
            raise StoreBusyError("access caller", "caller belongs to another thread")
        yield

    @property
    def store(self) -> Store:
        with self._access():
            return self._store

    @property
    def module_name(self) -> str | None:
        """Native module name, or None when the frame has no associated module."""
        with self._access():
            module = self._store._api.frame_module(self._frame)
            return _text(self._store._api.module_name(module)) if module else None

    @property
    def exports(self) -> Mapping[str, _Export]:
        with self._access():
            module = self._store._api.frame_module(self._frame)
            return _Exports(self._store, module, self._access)

    @property
    def export_names(self) -> tuple[str, ...]:
        return tuple(self.exports)

    def memory(self, index: int = 0) -> _externs.Memory:
        with self._access():
            return _externs.caller_memory(self._store, self._frame, index, self._access)


@dataclass(slots=True)
class _HostState:
    data: object
    registered: bool = False


class HostModule(Instance):
    """A module of host functions, memories, globals and tables for guest imports."""

    _host_state: _HostState

    @property
    def data(self) -> object:
        return self._host_state.data

    @data.setter
    def data(self, value: object) -> None:
        self._host_state.data = value

    def _check_export(self, name: String, kind: str) -> String:
        if self._host_state.registered:
            raise WasmEdgeError(f"add host {kind}", "host module is already registered")
        for find, _, _ in self._store._api.host_exports.values():
            if find(self._handle, name):
                raise ValueError(f"duplicate host export {_text(name)!r}")
        return name

    def _attach(self, kind, encoded, native, keepalive=None):
        store = self._store
        find, add, delete = store._api.host_exports[kind.__name__]
        try:
            if keepalive is None:
                result = kind._borrow(store, native, store._operation)
            else:
                result = None
                store._callbacks[native] = keepalive
            store._runtime.check(
                f"add host {kind.__name__.lower()}", add(self._handle, encoded, native)
            )
        except BaseException:
            if find(self._handle, encoded) != native:
                delete(native)
                store._callbacks.pop(native, None)
            raise
        return result

    def add_memory(
        self, name: str, memory_type: _externs.MemoryType
    ) -> _externs.Memory:
        """Define a linear memory in 64 KiB pages."""
        store = self._store
        with store._operation():
            key = self._check_export(_name(name), "memory")
            if not isinstance(memory_type, _externs.MemoryType):
                raise TypeError("memory_type must be a MemoryType")
            limits = memory_type.limits
            minimum, maximum = _externs.host_bounds(limits, memory=True)
            cap = store.config.max_memory_pages
            if limits.is_64_bit:
                cap = 65536 if cap is None else min(cap, 65536)
            if cap is not None and (cap < 65536 or limits.is_64_bit):
                if minimum > cap:
                    raise ValueError("initial memory exceeds the supported page limit")
                maximum = cap if maximum is None else min(maximum, cap)
            native = store._bridge.create_memory(minimum, maximum, limits)
            return self._attach(_externs.Memory, key, native)

    def add_global(
        self,
        name: str,
        global_type: _externs.GlobalType,
        value: object,
    ) -> _externs.Global:
        """Define a global with its initial Wasm value."""
        store = self._store
        with store._operation():
            key = self._check_export(_name(name), "global")
            if not isinstance(global_type, _externs.GlobalType):
                raise TypeError("global_type must be a GlobalType")
            if not isinstance(global_type.value_type, ValType):
                raise TypeError("global value_type must be a ValType")
            if not isinstance(global_type.mutable, bool):
                raise TypeError("mutable must be a bool")
            native = store._bridge.create_global(
                store, global_type.value_type, value, global_type.mutable
            )
            return self._attach(_externs.Global, key, native)

    def add_table(
        self, name: str, table_type: _externs.TableType, *, initial: object = None
    ) -> _externs.Table:
        """Define a nullable reference table with an optional initial value."""
        store = self._store
        with store._operation():
            key = self._check_export(_name(name), "table")
            if not isinstance(table_type, _externs.TableType):
                raise TypeError("table_type must be a TableType")
            if not isinstance(table_type.element_type, ValType):
                raise TypeError("table element_type must be a ValType")
            if table_type.element_type not in (ValType.FUNCREF, ValType.EXTERNREF):
                raise NotImplementedError(
                    "host tables require nullable funcref or externref elements"
                )
            minimum, maximum = _externs.host_bounds(table_type.limits, memory=False)
            native = store._bridge.create_table(
                store, minimum, maximum, table_type, initial
            )
            return self._attach(_externs.Table, key, native)

    def function(
        self,
        name: str,
        *,
        params: Iterable[ValType] = (),
        results: Iterable[ValType] = (),
        with_caller: bool = False,
        cost: int = 0,
    ) -> Callable[[_Callback], _Callback]:
        """Register a typed Python callable and return the original callable."""
        encoded = _name(name)
        cost = unsigned(cost, 64)
        signature = FuncType(tuple(params), tuple(results))
        store = self._store

        def decorate(callback: _Callback) -> _Callback:
            if not callable(callback):
                raise TypeError("a host function must be callable")

            def dispatch(calling_store, frame, args):
                if not with_caller:
                    return callback(*args)
                caller = Caller._for_callback(calling_store, frame)
                try:
                    return callback(caller, *args)
                finally:
                    caller._frame = None

            with store._operation():
                self._check_export(encoded, "function")
                native, keepalive = store._bridge.host_function(
                    store, signature, dispatch, cost
                )
                self._attach(Function, encoded, native, keepalive)
            return callback

        return decorate


class Store(_NativeObject):
    """Own a collection of core Wasm modules, instances and host callbacks."""

    @native_activity()
    def __init__(self, config: _config.Config | None = None) -> None:
        if config is None:
            config = _config.Config()
        if not isinstance(config, _config.Config):
            raise TypeError("config must be a Config")
        self._lock = _store_lock
        self._group = _StoreGroup(self)
        self._closed = False
        self._busy = False
        self._memory_exported = False
        self._executing: set[int] = set()
        self._calls: Counter[int] = Counter()
        self._vm_executors = {}
        self._cancel_probe = None
        self._readers = 0
        self._callback_thread = local()
        self._registered = {}
        self._has_failed_instance = False
        self._run_totals = None
        self._runtime = get_runtime()
        self._api = embedding_api(self._runtime)
        self._bridge = get_bridge(self._runtime)
        self._config = config
        try:
            self._native_config = self._resources.enter_context(
                config._configure(self._runtime)
            )
            self._initialize_engines(self._native_config)
            self._cost_limit = config.cost_limit
            self._cost_table = config.cost_table
            config._apply_statistics(self._runtime, self._statistics)
        except BaseException:
            self.close()
            raise

    @property
    def _resources(self):
        return self._group

    @property
    def _modules(self):
        return self._group.modules

    @property
    def _callbacks(self):
        return self._group.host_callbacks

    def _initialize_engines(self, conf):
        if self._config.run_mode is _config.RunMode.JIT:
            raise ValueError("use open_module() or run_wasi() for JIT execution")
        self._statistics = None
        if self._config._measure:
            stats = _config._config_api(self._runtime)
            self._statistics = self._own(stats.create(), stats.delete, "statistics")
        self._handle = self._own(
            self._api.store_create(), self._api.store_delete, "store"
        )
        self._module_context = _ModuleContext(self, conf, self.config.run_mode)
        self._executor = self._own(
            self._api.executor_create(conf, self._statistics),
            self._api.executor_delete,
            "executor",
        )

    def _own(self, native, delete, kind):
        if not native:
            raise WasmEdgeError("create " + kind, "native allocation failed")
        self._resources.callback(delete, native)
        return native

    @property
    def config(self) -> _config.Config:
        return self._config

    @property
    def statistics(self) -> _config.Statistics | None:
        with self._operation():
            return self._snapshot_statistics()

    def _snapshot_statistics(self):
        return _config.combine_statistics(
            self._run_totals,
            _config.snapshot(self._runtime, self._statistics, self._config),
        )

    def _restore_cost_limit(self):
        if self._statistics is not None:
            spent = self._run_totals.total_cost if self._run_totals else 0
            remaining = (
                None if self._cost_limit is None else max(0, self._cost_limit - spent)
            )
            _config.set_limit(self._runtime, self._statistics, remaining)

    def _finish_run(self, stats):
        self._run_totals = _config.combine_statistics(
            self._run_totals, _config.snapshot(self._runtime, stats, self._config)
        )
        self._restore_cost_limit()

    def _in_callback(self):
        return getattr(self._callback_thread, "frame", None) is not None

    @contextmanager
    def _callback_scope(self, frame, logical_executor):
        thread = self._callback_thread
        previous = getattr(thread, "frame", None)
        previous_logical = getattr(thread, "logical_executor", None)
        if previous is None:
            thread.frames = {}
            thread.interruptions = {}
        previous_frame = thread.frames.get(logical_executor)
        thread.frame = thread.frames[logical_executor] = frame
        thread.logical_executor = logical_executor
        try:
            yield
            if logical_executor in thread.interruptions:
                raise thread.interruptions[logical_executor]
        finally:
            thread.frame = previous
            thread.logical_executor = previous_logical
            if previous_frame is None:
                del thread.frames[logical_executor]
                thread.interruptions.pop(logical_executor, None)
            else:
                thread.frames[logical_executor] = previous_frame

    @contextmanager
    def _invocation(self, execution, explicit=False):
        thread = self._callback_thread
        frame = getattr(thread, "frame", None)
        logical = execution.executor if execution else self._executor
        if frame is not None:
            if thread.logical_executor in thread.interruptions:
                raise thread.interruptions[thread.logical_executor]
            if explicit:
                frame = thread.frames.get(logical)
            else:
                logical = thread.logical_executor
        if frame is None:
            with self._function_executor(execution, allow_callback=explicit) as executor:
                with self._route_callbacks(executor, execution):
                    yield executor
            return
        if logical in thread.interruptions:
            raise thread.interruptions[logical]
        executor = self._api.frame_executor(frame)
        if not executor:
            raise WasmEdgeError("invoke", "calling frame has no executor")
        previous = getattr(thread, "errors", None)
        errors = []
        thread.errors = executor, errors
        try:
            yield executor
        except _ExecutionInterrupted as interrupted:
            if not errors:
                thread.interruptions[logical] = interrupted
            raise
        finally:
            thread.errors = previous
            if errors:
                _raise_callback_error(errors[0])

    def reset_statistics(self) -> None:
        """Clear accumulated counters and time while preserving the cost schedule."""
        with self._operation():
            _config.clear(self._runtime, self._statistics)
            self._run_totals = None
            self._restore_cost_limit()

    def set_cost_limit(self, limit: int | None) -> None:
        """Set the cumulative cost limit, or remove the limit with None."""
        with self._operation():
            if not self._config._measure_cost:
                raise ValueError("enable cost measurement when creating the store")
            self._cost_limit = None if limit is None else unsigned(limit, 64)
            self._restore_cost_limit()

    def set_cost_table(self, costs: Sequence[int]) -> None:
        """Set costs in native opcode order. Use instruction_costs for mnemonic overrides."""
        with self._operation():
            if not self._config._measure_cost:
                raise ValueError("enable cost measurement when creating the store")
            self._cost_table = _config.set_cost_table(
                self._runtime, self._statistics, costs
            )

    @contextmanager
    def _route_callbacks(self, executor, execution):
        logical = execution.executor if execution else self._executor
        errors = []
        with self._lock:
            if executor in _active_executors:
                raise StoreBusyError("execute", "executor is already in use")
            _active_executors[executor] = self, errors, logical
        try:
            yield
        finally:
            with self._lock:
                del _active_executors[executor]
            if errors:
                _raise_callback_error(errors[0])

    def _callback_target(self, frame):
        executor = self._api.frame_executor(frame)
        with self._lock:
            return _active_executors[executor]

    def _save_exception(self, error, frame, invocation_errors):
        nested = getattr(self._callback_thread, "errors", None)
        errors = invocation_errors
        if nested is not None and nested[0] == self._api.frame_executor(frame):
            errors = nested[1]
        with self._lock:
            if not errors:
                errors.append(error)

    def _release_memory_view(self):
        with self._lock:
            self._memory_exported = False

    def _require_available(self, operation, *, allow_callback=False):
        for store in self._group.stores:
            if store._busy and not (allow_callback and store is self and self._in_callback()):
                raise StoreBusyError(operation, "another operation is active")
            if store._memory_exported:
                raise StoreBusyError(
                    operation, "a zero-copy memory view is still exported"
                )

    def _require_idle(self, operation):
        self._require_available(operation)
        if any(
            store._executing or store._calls or store._readers
            for store in self._group.stores
        ):
            raise StoreBusyError(operation, "another execution is active")

    def _check_open(self):
        if self._closed:
            raise StoreClosedError("access store", "store is closed")

    @contextmanager
    def _lookup(self):
        with native_activity():
            with self._lock:
                self._check_open()
                self._require_available("inspect store", allow_callback=True)
                self._readers += 1
            try:
                yield
            finally:
                with self._lock:
                    self._readers -= 1

    def _enable_vm_calls(self, execution):
        primary = execution.executor if execution else self._executor
        self._vm_executors[primary] = _ExecutorPool(primary)

    def _reserve_vm_calls(self, execution, count):
        if isinstance(count, bool):
            raise TypeError("concurrency must be an integer")
        count = unsigned(count, 32)
        if count == 0:
            raise ValueError("concurrency must be positive")
        with self._execution_operation(execution):
            primary = execution.executor if execution else self._executor
            self._vm_executors[primary].reserve(self, execution, count)

    def _prepare_cancel_probe(self):
        if self._cancel_probe is None:
            native, callback = self._bridge.host_function(
                self, FuncType((), ()), lambda *_: None, 0
            )
            self._own(native, self._api.host_exports["Function"][2], "cancel probe")
            self._callbacks[native] = callback
            self._cancel_probe = native

    def _drain_interruption(self, executor):
        # Cancellation may arrive after the guest's final interrupt check.
        # A zero-cost native function entry consumes a pending stop request.
        self._api.invoke_void(executor, self._cancel_probe, None, 0, None, 0)

    def _release_function(self, primary, pool, executor):
        with self._lock:
            if pool is not None:
                pool.available.append(executor)
            self._calls[primary] -= 1
            if not self._calls[primary]:
                del self._calls[primary]

    @contextmanager
    def _function_executor(self, execution, *, asynchronous=False, allow_callback=False):
        primary = execution.executor if execution else self._executor
        stats = execution.statistics if execution else self._statistics
        config = execution.native_config if execution else self._native_config
        pool = self._vm_executors.get(primary)
        if pool is None:
            with (
                self._execution_operation(execution, allow_callback=allow_callback),
                ExitStack() as resources,
            ):
                executor = primary
                if asynchronous:
                    executor = self._api.executor_create(config, stats)
                    if not executor:
                        raise WasmEdgeError(
                            "create async executor", "native allocation failed"
                        )
                    resources.callback(self._api.executor_delete, executor)
                    self._restore_cost_limit()
                yield executor
            return

        with native_activity(), ExitStack() as resources:
            with self._lock:
                self._check_open()
                self._require_available("execute", allow_callback=allow_callback)
                if primary in self._executing:
                    raise StoreBusyError(
                        "execute", "an exclusive VM operation is active"
                    )
                if stats is not None:
                    if not pool.prepared:
                        pool.reserve(self, execution, 2)
                    if not pool.available:
                        raise StoreBusyError(
                            "execute",
                            "reserve more concurrency on this metered VM while idle",
                        )
                    if asynchronous:
                        self._prepare_cancel_probe()
                    executor = pool.available.pop()
                elif asynchronous or self._calls[primary]:
                    executor = self._api.executor_create(config, None)
                    if not executor:
                        raise WasmEdgeError(
                            "create VM executor", "native allocation failed"
                        )
                else:
                    executor = primary
                self._calls[primary] += 1
                resources.callback(
                    self._release_function,
                    primary,
                    pool if stats is not None else None,
                    executor,
                )
                if stats is None and executor != primary:
                    resources.callback(self._api.executor_delete, executor)
            yield executor

    @contextmanager
    def _execution_operation(self, execution, *, allow_callback=False):
        with native_activity():
            with self._lock:
                self._check_open()
                self._require_available("execute", allow_callback=allow_callback)
                key = execution.executor if execution else self._executor
                if key in self._executing or key in self._calls:
                    raise StoreBusyError(
                        "execute", "another execution is active on this VM"
                    )
                self._executing.add(key)
            try:
                yield
            finally:
                with self._lock:
                    self._executing.remove(key)

    @contextmanager
    def _operation(self):
        with native_activity():
            with self._lock:
                self._check_open()
                self._require_idle("access store")
                self._busy = True
            try:
                yield
            finally:
                with self._lock:
                    self._busy = False

    @native_activity()
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._busy or self._executing or self._calls or self._readers:
                raise StoreBusyError("close store", "another operation is active")
            if self._memory_exported:
                raise StoreBusyError("close store", "a zero-copy memory view is still exported")
            self._closed = True
            group = self._group
            group.stores.discard(self)
            self._group = None
            last_store = not group.stores
        if last_store:
            group.close()
        self._module_context = None
        self._registered.clear()

    def __enter__(self) -> Self:
        with self._operation():
            return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_resources"):
            self.close()

    def _check_owner(self, value, cls):
        if not isinstance(value, cls):
            raise TypeError(f"expected {cls.__name__}")
        if value._store._closed:
            raise StoreClosedError("access reference", "originating store is closed")
        if value._store._group is not self._group:
            raise ValueError(f"{cls.__name__} belongs to a different store")

    def module_from_file(
        self, path: str | bytes | os.PathLike[str] | os.PathLike[bytes]
    ) -> Module:
        with self._operation():
            filename = os.fsencode(path)
            if b"\0" in filename:
                raise ValueError("module path cannot contain a NUL byte")
            return self._parse(self._runtime.parse_file, filename)

    def module_from_bytes(self, data: _Buffer) -> Module:
        with self._operation():
            return self._parse(self._api.parse_bytes, Bytes.wrap(data))

    def _parse(self, parse, source, context=None):
        if context is None:
            context = self._module_context
        ast = ct.c_void_p()
        with context.lock:
            result = parse(context.loader, ct.byref(ast), source)
        self._runtime.check("parse module", result)
        try:
            return Module._from_ast(context, ast)
        except BaseException:
            self._runtime.ast_delete(ast)
            raise

    def _check_module(self, module, profile=None):
        if not isinstance(module, Module):
            raise TypeError("expected Module")
        if profile is None:
            profile = self._module_context.profile
        if profile != module._context.profile:
            raise ValueError(
                "module requires matching Wasm proposals and AOT loader mode"
            )

    def _validate(self, module, profile=None):
        self._check_module(module, profile)
        module._context.validate(module)

    def validate(self, module: Module) -> None:
        with self._operation():
            self._validate(module)

    def _renew_native_store(self, *, exclude: str | None = None):
        # WasmEdge 0.18.1 retains only the last failed instance in each native
        # store. Earlier start functions may have published live references.
        handle = self._api.store_create()
        if not handle:
            raise WasmEdgeError("create store", "native allocation failed")
        try:
            for name, instance in self._registered.items():
                if name == exclude:
                    continue
                self._runtime.check(
                    "register module",
                    self._api.register_host(
                        self._executor, handle, instance._handle, _name(name)
                    ),
                )
            self._resources.callback(self._api.store_delete, handle)
        except BaseException:
            self._api.store_delete(handle)
            raise
        self._handle = handle
        self._has_failed_instance = False

    def instantiate(self, module: Module, *, name: str | None = None) -> Instance:
        with self._operation():
            return self._instantiate(module, name, None)

    def _instantiate(self, module, name, execution):
        self._validate(module, execution.module_context.profile if execution else None)
        if self._has_failed_instance:
            self._renew_native_store()
        native = ct.c_void_p()
        executor = execution.executor if execution else self._executor
        args = (executor, ct.byref(native), self._handle, module._handle)
        self._modules.add(module)
        with self._route_callbacks(executor, execution):
            if name is None:
                result = self._api.instantiate(*args)
            else:
                result = self._api.register(*args, _name(name))
            if result.code and (name is None or name not in self._registered):
                self._has_failed_instance = True
            if result.code == TERMINATED:
                self._api.module_delete(native)
                raise WasmTerminationError(
                    "instantiate",
                    "Wasm start section terminated",
                    code=TERMINATED,
                    category=0,
                )
            self._runtime.check("instantiate", result)
        self._own(native, self._api.module_delete, "instance")
        instance = Instance._from_handle(self, native)
        instance._execution = execution
        if name is not None:
            self._registered[name] = instance
        return instance

    def run_async(
        self,
        source: Module | _wasi.PathLike | _Buffer,
        export: str,
        *args: object,
    ) -> AsyncCall[object]:
        """Load, instantiate and invoke an export under one cancelable native run."""
        return self._run_async(source, export, args, execution=None)

    def _run_async(self, source, export, args, *, execution, on_active=None):
        from ._compiler import _compiler_api

        config = execution.config if execution else self.config
        context = execution.module_context if execution else self._module_context
        native_config = execution.native_config if execution else self._native_config

        key = _name(export)
        if config.run_mode is _config.RunMode.JIT:
            raise ValueError(
                "the one-shot VM does not compile eager JIT; use open_module()"
            )
        if isinstance(source, (bytes, bytearray, memoryview)):
            source = Bytes.wrap(source)
        elif not isinstance(source, Module):
            source = os.path.abspath(os.fsencode(source))
            if b"\0" in source:
                raise ValueError("module path cannot contain a NUL byte")
        async_api = _async_api(self._bridge)

        def prepare(resources):
            if isinstance(source, Module):
                module = source
            elif isinstance(source, Bytes):
                module = self._parse(self._api.parse_bytes, source, context)
            else:
                module = self._parse(self._runtime.parse_file, source, context)
            self._validate(module, context.profile)
            descriptor = self._api.export_descriptors(module._handle).get(export)
            function_type = self._api.export_function_type(module._handle, descriptor)
            if function_type:
                signature = self._bridge.signature(function_type)
                params = self._bridge.encode_arguments(self, signature, args)
                result_count = len(signature.results)
            elif on_active is not None:
                params = ()
                result_count = 0
            else:
                raise KeyError(export)
            with ExitStack() as owned:
                registry = self._api.store_create()
                if not registry:
                    raise WasmEdgeError("create store", "native allocation failed")
                owned.callback(self._api.store_delete, registry)
                for name in self._runtime.import_modules(module._handle):
                    if name not in self._registered:
                        raise WasmEdgeError(
                            "link module",
                            f"unknown import module {name!r}",
                            code=0x302,
                            category=0,
                        )
                    self._runtime.check(
                        "link module",
                        self._api.register_host(
                            execution.executor if execution else self._executor,
                            registry,
                            self._registered[name]._handle,
                            _name(name),
                        ),
                    )
                vm = new_vm(
                    self._runtime,
                    (ct.c_char_p * 0)(),
                    False,
                    False,
                    native_config,
                    wasi=False,
                    store=registry,
                )
                owned.callback(self._runtime.vm_delete, vm)
                vm_api = _compiler_api(self._runtime)
                resources.enter_context(self._route_callbacks(vm_api.executor(vm), execution))
                if config._measure:
                    stats = vm_api.statistics(vm)
                    table = execution.cost_table if execution else self._cost_table
                    limit = execution.cost_limit if execution else self._cost_limit
                    if table is not None:
                        _config.set_cost_table(self._runtime, stats, table)
                    if limit is not None:
                        totals = (
                            execution.snapshot(self) if execution else self._snapshot_statistics()
                        )
                        _config.set_limit(self._runtime, stats, max(0, limit - totals.total_cost))
                    if execution:
                        resources.callback(execution.finish_run, self, stats)
                    else:
                        resources.callback(self._finish_run, stats)
                self._resources.callback(owned.pop_all().close)
            self._modules.add(module)

            if on_active is not None:
                def publish_active():
                    native = vm_api.active(vm)
                    if native:
                        instance = Instance._from_handle(self, native)
                        instance._execution = execution
                        on_active(instance)

                resources.callback(publish_active)

            def decode(status, outputs):
                if not function_type and vm_api.active(vm):
                    raise KeyError(export)
                return self._bridge.decode_results(self, status, outputs)

            return (
                lambda: async_api.run_module(
                    vm, module._handle, key, params or None, len(params)
                ),
                result_count,
                decode,
            )

        with ExitStack() as resources:
            resources.enter_context(self._execution_operation(execution))
            if isinstance(source, Module):
                self._check_module(source, context.profile)
            return AsyncCall._launch(
                resources.pop_all(),
                async_api,
                self,
                prepare,
                exclusive_executor=execution.executor if execution else self._executor,
            )

    def host_module(self, name: str, *, data: object = None) -> HostModule:
        with self._operation():
            native = self._own(
                self._api.module_create(_name(name)),
                self._api.module_delete,
                "host module",
            )
            module = HostModule._from_handle(self, native)
            module._host_state = _HostState(data)
            return module

    def _register_import(self, instance: Instance, name: str) -> None:
        result = self._api.register_host(
            self._executor, self._handle, instance._handle, _name(name)
        )
        self._runtime.check("register host module", result)
        self._registered[name] = instance

    def register(self, module: Instance, *, name: str | None = None) -> None:
        with self._operation():
            if not isinstance(module, Instance):
                raise TypeError("expected Instance")
            source = module._store
            if source._closed:
                raise StoreClosedError("register module", "originating store is closed")
            independent = source._group is not self._group
            with source._operation() if independent else nullcontext():
                if name is None:
                    name = _text(self._api.module_name(module._handle))
                if source is self:
                    provider = module
                elif isinstance(module, HostModule):
                    provider = HostModule._from_handle(self, module._handle)
                    provider._host_state = module._host_state
                elif isinstance(module, WasiInstance):
                    provider = WasiInstance._from_handle(self, module._handle)
                    provider._wasi_state = module._wasi_state
                else:
                    provider = Instance._from_handle(self, module._handle)
                self._register_import(provider, name)
                if independent:
                    with self._lock:
                        self._group.join(source._group)
                if isinstance(provider, HostModule):
                    provider._host_state.registered = True

    @contextmanager
    def _new_import(self, name: str) -> Iterator[ExitStack]:
        with self._operation():
            if name in self._registered:
                raise WasmEdgeError(
                    "register host module", f"{name!r} is already registered"
                )
            resources = ExitStack()
            try:
                yield resources
                self._resources.callback(resources.close)
            except BaseException:
                self._registered.pop(name, None)
                resources.close()
                raise

    def register_wasi(
        self,
        *,
        argv: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        preopens: Mapping[str, _wasi.PathLike | _wasi.Preopen] | None = None,
        stdin: _wasi.Stream = 0,
        stdout: _wasi.Stream = 1,
        stderr: _wasi.Stream = 2,
    ) -> WasiInstance:
        """Register WASI Preview 1 with explicit argv, environment and directory mappings.

        argv includes the program name. The store retains duplicates of the supplied
        stream descriptors for the WASI instance's lifetime.
        """
        name = "wasi_snapshot_preview1"
        with self._new_import(name) as resources, ExitStack() as pending:
            args, environ, dirs = _wasi.wasi_parameters(argv, env, preopens)
            fds = _wasi.duplicate_streams(pending, stdin, stdout, stderr)
            owned = set(fds)
            resources.callback(_wasi.close_streams, owned)
            pending.pop_all()
            native = self._runtime.create_wasi(
                args, len(args), environ, len(environ), dirs, len(dirs), *fds
            )
            resources.callback(self._api.module_delete, native)
            wasi = WasiInstance._from_handle(self, native)
            _wasi.check_fds(self._runtime, native, dirs, fds)
            wasi._wasi_state = _WasiState(owned, 3 + len(dirs))
            self._register_import(wasi, name)
            return wasi

    def register_plugin(
        self, plugin: Plugin | str, module: str, *, name: str | None = None
    ) -> Instance:
        """Create a loaded plugin module and register its factory name or supplied alias."""
        alias = module if name is None else name
        plugin_name = plugin.name if isinstance(plugin, Plugin) else plugin
        with self._new_import(alias) as resources:
            _name(alias)
            _name(plugin_name)
            _name(module)
            native = create_plugin_module(self._runtime, plugin_name, module)
            resources.callback(self._api.module_delete, native)
            instance = Instance._from_handle(self, native)
            self._register_import(instance, alias)
            return instance

    @property
    def modules(self) -> Mapping[str, Instance]:
        """Snapshot of the names available to newly instantiated guests."""
        with self._lookup():
            return dict(self._registered)

    def unregister(self, name: str) -> None:
        """Remove an import name. Existing instances and exports retain their providers."""
        with self._operation():
            if name not in self._registered:
                raise KeyError(name)
            self._renew_native_store(exclude=name)
            del self._registered[name]

    def register_wasi_nn(
        self, *, models: Sequence[Model] = (), accelerator: _Accelerator = "cpu"
    ) -> Instance:
        """Register the packaged GGML module with this store's model aliases."""
        name = "wasi_ephemeral_nn"
        with self._new_import(name) as resources:
            preloads = _preloads(models, accelerator)
            native = new_wasi_nn(self._runtime, preloads, accelerator == "cuda")
            resources.callback(self._api.module_delete, native)
            module = Instance._from_handle(self, native)
            self._register_import(module, name)
            return module

    def __getitem__(self, name: str) -> Instance:
        with self._lookup():
            return self._registered[name]
