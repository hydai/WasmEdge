# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Native ahead-of-time compilation and the active-module VM workflow."""

import ctypes as ct
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _config
from ._async import AsyncCall
from ._capi import TERMINATED, Result, String, WasmEdgeError, get_runtime, new_vm, unsigned
from ._config import Config, Proposal, RunMode, _config_api, set_cost_table
from ._embedding import (
    Function,
    Instance,
    Module,
    Store,
    WasmTerminationError,
    _ModuleContext,
    _NativeObject,
    _module_profile,
    _name,
    _VMExecution,
)
from ._embedding_capi import Bytes
from ._logging import native_activity
from ._wasi import PathLike


class _CompilerAPI:
    def __init__(self, runtime):
        ptr = ct.c_void_p
        path = ct.c_char_p
        declare = runtime.declare
        self.create = declare("CompilerCreate", ptr, ptr)
        self.delete = declare("CompilerDelete", None, ptr)
        self.compile_file = declare("CompilerCompile", Result, ptr, path, path)
        self.compile_bytes = declare(
            "CompilerCompileFromBytes", Result, ptr, Bytes, path
        )
        self.find_module = declare("StoreFindModule", ptr, ptr, String)
        self.store_count = declare("StoreListModuleLength", ct.c_uint32, ptr)
        self.store_list = declare(
            "StoreListModule", ct.c_uint32, ptr, ct.POINTER(String), ct.c_uint32
        )
        self.unregister = declare("VMDeleteRegisteredModule", None, ptr, String)
        self.active = declare("VMGetActiveModule", ptr, ptr)
        self.load_file = declare("VMLoadWasmFromFile", Result, ptr, path)
        self.load_bytes = declare("VMLoadWasmFromBytes", Result, ptr, Bytes)
        self.executor = declare("VMGetExecutorContext", ptr, ptr)
        self.statistics = declare("VMGetStatisticsContext", ptr, ptr)

    def registered_names(self, registry):
        names = (String * self.store_count(registry))()
        self.store_list(registry, names, len(names))
        return {ct.string_at(name.buf, name.length) for name in names}


_compiler_api = cache(_CompilerAPI)


@native_activity()
def compiler_available() -> bool:
    """Return whether the loaded runtime can create an LLVM compiler."""
    api = _compiler_api(get_runtime())
    compiler = api.create(None)
    if not compiler:
        return False
    api.delete(compiler)
    return True


def _check_llvm_config(runtime, conf):
    if _config_api(runtime).has(conf, Proposal.ANNOTATIONS.value):
        raise WasmEdgeError(
            "configure compiler", "LLVM does not support the annotations proposal"
        )


def _check_jit(runtime, config, conf):
    if config.run_mode is RunMode.JIT:
        if not compiler_available():
            raise WasmEdgeError(
                "configure JIT", "the loaded runtime has no LLVM compiler"
            )
        _check_llvm_config(runtime, conf)


def _path(value: PathLike) -> bytes:
    raw = os.fsencode(value)
    if b"\0" in raw:
        raise ValueError("path cannot contain a NUL byte")
    return raw


@native_activity()
def _compile(source, destination, config, *, from_file):
    if config is None:
        config = Config()
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    target = Path(destination)
    _path(target)
    runtime = get_runtime()
    api = _compiler_api(runtime)
    with config._configure(runtime) as conf:
        _check_llvm_config(runtime, conf)
        compiler = api.create(conf)
        if not compiler:
            raise WasmEdgeError(
                "create compiler", "the loaded runtime has no LLVM compiler"
            )
        try:
            with TemporaryDirectory(dir=target.parent) as work:
                artifact = Path(work) / target.name
                compile_source = api.compile_file if from_file else api.compile_bytes
                runtime.check(
                    "compile module", compile_source(compiler, source, _path(artifact))
                )
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise WasmEdgeError(
                        "compile module", "native linker produced no artifact"
                    )
                os.replace(artifact, target)
        finally:
            api.delete(compiler)
    return target


def compile_file(
    source: PathLike, destination: PathLike, *, config: Config | None = None
) -> Path:
    """Compile a core Wasm file and publish the artifact at destination on success."""
    return _compile(_path(source), destination, config, from_file=True)


def compile_bytes(
    data: bytes | bytearray | memoryview,
    destination: PathLike,
    *,
    config: Config | None = None,
) -> Path:
    """Compile a Wasm buffer to a universal Wasm or native shared-library artifact."""
    return _compile(Bytes.wrap(data), destination, config, from_file=False)


class VM(_NativeObject):
    """A native execution context with its own executor and registered-function access."""

    def __init__(self) -> None:
        raise TypeError("create a VM with open_vm() or open_module()")

    @classmethod
    def _create(cls, store, execution):
        vm = object.__new__(cls)
        vm._store = store
        vm._execution = execution
        vm._active_instance = None
        store._enable_vm_calls(execution)
        return vm

    @property
    def store(self) -> Store:
        return self._store

    @property
    def config(self) -> Config:
        return self._execution.config if self._execution else self._store.config

    @property
    def statistics(self) -> _config.Statistics | None:
        if self._execution is None:
            return self._store.statistics
        with self._store._execution_operation(self._execution):
            return self._execution.snapshot(self._store)

    @property
    def active_instance(self) -> Instance | None:
        """The latest successfully instantiated anonymous guest on this VM."""
        with self._store._lock:
            self._store._check_open()
            return self._active_instance

    def _activate(self, instance):
        with self._store._lock:
            self._active_instance = instance

    def _bind(self, native):
        function = Function._from_handle(self._store, native)
        function._execution = self._execution
        function._explicit_execution = True
        return function

    def bind_function(self, function: Function) -> Function:
        """Bind an existing function to this VM's executor for future calls."""
        with self._store._lookup():
            self._store._check_owner(function, Function)
            return self._bind(function._handle)

    def registered_function(self, module: str, export: str) -> Function:
        """Resolve a named function for synchronous or asynchronous calls on this VM."""
        store = self._store
        with store._lookup():
            provider = _compiler_api(store._runtime).find_module(
                store._handle, _name(module)
            )
            if not provider:
                raise KeyError(module)
            native = store._api.find_function(provider, _name(export))
            if not native:
                raise KeyError(export)
            return self._bind(native)

    @property
    def _module_context(self):
        return self._execution.module_context if self._execution else self._store._module_context

    def _load(self, source):
        store = self._store
        context = self._module_context
        if isinstance(source, Module):
            store._check_module(source, context.profile)
            return source
        if isinstance(source, (bytes, bytearray, memoryview)):
            return store._parse(store._api.parse_bytes, Bytes.wrap(source), context)
        return store._parse(store._runtime.parse_file, _path(source), context)

    def load(self, source: PathLike | bytes | bytearray | memoryview | Module) -> Module:
        """Parse a module under this VM's loader settings for reflection and validation."""
        with self._store._operation():
            return self._load(source)

    def validate(self, module: Module) -> None:
        """Validate a parsed module under this VM's proposal and loading profile."""
        with self._store._operation():
            self._store._validate(module, self._module_context.profile)

    def instantiate(
        self,
        source: PathLike | bytes | bytearray | memoryview | Module,
        *,
        name: str | None = None,
    ) -> Instance:
        """Instantiate a fresh module with this VM's executor and optional import name."""
        store = self._store
        with store._operation():
            module = self._load(source)
            instance = store._instantiate(module, name, self._execution)
            if name is None:
                self._activate(instance)
            return instance

    def run_async(
        self,
        source: PathLike | bytes | bytearray | memoryview | Module,
        export: str,
        *args: object,
    ) -> AsyncCall[object]:
        """Prepare and execute a fresh guest under this VM's execution settings."""
        return self._store._run_async(
            source, export, args, execution=self._execution, on_active=self._activate
        )

    def reserve_concurrency(self, count: int) -> None:
        """Reserve at least count concurrent function calls on this idle VM.

        Metered VMs initially support two simultaneous calls. Unmetered VMs
        allocate executors on demand. Each call can be cancelled independently.
        """
        self._store._reserve_vm_calls(self._execution, count)

    def set_cost_limit(self, limit: int | None) -> None:
        """Change this VM's cumulative budget between invocations."""
        execution = self._execution
        if execution is None:
            self._store.set_cost_limit(limit)
            return
        with self._store._execution_operation(execution):
            if not execution.config._measure_cost:
                raise ValueError("enable cost measurement when creating the VM")
            execution.cost_limit = None if limit is None else unsigned(limit, 64)
            execution.restore_cost_limit(self._store)

    def set_cost_table(self, costs: Sequence[int]) -> None:
        """Change this VM's opcode costs while preserving accumulated measurements."""
        execution = self._execution
        if execution is None:
            self._store.set_cost_table(costs)
            return
        with self._store._execution_operation(execution):
            if not execution.config._measure_cost:
                raise ValueError("enable cost measurement when creating the VM")
            execution.cost_table = set_cost_table(
                self._store._runtime, execution.statistics, costs
            )

    def reset_statistics(self) -> None:
        """Start a new measurement interval with this VM's current cost settings."""
        execution = self._execution
        if execution is None:
            self._store.reset_statistics()
            return
        with self._store._execution_operation(execution):
            _config.clear(self._store._runtime, execution.statistics)
            execution.run_totals = None
            execution.restore_cost_limit(self._store)


class VMInstance(Instance):
    """A VM's active guest and its typed exports."""

    @property
    def vm(self) -> VM:
        return self._vm


def _start_vm(store, source, config, *, shared):
    runtime = store._runtime
    api = _compiler_api(runtime)
    with store._operation(), ExitStack() as resources:
        conf = resources.enter_context(config._configure(runtime))
        _check_jit(runtime, config, conf)
        if isinstance(source, Module):
            store._validate(source, _module_profile(runtime, conf, config.run_mode))
        if store._has_failed_instance:
            store._renew_native_store()
        if shared:
            providers = api.registered_names(store._handle)
        vm = new_vm(
            runtime,
            (ct.c_char_p * 0)(),
            False,
            False,
            conf,
            wasi=False,
            store=store._handle,
        )
        resources.callback(runtime.vm_delete, vm)
        executor = api.executor(vm)
        stats = api.statistics(vm) if config._measure else None
        execution = None
        if shared:
            for name in api.registered_names(store._handle) - providers:
                api.unregister(vm, String.wrap(name))
            context = _ModuleContext(store, conf, config.run_mode)
            execution = _VMExecution(
                config, conf, executor, stats, context, config.cost_limit, config.cost_table
            )
            config._apply_statistics(runtime, stats)
        else:
            store._run_totals = store._snapshot_statistics()
            store._executor = executor
            store._statistics = stats
            store._native_config = conf
            store._config = config
            store._restore_cost_limit()
            if store._cost_table is not None:
                set_cost_table(runtime, stats, store._cost_table)
        if source is None:
            store._resources.callback(resources.pop_all().close)
            return VM._create(store, execution), None
        if isinstance(source, Module):
            loaded = runtime.load(vm, source._handle)
        elif isinstance(source, (bytes, bytearray, memoryview)):
            loaded = api.load_bytes(vm, Bytes.wrap(source))
        else:
            loaded = api.load_file(vm, _path(source))
        runtime.check("load module", loaded)
        runtime.check("validate module", runtime.validate(vm))
        if isinstance(source, Module):
            store._modules.add(source)
        store._resources.callback(resources.pop_all().close)
        with store._route_callbacks(executor, execution):
            result = runtime.instantiate(vm)
            store._has_failed_instance = bool(result.code)
            runtime.check("instantiate", result)
            if result.code == TERMINATED:
                raise WasmTerminationError(
                    "instantiate",
                    "Wasm start section terminated",
                    code=TERMINATED,
                    category=0,
                )
        native = api.active(vm)
        if not native:
            raise WasmEdgeError("instantiate", "VM has no active core module")
        machine = VM._create(store, execution)
        instance = VMInstance._from_handle(store, native)
        instance._execution = execution
        instance._vm = machine
        machine._activate(instance)
        return machine, instance


@contextmanager
def _opened_vm(source, store, config, configure_imports):
    if store is not None and not isinstance(store, Store):
        raise TypeError("store must be a Store")
    if config is None:
        config = store.config if store is not None else Config()
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    if store is not None:
        if configure_imports is not None:
            with store._operation():
                pass
            configure_imports(store)
        yield _start_vm(store, source, config, shared=True)
        return
    linker_config = (
        replace(config, run_mode=RunMode.INTERPRETER)
        if config.run_mode is RunMode.JIT
        else config
    )
    with Store(linker_config) as store:
        if configure_imports is not None:
            configure_imports(store)
        yield _start_vm(store, source, config, shared=False)


@contextmanager
def open_vm(
    *,
    store: Store | None = None,
    config: Config | None = None,
    configure_imports: Callable[[Store], None] | None = None,
) -> Iterator[VM]:
    """Create a VM for invoking registered functions and instantiating modules."""
    with _opened_vm(None, store, config, configure_imports) as (vm, _):
        yield vm


@contextmanager
def open_module(
    source: PathLike | bytes | bytearray | memoryview | Module,
    *,
    store: Store | None = None,
    config: Config | None = None,
    configure_imports: Callable[[Store], None] | None = None,
) -> Iterator[VMInstance]:
    """Load a core module into a new VM and yield its active instance.

    Accepts a filename, a bytes-like object or a compatible parsed Module.
    When store is supplied, it provides the imports and owns the VM and its
    exports until the store closes. The VM defaults to that store's config.
    Otherwise a private store owns the VM for the duration of this block.

    configure_imports receives the owning store before the VM loads the guest.
    Dependencies instantiated there use the store's execution mode. A private
    store uses the interpreter to link dependencies for an eager JIT guest.
    """
    if source is None:
        raise TypeError("open_module requires a source module")
    with _opened_vm(source, store, config, configure_imports) as (_, instance):
        yield instance
