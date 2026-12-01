# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Native ahead-of-time compilation and the active-module VM workflow."""

import ctypes as ct
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from ._capi import TERMINATED, Result, String, WasmEdgeError, get_runtime, new_vm
from ._config import Config, Proposal, RunMode, _config_api, set_cost_table
from ._embedding import (
    Instance,
    Module,
    Store,
    WasmTerminationError,
    _module_profile,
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


def _load_active(store, source, config, *, shared):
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
            execution = _VMExecution(config, conf, executor, stats)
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
        instance = Instance._from_handle(store, native)
        instance._execution = execution
        return instance


@contextmanager
def open_module(
    source: PathLike | bytes | bytearray | memoryview | Module,
    *,
    store: Store | None = None,
    config: Config | None = None,
    configure_imports: Callable[[Store], None] | None = None,
) -> Iterator[Instance]:
    """Load a core module into a new VM and yield its active instance.

    Accepts a filename, a bytes-like object or a compatible parsed Module.
    When store is supplied, it provides the imports and owns the VM and its
    exports until the store closes. The VM defaults to that store's config.
    Otherwise a private store owns the VM for the duration of this block.

    configure_imports receives the owning store before the VM loads the guest.
    Dependencies instantiated there use the store's execution mode. A private
    store uses the interpreter to link dependencies for an eager JIT guest.
    """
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
        yield _load_active(store, source, config, shared=True)
        return
    linker_config = (
        replace(config, run_mode=RunMode.INTERPRETER)
        if config.run_mode is RunMode.JIT
        else config
    )
    with Store(linker_config) as store:
        if configure_imports is not None:
            configure_imports(store)
        yield _load_active(store, source, config, shared=False)
