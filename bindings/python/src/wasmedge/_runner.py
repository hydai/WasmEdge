# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import os

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from ._async import AsyncCall, _async_api
from ._bridge import get_bridge
from ._capi import (
    TERMINATED,
    WASI_HOST_REGISTRATION,
    String,
    WasmEdgeError,
    get_runtime,
    new_vm,
)
from ._compiler import _check_jit, _compiler_api
from ._config import Config, RunMode, Statistics, snapshot
from ._embedding_capi import embedding_api
from ._logging import native_activity
from ._wasi import (
    PathLike,
    Preopen,
    Stream,
    check_fds,
    duplicate_streams,
    wasi_parameters,
)
from ._wasi_nn import Model, _Accelerator, _preloads


@dataclass(frozen=True, slots=True)
class RunResult:
    """WASI command exit status and an optional snapshot of execution statistics."""

    exit_code: int
    statistics: Statistics | None = None


@native_activity()
def run_wasi(
    module: PathLike,
    *,
    config: Config | None = None,
    args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    preopens: Mapping[str, PathLike | Preopen] | None = None,
    stdin: Stream = 0,
    stdout: Stream = 1,
    stderr: Stream = 2,
    models: Sequence[Model] = (),
    accelerator: _Accelerator = "cpu",
) -> RunResult:
    """Run a Preview 1 command synchronously in a new VM.

    The guest receives the module filename as argv[0], followed by args.
    Supply guest-to-host directory mappings via preopens. Streams accept
    open file objects with fileno() or integer file descriptors. Native
    backend logging and streaming output use the host process streams.

    On Linux x86_64, accelerator selects the CPU or CUDA plugin for this process.
    Linux aarch64 uses the CPU plugin.
    On macOS, CPU and Metal share a plugin. The guest's GGML graph metadata
    controls actual layer offload. Guest traps raise WasmEdgeError.
    """
    with ExitStack() as resources:
        command = _Command(
            resources,
            module,
            config,
            args,
            env,
            preopens,
            stdin,
            stdout,
            stderr,
            models,
            accelerator,
        )
        runtime, vm, ast = command.open(resources)
        runtime.check("load", runtime.load(vm, ast))
        runtime.check("validate", runtime.validate(vm))
        result = runtime.instantiate(vm)
        runtime.check("instantiate", result)
        if result.code != TERMINATED:
            start = String.wrap(b"_start")
            signature = runtime.signature(vm, start)
            if not signature or runtime.arity(signature) or runtime.results(signature):
                raise WasmEdgeError(
                    "invoke _start", "expected a command export _start: () -> ()"
                )
            runtime.check("invoke _start", runtime.execute(vm, start, None, 0, None, 0))
        return command.result()


def run_wasi_async(
    module: PathLike,
    *,
    config: Config | None = None,
    args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    preopens: Mapping[str, PathLike | Preopen] | None = None,
    stdin: Stream = 0,
    stdout: Stream = 1,
    stderr: Stream = 2,
    models: Sequence[Model] = (),
    accelerator: _Accelerator = "cpu",
) -> AsyncCall[RunResult]:
    """Run a WASI command with a native cancelable start section and entry point."""
    with ExitStack() as resources:
        resources.enter_context(native_activity())
        command = _Command(
            resources,
            module,
            config,
            args,
            env,
            preopens,
            stdin,
            stdout,
            stderr,
            models,
            accelerator,
        )
        if command.config.run_mode is RunMode.JIT:
            raise ValueError(
                "the one-shot VM does not compile eager JIT; use open_module()"
            )
        bridge = get_bridge(command.runtime)
        api = _async_api(bridge)

        def prepare(ownership):
            runtime, vm, ast = command.open(ownership)
            types = embedding_api(runtime)
            exports = types.export_descriptors(ast)
            name = "_start"
            signature = types.export_function_type(ast, exports.get(name))
            valid = (
                signature
                and not runtime.arity(signature)
                and not runtime.results(signature)
            )
            if not valid:
                # A start section can exit before the command needs an export.
                while name in exports:
                    name += "\0"
            key = String.wrap(name.encode())

            def decode(status, _):
                if not valid and status.code == 5:
                    raise WasmEdgeError(
                        "invoke _start", "expected a command export _start: () -> ()"
                    )
                runtime.check("run WASI command", status)
                return command.result()

            return lambda: api.run_module(vm, ast, key, None, 0), 0, decode

        return AsyncCall._launch(resources.pop_all(), api, None, prepare)


class _Command:
    def __init__(
        self,
        resources,
        module,
        config,
        args,
        env,
        preopens,
        stdin,
        stdout,
        stderr,
        models,
        accelerator,
    ):
        if config is None:
            config = Config()
        if not isinstance(config, Config):
            raise TypeError("config must be a Config")
        self.config = config
        self.path = Path(module).absolute()
        self.argv, self.environ, self.dirs = wasi_parameters(
            args, env, preopens, program_name=os.fsencode(self.path.name)
        )
        self.preloads = _preloads(models, accelerator)
        self.fds = duplicate_streams(resources, stdin, stdout, stderr)
        self.accelerator = accelerator
        self.runtime = get_runtime()

    def open(self, resources):
        runtime = self.runtime
        conf = resources.enter_context(self.config._configure(runtime))
        _check_jit(runtime, self.config, conf)
        ast = resources.enter_context(runtime.parsed_module(self.path, conf))
        use_nn = (
            bool(self.preloads) or self.accelerator != "cpu" or runtime.needs_nn(ast)
        )
        vm = new_vm(runtime, self.preloads, use_nn, self.accelerator == "cuda", conf)
        resources.callback(runtime.vm_delete, vm)
        self.stats = (
            _compiler_api(runtime).statistics(vm) if self.config._measure else None
        )
        self.config._apply_statistics(runtime, self.stats)
        self.wasi = runtime.import_module(vm, WASI_HOST_REGISTRATION)
        if not self.wasi:
            raise WasmEdgeError("initialize WASI", "missing Preview 1 module")
        runtime.init_wasi(
            self.wasi,
            self.argv,
            len(self.argv),
            self.environ,
            len(self.environ),
            self.dirs,
            len(self.dirs),
            *self.fds,
        )
        check_fds(runtime, self.wasi, self.dirs, self.fds)
        return runtime, vm, ast

    def result(self):
        return RunResult(
            self.runtime.exit_code(self.wasi),
            snapshot(self.runtime, self.stats, self.config),
        )
