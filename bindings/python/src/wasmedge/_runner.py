# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import os
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from ._capi import (
    TERMINATED,
    WASI_HOST_REGISTRATION,
    String,
    WasmEdgeError,
    get_runtime,
    new_vm,
)
from ._compiler import _check_jit, _compiler_api
from ._config import Config, Statistics, snapshot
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

    On Linux, accelerator selects the CPU or CUDA plugin for this process.
    On macOS, CPU and Metal share a plugin. The guest's GGML graph metadata
    controls actual layer offload. Guest traps raise WasmEdgeError.
    """
    if config is None:
        config = Config()
    if not isinstance(config, Config):
        raise TypeError("config must be a Config")
    path = Path(module)
    argv, environ, dirs = wasi_parameters(
        args, env, preopens, program_name=os.fsencode(path.name)
    )
    preloads = _preloads(models, accelerator)

    with ExitStack() as resources:
        fds = duplicate_streams(resources, stdin, stdout, stderr)

        runtime = get_runtime()
        conf = resources.enter_context(config._configure(runtime))
        _check_jit(runtime, config, conf)
        with runtime.parsed_module(path, conf) as ast:
            use_nn = bool(models) or accelerator != "cpu" or runtime.needs_nn(ast)
            vm = new_vm(runtime, preloads, use_nn, accelerator == "cuda", conf)
            resources.callback(runtime.vm_delete, vm)
            runtime.check("load", runtime.load(vm, ast))
        stats = _compiler_api(runtime).statistics(vm) if config._measure else None
        config._apply_statistics(runtime, stats)
        wasi = runtime.import_module(vm, WASI_HOST_REGISTRATION)
        if not wasi:
            raise WasmEdgeError("initialize WASI", "missing Preview 1 module")
        runtime.init_wasi(
            wasi, argv, len(argv), environ, len(environ), dirs, len(dirs), *fds
        )
        check_fds(runtime, wasi, dirs, fds)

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
        return RunResult(runtime.exit_code(wasi), snapshot(runtime, stats, config))
