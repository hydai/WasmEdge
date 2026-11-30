# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import ctypes as ct
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from ._capi import (
    TERMINATED,
    WASI_HOST_REGISTRATION,
    String,
    WasmEdgeError,
    get_runtime,
    new_vm,
)


class _HasFileno(Protocol):
    def fileno(self) -> int:
        ...


_Path = str | os.PathLike[str]
_Stream = int | _HasFileno
_Accelerator = Literal["cpu", "metal", "cuda"]


@dataclass(frozen=True, slots=True)
class Model:
    """A host GGUF file registered under the guest's WASI-NN model alias."""

    alias: str
    path: _Path
    backend: Literal["ggml"] = "ggml"


@dataclass(frozen=True, slots=True)
class RunResult:
    """Exit status returned by a WASI command, including explicit proc_exit."""

    exit_code: int


def _strings(values: Sequence[bytes]):
    if any(b"\0" in value for value in values):
        raise ValueError("WASI strings cannot contain NUL bytes")
    return (ct.c_char_p * len(values))(*values)


def _preloads(models: Sequence[Model], accelerator: _Accelerator):
    if accelerator not in ("cpu", "metal", "cuda"):
        raise ValueError(f"unknown accelerator: {accelerator}")
    if accelerator == "metal" and sys.platform != "darwin":
        raise ValueError("the Metal plugin requires macOS")
    if accelerator == "cuda" and sys.platform != "linux":
        raise ValueError("the CUDA plugin requires Linux")
    device = b"cpu" if accelerator == "cpu" else b"gpu"
    aliases = set()
    values = []
    for model in models:
        if model.backend != "ggml":
            raise ValueError(f"unsupported model backend: {model.backend}")
        if not model.alias or ":" in model.alias or model.alias in aliases:
            raise ValueError(f"invalid or duplicate model alias: {model.alias!r}")
        aliases.add(model.alias)
        path = Path(model.path).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"expected a regular GGUF model file: {path}")
        with path.open("rb"):
            pass
        encoded_path = os.fsencode(path)
        sections = encoded_path.split(b":")
        if not sections[-1] or sections[-1] in sections[:-1]:
            raise ValueError(f"WasmEdge 0.18.1 cannot encode this model path: {path}")
        values.append(b":".join((model.alias.encode(), b"ggml", device, encoded_path)))
    return _strings(values)


def _guest_directory_name(path: str) -> str:
    """Match WasmEdge 0.18.1 VINode::canonicalGuest for preopen names."""
    parts = []
    for part in path.split("/"):
        if not part:
            continue
        if part == "..":
            if parts:
                parts.pop()
        elif not part.startswith(".") or len(parts) != 1:
            parts.append(part)
    return "/".join(parts) or "/"


def _directories(preopens: Mapping[str, _Path] | None):
    values = []
    names = set()
    for guest, host in (preopens or {}).items():
        directory = Path(host).resolve(strict=True)
        if not directory.is_dir():
            raise NotADirectoryError(str(directory))
        if not guest or ":" in guest or ":" in str(directory):
            raise ValueError(
                "WasmEdge 0.18.1 requires nonempty, colon-free directory mappings"
            )
        name = _guest_directory_name(guest)
        if name in names:
            raise ValueError(f"duplicate WASI directory mapping for {name!r}")
        names.add(name)
        values.append(guest.encode() + b":" + os.fsencode(directory))
    return _strings(values)


def _environment(env: Mapping[str, str] | None):
    values = []
    for key, value in (env or {}).items():
        if not key or "=" in key:
            raise ValueError(f"invalid environment variable name: {key!r}")
        values.append(key.encode() + b"=" + value.encode())
    return _strings(values)


def run_wasi(
    module: _Path,
    *,
    args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    preopens: Mapping[str, _Path] | None = None,
    stdin: _Stream = 0,
    stdout: _Stream = 1,
    stderr: _Stream = 2,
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
    path = Path(module)
    if isinstance(args, (str, bytes)):
        raise TypeError("args must be a sequence of individual argument strings")
    if any(not isinstance(value, str) for value in args):
        raise TypeError("each WASI argument must be a string")
    argv = _strings([os.fsencode(path.name), *(value.encode() for value in args)])
    environ = _environment(env)
    dirs = _directories(preopens)
    preloads = _preloads(models, accelerator)

    with ExitStack() as resources:
        fds = []
        for stream in (stdin, stdout, stderr):
            fd = os.dup(stream if isinstance(stream, int) else stream.fileno())
            resources.callback(os.close, fd)
            fds.append(fd)

        runtime = get_runtime()
        with runtime.parsed_module(path) as ast:
            use_nn = bool(models) or accelerator != "cpu" or runtime.needs_nn(ast)
            vm = new_vm(runtime, preloads, use_nn, accelerator == "cuda")
            resources.callback(runtime.vm_delete, vm)
            runtime.check("load", runtime.load(vm, ast))
        wasi = runtime.import_module(vm, WASI_HOST_REGISTRATION)
        if not wasi:
            raise WasmEdgeError("initialize WASI", "missing Preview 1 module")
        runtime.init_wasi(
            wasi, argv, len(argv), environ, len(environ), dirs, len(dirs), *fds
        )
        for guest_fd in range(3 + len(dirs)):
            handle = ct.c_uint64()
            if runtime.native_fd(wasi, guest_fd, ct.byref(handle)) != 0:
                raise WasmEdgeError(
                    "initialize WASI", f"could not map guest fd {guest_fd}"
                )

            if guest_fd < len(fds) and handle.value != fds[guest_fd]:
                raise WasmEdgeError(
                    "initialize WASI", f"unexpected mapping for guest fd {guest_fd}"
                )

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
        return RunResult(runtime.exit_code(wasi))
