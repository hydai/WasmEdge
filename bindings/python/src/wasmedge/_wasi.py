# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Shared construction and validation of WASI Preview 1 host inputs."""

import ctypes as ct
import os
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, KW_ONLY
from pathlib import Path
from typing import Protocol

from ._capi import Runtime, WasmEdgeError


class _HasFileno(Protocol):
    def fileno(self) -> int:
        ...


PathLike = str | os.PathLike[str]
Stream = int | _HasFileno


@dataclass(frozen=True, slots=True)
class Preopen:
    """A directory mapping with optional read-only WASI rights."""

    path: PathLike
    _: KW_ONLY
    read_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.read_only, bool):
            raise TypeError("read_only must be a bool")


def _strings(values: Sequence[bytes]):
    if len(values) > 0xFFFFFFFF:
        raise OverflowError("WASI string count exceeds uint32 length")
    if any(b"\0" in value for value in values):
        raise ValueError("WASI strings cannot contain NUL bytes")
    return (ct.c_char_p * len(values))(*values)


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


def _directories(preopens: Mapping[str, PathLike | Preopen] | None):
    values = []
    names = set()
    for guest, host in (preopens or {}).items():
        mapping = host if isinstance(host, Preopen) else Preopen(host)
        directory = Path(mapping.path).resolve(strict=True)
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
        mode = b":readonly" if mapping.read_only else b""
        values.append(guest.encode() + b":" + os.fsencode(directory) + mode)
    return _strings(values)


def _environment(env: Mapping[str, str] | None):
    values = []
    for key, value in (env or {}).items():
        if not key or "=" in key:
            raise ValueError(f"invalid environment variable name: {key!r}")
        values.append(key.encode() + b"=" + value.encode())
    return _strings(values)


def wasi_parameters(
    argv: Sequence[str],
    env: Mapping[str, str] | None,
    preopens: Mapping[str, PathLike | Preopen] | None,
    *,
    program_name: bytes | None = None,
):
    if isinstance(argv, (str, bytes)):
        raise TypeError("WASI arguments must be a sequence of individual strings")
    encoded = [] if program_name is None else [program_name]
    for arg in argv:
        if not isinstance(arg, str):
            raise TypeError("each WASI argument must be a string")
        encoded.append(arg.encode())
    return _strings(encoded), _environment(env), _directories(preopens)


def duplicate_streams(
    resources: ExitStack, stdin: Stream, stdout: Stream, stderr: Stream
) -> list[int]:
    fds = []
    for stream in (stdin, stdout, stderr):
        fd = os.dup(stream if isinstance(stream, int) else stream.fileno())
        resources.callback(os.close, fd)
        fds.append(fd)
    return fds


def close_streams(owned: set[int]) -> None:
    while owned:
        os.close(owned.pop())


def native_fd(runtime: Runtime, wasi: int, guest_fd: int) -> int | None:
    handle = ct.c_uint64()
    if runtime.native_fd(wasi, guest_fd, ct.byref(handle)):
        return None
    return handle.value


def check_fds(runtime: Runtime, wasi: int, dirs, fds: Sequence[int]) -> None:
    for guest_fd in range(3 + len(dirs)):
        handle = native_fd(runtime, wasi, guest_fd)
        if handle is None:
            raise WasmEdgeError("initialize WASI", f"could not map guest fd {guest_fd}")

        if guest_fd < len(fds) and handle != fds[guest_fd]:
            raise WasmEdgeError(
                "initialize WASI", f"unexpected mapping for guest fd {guest_fd}"
            )
