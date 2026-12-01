# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Process-wide logging for the bundled WasmEdge library."""

import ctypes as ct
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import cache
from queue import Empty, SimpleQueue
from threading import RLock

from ._capi import String, WasmEdgeError, get_runtime


class LogLevel(Enum):
    TRACE = 0
    DEBUG = 1
    INFO = 2
    WARNING = 3
    ERROR = 4
    CRITICAL = 5
    OFF = 6


@dataclass(frozen=True, slots=True)
class LogRecord:
    level: LogLevel
    message: str
    logger: str
    timestamp: int
    thread_id: int


class LogCapture:
    """A queue of runtime records collected across native threads."""

    def __init__(self):
        self._queue: SimpleQueue[LogRecord] = SimpleQueue()

    def drain(self) -> tuple[LogRecord, ...]:
        records = []
        while True:
            try:
                records.append(self._queue.get_nowait())
            except Empty:
                return tuple(records)


class _Message(ct.Structure):
    _fields_ = [
        ("message", String),
        ("logger", String),
        ("level", ct.c_int),
        ("timestamp", ct.c_long),
        ("thread_id", ct.c_uint64),
    ]


_lock = RLock()
_active = 0
_installed = False
_targets: tuple[LogCapture, ...] = ()
_level = LogLevel.INFO


@ct.CFUNCTYPE(None, ct.POINTER(_Message))
def _receive(pointer):
    targets = _targets
    if targets:
        msg = pointer.contents
        record = LogRecord(
            LogLevel(msg.level),
            ct.string_at(msg.message.buf, msg.message.length).decode(
                "utf-8", "replace"
            ),
            ct.string_at(msg.logger.buf, msg.logger.length).decode("utf-8", "replace"),
            msg.timestamp,
            msg.thread_id,
        )
        for target in targets:
            target._queue.put(record)


@cache
def _api():
    declare = get_runtime().declare
    return (
        declare("LogSetCallback", None, ct.c_void_p),
        declare("LogSetLevel", None, ct.c_int),
        declare("LogOff", None),
    )


def _apply_level(level):
    _, set_level, off = _api()
    if level is LogLevel.OFF:
        off()
    else:
        set_level(level.value)


def get_log_level() -> LogLevel:
    """Return the process log threshold selected through this SDK."""
    with _lock:
        return _level


def set_log_level(level: LogLevel) -> None:
    """Set the native log threshold for this process."""
    if not isinstance(level, LogLevel):
        raise TypeError("level must be a LogLevel")
    global _level
    with _lock:
        _apply_level(level)
        _level = level


def _restore_if_idle():
    global _installed
    if _installed and not _targets and not _active:
        _api()[0](None)
        _installed = False
        _apply_level(_level)


@contextmanager
def native_activity():
    global _active
    with _lock:
        _active += 1
    try:
        yield
    finally:
        with _lock:
            _active -= 1
            _restore_if_idle()


@contextmanager
def capture_logs():
    """Collect native log records until scope exit. Enter before starting native work."""
    global _targets, _installed
    capture = LogCapture()
    with _lock:
        if not _installed:
            if _active:
                raise WasmEdgeError("capture logs", "native work is in progress")
            _api()[0](ct.cast(_receive, ct.c_void_p))
            _installed = True
            _apply_level(_level)
        _targets += (capture,)
    try:
        yield capture
    finally:
        with _lock:
            _targets = tuple(target for target in _targets if target is not capture)
            _restore_if_idle()
