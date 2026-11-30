# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Embed core WebAssembly modules and run WASI applications with WasmEdge."""

from ._async import AsyncCall
from ._bridge import ExternRef, FuncType, ValType
from ._capi import WasmEdgeError
from ._config import Config, Proposal, Statistics
from ._embedding import (
    Caller,
    ExportType,
    Function,
    HostModule,
    ImportType,
    Instance,
    Module,
    Store,
    StoreBusyError,
    StoreClosedError,
    WasiInstance,
    WasmTerminationError,
)
from ._externs import (
    Global,
    GlobalType,
    Limits,
    Memory,
    MemoryType,
    Table,
    TableType,
    Tag,
    TagType,
)
from ._logging import LogCapture, LogLevel, LogRecord, capture_logs, set_log_level
from ._plugins import Plugin, RuntimeVersion, load_plugins, plugins, runtime_version
from ._runner import RunResult, run_wasi
from ._wasi import Preopen
from ._wasi_nn import Model

__all__ = [
    "AsyncCall",
    "Caller",
    "Config",
    "ExportType",
    "ExternRef",
    "FuncType",
    "Function",
    "Global",
    "GlobalType",
    "HostModule",
    "ImportType",
    "Instance",
    "Limits",
    "LogCapture",
    "LogLevel",
    "LogRecord",
    "Memory",
    "MemoryType",
    "Model",
    "Module",
    "Plugin",
    "Preopen",
    "Proposal",
    "RunResult",
    "RuntimeVersion",
    "Statistics",
    "Store",
    "StoreBusyError",
    "StoreClosedError",
    "Table",
    "TableType",
    "Tag",
    "TagType",
    "ValType",
    "WasiInstance",
    "WasmEdgeError",
    "WasmTerminationError",
    "capture_logs",
    "load_plugins",
    "plugins",
    "run_wasi",
    "runtime_version",
    "set_log_level",
]
