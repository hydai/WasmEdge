# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Embed core WebAssembly modules and run WASI applications with WasmEdge."""

from ._async import AsyncCall
from ._bridge import ExternRef, FuncType, ValType
from ._capi import HostError, HostTermination, ResultCode, WasmEdgeError
from ._compiler import (
    VM,
    VMInstance,
    compile_bytes,
    compile_file,
    compiler_available,
    open_module,
    open_vm,
)
from ._config import (
    Config,
    OptimizationLevel,
    OutputFormat,
    Proposal,
    RunMode,
    Statistics,
    WasmStandard,
    instruction_costs,
)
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
from ._logging import LogCapture, LogLevel, LogRecord, capture_logs, get_log_level, set_log_level
from ._plugins import Plugin, RuntimeVersion, load_plugins, plugins, runtime_version
from ._runner import RunResult, run_wasi, run_wasi_async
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
    "HostError",
    "HostModule",
    "HostTermination",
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
    "OptimizationLevel",
    "OutputFormat",
    "Plugin",
    "Preopen",
    "Proposal",
    "ResultCode",
    "RunMode",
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
    "VM",
    "VMInstance",
    "ValType",
    "WasiInstance",
    "WasmEdgeError",
    "WasmStandard",
    "WasmTerminationError",
    "capture_logs",
    "compile_bytes",
    "compile_file",
    "compiler_available",
    "get_log_level",
    "instruction_costs",
    "load_plugins",
    "open_module",
    "open_vm",
    "plugins",
    "run_wasi",
    "run_wasi_async",
    "runtime_version",
    "set_log_level",
]
