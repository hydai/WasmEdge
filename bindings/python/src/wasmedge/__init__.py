# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Embed core WebAssembly modules and run WASI applications with WasmEdge."""

from ._bridge import FuncType, ValType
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
from ._runner import RunResult, run_wasi
from ._wasi_nn import Model

__all__ = [
    "Caller",
    "Config",
    "ExportType",
    "FuncType",
    "Function",
    "Global",
    "GlobalType",
    "HostModule",
    "ImportType",
    "Instance",
    "Limits",
    "Memory",
    "MemoryType",
    "Model",
    "Module",
    "Proposal",
    "RunResult",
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
    "run_wasi",
]
