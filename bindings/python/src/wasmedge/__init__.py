# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Run WASI Preview 1 commands with packaged WasmEdge and WASI-NN."""

from ._capi import WasmEdgeError
from ._runner import Model, RunResult, run_wasi

__all__ = ["Model", "RunResult", "WasmEdgeError", "run_wasi"]
