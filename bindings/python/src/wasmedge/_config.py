# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Configuration and execution statistics for a core Wasm store."""

import ctypes as ct
import math
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import cache

from ._capi import WasmEdgeError, unsigned


class Proposal(Enum):
    """Core Wasm proposals recognized by the bundled WasmEdge 0.18.1 runtime."""

    MUTABLE_GLOBALS = 0
    NON_TRAPPING_FLOAT_TO_INT = 1
    SIGN_EXTENSION = 2
    MULTI_VALUE = 3
    BULK_MEMORY = 4
    REFERENCE_TYPES = 5
    SIMD = 6
    TAIL_CALL = 7
    EXTENDED_CONST = 8
    FUNCTION_REFERENCES = 9
    GC = 10
    MULTIPLE_MEMORIES = 11
    RELAXED_SIMD = 12
    ANNOTATIONS = 13
    EXCEPTION_HANDLING = 14
    MEMORY64 = 15
    THREADS = 16


@dataclass(frozen=True, slots=True)
class Statistics:
    instruction_count: int
    instructions_per_second: float | None
    total_cost: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    enable_proposals: frozenset[Proposal] = frozenset()
    disable_proposals: frozenset[Proposal] = frozenset()
    max_memory_pages: int | None = None
    count_instructions: bool = False
    measure_time: bool = False
    measure_cost: bool = False
    cost_limit: int | None = None

    def __post_init__(self):
        for name in ("enable_proposals", "disable_proposals"):
            values = frozenset(getattr(self, name))
            if not all(isinstance(proposal, Proposal) for proposal in values):
                raise TypeError(f"{name} requires Proposal members")
            object.__setattr__(self, name, values)
        if self.enable_proposals & self.disable_proposals:
            raise ValueError("a proposal cannot be both enabled and disabled")
        for name in ("count_instructions", "measure_time", "measure_cost"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("max_memory_pages", "cost_limit"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, unsigned(value, 64))

    @contextmanager
    def _native(self, runtime):
        api = _config_api(runtime)
        with ExitStack() as resources:
            config = runtime.configure_create()
            if not config:
                raise WasmEdgeError("create configuration", "native allocation failed")
            resources.callback(runtime.configure_delete, config)
            for proposal in self.enable_proposals:
                api.enable(config, proposal.value)
            for proposal in self.disable_proposals:
                api.disable(config, proposal.value)
            if self.max_memory_pages is not None:
                api.max_pages(config, self.max_memory_pages)
            stats = None
            cost = self.measure_cost or self.cost_limit is not None
            if self.count_instructions or self.measure_time or cost:
                stats = api.create()
                if not stats:
                    raise WasmEdgeError("create statistics", "native allocation failed")
                resources.callback(api.delete, stats)
                api.count(config, self.count_instructions)
                api.time(config, self.measure_time)
                api.cost(config, cost)
            yield config, stats

    def _apply_cost_limit(self, runtime, stats):
        if self.cost_limit is not None:
            _config_api(runtime).limit(stats, self.cost_limit)


def snapshot(runtime, stats, config: Config) -> Statistics | None:
    if stats is None:
        return None
    api = _config_api(runtime)
    rate = None
    if config.count_instructions and config.measure_time:
        measured = api.rate(stats)
        if math.isfinite(measured):
            rate = measured
    return Statistics(api.instructions(stats), rate, api.total(stats))


class _ConfigAPI:
    def __init__(self, runtime):
        declare = runtime.declare
        ptr = ct.c_void_p
        u64 = ct.c_uint64
        self.enable = declare("ConfigureAddProposal", None, ptr, ct.c_int)
        self.disable = declare("ConfigureRemoveProposal", None, ptr, ct.c_int)
        self.max_pages = declare("ConfigureSetMaxMemoryPage", None, ptr, u64)
        self.count = declare(
            "ConfigureStatisticsSetInstructionCounting", None, ptr, ct.c_bool
        )
        self.time = declare("ConfigureStatisticsSetTimeMeasuring", None, ptr, ct.c_bool)
        self.cost = declare("ConfigureStatisticsSetCostMeasuring", None, ptr, ct.c_bool)
        self.create = declare("StatisticsCreate", ptr)
        self.delete = declare("StatisticsDelete", None, ptr)
        self.limit = declare("StatisticsSetCostLimit", None, ptr, u64)
        self.instructions = declare("StatisticsGetInstrCount", u64, ptr)
        self.rate = declare("StatisticsGetInstrPerSecond", ct.c_double, ptr)
        self.total = declare("StatisticsGetTotalCost", u64, ptr)


_config_api = cache(_ConfigAPI)
