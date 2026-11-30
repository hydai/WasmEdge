# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Configuration and execution statistics for a core Wasm store."""

import ctypes as ct
import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import cache

from ._bridge import get_bridge
from ._capi import WasmEdgeError, get_runtime, unsigned
from ._logging import native_activity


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


class WasmStandard(Enum):
    WASM_1 = 0
    WASM_2 = 1
    WASM_3 = 2


class RunMode(Enum):
    INTERPRETER = 0
    JIT = 1
    AOT = 2


class OptimizationLevel(Enum):
    O0 = 0
    O1 = 1
    O2 = 2
    O3 = 3
    OS = 4
    OZ = 5


class OutputFormat(Enum):
    NATIVE = 0
    WASM = 1


@cache
def _instruction_names() -> tuple[str, ...]:
    name = get_bridge(get_runtime()).lib.wepy_opcode_name
    name.argtypes = [ct.c_uint32]
    name.restype = ct.c_char_p
    names = []
    while (mnemonic := name(len(names))) is not None:
        names.append(mnemonic.decode("ascii"))
    return tuple(names)


def instruction_costs(
    overrides: Mapping[str, int], *, default: int = 1
) -> tuple[int, ...]:
    """Build a native cost table from Wasm mnemonics and the default per instruction.

    An override for a mnemonic shared by multiple instructions, such as select,
    applies to all of its encodings.
    """
    names = _instruction_names()
    unknown = overrides.keys() - set(names)
    if unknown:
        raise ValueError(f"unknown Wasm instruction {next(iter(unknown))!r}")
    default = unsigned(default, 64)
    return tuple(unsigned(overrides.get(name, default), 64) for name in names)


def _costs(values: Sequence[int]) -> tuple[int, ...]:
    if len(values) > 65536:
        raise ValueError("the instruction cost table has at most 65536 entries")
    return tuple(unsigned(value, 64) for value in values)


@dataclass(frozen=True, slots=True)
class Statistics:
    instruction_count: int
    instructions_per_second: float | None
    total_cost: int


def combine_statistics(left, right):
    if left is None:
        return right
    if right is None:
        return left
    count = left.instruction_count + right.instruction_count
    rates = (left.instructions_per_second, right.instructions_per_second)
    rate = None
    if not left.instruction_count and left.instructions_per_second is None:
        rate = right.instructions_per_second
    elif not right.instruction_count and right.instructions_per_second is None:
        rate = left.instructions_per_second
    elif all(r is not None and r > 0 for r in rates):
        seconds = left.instruction_count / rates[0] + right.instruction_count / rates[1]
        if seconds:
            rate = count / seconds
    return Statistics(count, rate, left.total_cost + right.total_cost)


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    standard: WasmStandard | None = None
    run_mode: RunMode = RunMode.INTERPRETER
    enable_proposals: frozenset[Proposal] = frozenset()
    disable_proposals: frozenset[Proposal] = frozenset()
    max_memory_pages: int | None = None
    max_stack_bytes: int | None = None
    allow_af_unix: bool = False
    optimization_level: OptimizationLevel = OptimizationLevel.O3
    output_format: OutputFormat = OutputFormat.WASM
    generic_binary: bool = False
    interruptible: bool = False
    dump_ir: bool = False
    count_instructions: bool = False
    measure_time: bool = False
    measure_cost: bool = False
    cost_limit: int | None = None
    cost_table: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.standard is not None and not isinstance(self.standard, WasmStandard):
            raise TypeError("standard must be a WasmStandard")
        for name, kind in (
            ("run_mode", RunMode),
            ("optimization_level", OptimizationLevel),
            ("output_format", OutputFormat),
        ):
            if not isinstance(getattr(self, name), kind):
                raise TypeError(f"{name} must be a {kind.__name__}")
        if self.cost_table is not None:
            object.__setattr__(self, "cost_table", _costs(self.cost_table))
        for name in ("enable_proposals", "disable_proposals"):
            values = frozenset(getattr(self, name))
            if not all(isinstance(proposal, Proposal) for proposal in values):
                raise TypeError(f"{name} requires Proposal members")
            object.__setattr__(self, name, values)
        if self.enable_proposals & self.disable_proposals:
            raise ValueError("a proposal cannot be both enabled and disabled")
        for name in (
            "count_instructions",
            "measure_time",
            "measure_cost",
            "allow_af_unix",
            "generic_binary",
            "interruptible",
            "dump_ir",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("max_memory_pages", "max_stack_bytes", "cost_limit"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, unsigned(value, 64))

    @property
    def _measure_cost(self) -> bool:
        return (
            self.measure_cost
            or self.cost_limit is not None
            or self.cost_table is not None
        )

    @property
    def _measure(self) -> bool:
        return self.count_instructions or self.measure_time or self._measure_cost

    @native_activity()
    def has_proposal(self, proposal: Proposal) -> bool:
        """Query the effective native proposal set, including standard dependencies."""
        if not isinstance(proposal, Proposal):
            raise TypeError("proposal must be a Proposal")
        runtime = get_runtime()
        with self._configure(runtime) as conf:
            return _config_api(runtime).has(conf, proposal.value)

    @contextmanager
    def _configure(self, runtime):
        api = _config_api(runtime)
        config = runtime.configure_create()
        if not config:
            raise WasmEdgeError("create configuration", "native allocation failed")
        try:
            if self.standard is not None:
                api.standard(config, self.standard.value)
            for proposal in sorted(self.enable_proposals, key=lambda p: p.value):
                api.enable(config, proposal.value)
            for proposal in sorted(self.disable_proposals, key=lambda p: -p.value):
                api.disable(config, proposal.value)
            if self.max_memory_pages is not None:
                api.max_pages(config, self.max_memory_pages)
            if self.max_stack_bytes is not None:
                api.max_stack(config, self.max_stack_bytes)
            api.mode(config, self.run_mode.value)
            api.af_unix(config, self.allow_af_unix)
            api.optimize(config, self.optimization_level.value)
            api.output(config, self.output_format.value)
            api.generic(config, self.generic_binary)
            api.interruptible(config, self.interruptible)
            api.dump(config, self.dump_ir)
            api.count(config, self.count_instructions)
            api.time(config, self.measure_time)
            api.cost(config, self._measure_cost)
            yield config
        finally:
            runtime.configure_delete(config)

    def _apply_statistics(self, runtime, stats):
        if self.cost_limit is not None:
            set_limit(runtime, stats, self.cost_limit)
        if self.cost_table is not None:
            set_cost_table(runtime, stats, self.cost_table)


def set_limit(runtime, stats, limit: int | None):
    value = None if limit is None else unsigned(limit, 64)
    _config_api(runtime).limit(stats, (1 << 64) - 1 if value is None else value)
    return value


def set_cost_table(runtime, stats, costs: Sequence[int]):
    values = _costs(costs)
    table = (ct.c_uint64 * len(values))(*values)
    _config_api(runtime).table(stats, table, len(values))
    return values


def clear(runtime, stats):
    _config_api(runtime).clear(stats)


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
        self.standard = declare("ConfigureSetWASMStandard", None, ptr, ct.c_int)
        self.has = declare("ConfigureHasProposal", ct.c_bool, ptr, ct.c_int)
        self.mode = declare("ConfigureSetRunMode", None, ptr, ct.c_int)
        self.max_stack = declare("ConfigureSetMaxStackSize", None, ptr, u64)
        self.af_unix = declare("ConfigureSetAllowAFUNIX", None, ptr, ct.c_bool)
        self.optimize = declare(
            "ConfigureCompilerSetOptimizationLevel", None, ptr, ct.c_int
        )
        self.output = declare("ConfigureCompilerSetOutputFormat", None, ptr, ct.c_int)
        self.generic = declare(
            "ConfigureCompilerSetGenericBinary", None, ptr, ct.c_bool
        )
        self.dump = declare("ConfigureCompilerSetDumpIR", None, ptr, ct.c_bool)
        self.interruptible = declare(
            "ConfigureCompilerSetInterruptible", None, ptr, ct.c_bool
        )
        self.max_pages = declare("ConfigureSetMaxMemoryPage", None, ptr, u64)
        self.count = declare(
            "ConfigureStatisticsSetInstructionCounting", None, ptr, ct.c_bool
        )
        self.time = declare("ConfigureStatisticsSetTimeMeasuring", None, ptr, ct.c_bool)
        self.cost = declare("ConfigureStatisticsSetCostMeasuring", None, ptr, ct.c_bool)
        self.create = declare("StatisticsCreate", ptr)
        self.delete = declare("StatisticsDelete", None, ptr)
        self.limit = declare("StatisticsSetCostLimit", None, ptr, u64)
        self.table = declare(
            "StatisticsSetCostTable", None, ptr, ct.POINTER(u64), ct.c_uint32
        )
        self.clear = declare("StatisticsClear", None, ptr)
        self.instructions = declare("StatisticsGetInstrCount", u64, ptr)
        self.rate = declare("StatisticsGetInstrPerSecond", ct.c_double, ptr)
        self.total = declare("StatisticsGetTotalCost", u64, ptr)


_config_api = cache(_ConfigAPI)
