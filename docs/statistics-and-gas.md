# Execution budgets and statistics in WasmEdge

Local design record for review. The baseline is
[`eaa304d3f`](https://github.com/WasmEdge/WasmEdge/tree/eaa304d3f583d7e0f12fcf58696fd0c3fad97415).
The baseline evidence describes that revision. The implementation and
compatibility sections record the local decisions for review.

## Motivation

A fixed Wasm workload should have a predictable execution budget. A user who
turns on a timer should see the same program result and budget decision as
before. An embedder needs cumulative counters across invocations. A CLI user
needs one report for the command, including initialization.

WasmEdge inherited gas accounting from Ewasm. The [release history](../Changelog.md)
records cost limits in 0.2.0, the Statistics API in 0.6.2, AOT metering in
0.6.9, and the cost table moving into Statistics in 0.8.0. Version 0.9.0 made
measurement optional, 0.9.1 added the CLI limit and 0.10.0 added the AOT
limit. We will keep the existing gas flags and C API during the refactor.

## Baseline evidence

The following module isolates a control transfer without imports. The two
branches return 1 and 2 respectively.

```wat
(module
  (func (export "choose") (param i32) (result i32)
    local.get 0
    if (result i32) i32.const 1 else i32.const 2 end))
```

Save the module as `branch.wat`. Use a build with LLVM and put that build's
tools and shared library first on the search paths.

```sh
wat2wasm branch.wat -o branch.wasm
wasmedgec --enable-gas-measuring --enable-instruction-count branch.wasm both.wasm
wasmedge --run-mode=interpreter --gas-limit=5 --enable-instruction-count --reactor both.wasm choose 0
```

Repeat with each run mode and limit. On macOS arm64 with LLVM 23, all ten
trials per cell gave the same outcome. The number is the reported total
cost with the default table.

| CLI mode | Limit 4 | Limit 5 | Limit 6 |
| --- | --- | --- | --- |
| Interpreter | stopped, 4 | stopped, 5 | returned 2, 6 |
| JIT | stopped, 5 | returned 2, 5 | returned 2, 5 |
| LazyJIT | stopped, 5 | returned 2, 5 | returned 2, 5 |
| AOT | stopped, 5 | returned 2, 5 | returned 2, 5 |

Use the staged load, validate, instantiate and execute APIs to test LazyJIT.
The one-shot `runWasmFile` path can run in the interpreter. With only time
measurement enabled on a fresh VM, `choose(0)` returned 2 in every mode.
The interpreter exposed an instruction count and a cost of 1 each. The
instrumented AOT artifact exposed 5 each. Staged JIT and LazyJIT exposed
zero. All modes exposed zero with every option disabled.

Other independent cases to preserve for issue reports follow.

- Copying a `Configure` with cost measurement enabled and limit 100 preserved
  the flag but restored the unlimited default. The executor constructor
  used the original argument, so direct CLI limits still took effect.
- Each default `Statistics` constructed a table of 65,536 entries. The table
  payload alone occupied 512 KiB per VM, even with all measurements off.
- A reactor with a Wasm start section, an exported `_initialize` and an
  exported function printed three cumulative reports for one command.
  The lifecycle timing proposal in [#5856](https://github.com/WasmEdge/WasmEdge/pull/5856)
  printed an instantiation time of zero in the first report because the
  start section ran before instantiation finished.

## Responsibilities and compatibility

| Owner | Responsibility |
| --- | --- |
| Configuration | Resolve independent instruction, cost and time options once for an executor. Preserve the limit on copy. |
| Execution budget | Own the cost table, limit and accumulated charges. Enforce the limit independently of presentation. |
| Execution statistics | Record enabled counters and Wasm and host durations. Keep existing VM and C API getters. |
| Snapshot | Read the counters and completed durations for a report without clearing them. |
| Reporting | Keep per-call reports for embedders by default. Let the CLI emit a single final snapshot. |

The VM owns the aggregate. A caller may also supply a statistics context to
an executor. Linked modules in one execution share the budget. The compiled
`ExecutorContext` carries the execution state across calls, while
`ModuleContext` changes with the callee, as established in
[#5189](https://github.com/WasmEdge/WasmEdge/pull/5189). Keep the layout
and lifetime of pointers used by compiled code stable. Each disabled counter
must stay isolated when an artifact was compiled with more instrumentation
than the runtime requests.

Preserve the existing symbols, the meaning of a zero limit, the default
unlimited value, the cumulative getters, and clear without resetting the
cost table or limit. Default opcode weights are one. A short custom table
is padded with zero. Retain the mutable C++ table interface and isolate one
VM's mutations from other VMs. Changing a cost table or clearing a context
while execution is in progress requires a separate concurrency contract.

## Decisions in the first implementation

The baseline table above describes unmodified code. For a new build, use
the following rules when evaluating a change or reporting a discrepancy.

| Event | Instruction count | Gas |
| --- | --- | --- |
| Dispatch a Wasm operation | Count the attempt once | Debit its weight before it can have observable effects |
| Reject a debit | Keep the attempted instruction in the count | Leave the last accepted total unchanged |
| Trap after a successful debit | Keep the instruction | Keep the debit |
| Enter a host function | The Wasm call has already been counted | Debit the host function's declared cost before invoking it |
| Return from the host | Resume Wasm timing when enabled | Share the caller's remaining budget |
| Clear a context between executions | Reset counters and recorded durations | Reset the total and retain the limit and weights |

A zero limit admits zero-cost operations. An exact fit succeeds. A charge
that cannot fit in a 64-bit total fails, including at the default limit.
A failed batch accepts only the prefix that fits. A prior write remains
visible when a later instruction fails. A rejected write has no effect.

### Control flow

Use the interpreter's visits to Wasm control instructions as the reference.
A normal traversal of either arm of an explicit `if/else` visits one
`else` and the matching `end`. The function has a separate `end`. A false
`if` without an `else` visits the matching `end`. A taken branch visits
the target `loop` or `end`. An explicit `return` skips the function's
`end`. The interpreter now charges the actual `else` weight on both paths
and no longer needs a refund. The public refund operation keeps its
previous rule for a full refund.

The two arms of `choose` each cost six with unit weights. With weights
of seven for `else`, three for `end` and zero elsewhere, they each cost
thirteen. Recompile the artifact before comparing engines.

| Unit-weight limit | Result of `choose(0)` | Attempted instructions | Accepted cost |
| --- | --- | --- | --- |
| 4 | CostLimitExceeded | 5 | 4 |
| 5 | CostLimitExceeded | 6 | 5 |
| 6 | 2 | 6 | 6 |

LLVM emits the charge at the destination of a jump after merging incoming
values. It can combine up to 16 operations when the prefix has no externally
visible effects and cannot trap. A control transfer, a potentially trapping
operation or a write to shared state ends the group. A branch target starts
a new group. The helper adds the previous total and the group cost in
128 bits. Even 17 maximum 64-bit values fit. A successful comparison with
the limit allows an atomic compare-and-exchange on the 64-bit total. A
competing update causes a retry with the observed total. If the group does
not fit, the code retries individual charges in program order. The trap
handler has no pending gas to add.

For a group beginning at a loop header, LLVM computes the sum of its
weights before entering the loop. The check and debit still run on every
visit, including backward branches. A new invocation reads the table
again. Keep table storage and weights stable throughout execution. In
interruptible code, charge the loop header separately before polling for
interruption.

### Ownership and output

The executor binds an instruction counter, an execution budget and a timer
independently. A compiled module can use more channels than its caller.
Inactive channels receive private counters per thread and a shared zero
table for disabled gas. The interpreter can charge the default unit weight
without reading a table. Compiled code borrows a shared read-only default
table. Requesting mutable access materializes an isolated table.

The runtime CLI takes one cumulative snapshot from the VM that owns the
execution. If the start section, initializer and export of a reactor
each cost two, the single report shows six. Failure during initialization
reports the accepted prefix once. The CLI displays `N/A` when a rate cannot be
represented. The C API rate getter retains its existing behavior.

### Embedding compatibility

The default configuration keeps automatic reports at the info log level.
An application with a log callback still sees the cumulative totals 2, 4
and 6 for start, initialization and export. A failed start now reports
once. Previously the executor reported both the failed call and the
resulting instantiation failure. Ordinary diagnostics and log levels
remain independent of automatic statistics reports.

Embedders can turn off reports before constructing a VM or executor.
The CLI does this for both core and component execution. An explicit
C++ `dumpToLog` still works. A C caller can read all five fields without
installing a log callback.

```c
WasmEdge_ConfigureStatisticsSetAutomaticLogging(Conf, false);
WasmEdge_ConfigureStatisticsSetTimeMeasuring(Conf, true);
WasmEdge_VMContext *VM = WasmEdge_VMCreate(Conf, NULL);
/* Load and run the module. */
WasmEdge_StatisticsSnapshot Data =
    WasmEdge_StatisticsGetSnapshot(WasmEdge_VMGetStatisticsContext(VM));
WasmEdge_VMDelete(VM);
```

The snapshot contains `InstrCount`, `TotalCost`, `WasmTimeNs`, `HostTimeNs`
and their time sum `TotalTimeNs`. It includes completed durations. Reading
it neither resets the statistics nor emits a log. A null context returns
all zeros. Read after workers have finished for a consistent result across
fields. `WasmEdge_ConfigureStatisticsIsAutomaticLogging` reads the reporting
option. The three new functions leave existing C signatures intact.

### AOT compatibility

Keep AOT binary version 4 and the layout of both compiled contexts.
Version the charging rules separately. The compiler records the options
that produced the code, even if the code generator has a different
configuration. A native library exports a 32-bit `wasmedge.metering`
constant. A universal artifact appends the same word as unsigned LEB128
after the last section payload in the `wasmedge` custom section. Older
readers can ignore the addition. Only a new runtime checks these rules.

| Field | Meaning |
| --- | --- |
| Bits 8–31 | Charging rules version, currently 1 |
| Bit 0 | Instruction counting was compiled in |
| Bit 1 | Gas checks were compiled in |
| Bits 2–7 | Reserved, must be zero for this version |

An absent word means unknown instrumentation. When counting or gas is
requested, require a known version and every requested bit. An unexpected
version or reserved bit also fails this check. Timing alone needs no code
instrumentation. Existing checks for binary version, OS and architecture
still apply. Metadata describes the compiler output. It cannot establish
the trustworthiness of native code.

1. The loader checks compatibility before deciding to skip Wasm function
   bodies. Both native libraries and universal artifacts include the Wasm.
   For a mismatch, warn, parse and validate those bodies, then interpret
   them. Invalid embedded Wasm fails normal validation. Recompile with
   the required options to regain compiled execution.
2. Embedders can use a separate loader or share an existing instance.
   Once only compiled symbols are available, reject missing capabilities
   with `InvalidAOTConfigure` before instantiation or entering an incompatible
   function. This includes direct calls, table calls and function references
   across modules. An insufficient budget still yields `CostLimitExceeded`.
3. Cached files follow the same loader path. The path helper hashes the
   input and accepts a caller-supplied key. It has no execution path of its
   own. The cache key is unchanged. Lazy JIT batches must match the
   instrumentation of their owning JIT library.

Use the baseline compiler and the local compiler to build separate copies
of `branch.wasm`. Request both counters and a limit of five when running
`choose(0)`. Results matched for universal Wasm and macOS native libraries.

| Producer | Before compatibility checks | Selected path now | Result now | Count | Gas |
| --- | --- | --- | --- | --- | --- |
| Baseline compiler with both options | Returned 2 | Interpreter | CostLimitExceeded | 6 | 5 |
| Local compiler with both options | CostLimitExceeded | AOT | CostLimitExceeded | 6 | 5 |
| Local compiler without instrumentation | Returned 2 | Interpreter | CostLimitExceeded | 6 | 5 |

For an example of a separate binary layout issue, wide arithmetic shifted
SIMD and atomic table indices in [#5375](https://github.com/WasmEdge/WasmEdge/pull/5375).
The binary version changed in [#5679](https://github.com/WasmEdge/WasmEdge/pull/5679).

### JIT loop measurement

Use the staged C API with JIT, cost measurement only and logging off.
Load, validate and instantiate before timing. Run one warm-up and time
seven invocations per process. The workload was the following export in
the control-flow module.

```wat
(func (export "repeat") (param i32)
  loop
    local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  end)
```

The unmodified JIT charged 1,500,003 units for 300,000 iterations. The
local JIT charges 1,800,002, including each visit to the loop header.
Compare the two local revisions to isolate the optimization under the
same accounting rules.

The table gives medians in microseconds from 12 rounds of interleaved
processes, 84 samples per revision and workload. Each invocation started
with a cleared total and a limit equal to the expected new cost. The
weighted variant used 5 for `loop`, 7 for `local.get` and 1 elsewhere.

| Workload | Baseline | Before loop optimization | After loop optimization |
| --- | ---: | ---: | ---: |
| 300,000 iterations | 498 | 525 | 492 |
| 3,000,000 iterations | 4,971.5 | 5,246.5 | 4,907 |
| 300,000 with custom weights | 495.5 | 524 | 491 |

A separate interleaved run of the original unlimited benchmark gave
889.5, 942 and 880.5 microseconds respectively across 42 samples per
revision. Absolute times varied between runs. Five short repeats ranged
from about 5% faster to 3% slower than baseline. The measurements support
a reduction of about 6% against the first local implementation on this
machine. They do not establish a general runtime speedup.

### Regression coverage

| Existing test | What to verify |
| --- | --- |
| [StatisticsTest](../test/common/StatisticsTest.cpp) | Limit copies, overflow, shared charges, table isolation and clear |
| [ExecutorRegressionTest.CostLimit](../test/executor/ExecutorRegressionTest.cpp) | Both interpreter arms and host charges with all eight flag combinations, plus host re-entry |
| [LLVMRegressionTest.BranchMetering](../test/llvm/LLVMRegressionTest.cpp) | Branch targets, custom weights, traps and writes at the boundary across interpreter, JIT and LazyJIT |
| [LLVMRegressionTest.MeteringRunsWithStatisticsOff](../test/llvm/LLVMRegressionTest.cpp) | One metered native artifact under all eight run-time combinations |
| [LLVMRegressionTest.MeteringCapabilities](../test/llvm/LLVMRegressionTest.cpp) | Native and universal capability combinations, version mismatch, separate executors and cross-module calls |
| [APIUnitTest.StatisticsSnapshot](../test/api/APIUnitTest.cpp) | Default callback, opt-out, successful and failed calls, failed start, clear and null contexts |
| [DriverToolTest.Statistics](../test/driver/DriverToolTest.cpp) | One final report on success, start failure and initializer failure, silent when disabled |
| [DriverToolTest.Run](../test/driver/DriverToolTest.cpp) | A lifted core export stops at a limit of three and succeeds at four |

## Validation and remaining work

Local checks used a Release build on macOS arm64 with LLVM 23, LTO off,
the experimental WAT loader off and external plugins off. The CLI used a
newly compiled, metered artifact. All 120 executions matched the table in
the control flow section. The staged and one-shot C API paths each matched
the expected enabled counters on 64 combinations of engine, options and
branch. Use the staged path to check LazyJIT specifically. A callback
that re-entered the same executor consumed the caller's budget. The outer
function's final `end` failed at 17 units and succeeded at 18.

An additional comparison took 842 successful invocations with integer or
empty argument lists from twelve Wasm 1.0 spec groups covering control
flow, calls, selection and no-ops. The interpreter, JIT, LazyJIT and AOT
agreed on status, count and total cost with both the unit table and a
256-entry table using `(17 * index) % 11`. These checks cover selected
programs. They do not establish equivalence for every Wasm instruction.

All 15 unit targets passed with LLVM enabled. Seven affected targets passed
with LLVM disabled, including the loader. The selected control-flow spec
tests passed in all six targets, 376 cases total. A separate 120-case
AOT matrix covered both file formats, older compilers, partial and complete
instrumentation, disabled counters and limits 0, 4, 5 and 6. The build
without LLVM also enforced the limit for all six tested files. A C11 caller
read time-only snapshots with logging enabled and disabled in both builds.
The macOS library retained 742 exported symbols and added the three C
functions above.

### Further evaluation

- Preserve the disabled interpreter path from
  [#5400](https://github.com/WasmEdge/WasmEdge/pull/5400). Measure VM
  creation, compilation time, code size and metered execution separately.
  Compare multiple CPU architectures before making performance claims.
- Check nested host timing, shared contexts, component transitions and
  concurrent reconfiguration. Specify which operations require a quiescent
  context. Verify the precedence of an explicit context limit.
- Define boundaries for parse, validation, compilation, instantiation and
  execution. A start function runs inside instantiation. Account for that
  overlap when presenting phase durations.
- Keep additional CLI formats and process metrics separate. Specify how
  to handle missing samples, zero limits and guest stdout before adding
  output options.

## Questions for follow-up issues

| Topic | Prior discussion | Decision or evidence needed |
| --- | --- | --- |
| Budget arithmetic | [#5228](https://github.com/WasmEdge/WasmEdge/issues/5228), [#5242](https://github.com/WasmEdge/WasmEdge/issues/5242) | Check whether embedders rely on refunds. Existing tests reject a full refund. |
| Partial instrumentation | [#5246](https://github.com/WasmEdge/WasmEdge/pull/5246), [#5779](https://github.com/WasmEdge/WasmEdge/pull/5779) | Review interpreter fallback at load time and rejection after binding compiled code. |
| C API limits | [#5209](https://github.com/WasmEdge/WasmEdge/issues/5209#issuecomment-5204528432), [#5215](https://github.com/WasmEdge/WasmEdge/issues/5215) | Decide precedence between an explicit context limit and executor configuration before adding setters. |
| Logical operations | [#4769](https://github.com/WasmEdge/WasmEdge/issues/4769) | Specify how fused instructions preserve the original cost. |
| CLI gas display | [#4561](https://github.com/WasmEdge/WasmEdge/issues/4561), [#4562](https://github.com/WasmEdge/WasmEdge/pull/4562), [#5381](https://github.com/WasmEdge/WasmEdge/pull/5381) | A zero limit can be displayed with an unavailable percentage. |
| Lifecycle | [#4591](https://github.com/WasmEdge/WasmEdge/issues/4591), [#5856](https://github.com/WasmEdge/WasmEdge/pull/5856) | Verify start sections, initializers, failures and component ownership. |
| Profiling | [#4076](https://github.com/WasmEdge/WasmEdge/issues/4076), [#4824](https://github.com/WasmEdge/WasmEdge/pull/4824) | Separate process-wide CPU and peak RSS from per-VM time series. |
| Structured output | [#4879](https://github.com/WasmEdge/WasmEdge/issues/4879), [#4918](https://github.com/WasmEdge/WasmEdge/pull/4918) | Identify the consumer, schema and output channel before introducing flags. |

For each report, include a small module, the exact revision, compiler and
runtime options, expected and observed values, and a regression test.
Group reports that share a cause under a single tracking issue. Keep
security reports on the [private reporting path](../SECURITY.md).
