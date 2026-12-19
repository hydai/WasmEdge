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

### Metering in the execution engines

The interpreter binds the enabled counter and budget pointers once per
dispatch loop. It inlines the per-instruction check. Counting alone still
performs one relaxed atomic increment per attempt. Gas alone still checks
the limit before dispatch.

The [LLVM compiler](../lib/llvm/compiler/function_compiler.cpp) groups
up to 16 instructions. It can combine local operations, non-trapping
arithmetic and non-memory SIMD instructions. A short function containing
only those operations can include its final `end` in the same debit.
A branch target starts a new group. Calls, stores, atomic accesses,
integer division and trapping conversions end a group. An interruptible
block or loop must reach its poll before any later instruction is charged.

One intermediate instruction can shorten the group at run time.

- A taken `br_if` selects only the prefix through the branch. The
  fallthrough path includes the remaining instructions.
- A scalar load from unshared memory checks the effective address and
  access width before the debit. An invalid load selects only the prefix
  through the load. If the budget covers that prefix, the load traps with
  `MemoryOutOfBounds`. If the budget runs out first, `CostLimitExceeded`
  takes precedence. A valid load can share a debit with later operations.
  The generated code charges the selected group before accessing memory.

A non-interruptible loop may end with local computations and a branch
back to its header. If these operations cannot trap or have externally
visible effects, the compiler can defer their debit until the branch.
It recognizes a tail of up to 16 instructions after a scalar store,
global write or call, or starting at the `end` of an inner block.

- Entry and other backward branches charge the selected header only.
- A taken tail branch charges the tail and the selected header together.
  The opcode array stores them in this order so a partial debit can stop
  in either group.
- An untaken `br_if` charges just the tail before continuing out of the
  loop. The loop's closing `end` remains a separate target.

The compiler computes the header and tail weights before entering the
loop. A private helper sums sequences of four or more weights there to
reduce generated code size. Short sums use inline loads. The atomic
debit runs inside the loop. Other groups call the module's private debit
helper. The sum of up to 32 weights and the previous total fits in 128
bits. A successful limit check allows an atomic compare-and-exchange on
the 64-bit total. Contention retries with the observed total. Keep the
weights and table storage stable throughout execution. The next invocation
reads the table again.

On rejection, the helper retries individual charges in program order.
It publishes the outstanding instruction count, including the rejected
attempt, before trapping. The helper reads 16-bit opcode indices from one
constant array per compiled module. Call sites pass integer offsets. This
also keeps branch tables in universal AOT files independent of the load
address. In an earlier experiment the optimizer emitted a table of absolute
pointers to separate opcode arrays. A partial debit after a large
`br_table` then faulted when the universal artifact was loaded elsewhere.

When instruction counting is enabled, explicit memory32 bounds checks
route faults through the compiled trap handler. A guard-page fault alone
would lose the function's pending count. A memory32 access that needs
neither counting nor an intermediate gas check keeps the guard-page path.
Memory64 retains explicit bounds checks.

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

### Comparing application workloads

Run [the comparison script](../utils/statistics/compare.py) from the
repository root with two Release build directories. Use the same compiler,
LLVM version, build flags and CPU. Both builds need the shared C API. The
candidate also needs the snapshot API. Enable LLVM and build `wasmedgec`
for the full matrix. The script also needs Python 3.9 or later, a C11
compiler (`CC` or `cc`), and WABT's `wat2wasm` on the path. On Linux and
macOS it puts each build's own library directory first for that build's
processes.

```sh
python3 utils/statistics/compare.py build/baseline build
```

The default comparison treats instruction counting and time measurement as
one switch and gas as another. The table maps the C API settings to the
CLI flags.

| Profile | Gas | Instructions | Time | CLI options |
| --- | --- | --- | --- | --- |
| `off` | Off | Off | Off | None |
| `stats` | Off | On | On | `--enable-instruction-count --enable-time-measuring` |
| `all` | On | On | On | `--enable-all-statistics` |
| `gas` | On | Off | Off | `--enable-gas-measuring` |

The runtime CLI also enables gas measurement when given `--gas-limit`.
Gas-only execution still needs a budget and a running total. An embedder
can turn off automatic reports without disabling that budget. The CLI
prints the gas total at the info level. To isolate individual channels or
use custom weights, run a separate comparison with
`--profiles count time weighted --output build/statistics-extra`.

[One module](../utils/statistics/workloads.wat) exports six workloads. The
Python reference calculates each expected return value independently.

| Export | Work per invocation at the default settings |
| --- | --- |
| `sort` | Insert 256 generated unsigned integers into a sorted array in linear memory and hash the ordered result |
| `branch` | Run 16,384 state transitions with a direct call, nested blocks, a branch table and a conditional |
| `memory` | Clear 16 KiB and perform 16,384 dependent loads, rotates and stores |
| `indirect` | Select a table entry from the previous result for each of 16,384 indirect calls |
| `simd` | Update four integer lanes for 16,384 iterations and reduce them to a scalar |
| `host` | Make 2,048 calls to a C import with a declared cost of 13 units per call |

The [C runner](../utils/statistics/runner.c) uses the staged VM API. It
checks the configured flags and each result, rejects unexpected warnings
such as a fallback to the interpreter, and checks accumulated counts and
costs across repeated calls. The candidate snapshot must agree with the
getters and report only the enabled durations, including host time for the
import. The engines must agree on enabled counters in the candidate. Unit
gas must equal the instruction count plus host charges. Disabled counters
must stay at zero. The custom table assigns `1 + (17 * index) % 11` to
each of the 65,536 entries. Before timing, each metered case must return
the expected result at its exact budget and fail with `CostLimitExceeded`
one unit below it. The baseline runs the same program under its historical
accounting rules. Its counters can differ.

Timed calls suppress statistics output and use a limit of 2^48 when gas is
enabled. Each AOT comparison compiles the same input with the matching
build and profile. Each round shuffles engine/profile pairs and reverses
which build runs first for each pair. The first call per export includes
any lazy compilation. Steady-state samples time a batch of calls including
C result checks, with counter clearing and reads outside the timed
interval. The batch size is one for the interpreter and host workloads,
eight for other metered workloads and 32 for other unmetered workloads.

`build/statistics-matrix/samples.csv` contains raw samples and per-call
counters. `summary.csv` records the flags and separates VM creation, load
through instantiation, first call, steady calls, AOT compiler wall time
and universal artifact bytes. Times are in nanoseconds. Take the median
time per call in each process, divide candidate by baseline within each
round, then report the median ratio and its interquartile range. A ratio
above 1 means more time or bytes. The ratio of the two overall medians can
differ from the median of the paired ratios.

Use `--engines interp jit aot` to skip LazyJIT. Use `--output` to retain
separate runs. For a local regression check, `--max-ratio 1.10` fails
after writing the CSV files if the lower quartile of any steady-state time
ratio exceeds 1.10. This optional tolerance is an example. Run the same
build on both sides to estimate local noise.

#### Local workload results before optimization

These measurements compare `eaa304d3f` with `92926338b` on macOS arm64,
Apple Clang 21 and LLVM 23, with LTO off. Each cell gives the median of 12
paired steady-state time ratios with seven samples per process. Both
builds returned the same answers for all 96 combinations. Use this table
to identify workloads to investigate on other machines.

| Engine | Profile | Sort | Branch | Memory | Indirect | SIMD | Host |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | `off` | 1.00 | 1.02 | 0.95 | 0.98 | 1.03 | 0.93 |
| Interpreter | `stats` | 1.25 | 1.32 | 1.33 | 1.22 | 1.34 | 1.00 |
| Interpreter | `all` | 0.96 | 0.97 | 0.97 | 0.97 | 0.97 | 0.96 |
| Interpreter | `gas` | 0.94 | 0.99 | 0.96 | 0.97 | 1.03 | 0.54 |
| JIT | `off` | 1.00 | 1.01 | 1.00 | 0.99 | 1.00 | 0.96 |
| JIT | `stats` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| JIT | `all` | 6.36 | 1.89 | 5.66 | 1.57 | 4.84 | 0.99 |
| JIT | `gas` | 6.24 | 1.90 | 5.62 | 1.66 | 4.64 | 0.47 |
| AOT | `off` | 1.01 | 1.00 | 1.01 | 1.00 | 1.00 | 0.95 |
| AOT | `stats` | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 0.96 |
| AOT | `all` | 6.28 | 1.89 | 5.64 | 1.56 | 4.82 | 1.03 |
| AOT | `gas` | 6.21 | 1.89 | 5.67 | 1.65 | 4.83 | 0.48 |
| LazyJIT | `off` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 |
| LazyJIT | `stats` | 1.00 | 0.89 | 1.00 | 0.99 | 1.00 | 1.01 |
| LazyJIT | `all` | 3.99 | 1.89 | 4.53 | 1.60 | 3.68 | 0.97 |
| LazyJIT | `gas` | 4.18 | 2.00 | 5.07 | 1.73 | 4.46 | 0.49 |

The baseline updated disabled counters in six combinations. With
gas disabled and both other channels enabled, the host workload consumed
26,624 gas units in all four engines. The interpreter also charged 4,081
units for the branch workload. With gas alone, that branch workload
reported 4,081 instructions in the interpreter. The candidate kept all
those disabled counters at zero. Both versions ran the same guest code.
Their accounting work differs.

The interpreter took 1.22 to 1.34 times as long on the five non-host
workloads in the `stats` profile. A count-only run reproduced the slowdown.
Time-only ratios stayed between 0.94 and 1.04. JIT and AOT kept
similar times in `stats`. With all channels enabled, JIT took 34.60 and
213.75 microseconds for `sort` in the baseline and candidate. The
interquartile range of the paired ratios was 6.24 to 6.38.

VM creation in interpreter mode with statistics off fell from 45.23 to
5.94 microseconds. With all channels enabled, JIT load through
instantiation rose from 25.58 to 45.89 ms. AOT compiler wall time rose
from 56.16 to 75.93 ms. The universal artifact grew from 9,593 to 16,928
bytes in that profile. With statistics off it grew from 6,569 to 6,571
bytes.

The gas-only optimized LLVM IR from `wasmedgec --dump` showed one atomic
debit per SIMD loop iteration in the baseline. At `92926338b` the same
iteration called `charge_gas` five times on the successful path. The short
countdown loop above does not represent these execution paths.

The second run used `--iterations 65536 --rounds 6 --samples 5`. The host
case ran 8,192 calls and the sort kept its fixed input size. The compiled
gas regressions persisted, including a 5.80 ratio for JIT memory with all
channels enabled. The five non-host interpreter cases in `stats` ranged
from 1.18 to 1.33.

Using the example 1.10 lower-quartile threshold, 34 of the 96 combinations
exceeded the threshold in the default run. Of these, 30 were compiled
workloads with gas enabled and four were interpreter workloads with only
instruction counting and timing. A control run with the candidate on
both sides and `--rounds 8 --samples 5` exceeded the threshold in zero
of 96 cases. These are local observations on one CPU architecture.

#### First optimization results

These measurements use the same machine and settings. The candidate
contains the interpreter and LLVM changes through `6a559b4e6`.
The benchmark commit `bb047e1ea` left the runtime at `92926338b`.
Keep the original build and the first refactor in separate build
directories. Recompile each AOT file with the corresponding toolchain.

```sh
python3 utils/statistics/compare.py build/baseline build \
  --output build/statistics-optimized
python3 utils/statistics/compare.py build/statistics-before-optimizations build \
  --rounds 8 --samples 5 --output build/statistics-vsrefactor
python3 utils/statistics/compare.py build/baseline build \
  --iterations 65536 --rounds 6 --samples 5 --output build/statistics-optimized-long
```

The table compares the optimized working tree to `eaa304d3f`. Each cell
is the median of 12 paired steady-state time ratios. Lower is faster.
All 96 combinations passed the result and enabled-counter checks on the
candidate. Gas-only runs kept instruction counting and timing disabled.

| Engine | Profile | Sort | Branch | Memory | Indirect | SIMD | Host |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | `off` | 0.99 | 1.01 | 0.99 | 1.00 | 1.00 | 0.88 |
| Interpreter | `stats` | 0.96 | 0.98 | 0.96 | 0.96 | 1.02 | 1.01 |
| Interpreter | `all` | 0.95 | 0.97 | 0.91 | 0.98 | 1.00 | 0.96 |
| Interpreter | `gas` | 0.91 | 0.98 | 1.04 | 0.99 | 1.12 | 0.55 |
| JIT | `off` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 |
| JIT | `stats` | 1.48 | 0.99 | 1.00 | 1.00 | 1.00 | 0.95 |
| JIT | `all` | 2.80 | 1.04 | 1.92 | 1.46 | 0.99 | 0.96 |
| JIT | `gas` | 2.78 | 1.04 | 1.93 | 1.40 | 0.99 | 0.42 |
| AOT | `off` | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 0.96 |
| AOT | `stats` | 1.51 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 |
| AOT | `all` | 2.79 | 1.04 | 1.92 | 1.45 | 0.99 | 0.88 |
| AOT | `gas` | 2.77 | 1.04 | 1.94 | 1.41 | 0.99 | 0.44 |
| LazyJIT | `off` | 1.00 | 1.04 | 1.00 | 0.99 | 1.01 | 0.92 |
| LazyJIT | `stats` | 1.26 | 0.89 | 1.29 | 1.00 | 1.00 | 0.95 |
| LazyJIT | `all` | 2.18 | 1.25 | 1.82 | 1.39 | 0.71 | 0.94 |
| LazyJIT | `gas` | 2.10 | 1.25 | 1.77 | 1.44 | 0.87 | 0.45 |

For a direct comparison with the first refactor, the next table uses
eight paired rounds with five samples per process. The final column
uses the separate 12-round comparison with the original baseline. Each
ratio uses paired measurements. Times in the middle columns are the
overall medians of the eight-round comparison.

| Measurement | Before optimization | After | After / before | After / original |
| --- | ---: | ---: | ---: | ---: |
| Interpreter `stats` memory, µs | 927.00 | 660.85 | 0.72 | 0.96 |
| JIT `all` sort, µs | 190.87 | 84.61 | 0.44 | 2.80 |
| JIT `all` branch, µs | 357.92 | 197.31 | 0.55 | 1.04 |
| JIT `all` memory, µs | 162.79 | 55.94 | 0.34 | 1.92 |
| JIT `all` indirect, µs | 152.03 | 140.49 | 0.92 | 1.46 |
| JIT `all` simd, µs | 135.58 | 28.00 | 0.21 | 0.99 |
| JIT `stats` sort, µs | 6.60 | 9.78 | 1.48 | 1.48 |
| JIT `all` setup, ms | 40.00 | 27.31 | 0.68 | 1.22 |
| AOT `all` compile, ms | 63.12 | 52.70 | 0.83 | 1.08 |
| AOT `all` bytes | 16,928 | 12,011 | 0.71 | 1.25 |
| AOT `gas` bytes | 15,015 | 11,251 | 0.75 | 1.23 |

The interpreter's five non-host `stats` workloads took 0.72 to 0.79
times as long as the first refactor. The JIT SIMD loop now makes one
atomic debit per iteration on the successful path. Sorting still reaches
separate debit sites for a read, a write and the loop back edge. The
memory workload can group a valid read with the following write but must
still account for the tail of the loop. Indirect calls retain a debit
boundary before entering the callee.

Explicit memory32 checks preserved trap counts and introduced a measurable
cost with gas off. JIT sorting took 6.57 µs in the original build and
9.76 µs in the optimized build. Its paired ratio had an interquartile
range of 1.47 to 1.49. The additional checks also affected AOT sorting,
LazyJIT sorting and LazyJIT memory. The other counted workloads did not
cross the 1.10 lower-quartile threshold in the `stats` profile.

The default and longer runs both exceeded that threshold in 24 of 96
combinations, down from 34 in the original comparison. Fourteen cases
dropped below the threshold and the four `stats` cases above crossed it
for the first time. The other 20 cases were split evenly between `gas`
and `all`. No `off` workload crossed it.
The longer run keeps the sort size fixed. With all channels enabled, its
JIT memory ratio was 1.96 and its indirect call ratio was 1.44.

A six-round run with the optimized build on both sides exceeded the same
threshold in zero of 96 cases. A separate run with
`--profiles count time weighted` gave ratios of 0.98 to 1.05 for the
interpreter's five non-host count-only workloads. The short JIT countdown
loop, measured again with 42 samples per build, took 507.5 µs originally,
488.5 µs in the first refactor and 492.0 µs after optimization. These
measurements are specific to this host and workload.

#### Loop and call optimization results

This follow-up uses the same host and Release flags. The original build
is `eaa304d3f`. The saved first optimization build matches the source
through `6a559b4e6`. Its version string still contains `bb047e1ea` from
configuration. The candidate matches `b037187bf` and reports `e65182d00`
from configuration. Each build used its own runtime and AOT compiler.

```sh
python3 utils/statistics/compare.py build/baseline build \
  --rounds 12 --samples 7 --output build/statistics-round2
python3 utils/statistics/compare.py build/statistics-before-round2 build \
  --rounds 8 --samples 5 --output build/statistics-vsround1
python3 utils/statistics/compare.py build/baseline build \
  --iterations 65536 --rounds 6 --samples 5 --output build/statistics-round2-long
python3 utils/statistics/compare.py build/baseline build \
  --profiles count time weighted --rounds 6 --samples 5 \
  --output build/statistics-round2-extra
python3 utils/statistics/compare.py build build \
  --rounds 6 --samples 5 --output build/statistics-round2-control
```

Each entry is the median of the paired steady-state time ratios, candidate
over original. The main comparison has 16,128 samples across both builds.
Every candidate profile passed the result and counter checks on all four
engines. Gas alone did not activate instruction counting or timing.
The original runtime still reported a disabled counter in six cases,
including host gas under `stats` on all four engines.

| Engine | Profile | Sort | Branch | Memory | Indirect | SIMD | Host |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | `off` | 1.04 | 1.01 | 0.94 | 0.98 | 1.00 | 0.94 |
| Interpreter | `stats` | 0.95 | 0.97 | 0.92 | 0.96 | 1.01 | 0.97 |
| Interpreter | `all` | 1.00 | 1.01 | 1.01 | 1.00 | 0.97 | 0.91 |
| Interpreter | `gas` | 0.94 | 0.98 | 0.97 | 0.99 | 0.95 | 0.55 |
| JIT | `off` | 1.00 | 1.00 | 1.02 | 1.00 | 1.00 | 0.99 |
| JIT | `stats` | 1.48 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 |
| JIT | `all` | 1.95 | 0.76 | 1.00 | 1.00 | 0.94 | 0.95 |
| JIT | `gas` | 1.91 | 0.76 | 1.00 | 0.96 | 0.99 | 0.41 |
| AOT | `off` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.91 |
| AOT | `stats` | 1.54 | 1.00 | 0.99 | 1.00 | 1.00 | 0.93 |
| AOT | `all` | 1.99 | 0.76 | 1.01 | 1.00 | 0.99 | 1.02 |
| AOT | `gas` | 1.91 | 0.76 | 1.00 | 0.94 | 0.99 | 0.44 |
| LazyJIT | `off` | 1.00 | 1.02 | 1.01 | 0.99 | 1.01 | 0.96 |
| LazyJIT | `stats` | 1.26 | 0.87 | 1.32 | 1.00 | 1.00 | 0.97 |
| LazyJIT | `all` | 1.75 | 0.96 | 1.01 | 0.82 | 0.73 | 0.92 |
| LazyJIT | `gas` | 1.35 | 0.93 | 0.98 | 0.83 | 0.83 | 0.45 |

The next table uses eight rounds against the saved first optimization
build. The last column uses the 12-round comparison with `eaa304d3f`.
Times and sizes are medians. The ratios use the paired observations.

| Measurement | First optimization | Follow-up | Follow-up / first | Follow-up / original |
| --- | ---: | ---: | ---: | ---: |
| JIT `all` sort, µs | 84.46 | 59.57 | 0.71 | 1.95 |
| JIT `all` branch, µs | 195.97 | 144.57 | 0.74 | 0.76 |
| JIT `all` memory, µs | 55.68 | 28.94 | 0.52 | 1.00 |
| JIT `all` indirect, µs | 139.36 | 95.66 | 0.69 | 1.00 |
| JIT `gas` memory, µs | 55.80 | 28.83 | 0.52 | 1.00 |
| JIT `gas` indirect, µs | 128.57 | 86.59 | 0.67 | 0.96 |
| JIT `stats` sort, µs | 9.72 | 9.73 | 1.00 | 1.48 |
| JIT `all` setup, ms | 26.57 | 24.78 | 0.93 | 1.18 |
| AOT `all` compile, ms | 50.17 | 47.90 | 0.95 | 1.06 |
| AOT `all` bytes | 12,011 | 11,753 | 0.98 | 1.23 |
| AOT `gas` bytes | 11,251 | 11,021 | 0.98 | 1.21 |

With gas and statistics enabled, JIT memory took 52% of its previous time
and indirect calls took 69%. Both were within 1% of the original time
in the main comparison. The memory loop can combine the instructions
after its store with the next header. The indirect call still debits
before entering its callee. Its short callees can charge their final
`end` with their arithmetic. The branch workload can end its inner block
and continue to the loop header with one debit.

Ten of the 96 cases had a lower quartile above 1.10, down from 24 in the
previous pass. Nine were sorting on JIT, AOT and LazyJIT in the three
instrumented profiles. The tenth was LazyJIT memory with `stats`.
No interpreter or `off` case exceeded the threshold. The longer run
flagged the same ten cases. Neither the direct comparison with the first
optimization nor the same-build control flagged any case.

In the inner sorting loop, a load determines whether a store will run.
The arm64 AOT code debits through the load before accessing memory. A
second debit covers the comparison and branch and includes the store only
when the branch falls through. With `stats` alone, explicit checks before
the load and store keep the faulting instruction in the count. The two
optimization passes generated identical arm64 assembly for this function
with `stats`. JIT sorting had an interquartile range of 1.86 to 1.98 with
`all` and 1.47 to 1.49 with `stats`.

Counting alone reproduced the four `stats` regressions. Timing alone
flagged none. With weighted gas, only sorting exceeded the threshold
on the three compiled engines. In a separate JIT gas-only countdown
test, the medians of 42 samples per build were as follows.

| Workload | Original | First optimization | Follow-up |
| --- | ---: | ---: | ---: |
| 300,000 iterations | 497 µs | 486 µs | 482 µs |
| 3,000,000 iterations | 4,937 µs | 4,739 µs | 4,775 µs |
| 300,000 iterations, weighted | 494 µs | 465.5 µs | 488.5 µs |

The weighted countdown took 4.9% longer than the first optimization and
1.1% less time than the original. These comparisons cover one macOS
arm64 machine. Recheck other targets before generalizing.

### Regression coverage

| Existing test | What to verify |
| --- | --- |
| [StatisticsTest](../test/common/StatisticsTest.cpp) | Limit copies, overflow, shared charges, table isolation and clear |
| [ExecutorRegressionTest.CostLimit](../test/executor/ExecutorRegressionTest.cpp) | Both interpreter arms and host charges with all eight flag combinations, plus host re-entry |
| [LLVMRegressionTest.BranchMetering](../test/llvm/LLVMRegressionTest.cpp) | Branch targets, custom weights, traps and writes at the boundary across interpreter, JIT and LazyJIT |
| [LLVMRegressionTest.GasBatchMetering](../test/llvm/LLVMRegressionTest.cpp) | Partial debits, overflow, SIMD, writes, loads, conditional branches and branch tables across all four engines |
| [LLVMRegressionTest.LoopTailMetering](../test/llvm/LLVMRegressionTest.cpp) | Entry, multiple back edges, fallthrough, block exits, leaf calls, write boundaries and overflow across all four engines |
| [LLVMRegressionTest.MemoryTrapMetering](../test/llvm/LLVMRegressionTest.cpp) | Atomic alignment, memory bounds and trap counts with gas on or off |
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
256-entry table using `(17 * index) % 11`.

A separate local C API check used the same formula for all 65,536 entries.
For each invocation it compared the unlimited result, limits zero through
the smaller of 64 and the measured total, and the last two limits for
larger totals. The four engines agreed on the status, attempted count and
accepted gas in all 25,993 comparisons. This included the 60 cases that
caught the universal AOT branch table problem.

A second local check exercised all 14 scalar load types with memory32 and
memory64. It used an offset of three, the last valid address, a crossing
access and two addresses near the maximum. Unit, weighted and overflowing
costs gave matching status and counters in 10,172 comparisons. These
checks cover selected programs and limits. The in-tree regression tests
above preserve the boundary cases independently of the local harnesses.

All 15 unit targets passed with LLVM enabled. Seven affected targets passed
with LLVM disabled, including the loader. A selection covering control
flow, memory, conversions and traps passed in all six spec targets, 696
cases total. A separate 120-case AOT matrix covered both file formats,
older compilers, partial and complete instrumentation, disabled counters
and limits 0, 4, 5 and 6. A separate check of both AOT formats used
four modules at optimization levels 0, 1, 2, 3, s and z with interrupt
polling enabled and disabled. The modules cover branch tables, an empty
function, loops with several exits or calls, and a loop with a load and
store at the memory boundary. For the weighted table, this check extended
the sweep through 512 units or the measured total, whichever was smaller.
All 32,040 budget comparisons agreed across the four engines.

Another local sweep used 80 functions with padding on both sides of the
16-instruction cutoff. The cases covered nested loops, multiple backward
branches, block exits, loop parameters, calls, stores and memory faults.
The engines agreed on the return value or error, global value, stored byte,
instruction count and cost in 27,198 weighted and 5,543 unit-cost cases.

The build without LLVM also enforced the limit for all six tested files.
A C11 caller read time-only snapshots with logging enabled and disabled
in both builds.
The macOS library retained 742 exported symbols and added the three C
functions above.

### Further evaluation

- Preserve the disabled interpreter path from
  [#5400](https://github.com/WasmEdge/WasmEdge/pull/5400). Investigate the
  remaining costs in loops that branch on a loaded value before a store.
  Measure explicit memory32 checks separately and retain exact counts
  on faults. Repeat on other CPU architectures.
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
