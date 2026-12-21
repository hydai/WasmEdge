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

The interpreter binds the enabled counter and the gas cell of its thread
once per dispatch loop, and reads the cell again after each call. It
inlines the per-instruction charge on that cell. Counting alone still
performs one relaxed atomic increment per attempt. Gas alone still
charges before dispatch.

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
A header that crosses a non-shared scalar load can also end at a
`br_if` or a second non-shared scalar load. In this case the tail
must start immediately after the header. A taken branch in the
header skips the tail, even if it jumps to the same loop. A fault
at the second load charges the entire header and skips the tail.

- Entry and other backward branches charge the selected header only.
- A taken tail branch charges the tail and the selected header together.
  The opcode array stores them in this order so a partial debit can stop
  in either group.
- An untaken `br_if` charges just the tail before continuing out of the
  loop. The loop's closing `end` remains a separate target.

The compiler computes the header and tail weights before entering the
loop. A helper sums sequences of four or more weights there to
reduce generated code size. Short sums use inline loads. The debit runs
inside the loop. The sum of up to 32 weights and the previous total fits
in 128 bits. After a successful check the code stores the 64-bit total
in the cell of its thread, as the
[ledger rules](#leased-gas-accounting) describe. Keep weights and
table storage stable throughout execution. The next invocation reads
the table again.

A budget without a table of its own charges one for each instruction.
For such a budget the runtime sets one word after the execution context
at the start of an invocation. In eager JIT and AOT the sum helper
takes that word as a flag and returns the number of weights. Inline
loads still read the shared table of ones.

In eager JIT and AOT, a loop with a deferred tail and a distance of
33 to 64 instructions from `loop` to its matching `end` can also
compute body costs before the loop. Nested blocks inherit that point.
An inner loop with a deferred tail can reuse it for the body. An
inner loop without such a tail stops propagation into its body.
This applies with or without instruction counting. The compiler
also uses the sum helper for groups of four or more weights in these
precomputed costs and in a function-level batch just before a loop.
Computing a sum for a skipped path does not debit the budget.

LazyJIT uses that point only for the header and tail sums of an inner
loop. Without it these sums run again on each entry of that loop. The
point stays valid while every instruction falls through. These are
blocks, loops, their ends, memory accesses and instructions with a
deferrable charge. Any other instruction, such as a branch, a call or a
division, removes the point from all enclosing loops. A loop that the
code can skip then keeps its sums at its own entry. Other LazyJIT
batches keep inline sums.

With gas and instruction counting enabled, eager JIT and AOT specialize
conditional exits from loops with a deferred tail. With gas alone
this applies to a body batch that uses a precomputed cost. A header
with a conditional branch still selects between two costs. To identify
an exit, the compiler checks whether a `br_if` targets a label outside
the loop, accounting for blocks opened earlier in the same batch.

- Fallthrough uses the full cost computed from the stable weights.
- The taken path sums the actual prefix from the opcode array. If the
  header exits after a tail branch, the range starts at the deferred
  tail and ends at the header's `br_if`. A skipped write costs nothing.
  Both paths debit the budget at the original point in the loop.
  When counting is enabled they also count the selected operations.

On a body fallthrough with a precomputed cost, the inline check can
test `total <= limit - cost`. The compiler zero-extends the
64-bit total and limit and performs the subtraction and comparison
as signed 128-bit operations. A body batch contains at most 16
unsigned 64-bit weights, so the difference fits even when it is
negative. A negative threshold sends the batch to the usual helper
for partial charges. Only the threshold can move out of the loop.
Each attempt still checks the state of the cell and reads the current
total.

For a scalar load in a loop header, eager JIT and AOT can also
specialize the failure path. The header and any deferred tail must
cover the entire loop up to its closing `end`. With gas alone this
applies to all such load prefixes. With instruction counting enabled
the header must end in a `br_if` or a second non-shared scalar load.
This includes a `br_if` that closes the loop without a separate tail.
A valid first address uses the precomputed cost. On a bounds failure
the helper sums the range ending at the first load, including the
deferred tail only on a back edge that executed it.
The usual partial debit handles a limit inside that range. Other
load batches still select between the prefix and full costs.

The shared helper first repeats the inline check and returns when the
cell of the thread can pay. Otherwise it goes to a slow function of its
own, so the helper saves no register for the runtime calls on the usual
path. The slow function calls the runtime through the `kChargeGas`
intrinsic, which charges on the [ledger](#leased-gas-accounting). It
uses one retry loop for both the full charge and individual charges. It
starts with the batch width and an empty accepted prefix. When a
multi-instruction charge fails, it starts again at the first opcode
with width one. Each successful debit advances the prefix. A rejected
single opcode ends the retry and publishes the outstanding instruction
count, including the rejected attempt, before trapping. The runtime
takes a 64-bit cost. A larger cost is above every limit and goes to the
retry without a call.

Each engine thus has one slow path. The ledger has the only limit, so a
new limit applies at the next charge that reaches the ledger, in the
interpreter and in compiled code. Earlier, compiled code kept the limit
of its entry until the activation returned. An `Executor` sets the
limit of its statistics context from its configuration when it is
constructed. On a shared context this also changes the limit of Wasm
that other executors run at that time.

Eager JIT and AOT keep both helpers private to their compilation unit.
They read 16-bit opcode indices from one constant array. Call sites pass
integer offsets. This keeps branch tables in universal AOT files
independent of the load address. In an earlier experiment the optimizer
emitted a table of absolute pointers to separate opcode arrays. A partial
debit after a large `br_table` then faulted when the universal artifact
was loaded elsewhere.

LazyJIT defines `charge_gas` once in the infrastructure module when gas
is enabled and there are local functions. Each batch declares the helper
and keeps a separate array. The compiler fills in a private constant
pointing at that array once all bodies in the batch have contributed
their opcodes. Each call passes a pointer to the selected range. A later
batch can use offset zero for a different sequence without affecting a
previously compiled function. The helper reads weights and the budget
from the invoking execution context.

LazyJIT does not optimize the infrastructure module, so an IR helper
there adds weights slowly. Its batches call a native function of the
runtime instead, through the address of that function in the current
process. LazyJIT code does not leave the process, so the address stays
valid. The function writes the 128-bit sum to one stack slot of the
caller, which reads it with one load. Eager JIT and AOT cannot embed
an address and keep the private `sum_gas`. The native function reads
the table for each budget. A check for unit costs gave no measurable
gain in LazyJIT.

When instruction counting is enabled, explicit memory32 bounds checks
route faults through the compiled trap handler. A guard-page fault alone
would lose the function's pending count. A memory32 access that needs
neither counting nor an intermediate gas check keeps the guard-page path.
Memory64 retains explicit bounds checks.

When counting instructions, a short, non-interruptible loop can reuse
the page count from its entry. This requires unshared memory32 at index
zero and a flat body with scalar accesses and no operation that can
change the page count. The compiler limits the scan to 64 instructions.
All three compiled engines can reuse this count when both gas and
instruction counting are enabled. LazyJIT also reuses it for gas-only
loads that need an intermediate budget check. Each access still checks
its own address. Entering the loop again reads the current size.

Without gas the compiler can also select a second loop for a descending
scan. The loop has no parameters or results. It either tests for zero
before any access and branches back unconditionally, or updates the
index with `local.tee` and branches back on a nonzero result. The only
back edge subtracts a fixed power of two. No other instruction may
change the index. An earlier `br_if` may exit the loop.

For an indexed address the compiler recognizes `(index - delta) * scale`
with optional subtraction and multiplication. The unsigned constants
satisfy `delta <= step`. A fixed address may occur alongside an indexed
one. Store values must be constants or direct local reads.

The initial index must be divisible by the step. A bottom-tested loop
also requires a nonzero start. Each executed access then sees an index
of at least one step, so the subtraction cannot wrap. The compiler
computes two upper bounds in 64 bits.

- For indexed accesses, multiply the starting index by the largest
  scale, then add the largest indexed static offset and seven.
- For fixed accesses, take the largest sum of address and static
  offset, then add seven.

Even the largest 32-bit product plus a 32-bit offset and seven fits
in 64 bits. These bounds cover the last byte of every scalar access.
A wrapped 32-bit product can only lower the unsigned address. If both
bounds fit in the current page count, the loop counts through each
branch and skips individual bounds checks. The two copies share the
exit so that fallthrough counts the loop end once. Otherwise the
original checks preserve earlier writes, 32-bit arithmetic and the
exact faulting instruction. Near the end of memory the conservative
bounds may reject a valid range. No gas check moves across an access.

### Leased gas accounting

The [budget](../include/common/statistics.h) is a ledger. It has the
claimed total, the limit, a lock and a list of cells. Each thread that
runs Wasm charges on a cell of its own. A cell holds a part of the
units that remain, and its thread charges on the part without a write
to shared memory.

A cell has two 64-bit words. The first is `UINT64_MAX` minus the unused
units of the part. The limit in the execution context is always
`UINT64_MAX`, so the inline check of compiled code accepts a cost up to
the unused units. The second word is the state: empty, recalled, or
the value that the inline check expects. The owner thread reads the
state and writes the first word without the lock.

1. The claimed total is the spent units plus the unused units of all
   cells.
2. A thread has a cell of the budget only while it runs Wasm. A host
   function runs without the cell of its caller.
3. On one thread, only the innermost cell holds a part.
4. Each change of the ledger or of a cell state has the lock. A charge
   on a part does not take it.
5. The ledger refuses a charge only when no cell holds a part and the
   claimed total plus the cost is above the limit.
6. No part goes out while a thread waits for a recall, or after a
   caller took a mutable reference to the total.
7. A thread that recalls the parts takes the parts of its own cells
   back itself. No thread waits for itself.

The limit is thus exact. A charge fails if and only if the spent total
plus the cost is above the limit.

| Event | Ledger action |
| --- | --- |
| A thread enters Wasm, or a host function calls Wasm | Enroll a new cell and give it a part in one lock round trip. Remove the cell on return. |
| Wasm calls Wasm, also across engines | Charge on the cell of the caller. |
| The cell cannot pay a charge | Take the part back, pay the cost from the ledger, then give a new part. Each engine uses this one slow path. |
| The ledger cannot pay while other cells hold parts | Recall: mark those cells, release the lock and wait until no cell holds a part. Then decide again. |
| A marked cell charges | Its thread gives the part back and pays from the ledger. |
| Host function | Take the part back and remove the cell with the charge of the declared cost. A refused cost keeps the cell. The return enrolls a cell on the thread that the call is in then. |
| `memory.atomic.wait`, a logging callback, a LazyJIT compilation or a wait for one, the stack trace of a failure | Give the part back first. Take a part at the next charge. |
| Read or refund | Subtract the unused units of all cells under the lock. No cell gives its part back. |
| `clear` | Recall all parts, then set the total to zero. The limit stays. |
| Lower limit | Mark all cells and do not wait. Each thread uses the new limit from its next charge. |
| Mutable reference to the total | Recall all parts. After that no cell takes a part, and each charge goes through the ledger. |

[LLVM](../lib/llvm/compiler/context.cpp) emits the check of a part
inline at loop headers and at selected conditional batches in loops
with a combined tail. On macOS arm64, LazyJIT also emits it for
multi-instruction batches inside nested control frames. Each other
batch calls the module helper.

While only one thread used the budget since the last clear, its cell
takes all that remains, so a tight limit adds no slow path. After two
threads had cells at the same time, a part is the remainder divided by
twice the highest number of such threads. A thread in a host function
has no cell and does not count. A cell takes no part below 64 times the
cost of the present charge. Parts thus become smaller near the limit,
and a recall is rare. The limit does not depend on these numbers.

A top-level call makes two lock round trips, and one more with
automatic reports. A host call makes two, and each walks the list of
cells to count the threads. A recall has no time bound. It ends when
each holder charges, enters a host function, waits or returns.

The cells of a thread are in a heap block behind a thread-local pointer
without a destructor. The block goes away when the thread ends with no
cell in use. Wasm that a thread-local destructor runs after that gets a
new block until its outermost activation ends.

A host function can stop its call and let it go on later, out of order
or in another thread, as a fiber or coroutine library does. The Rust
SDK runs an async call on a fiber that stops in an async host function,
and its future can move to another thread (`wasmedge-sys` 0.21.1, read
and not run). So a thread has no cell of the budget while a host
function runs. The return takes a cell on the thread that the call is
in then, and the interpreter reads the cell of its thread again after
each call. Two tests switch stacks with `ucontext`, in both orders and
to a second thread. A call with a compiled frame must go on in its
thread, in the reverse order of the starts. The compiled engines keep
the executor, the stack and the execution context in thread-local
variables, as they did before the ledger. This is
[not decided](#further-evaluation). A logging callback must return in
the thread and on the stack of its call.

`WasmEdge_LogSetCallback` and `Log::setLoggingCallback` install a
logger that runs a hook before the callback, and before it takes the
lock of the callback sink. The executor registers the hook. It gives
back the part of the calling thread, if the thread holds one. The
default logger and a sink that a caller adds to spdlog directly do not
run the hook, so a thread can wait for the lock of such a sink with a
part. A sink that clears the total, takes the mutable reference,
charges or runs Wasm on a shared statistics context while it holds its
lock can thus wait for a recall that does not end. A program outside
the tree showed it with two interpreter threads that trap, and
`f45c8f962` completed that program. `LazyJITEngine::compileOnDemand`
calls a function of its caller before it compiles and before it waits
for another thread that compiles. The VM passes the same give-back
function.

A read during a run gives a value between the spent total at its start
and the spent total at its end, because the cells charge while the read
adds them up. Timing data and the instruction count can change at
different points.
The lock coordinates charges, refunds, reads, clears and limit
changes. It does not synchronize changes to the cost table, the timer
or the configuration, so make these between executions. Rebuild C++
callers that embed an execution budget or statistics object, because
its layout changed. C callers use opaque handles.

Earlier revisions of this branch coordinated writers on one counter
with an exclusive state, a shared state and delays after a contested
charge. That code is gone. The measurement subsections before
[the leased budget](#a-leased-budget-for-shared-contexts) that speak of
writers, ownership, handoff or retries describe it.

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

Both compiled contexts retain their field order. The execution context
has one more word after its last field since `f45c8f962`. That word is
not zero while each weight is one. Version 5 code of eager JIT and AOT
from that revision reads it when it adds weights with the helper. A
runtime from an earlier revision of this branch has no such word, and
the binary version does not tell the two apart. No release has
version 5. The gas pointer addresses two adjacent 64-bit words.
Version 4 code uses only the first. New code with gas checks reads
both, even when a particular caller disables gas. The runtime supplies
a thread-local counter and zero weights for that case. The compiler
uses binary version 5 for code with gas checks and continues to emit
version 4 for other code.

Version 5 code charges on the cell of its thread and calls the runtime
when the cell cannot pay. Version 4 code with gas checks updates the
shared total itself, without a call to the runtime, so it cannot use a
cell. Only revisions of this branch before `67fdb29a0` made such code.
With gas on, the runtime treats it as code without gas checks.

| Artifact | Runtime through `f6f7e1f34` | Runtime at `67fdb29a0` | Runtime with the leased budget |
| --- | --- | --- | --- |
| Version 4 without gas checks, supported metering | Compiled | Compiled | Compiled |
| Version 4 with gas checks | Compiled | Compiled with shared gas updates | Compiled with gas off. With gas on, interpret the embedded Wasm |
| Version 5, universal Wasm | Interpret the embedded Wasm | Compiled with handoff support | Compiled, charges on a cell |
| Version 5, native library | Reject the binary version | Compiled with handoff support | Compiled, charges on a cell |

Compile a version 5 artifact from an earlier revision of this branch
again. No check refuses it. Its helper does not call the runtime. It
reports `CostLimitExceeded` when its cell has no part or the part is
used up, before the limit. It does not answer a recall, so a thread
that recalls waits until that code returns or calls a host function.
It does not charge above the limit.

Deploy the runtime first when upgrading native artifacts. Keep version 4
artifacts for hosts that still use the earlier runtime. A version 5
artifact cannot safely assume the extra counter word on such a host.
The binary version describes the storage contract. The charging rules
retain their own version because the weights and accounting order are
unchanged.

The compiler records the options that produced the code, even if the
code generator has a different configuration. A native library exports
a 32-bit `wasmedge.metering` constant. A universal artifact appends
the same word as unsigned LEB128 after the last section payload in the
`wasmedge` custom section.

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

The script compiles AOT, JIT and LazyJIT code at optimization level 3 in
both builds. Use `--optimize` to select another level, or give two levels
to set the baseline and the candidate apart. Outside the script the
defaults differ: `wasmedgec` uses level 2, the runtime CLI uses level 1
for JIT and LazyJIT, and the C API uses level 3. LazyJIT always generates
machine code at the lowest LLVM code generation level. Unless a section
names another level, the comparisons up to "Scaled descending scans
without gas" used level 2 for AOT files and level 3 for JIT and LazyJIT.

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

By default, timed calls suppress statistics output and use a limit of
2^48 when gas is enabled. Each AOT comparison compiles the same input
with the matching build and profile. Each round shuffles engine/profile
pairs and reverses which build runs first for each pair. The first call
per export includes any lazy compilation. Steady-state samples time a
batch of calls including C result checks, with counter clearing and reads
outside the timed interval. The batch size is one for the interpreter and
host workloads, eight for other metered workloads and 32 for other
unmetered workloads.

Use `--load-loops` for a module with 16 scalar load loops. The tool
saves the generated source as `loads.wat` beside `workloads.wasm`.
Choose 8 to 16,384 iterations so every 32-bit word in the descending
scan fits in the first page. Only the first byte has a nonzero initial
value. Each loop accumulates the loaded value or a nonzero test.

| Address pattern | Read | Expected sum for N iterations |
| --- | --- | ---: |
| `sum` | Descending words at four-byte intervals | 1 |
| `zero` | Word at address zero | N |
| `byte` | Byte at the countdown value modulo 1,024 | floor(N / 1,024) |
| `unaligned` | Nonzero word at the countdown value modulo 2,048 | floor(N / 2,048) |

Each pattern runs alone (`plain`), with a write to the second page
(`store`), with a conditional exit that stays untaken (`branch`), or
with a second read at address zero (`twice`). The second read adds N
to the expected sum. The expected instruction count is five outside
the loop plus N times the length from `loop` through the last `br_if`,
inclusive. Use a separate output directory for each comparison.

```sh
python3 utils/statistics/compare.py build/baseline build \
  --load-loops --iterations 8192 --rounds 12 --samples 7 --tight-limit \
  --profiles off stats gas all weighted --output build/load-loops
```

Use `--sort-sizes 64 256 1024 4096` to replace the six workloads with
[one insertion sort](../utils/statistics/sort.wat). Each size runs on
ascending, reverse, deterministic random and duplicate-heavy inputs.
The last distribution uses the top three bits of each random value.
The runner puts the input outside the destination array before timing.
Each call rebuilds its output from that same input. All cases share the
`sort` export, so only its first invocation can pay for lazy compilation.
For non-ascending inputs above 256 elements, the batch size decreases
with the square of the size, down to one invocation.

The reference inserts after equal values using binary search. It checks
the digest and derives the expected instruction count and unit gas as
`10 + 37 * n + 8 * comparisons + 12 * shifts`. Here each comparison
reads a previous element and each shift moves one element to the right.
The reference counts a final comparison only if an element remains to
the left. Accepted sizes range from 1 to 4,096.

Use `--short-loops` for a module of callees that return after a short
time. The tool saves the generated source as `short.wat`. Each export
calls its own copy of one callee `--iterations` times and adds the
results. A case with a number gives its callee 1, 2 or 16 iterations of
the outer loop. The other cases pass 1. A length counts the instructions
from `loop` through its matching `end`.

| Case | Callee |
| --- | --- |
| `skip-N` | A nest of 41 instructions. A guard skips the inner loop and the code after it |
| `take-N` | The same nest. The inner loop runs twice in each outer iteration |
| `arms-N` | A loop of 45 instructions. Each iteration runs one of two arms of 14 instructions |
| `small-arms-N` | A loop of 21 instructions. Each iteration runs the `else` arm of four instructions |
| `small-take-N` | A loop of 16 instructions. Its inner loop runs twice in each outer iteration |
| `early` | A loop of 13 instructions that exits at its first branch |
| `exit` | A loop of 53 instructions that exits at its first branch |
| `split` | One arm of an `if` with an `else`, without a loop |
| `straight` | 45 instructions without a branch |

```sh
python3 utils/statistics/compare.py build/baseline build \
  --short-loops --iterations 4096 --rounds 6 --samples 5 --tight-limit \
  --engines jit lazy aot --profiles off stats gas all weighted \
  --output build/short-loops
```

With `--tight-limit`, each build measures the gas for one call during
warm-up. The runner sets the limit to that cost times the number of calls
before each timed sample and verifies the final total. This allows each
build to exhaust its own budget even if their counting rules differ.
The `tight_limit` column marks the affected profiles.

`build/statistics-matrix/samples.csv` contains raw samples and per-call
counters. `summary.csv` records the flags and separates VM creation, load
through instantiation, first call, steady calls, AOT compiler wall time
and universal artifact bytes. Times are in nanoseconds. Take the median
time per call in each process, divide candidate by baseline within each
round, then report the median ratio and its interquartile range. A ratio
above 1 means more time or bytes. The ratio of the two overall medians can
differ from the median of the paired ratios.

Each run also writes `environment.json` to the output directory. Keep it
with the CSV files. It records:

- The command line, every option value and the script hashes.
- The host: CPU, core types, memory, operating system, power source, and
  the load average at the start and at the end.
- The versions of the C compiler and `wat2wasm`.
- For each build: the CMake settings, the compiler, the hashes of the
  library and of the LLVM library it loads, and the source revision.
- Each child command once, with the variables the script changed.
- The hash of each output file, including the AOT artifacts.

The source revision is the HEAD of the build's source directory.
Uncommitted changes go to `baseline.diff` or `candidate.diff`. The script
stops if a tracked source is newer than the library. Pass
`--baseline-revision` or `--candidate-revision` for a build that no
longer has its source directory.

Two additional rows combine phases within each process before pairing
the builds. `setup_plus_first_ns` adds the first invocation of the first
workload to the time from load through instantiation.
`setup_plus_all_first_ns` adds the first invocation of every workload
to that setup time. Both exclude VM creation, host registration, AOT
compilation and the timed repetitions between workloads. They measure
the sum of those phases on the first VM, even in a multi-worker run.
In the sort matrix every workload uses the same export, so only the
first one can trigger compilation.

Use `--engines interp jit aot` to skip LazyJIT. Use `--output` to retain
separate runs. For a local regression check, `--max-ratio 1.10` fails
after writing the CSV files if the lower quartile of any steady-state time
ratio exceeds 1.10. This optional tolerance is an example. Run the same
build on both sides to estimate local noise.

Use `--workers N` to measure concurrent calls. Each worker owns a VM,
module, host import and executor. By default each executor has its own
statistics context. Adding `--shared-budget` gives every executor the
same context, including any enabled instruction counter and timer.
For example, to isolate gas contention between two local builds, run

```sh
for workers in 1 4; do
  python3 utils/statistics/compare.py build/statistics-before-round5 build \
    --workers "$workers" --profiles gas weighted --tight-limit \
    --output "build/private-$workers"
done
python3 utils/statistics/compare.py build/statistics-before-round5 build \
  --workers 4 --shared-budget --profiles gas weighted --tight-limit \
  --output build/shared-4
```

The runner measures creation, setup and the first call on the first VM.
It warms each executor on its own worker thread. Threads stay alive
across samples of the same export. Each worker runs one timed call per
sample. Group time runs from the coordinator releasing the workers until
the last worker finishes. It includes scheduling after release.
Thread creation and joins are outside the interval. The runner checks
every return value and the accumulated counters for each context. An
exact limit covers one call per private context or all calls in the
shared context. The CSV files add `workers` and `contexts` in this mode.
Counter columns still describe one invocation. The steady-state time
describes the whole group.

To measure the latency of one worker competing with longer calls, use
[the latency script](../utils/statistics/latency.py) with two builds
that charge the countdown loop identically. The
[runner](../utils/statistics/latency.cpp) needs a C++17 compiler
(`CXX` or `c++`). It enables only gas, warms the modules and executors,
then starts two or four threads together. Each makes 1,024 calls.
By default the first worker counts down from one and the others
count down from 1,024. A call with `n` iterations costs `6 * n + 2`
units. The group must exhaust the exact shared limit.

```sh
python3 utils/statistics/latency.py build/statistics-before-round7 build \
  --rounds 16 --output build/mixed-calls
```

Use `--short-iterations` for the first worker and `--long-iterations` for
the others. Use the same value for both to measure equal-length calls.
For example, repeat the command with
`--short-iterations 32 --long-iterations 32 --output build/equal-calls`.
Each round runs both builds in alternating order. The script prints two
medians across rounds, the first worker's p99 and the highest p99 among
the workers in each group. In a mixed run the second number can come from
a worker doing more work. Use equal lengths to compare workers directly.
`samples.csv` records p50, p95, p99, maximum call time, the first
worker's completion time and group completion time in nanoseconds.
`workers.csv` gives the same call percentiles, maximum call time and
completion time for each worker. Worker zero runs the short loop.
The group finishes when the last worker finishes. Completion times
include scheduling after release. Each worker issues its next call as
soon as the last one finishes. These measurements exclude queueing before
invocation and give no upper bound on request latency. The latency script
takes one `--optimize` level and writes the same `environment.json`.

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

#### Counted memory loops and shared gas budgets

The candidate matches `f6f7e1f34` and reports the configure-time revision
`e094995e8`. The previous build matches `b037187bf` and the original is
`eaa304d3f`. All three used Apple Clang 21 and LLVM 23.1.7 on macOS arm64.
Repeat the preceding five comparisons using `build/statistics-before-round3`
for the previous build and fresh output directories. The main run used
12 paired rounds and seven samples per process, or 16,128 steady-state
samples. The direct comparison against the previous build used eight
rounds and five samples. All ratios below use paired timings or sizes.
Lower values are better.

| Measurement with `stats` | Previous | Candidate | Candidate / previous | Candidate / original |
| --- | ---: | ---: | ---: | ---: |
| JIT sort, µs | 9.82 | 6.70 | 0.68 | 1.02 |
| AOT sort, µs | 9.82 | 6.54 | 0.67 | 1.03 |
| LazyJIT sort, µs | 51.72 | 38.20 | 0.74 | 0.94 |
| LazyJIT memory, µs | 49.40 | 35.81 | 0.72 | 0.96 |
| JIT load through instantiation, ms | 12.71 | 15.20 | 1.19 | 1.07 |
| Universal AOT bytes | 7,167 | 7,231 | 1.01 | 1.00 |

The extra loop costs compilation time. For this module the JIT setup
difference was 2.49 ms and the steady saving was 3.11 µs per sort.
It would take roughly 800 calls to recover that difference if the VM
only ran this export. Measure setup separately for short-lived VMs.

Six of 96 steady-state comparisons with the original exceeded 1.10 at
the lower quartile, down from ten. All six were compiled sorts with gas.
The longer run agreed. No case exceeded that threshold against the
previous build or in the same-build control. Running counting and timing
separately flagged no cases. Weighted gas flagged the three compiled
sorts. The original still recorded disabled counters in six main cases.
All candidate checks passed.

| Sort time relative to original | `off` | `stats` | `all` | `gas` | `weighted` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 1.00 | 0.98 | 0.93 | 1.01 | 0.97 |
| JIT | 1.00 | 1.02 | 1.98 | 1.90 | 1.91 |
| AOT | 1.01 | 1.03 | 2.01 | 1.92 | 1.93 |
| LazyJIT | 0.99 | 0.94 | 1.76 | 1.38 | 1.40 |

The default sort uses 256 integers even with `--iterations 65536`.
The following separate runs vary its size and distribution. For the
compiled engines, repeat the first command with the previous build as
the baseline and a separate output directory.

```sh
python3 utils/statistics/compare.py build/baseline build \
  --sort-sizes 64 256 1024 4096 --profiles off stats all gas weighted \
  --engines jit lazy aot --tight-limit --rounds 4 --samples 3 \
  --output build/statistics-round3-shapes-old
python3 utils/statistics/compare.py build/baseline build \
  --sort-sizes 64 256 1024 4096 --profiles off stats all gas weighted \
  --engines interp --tight-limit --rounds 2 --samples 1 \
  --output build/statistics-round3-shapes-interp
```

The candidate passed the result and counter checks in all 320 engine,
profile and input combinations. A local check independently reconstructed
weighted charges from the executed opcode frequencies and
the ordinal indices in [the opcode list](../include/common/enum.inc).
Use these indices for the weight table. Reserved wire opcodes leave gaps
in the binary encoding.

With 4,096 random values and `stats`, JIT and AOT took 0.51 and 0.50
times the previous time. Both were within 1% of the original. Ascending
input exits the inner scan immediately and has little work over which
to spread the extra checks. At 4,096 elements the ratios to the original
were 1.20 for both JIT and AOT. With `all`, random input still took
2.08 and 2.10 times the original time respectively.

LazyJIT on 1,024 ascending values with `stats` took 1.22 times the
previous time in the four-round run. A separate 12-round run measured
1.05 with an interquartile range of 1.04 to 1.26. Against the original,
the repeat measured 1.74 with a range of 1.64 to 1.84. All four ascending
sizes exceeded the threshold against the original. None exceeded it
against the previous build or in the eight-round same-build control.
The interpreter run used only two rounds. Its one flagged case, weighted
gas on 1,024 ascending values, did not recur in ten rounds with five
samples per process.

#### Gas experiments

Five local variants tested the cost of the debit operation and its
inputs. Each used six paired rounds with five samples against `b037187bf`.
The single-writer and fixed-weight variants only estimate the potential
benefit under those assumptions. None of these changes ships in the
candidate.

| Variant | JIT `gas` sort ratio | JIT `all` setup ratio | AOT `all` bytes |
| --- | ---: | ---: | ---: |
| Previous build | 1.00 | 1.00 | 11,753 |
| Single writer, load and store the total | 0.58 | 1.09 | 12,021 |
| Force all opcode weights to one | 0.97 | 0.73 | 10,129 |
| Single writer and unit weights | 0.39 | 0.82 | 10,321 |
| Precompute additional cost sums at loop entry | 0.99 | 0.96 | 11,521 |
| Precompute sums only for the immediate loop body | 1.00 | 0.98 | 11,641 |

Four concurrent calls to `again(2048)` require 98,332 units. In one
single-writer trial the recorded total was 35,906. All four calls also
succeeded with a limit of 98,331. Revision `f6f7e1f34` retained atomic
compare-and-exchange. The regression test verifies the exact total and
requires one failure when one unit is missing on every engine. This
failure motivated the ownership protocol in the next revision.

Fixed weights reduced setup time and artifact size but would ignore a
custom table. A specialization must bind to a known table and handle
changes between calls. Moving more sums to loop entry gave little
steady-state benefit and could evaluate costs on untaken paths.

A local C API test used a countdown loop with five instructions in its
body and gas alone. Each worker ran one call after warm-up. Timing began
after all workers were ready and ended before thread joins. The first
test compared a shared VM with a separate VM for each worker. To isolate
budget sharing, a second test kept a separate executor and module instance
for every worker and varied only the statistics context passed to
`WasmEdge_ExecutorCreate`.

The table gives median wall time in microseconds for the second test on
the candidate with unit weights and a limit of 2^48. Four workers complete
four times as much work as one worker. All 2,304 timed samples had the
expected totals. Each of the two tests ran on the previous and candidate
builds with four engines, unit and custom weights, large and exact limits,
three worker layouts and 12 repetitions of each combination.

| Engine | Iterations per worker | One worker | Four private budgets | One shared budget for four |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 16,384 | 286 | 309 | 15,473 |
| JIT | 65,536 | 115 | 141 | 7,971 |
| AOT | 65,536 | 116 | 134 | 7,675 |
| LazyJIT | 65,536 | 272 | 275 | 3,043 |

The JIT and AOT results show high contention even with separate
executors. The countdown performs very little work between debits. These
ratios do not predict application throughput. Separate budgets also
change the limit seen by each caller and cannot enforce a shared cap.

#### Single-writer measurements

Revision `67fdb29a0` used the same macOS arm64 host, Apple Clang 21,
LLVM 23.1.7 and Release flags. The runtime reports the configure-time
revision `a54d22693`. The original is `eaa304d3f` and the previous
build matches `f6f7e1f34`. Each build used its own AOT compiler.

```sh
python3 utils/statistics/compare.py build/baseline build \
  --rounds 12 --samples 7 --output build/statistics-round4
python3 utils/statistics/compare.py build/statistics-before-round4 build \
  --rounds 8 --samples 5 --output build/statistics-vsround3
```

The first two numeric columns are medians from the direct comparison
with the previous build. The ratios use paired rounds, with the final
column from the comparison with the original. Lower values are better.

| Measurement | Previous | Candidate | Candidate / previous | Candidate / original |
| --- | ---: | ---: | ---: | ---: |
| JIT `gas` sort, µs | 55.54 | 26.20 | 0.47 | 0.87 |
| JIT `all` sort, µs | 58.84 | 35.10 | 0.60 | 1.20 |
| AOT `gas` sort, µs | 55.47 | 27.07 | 0.49 | 0.93 |
| AOT `all` sort, µs | 56.46 | 46.70 | 0.83 | 1.64 |
| LazyJIT `gas` sort, µs | 163.21 | 72.68 | 0.44 | 0.57 |
| LazyJIT `all` sort, µs | 216.46 | 105.48 | 0.49 | 0.87 |
| JIT `gas` branch, µs | 141.95 | 95.71 | 0.67 | 0.53 |
| JIT `gas` SIMD, µs | 26.41 | 19.09 | 0.72 | 0.69 |
| JIT `all` memory, µs | 28.11 | 25.27 | 0.90 | 0.91 |
| JIT `all` indirect, µs | 95.69 | 92.93 | 0.97 | 0.98 |
| JIT `gas` setup, ms | 21.73 | 25.54 | 1.18 | 1.36 |
| JIT `all` setup, ms | 23.45 | 27.43 | 1.16 | 1.37 |
| AOT `all` compile, ms | 46.73 | 47.16 | 1.03 | 1.12 |
| AOT `gas` bytes | 11,021 | 11,781 | 1.07 | 1.29 |
| AOT `all` bytes | 11,753 | 12,201 | 1.04 | 1.27 |

Gas-only JIT sorting saved about 29 µs per invocation at a cost of
3.81 ms in setup for the six-export module. A VM that only calls this
export needs roughly 130 calls to recover the difference. Include setup
in measurements of short-lived processes. The interpreter continued
using compare-and-exchange. Its measured timings also changed, so the
comparison between builds cannot isolate the cost of a single CPU
instruction.

The main run covered 96 cases and 16,128 steady-state samples across the
two builds. No case exceeded 1.10 at the lower quartile against the
previous build. Against the original, two cases exceeded the threshold,
down from six. Both were sorts with gas and statistics enabled. The
interquartile ranges were 1.18 to 1.22 for JIT and 1.61 to 1.65 for AOT.
The run with `--iterations 65536` reproduced both cases. That option
keeps the sort at 256 elements. The six-round comparisons with five
samples per process found no cases over the threshold with counting,
timing or weighted gas alone, or in the same-build control. The original
still recorded disabled counters in six cases in the main run. The
candidate passed the counter and result checks in all profiles.

The separate sort runs repeated the sizes, distributions, profiles, exact
limits and sample counts from the preceding revision. All 320 cases
passed, including an independent calculation of the weighted cost. Across
the 16 inputs, the median ratios to the previous build were as follows.

| Engine | Gas only | Weighted gas | Gas and statistics |
| --- | ---: | ---: | ---: |
| JIT | 0.48 | 0.47 | 0.59 |
| AOT | 0.46 | 0.46 | 0.82 |
| LazyJIT | 0.42 | 0.43 | 0.47 |

Against the original, 55 of the 320 cases crossed the threshold. Of
those, 32 had gas and statistics enabled. The other 23 used ascending
input. With 4,096 random elements JIT and AOT used 0.88 and 0.91 times
the original time with gas alone, and 1.16 and 1.60 with gas and statistics.
Ascending input with gas alone took 1.12 and 1.17 times the original
time. Measure both distributions when changing the inner scan.

Only one of the 240 compiled cases exceeded the threshold against the
previous build. LazyJIT with `stats` on 1,024 ascending values measured
1.17. A repeat with 16 paired rounds and seven samples measured 0.99
with an interquartile range of 0.90 to 1.05. It measured 1.00 in the
same-build control and 1.77 against the original. The difference from
the original is reproducible.

#### Cost of sharing the budget

Both concurrent countdown tests above passed all 2,304 samples. A second
run repeated the separate-executor test in six blocks, rotating the
engines and alternating the order of the builds for each engine. All
6,912 samples passed the total checks. The table gives median times in
microseconds for unit weights and a limit of 2^48. Each block used the
median of 12 repetitions. The last column gives the median of the six
paired ratios with a shared budget.

| Engine | One worker, previous | One worker, candidate | Four private, candidate | Four shared, previous | Four shared, candidate | Shared ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 283 | 188 | 190 | 14,864 | 17,413 | 1.17 |
| JIT | 118 | 92 | 89 | 7,937 | 12,146 | 1.52 |
| AOT | 118 | 92 | 89 | 7,848 | 12,205 | 1.55 |
| LazyJIT | 273 | 121 | 118 | 3,012 | 4,028 | 1.34 |

All four engines lost throughput on the shared countdown. The paired
interquartile ranges for JIT and AOT were 1.51 to 1.56 and 1.52 to 1.56.
This test includes both the transfer of ownership and the subsequent
contended updates. It cannot separate those costs. The interpreter uses
shared updates throughout.

#### Shared updates in single-batch loops

Revision `c008f6f2b` uses an inline shared debit when a single batch
covers the entire loop body without a conditional prefix. The code first
checks the ownership bit. A pending handoff or a rejected debit still
uses the module helper. This change does not alter the binary version.

Two experiments constrained the choice of loops. Inlining both paths at
every previously inlined site increased gas-only sort time by 63% on JIT
and 56% on AOT relative to `67fdb29a0`. Restricting the change to whole
iterations kept the sort times close to that build. LazyJIT still took
1.52 times as long on gas-only SIMD in the six-round trial, so it retains
the original helper for shared debits.

The final build used the same toolchain, host and flags as `67fdb29a0`.
We repeated the main run, extended profiles, longer run, control, sort
inputs and worker layouts. We also compared directly with `67fdb29a0`
using six rounds of five samples. The runtime version string identifies
`a54d22693` for both builds. Keep separate copies of each library and
compiler when repeating the comparisons.

No steady-state case in the main matrix crossed the lower-quartile
threshold of 1.10 against either `f6f7e1f34` or `67fdb29a0`. Against
`eaa304d3f`, the two exceptions were still JIT and AOT sorting with all
channels active. All 24 gas-only median ratios were below 1.00. The table
shows paired time ratios for the default 256-element sort.

| Engine | `off` vs original | `stats` vs original | `all` vs original | `gas` vs original | `all` vs `f6f7e1f34` | `gas` vs `f6f7e1f34` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 0.96 | 0.95 | 0.77 | 0.72 | 0.78 | 0.81 |
| JIT | 1.01 | 1.02 | 1.18 | 0.88 | 0.59 | 0.47 |
| AOT | 0.99 | 1.03 | 1.63 | 0.94 | 0.84 | 0.49 |
| LazyJIT | 1.00 | 0.96 | 0.87 | 0.59 | 0.47 | 0.44 |

Relative to `f6f7e1f34`, JIT setup took 20% longer for `gas` and 17%
longer for `all`. Universal AOT grew by 7% and 4% respectively to 11,833
and 12,261 bytes. Against the original, JIT setup took 38% longer for
both profiles. The artifacts were 29% and 28% larger.

The longer run found the same two exceptions. The extra profiles and
same-build control found none. All 320 input and profile checks passed,
including exact limits and independent weighted totals. Against the
original, 55 cases exceeded the threshold. Of these, 34 had gas and
statistics enabled. The other 21 used ascending input. With 4,096
elements and gas alone, JIT and AOT took 0.88 and 0.89 times the original
time for random input, but 1.12 and 1.18 times for ascending input.
No compiled case out of 240 crossed the threshold against `f6f7e1f34`.

The countdown used six paired blocks and 12 repetitions per layout.
Each worker had a separate executor and module. The times below are
medians in microseconds with four workers, one shared budget, unit
weights and a limit of 2^48. The ratios compare the final build with
`f6f7e1f34` within each block. The first implementation column comes
from the preceding six-block run of `67fdb29a0`.

| Engine | Before ownership | First implementation | Final | Final / before ownership |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 14,939 | 17,413 | 16,745 | 1.13 |
| JIT | 7,918 | 12,145 | 7,985 | 1.01 |
| AOT | 7,928 | 12,205 | 8,069 | 1.01 |
| LazyJIT | 3,009 | 4,028 | 3,949 | 1.32 |

A separate test used the branch, indirect call, memory, SIMD and sort
exports from [the main workload](../utils/statistics/workloads.wat).
The test removed the host export and import. Each worker had a private
executor and module. We checked the return value against the Python
reference, isolated the charge for one warmed invocation, then ran each
layout with exactly enough gas. Each non-sort export ran 2,048 iterations
on the interpreter and 8,192 on compiled engines. Sorting used 256
integers. Six blocks covered all orders of the three builds. Each block
used eight repetitions of the three layouts with unit weights. All
8,640 timed samples passed the result and budget checks.

The table gives paired wall time ratios to `f6f7e1f34` with four workers
sharing a budget.

| Engine | Branch | Indirect call | Memory | SIMD | Sort |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 1.18 | 1.12 | 1.24 | 1.18 | 1.16 |
| JIT | 1.42 | 1.52 | 1.61 | 0.99 | 1.51 |
| AOT | 1.44 | 1.50 | 1.59 | 1.01 | 1.51 |
| LazyJIT | 1.07 | 1.11 | 1.20 | 1.37 | 1.34 |

No case exceeded the 1.10 lower-quartile threshold with one worker
or with four private budgets. With four workers sharing a budget, 15
of 20 cases exceeded it. JIT and AOT were close to the previous build
on the SIMD loop. The other four compiled workloads on these two
engines took 1.42 to 1.61 times the previous time. None of the 60 cases
crossed the threshold against `67fdb29a0`.

The shared countdown alone would miss this regression. Retain the
multi-batch workloads when comparing shared paths. Separate budgets
improve throughput here but do not provide the same aggregate limit.

#### Retrying a contested charge on Apple silicon

The baseline for this experiment was `c008f6f2b`. It retains the ownership
protocol and inlines the shared update on eligible loops. We also ran
`f6f7e1f34` to measure the remaining difference from before ownership.
The candidate was `81d3d7960`. All three builds ran on macOS arm64 with
Apple Clang 21, LLVM 23.1.7, release optimization and LTO disabled.
Both recent builds reported `0.19.0-19-g22a41d15c`, so we checked the
saved libraries and source files against their recorded hashes.

We tried several policies after an unsuccessful compare-and-exchange.
A fresh load alone took 1.02 times the previous JIT time across the five
shared workloads. Polling 32 times took 1.60 times as long. Issuing 4,096
hints after every collision improved throughput, but caused long waits
when one worker made short calls alongside three long-running workers.
In the initial trial the short worker's p99 rose from 3 to 351 microseconds
on the interpreter and from 5 to 40 microseconds on JIT.

Limiting the delay to the first collision kept most of the throughput
gain. We tried 2,048, 4,096 and 8,192 hints on the interpreter. Their
shared time ratios were 0.42, 0.25 and 0.18. The larger count increased
the short worker's p99 from 3.77 to 6.19 microseconds relative to 4,096.
We chose 4,096 and kept the interpreter's first attempt inline. A separate
retry function keeps the delay off the common instruction path.

We repeated the six-block comparison above with independent modules
and executors, an exact unit-cost limit and all six build orders. All
8,640 timed samples matched the reference results and charges. Values
in the table are median paired group time ratios for four workers
sharing a single context. Values below 1.00 mean less elapsed time.

| Engine | Compared with | Branch | Indirect call | Memory | SIMD | Sort |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | `c008f6f2b` | 0.22 | 0.23 | 0.22 | 0.23 | 0.22 |
| JIT | `c008f6f2b` | 0.23 | 0.22 | 0.21 | 0.28 | 0.21 |
| AOT | `c008f6f2b` | 0.23 | 0.23 | 0.21 | 0.23 | 0.20 |
| LazyJIT | `c008f6f2b` | 0.95 | 1.03 | 0.87 | 1.05 | 0.98 |
| Interpreter | `f6f7e1f34` | 0.27 | 0.27 | 0.27 | 0.27 | 0.27 |
| JIT | `f6f7e1f34` | 0.33 | 0.34 | 0.34 | 0.28 | 0.32 |
| AOT | `f6f7e1f34` | 0.33 | 0.34 | 0.34 | 0.24 | 0.30 |
| LazyJIT | `f6f7e1f34` | 1.05 | 1.13 | 1.05 | 1.41 | 1.30 |

Against `c008f6f2b`, no layout crossed the 1.10 lower-quartile threshold
in any of the 60 comparisons. Against `f6f7e1f34`, the shared layout
had three exceptions out of 20, down from 15. All three involve LazyJIT.
One worker and four workers with private budgets had no exceptions.

We measured a countdown with one, two, four and eight workers. With
1,024 iterations per call, four workers and an exact shared limit, the
paired group time ratios against `c008f6f2b` were 0.25 on the interpreter,
0.28 on JIT, 0.32 on AOT and 0.93 on LazyJIT. At one iteration the ratios
ranged from 0.97 to 1.04. The four-block trial also showed variable tail
latency when short calls competed with long ones.

We repeated the mixed workload in 16 paired blocks, alternating build
order. One worker called the one-iteration export while each other
worker ran 1,024 iterations per call. Each worker made 1,024 calls.
The following values are the median of the short worker's per-block
99th percentiles in microseconds. All calls shared one exact budget.

| Engine | Two workers before | Two workers after | Four workers before | Four workers after |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 1.46 | 1.94 | 3.04 | 4.13 |
| JIT | 1.83 | 2.31 | 3.33 | 6.65 |
| AOT | 1.67 | 3.29 | 3.46 | 6.06 |
| LazyJIT | 19.94 | 24.71 | 87.33 | 95.54 |

Short calls paid more at the tail on all four engines. In the four-worker
test, the short worker finished its calls in about half the previous time
on the interpreter, but took 21% longer on JIT, 19% longer on AOT and
21% longer on LazyJIT. Group time alone hides this cost.

As a sensitivity check we ran 12 more blocks of the mixed JIT workload
with four workers. Median group time and the short worker's p99 moved
in opposite directions.

| Policy | Group time (ms) | Short worker p99 (µs) |
| --- | ---: | ---: |
| `c008f6f2b` | 97.73 | 4.27 |
| 2,048 hints on the first collision | 33.74 | 4.71 |
| 4,096 hints after two collisions | 38.28 | 5.65 |
| 4,096 hints on the first collision | 27.82 | 5.92 |

The selected count favors total elapsed time for sustained contention.
The 2,048-hint variant kept short calls closer to their previous latency.
No experiment here establishes an optimal wait for other hardware.

For single-threaded calls, we compared the same six exports and four
profiles on each engine. We used 12 rounds of seven samples against
the original `eaa304d3f`, eight rounds of five samples against
`c008f6f2b` and six rounds of five samples for a same-build control.
The following table shows the median of the six steady-state ratios
per engine relative to the original runtime. This run used a separate
snapshot preflight so both timed programs had the same compiler flags.

| Engine | Neither | Statistics | Gas | Gas and statistics |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.98 | 0.98 | 0.72 | 0.80 |
| JIT | 1.00 | 1.00 | 0.77 | 0.89 |
| AOT | 1.00 | 1.00 | 0.78 | 0.88 |
| LazyJIT | 1.00 | 0.98 | 0.56 | 0.75 |

Sorting with gas and statistics still took 1.62 times the original
time on AOT. The JIT ratio was 1.10, with a lower quartile of 1.04.
Earlier runs using the original comparison tool found ratios of 1.65
and 1.20 for AOT and JIT. They also exceeded the threshold in the
65,536-iteration run. The separate count, time and weighted profiles
showed no exceptions. No case in the 96-cell matrix crossed the
threshold against `c008f6f2b` or in the same-build control. Relative
to `c008f6f2b`, JIT setup took 4% longer with gas alone and 3% longer
with all channels active. Universal AOT grew by 172 bytes in both
profiles, to 12,005 and 12,433 bytes respectively.

Before separating preflight, the gas-only LazyJIT memory test had a
median ratio of 1.20 against `c008f6f2b` in eight rounds. A repeat with
24 rounds and nine samples per round gave 1.03 with an interquartile
range of 0.95 to 1.17. The same-build control measured 1.02 with a
range of 0.83 to 1.08.
The larger slowdown did not repeat. The final comparison measured 0.97.

All 320 sort cases passed the result and counter checks with exact
budgets, including independent weighted totals. Relative to the original
runtime, 60 cases crossed the threshold, including 35 on ascending data.
None of the 240 compiled cases crossed it against `c008f6f2b`.

We repeated the comparison using the worker mode from `085145bdb`,
four executors, 4,096 iterations, the host import, all four flag
combinations and a custom table. Each build used its own exact limit
with gas enabled. All 8,640 samples in six shared rounds and 3,840
samples in four private rounds passed the result and counter checks.
The table gives the median over all six exports with a shared context
relative to `c008f6f2b`. To repeat this comparison, use
`--workers 4 --iterations 4096 --profiles off stats gas all weighted --tight-limit`
with `--shared-budget --rounds 6 --samples 6` for the shared context
and `--rounds 4 --samples 4` for private contexts.

| Engine | Neither | Statistics | Gas | Gas and statistics | Weighted gas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 1.01 | 1.00 | 0.23 | 0.21 | 0.23 |
| JIT | 1.02 | 0.99 | 0.23 | 0.23 | 0.23 |
| AOT | 0.98 | 1.01 | 0.23 | 0.24 | 0.23 |
| LazyJIT | 1.01 | 1.01 | 0.96 | 0.90 | 0.96 |

The host export was sensitive to how we measured it. Swapping the
benchmark binaries changed timings even with a fixed runtime. We moved
snapshot validation to a separate executable. We also repeated the
comparison using a single timed binary, changing only the loaded library
and using byte-identical unmetered AOT input. Each of 12 blocks compared
the previous runtime and two runs of the candidate in balanced order.

With four private contexts, gas and statistics disabled, a new thread
per sample and 512 host calls per worker, group time rose by 16% on JIT
and 20% on AOT. With a warm invocation on each worker and thread reuse
across samples, the ratios were 0.98 and 0.96. At 2,048 host calls per
worker the corresponding ratios were 1.12 and 1.12 on fresh threads,
0.97 and 1.01 with reuse. The checked-in benchmark measures warmed
workers. The cost of host calls on fresh threads needs more study.

None of the 120 shared cases crossed the threshold. Four private cases
did, all in the host export. We repeated those four cases for 18 paired
blocks with nine samples and a same-build control. The JIT ratios were
0.99 with gas alone and 0.92 with all channels. The AOT ratios were
1.18 with statistics alone and 1.08 with all channels. All four lower
quartiles were below 1.10 in the repeat. The AOT statistics-only range
of 1.03 to 1.30 still warrants attention.

For this change, 14 affected unit targets passed with LLVM and seven
passed without it. The six spec targets passed the same 696 selected
cases. We repeated `StatisticsTest.Cost`, `BudgetHandoff` and
`LoopTailMetering` 50 times each. The local compatibility checks passed
3,168 version and flag combinations, 1,000 concurrent mixed groups,
400 callback cases and 48,264 gas checks across 120 AOT configurations.

#### Mixed call latency and LazyJIT shared charges

We compared `dc447cea4` with the previous runtime `81d3d7960` on the
same macOS arm64 host. Both builds used Apple Clang 21, LLVM 23.1.7,
Release mode and no LTO. We checked the library and source hashes
because the runtime version strings were identical.

The sampled LazyJIT machine code used an exclusive load and store loop
for the shared update and accessed a stack slot for every delay hint.
JIT emitted a single compare-and-swap instruction. Switching all LazyJIT
functions from LLVM's `None` to `Less` code generation level reduced
the four-worker p99 from 96.79 to 5.17 microseconds in one trial.
Gas-only setup took 1.54 times as long and first calls took 1.58 to 1.75
times as long. We kept the original code generation level and used the
runtime helper for shared charges instead.

We tried one, two, four and eight immediate retries on compiled calls.
The first version, `5b9be723f`, used eight in all engines. With four
workers making equal calls of 32 iterations, changing eight to four
reduced the group time ratio against the previous runtime from 1.27
to 1.09 on JIT and from 1.49 to 1.32 on LazyJIT in eight paired rounds.
Two retries reduced the latter to 1.29. In a separate mixed trial with
eight iterations on the short worker, two retries increased its LazyJIT
p99 from 2.08 to 4.60 microseconds compared with four retries.

We kept four retries for compiled calls. With four workers, delays of
2,048, 4,096, 6,144, 8,192 and 12,288 hints gave shared LazyJIT time
ratios of 1.25, 0.80, 0.68, 0.62 and 0.55 over indirect calls, SIMD and
sorting. With equal calls of 128 iterations the two largest delays gave
p99 ratios of 2.28 and 2.68. We kept 6,144 to limit this trade-off.

Before the additional inlining, the single-threaded gas-only branch ran
12% slower in a six-round trial. Inlining the exclusive check in nested
batches brought its time ratio to 0.93 in the ten-round comparison.
With gas and statistics the ratio was 0.83. Across all six exports,
the median LazyJIT first-call ratio was 0.85 for both profiles.
JIT setup ratios were 1.00 and 1.04 respectively.
The universal AOT modules grew from 12,005 to 12,349 bytes with gas
and from 12,433 to 12,785 bytes with gas and statistics enabled.

The first latency comparison used `eb8d05294` for 16 paired rounds, one
iteration on the short worker and 1,024 on every other worker. All 256
groups exhausted their exact budgets. The first four result columns
show the median short-call p99 in microseconds. The last two show
the paired ratios of time to finish all 1,024 short calls and time for
the entire group to finish, both with four workers.

| Engine | Two before | Two after | Four before | Four after | Short worker | Group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 2.79 | 0.71 | 4.04 | 0.88 | 0.38 | 0.88 |
| JIT | 3.77 | 1.58 | 4.85 | 3.21 | 0.40 | 1.04 |
| AOT | 4.35 | 1.46 | 5.06 | 3.12 | 0.39 | 1.00 |
| LazyJIT | 24.52 | 1.25 | 91.50 | 2.12 | 0.02 | 0.86 |

The JIT and AOT group ratios had interquartile ranges of 0.99 to 1.09
and 0.98 to 1.10. LazyJIT completed the 1,024 short calls in a median
of 0.75 milliseconds, down from 32.69 milliseconds.

We repeated the comparison after adding configurable call lengths in
`c98a4e09d`. With four workers, the short-call p99 fell from 4.12 to
0.94 microseconds on the interpreter, 4.67 to 2.88 on JIT, 4.98 to 3.00
on AOT and 96.15 to 1.88 on LazyJIT. Group ratios were 0.84, 1.09,
1.08 and 0.84 respectively. The two-worker interpreter baseline varied
from 2.79 to 24.00 microseconds between runs. These timings depend
on scheduling. In eight rounds each at eight and 32 short iterations,
the four-worker LazyJIT p99 fell from 95.23 to 2.15 and from 115.17 to
3.23 microseconds respectively.

We also set both iteration counts to the same value for 16 rounds at
each size. The table shows median paired group time ratios with four
workers. The last two columns give the first worker's p99 in microseconds
when all calls ran for 32 iterations.

| Engine | 1 iteration | 32 iterations | 1,024 iterations | p99 before | p99 after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 1.09 | 1.05 | 0.80 | 17.42 | 69.79 |
| JIT | 1.01 | 1.13 | 0.99 | 10.94 | 14.94 |
| AOT | 1.02 | 1.11 | 0.96 | 11.04 | 14.73 |
| LazyJIT | 1.00 | 1.33 | 0.69 | 15.23 | 16.81 |

With 32 iterations, all four engines had higher p99. The interpreter
had the largest increase even though group time rose only 5%. With
two workers and 1,024 iterations, JIT and AOT group times rose 42%
and 23%. The first worker's p99 rose from 20.06 to 37.33 microseconds
on JIT, from 19.21 to 36.50 on AOT and from 29.52 to 87.17 on LazyJIT.
The policy favors short calls running alongside long ones. A deployment
with similar calls across workers needs separate evaluation.

We repeated the five-export comparison with four workers sharing one
exact budget and all six orders of the three builds. Each of the 8,640
samples across all three worker layouts matched its reference. Median
shared group ratios against `81d3d7960` were 0.83 on the interpreter,
0.81 on JIT, 0.85 on AOT and 0.69 on LazyJIT. None of the 60 cases
crossed the 1.10 lower-quartile threshold against either `81d3d7960`
or `f6f7e1f34`. Against the latter, shared LazyJIT indirect calls,
SIMD and sorting measured 0.79, 0.99 and 0.79.

We used 12 rounds of seven samples for the original runtime
`eaa304d3f`, ten rounds of seven samples for `81d3d7960` and six rounds
of five samples for a same-build control. None of the 96 steady-state
cases crossed the threshold against the previous runtime or in the
control. The table gives the median across the six exports relative
to `eaa304d3f`.

| Engine | Neither | Statistics | Gas | Gas and statistics |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 1.00 | 0.99 | 0.76 | 0.79 |
| JIT | 1.00 | 1.01 | 0.76 | 0.93 |
| AOT | 1.00 | 1.00 | 0.78 | 0.94 |
| LazyJIT | 1.00 | 0.99 | 0.54 | 0.77 |

With gas and statistics, sorting still took 1.16 times as long on JIT
and 1.57 times as long on AOT as the original runtime. These were the
two steady-state exceptions relative to that build. JIT setup took
1.44 times as long with gas alone or with gas and statistics.

The 72 extra profile cases and 96 long-running cases stayed below
the lower-quartile threshold against `81d3d7960`. All 320 sort cases
matched the reference results and counters, including an independent
calculation of the weighted totals. Three time comparisons crossed the
threshold. We repeated the two AOT gas-only cases for 16 rounds of nine
samples. The ratios were 0.99 for 256 random values and 1.00 for 256
values with duplicates. The interpreter statistics-only case with
1,024 duplicate-heavy values measured 1.01 in 12 rounds of five samples.
None of those three crossed the threshold again.

With the host import included, we repeated the four-worker comparison
at 4,096 iterations. All 8,640 shared samples and 3,840 private samples
matched the expected results and counters. The median over the six
exports with a shared budget and gas alone was 0.81 on the interpreter,
0.92 on JIT, 0.88 on AOT and 0.73 on LazyJIT relative to `81d3d7960`.

One of the 120 shared cases crossed the threshold, AOT SIMD with
statistics alone at 1.17. Both builds produced byte-identical AOT
modules for that profile. One of the 120 private cases crossed it,
JIT host calls with weighted gas at 1.28. We repeated the affected
exports using a single runner per layout. Each of 18 rounds included
nine samples on the previous build and two runs on the new build,
rotating through all six orders. The repeat ratios were 0.99 and 0.98.
LazyJIT host calls on a shared budget still took 1.11 times as long
with gas alone and 1.12 times as long with custom weights. Their
lower quartiles were 1.08 and 1.07. The same-build medians for these
two cases were 0.99 and 1.00.

The final build passed 14 affected CTest targets with LLVM, seven
without LLVM and the same 696 selected spec cases in six modes.
`StatisticsTest.Cost`, `BudgetHandoff` and `LoopTailMetering` each
passed 50 repetitions. We checked 3,168 version and flag combinations,
1,000 concurrent mixed groups, 400 cross-thread callback cases and
48,264 gas comparisons across 120 AOT configurations. We also compiled
the affected runtime sources with the Apple-specific branches disabled
in a syntax-only check. Native measurements here cover macOS arm64.

#### Adaptive delays on shared gas charges

We compared `10261a72b` with `0321ba513` on the same macOS arm64
host using Apple Clang 21 and LLVM 23.1.7 in Release mode without LTO.
The previous runtime retried the first eight interpreter collisions
or four compiled collisions immediately, then issued 6,144 hints for
each contested charge. Both builds use the same charging rules. We
checked the library and source hashes and compiled AOT modules for each
build separately.

We tried increasing delays exponentially, polling the counter between
short waits, counting executed instructions and waiting on consecutive
failed exchanges. In short trials, waiting earlier often reduced p99
for equal calls but also delayed a short call running alongside long
ones. Polling could increase the time for the group to finish.

The first version, `c7fc88a67`, added an intermediate delay and used
8,192 hints for sustained contention. With four workers each running
32 iterations, group time fell 6–11% across engines. With two workers
and 1,024 iterations the first worker's p99 rose from 33.40 to 43.38
microseconds on JIT and from 34.87 to 42.96 on AOT. In a six-round
trial on the JIT workload, limiting the delay to 4,096 hints with two
writers reduced the highest worker p99 by 31% but increased group time
by 13%. We chose 6,144 for at most two writers and kept 8,192 for
larger groups. The policy reads the existing writer count after a
collision and adds no shared state or clock reads.

For the final comparison we used `c70464092` to record all workers.
Each made 1,024 calls. We alternated build order for 16 rounds at
each of three equal lengths (32, 128 and 1,024) and two mixed lengths
(1 or 32 against 1,024). We ran eight rounds each for one iteration
per worker and for eight against 1,024. All 1,536 groups exhausted
the exact budget across 4,718,592 calls. Each ratio below is the
median of paired candidate times divided by baseline times. Smaller
values indicate less time.

For equal calls, each pair of columns shows the highest per-worker
p99 in the group and the time until the last worker finished. The first
three pairs use four workers. The last uses two.

| Engine | 32 p99 | Group | 128 p99 | Group | 1,024 p99 | Group | 1,024 p99 (two) | Group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 0.99 | 0.91 | 0.78 | 0.94 | 0.97 | 0.92 | 0.81 | 0.86 |
| JIT | 1.05 | 0.97 | 0.92 | 1.01 | 1.12 | 0.93 | 0.84 | 0.98 |
| AOT | 1.03 | 0.92 | 0.87 | 1.01 | 1.14 | 0.95 | 0.81 | 0.95 |
| LazyJIT | 1.20 | 0.97 | 0.93 | 0.98 | 1.18 | 0.97 | 0.96 | 1.01 |

With two workers running 1,024 iterations, the highest p99 fell
from 40.27 to 33.19 microseconds on JIT and from 36.90 to 30.52 on
AOT. The interquartile ranges of the paired ratios were 0.75–1.08
and 0.75–0.85 respectively. With four workers, the compiled engines
finished the group sooner but had a higher p99 at that length.

The mixed runs below used four workers. Worker zero ran one or 32
iterations per call and the other three ran 1,024. Each set of three
columns shows worker zero's p99, the highest p99 and group time.

| Engine | 1 short | Highest | Group | 32 short | Highest | Group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 0.98 | 0.97 | 0.94 | 1.13 | 1.00 | 0.96 |
| JIT | 1.09 | 1.08 | 0.93 | 0.78 | 1.13 | 0.95 |
| AOT | 1.03 | 1.05 | 0.94 | 0.77 | 1.16 | 0.93 |
| LazyJIT | 0.96 | 1.21 | 0.95 | 0.88 | 1.21 | 0.96 |

The cost to long calls was clearest on LazyJIT. With four workers
and short calls of one, eight and 32 iterations, the highest p99
ratios were 1.21, 1.23 and 1.21. Their lower quartiles were 1.17,
1.19 and 1.15. For equal calls of 1,024 iterations, the highest p99
rose from 75.98 to 89.58 microseconds.

A separate run used a single runner with the previous library and
two runs of the new library. We rotated through the six orders twice
for equal lengths of 32, 128 and 1,024 and for 32 against 1,024.
All 1,152 groups matched their budgets. With two workers running 1,024
iterations, the highest p99 ratios were 0.81 on JIT and 0.83 on AOT.
With four workers running 32 against 1,024 the highest p99 rose again,
to 1.21 on JIT, 1.19 on AOT and 1.18 on LazyJIT. Their same-build
controls were 0.93, 0.91 and 1.04. Deployments sensitive to the
latency of the longest calls should measure it separately from group
throughput.

We repeated the six-export, four-worker comparison at 4,096 iterations
with five profiles including custom weights. We ran six rounds of six
samples per build with a shared budget and four rounds of four samples
with private budgets. All 8,640 shared and 3,840 private samples passed
the result and counter checks. None of the 120 shared cases had a
lower quartile above 1.10 relative to `0321ba513`. The table gives
median ratios across the six exports.

| Engine | Shared gas | Shared gas and statistics | Shared custom weights | Private gas |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.87 | 1.01 | 0.95 | 1.01 |
| JIT | 0.93 | 0.88 | 0.91 | 1.03 |
| AOT | 0.91 | 0.91 | 0.92 | 1.03 |
| LazyJIT | 0.92 | 0.92 | 0.93 | 1.00 |

With a single worker we compared against the original runtime
`eaa304d3f` for 12 rounds of seven samples, against `0321ba513` for
ten rounds of seven and against the same build for six rounds of five.
The table gives median steady-state ratios against the original runtime.

| Engine | Neither | Statistics | Gas | Gas and statistics |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.99 | 0.98 | 0.72 | 0.78 |
| JIT | 1.00 | 1.00 | 0.76 | 0.91 |
| AOT | 1.01 | 1.00 | 0.80 | 0.93 |
| LazyJIT | 1.00 | 1.00 | 0.53 | 0.77 |

With both features enabled, sorting still took 1.15 times as long
on JIT and 1.65 times as long on AOT as the original runtime. JIT
setup took 1.47 times as long with gas alone and 1.44 with both
features. Relative to `0321ba513`, the AOT modules grew from 12,349
to 12,573 bytes with gas and from 12,785 to 13,045 with both features.
The modules without gas were byte-identical across those builds.

Against `0321ba513`, each of the 16 single-worker medians across
exports was within 1% of parity. One of the 96 cases crossed the
lower-quartile threshold, the AOT branch with gas and statistics
at 1.14. No case crossed the threshold in the same-build control,
the 72 extra profile cases or the 96 longer workloads.

With private budgets, AOT memory access with both features disabled
and LazyJIT host calls with custom weights measured 1.12 and 1.23.
We repeated these two exports and the AOT branch separately using a
single runner per layout. Each of 18 rounds took nine samples per
build, rotating through all six orders of one previous build and two
runs on the new build. The three ratios were 0.95, 1.07 and 1.08.
The same-build controls measured 1.01, 0.93 and 1.00 respectively.
The AOT branch remains worth checking in the full sequence.

We repeated the AOT branch with both compilers and both runtimes
using one runner, seven samples per combination and all 24 orderings.
We tested the complete export sequence and the branch alone. In the
full sequence, changing the compiler while keeping the old or new
runtime fixed gave ratios of 1.065 and 1.048. Changing only the runtime
gave 1.002 with the previous module and 1.006 with the new one.
Changing both gave 1.083 in the full sequence and 1.039 on the branch
alone. This suggests a contribution from the generated code, with
substantial run-to-run variation. The original 1.14 ratio did not
repeat consistently.

All 320 sort cases passed the counter and result checks, including the
independent calculation for weighted gas. The statistics-only LazyJIT
case with 1,024 ascending values measured 1.16. A repeat of 12 rounds
with seven samples gave 0.97 and the same-build control gave 1.01.

The final runtime passed 14 affected CTest targets with LLVM and seven
without. We ran 480 selected spec cases in six modes. `Cost`,
`ChargeBackoff`, `BudgetHandoff` and `LoopTailMetering` passed 50
repetitions each. The additional checks covered 3,168 version and
flag combinations, 1,000 mixed groups, 400 cross-thread callbacks and
48,264 budget comparisons across 120 AOT compiler configurations.

We inspected the countdown module's LLVM IR at all six optimization
levels with each combination of instruction counting and gas. The
46 retry sites in the metered outputs masked the writer flags,
selected the three delays and reloaded the total. There were no
delay hints in the other outputs. We compiled the affected runtime
sources with the Apple-specific branches disabled for a syntax check.
The native measurements cover macOS arm64.

#### LLVM loop exits and shared charge size

We compared `a2a26190e` with the previous build at `87d594ae2`
and the original runtime at `eaa304d3f` on macOS arm64. We used
Apple Clang 21, LLVM 23.1.7 and Release builds without LTO. The
benchmark sources at `c70464092` and the input Wasm were the same
for each pair. We checked the source and library hashes and compiled
the AOT files separately for each build.

The insertion sort in [workloads.wat](../utils/statistics/workloads.wat)
tests for an empty range and then compares the previous element with
the value to insert. Both branches can exit the inner loop. Previously
the common path selected between two costs at each test. AOT also
reloaded four weights in each shift. The new path charges a full batch
on fallthrough and computes the shorter charge only on exit. Compiling
the exit separately with gas alone slowed sorting by about 20% in short
trials, so that mode keeps the original selection.

We tried specializing the whole loop after an entry bounds check.
It took about 28 microseconds to sort the 256 values but added over
900 bytes to the six-export module. Disabling LLVM loop unrolling
reduced the module size but increased gas-only sort time by about 47%.
We kept the bounds checks and left the LLVM pass settings unchanged.

##### Instructions on the repeated path

We disassembled the native AOT library and the object emitted by ORC
for eager JIT. With both features enabled, we followed the successful
single-writer path from a store that shifts an element to the next such
store. This path stays in bounds and makes no helper calls. The static
counts below exclude the next store. Stack references use `sp` or
`x29` as the base. We counted instructions in the disassembly
without sampling hardware performance counters.

| Engine | Instructions per shift | Loads | Stack references | Conditional selects (`csel`) | Whole sort function |
| --- | ---: | ---: | ---: | ---: | ---: |
| JIT | 49 → 34 | 7 → 5 | 0 → 0 | 6 → 0 | 545 → 523 |
| AOT | 77 → 34 | 16 → 5 | 3 → 0 | 9 → 0 | 454 → 522 |

AOT now peels the first iteration as JIT already did. The AOT sort
function grew by 68 instructions even as its repeated path shortened.
The branch function shrank from 294 to 278 instructions on both
engines. Stack references across that function fell from 51 to 40
on AOT and from 50 to 40 on JIT.

##### Module size and repeated loops

In `796c2176e` the module helper started using a single shared charge
loop for the whole batch and for replay. We checked the countdown
module at optimization levels 0, 1, 2, 3, s and z with all four
combinations of gas and instruction counting. The twelve gas-enabled
IR dumps contained 24 backoff sites in total, down from 46. Each kept
the writer mask, three delay choices and counter reload. The other
twelve contained no delay hints.

| Universal AOT bytes for the six exports | Original | Previous | New |
| --- | ---: | ---: | ---: |
| Gas | 9,145 | 12,573 | 12,381 |
| Gas and statistics | 9,593 | 13,045 | 12,981 |

The unmetered and statistics-only modules were byte-identical to
the previous build at 6,571 and 7,231 bytes respectively.

The aggregate hides the cost of repeated loop bodies. We generated
modules with one, four and sixteen copies of the function in
[sort.wat](../utils/statistics/sort.wat), varying the export name and
the odd multiplier used for the result hash. We checked the result and
counters of every copy. With both features enabled, default universal
AOT size rose from 7,033 to 7,281 bytes for one copy, from 12,796 to
14,108 for four and from 35,928 to 41,370 for sixteen. With gas alone,
the new module was 192 bytes smaller at all three sizes.

For sixteen copies we also compiled with the size optimization levels.
We measured the first export on 256 random values with an exact budget
in twelve randomized rounds of seven samples. The times below are
steady-state medians in microseconds for AOT with both features enabled.

| Compiler option | Previous bytes | New bytes | Previous time | New time |
| --- | ---: | ---: | ---: | ---: |
| Default | 35,928 | 41,370 | 46.40 | 23.92 |
| `--optimize=s` | 36,112 | 36,860 | 46.30 | 28.99 |
| `--optimize=z` | 27,538 | 26,622 | 46.61 | 30.92 |

Forcing size optimization only on functions with a split exit or
disabling unrolling only for selected loops brought the default file
down to 36,952 or 36,824 bytes. Both versions took about 19% longer
than the new default. We kept the default settings so callers can
choose a smaller module when that trade-off suits their workload.

##### Steady-state and startup time

We measured single-worker steady-state time in 12 rounds of seven
samples against the original runtime and ten rounds of seven against
the previous build. A control compared the new build with itself in
six rounds of five. The table gives median paired time ratios across
the six exports against the original runtime. Lower is faster.

| Engine | Neither | Statistics | Gas | Gas and statistics |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.99 | 0.97 | 0.70 | 0.78 |
| JIT | 0.99 | 1.00 | 0.76 | 0.85 |
| AOT | 1.00 | 1.00 | 0.80 | 0.86 |
| LazyJIT | 0.99 | 0.99 | 0.54 | 0.77 |

With gas and statistics enabled, the following times are for one sort
of 256 pseudorandom values. Each time column reports an independent
median in microseconds. The ratios use paired rounds.

| Engine | Previous | New | Sort vs previous | Sort vs original | Branch vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| JIT | 33.51 | 23.72 | 0.705 | 0.808 | 0.855 |
| AOT | 46.33 | 23.05 | 0.497 | 0.808 | 0.857 |

None of the 96 steady-state comparisons against either baseline had
a lower quartile above 1.10. One same-build control crossed that
threshold, the AOT host call with statistics alone at 1.13. The 72
additional cases with instruction counts, timing or custom weights
and the 96 cases with a longer loop parameter stayed below the
threshold against the previous build.

JIT setup includes loading, validation and instantiation. It took
0.98 times as long with gas and 0.96 with both features relative to
the previous build. Against the original runtime the ratios were 1.43
and 1.39. LazyJIT first calls still took 1.76 and 1.72 times as
long as the original runtime across the six exports.

For AOT we used one runner with all four combinations of the previous
and new compilers and runtimes. We used each of the 24 possible orders,
taking seven samples per combination with gas and statistics enabled.
We tested the full export sequence and each target on its own. In the
full sequence, changing only the compiler nearly halved the sort time.
Changing only the runtime moved it by less than 1%.

| Change from previous to new | Sort | Branch |
| --- | ---: | ---: |
| Compiler with previous runtime | 0.505 | 0.853 |
| Compiler with new runtime | 0.507 | 0.824 |
| Runtime with previous module | 0.993 | 1.004 |
| Runtime with new module | 1.007 | 1.003 |
| Both in the full sequence | 0.512 | 0.856 |
| Both with the target alone | 0.511 | 0.851 |

We tested ascending, reverse, random and duplicate-heavy inputs with
64, 256, 1,024 and 4,096 elements. All 320 cases passed the result
and counter checks, including an independent calculation for custom
weights. For gas and statistics together, the table shows median ratios
over the four lengths relative to the previous build. Ascending inputs
do no shifts. With gas alone all eight JIT and AOT medians were
between 0.98 and 1.03.

| Engine | Ascending | Reverse | Random | Duplicates |
| --- | ---: | ---: | ---: | ---: |
| JIT | 1.01 | 0.67 | 0.67 | 0.69 |
| AOT | 1.00 | 0.47 | 0.48 | 0.48 |

##### Concurrency and correctness

The four-worker runs used a loop parameter of 4,096 with either one
shared budget or four private budgets. The shared runs covered 8,640
steady-state samples and the private runs covered 3,840. We compared
the previous and new builds across 120 cases per layout. Five had a
lower quartile above 1.10. We repeated each in isolation for 18
rounds of nine samples with one runner, rotating through the six
orders of one previous build and two runs on the new build.

| Layout | Engine and workload | Profile | Full run | Isolated | Same build |
| --- | --- | --- | ---: | ---: | ---: |
| Shared | AOT SIMD | Gas | 1.21 | 1.04 | 0.97 |
| Shared | LazyJIT memory | Statistics | 1.25 | 0.97 | 0.95 |
| Private | AOT host | Statistics | 1.25 | 0.98 | 0.98 |
| Private | AOT sort | Statistics | 1.16 | 1.00 | 1.00 |
| Private | JIT host | Statistics | 1.26 | 1.03 | 1.05 |

For shared AOT SIMD the isolated interquartile range was 0.94–1.28.
The gas-only native function contained 143 instructions in each build.
The disassembly differed in a helper call target and two literal
addresses. In the 24-order AOT crossover, changing compiler and
runtime together gave 0.97 in the full sequence and 0.99 on SIMD
alone. The 1.21 ratio did not repeat consistently.

We measured the countdown with two and four workers at four equal
and three mixed call lengths. Each worker made 1,024 calls. All
1,536 groups exhausted their exact budgets across 4,718,592 calls.
None of the 168 comparisons of the first worker's p99, highest
worker p99 and group time had a lower quartile above 1.10.

For two workers running 1,024 iterations the highest p99 ratios were
1.15 on LazyJIT and 1.01 on AOT. A separate 18-round run with one
runner and a repeated candidate measured 0.98 and 1.13 respectively.
The same-build controls measured 0.99 and 0.94. The two-worker tail
latencies varied between runs.

The final build passed 14 affected CTest targets with LLVM, seven
without LLVM and 480 selected spec cases across six modes. Four
metering and concurrency tests each passed 50 repetitions.
We added a loop with two exits to `LoopTailMetering`. It checks each
budget cutoff, the last visible write and the returned value on both
paths, including after a back edge. A separate case changes weights
between calls and reaches the maximum total while skipping a write.

Additional local checks covered 59,064 weighted comparisons across
144 AOT compiler configurations, 3,168 version and flag combinations,
1,000 mixed execution groups and 400 cross-thread callbacks. We also
ran a syntax check with the Apple-specific branches disabled. Native
performance measurements here cover macOS arm64.

#### JIT setup and the first LazyJIT calls

We compared `ef42a2c2d` with the previous build (`96ace10e0`) and the
original runtime (`eaa304d3f`) on macOS arm64. All three used Apple
Clang 21, LLVM 23.1.7 and Release builds with LTO off. The previous
build compiled both gas helpers with every lazy batch. A call to each
of the six exports triggered eight batches in total. The indirect call
needed three batches because it also reached two table entries.

##### Where compilation time goes

We timed IR generation and the LLVM pass pipeline in separate local
builds. We measured code generation from the ORC IR transform callback
to the object transform callback. The remaining lookup time includes
linking, symbol resolution and callback overhead. We checked the object
counts and byte sizes against separate captures. These probes are absent
from the regular benchmarks.

The table shows independent medians in milliseconds over 12 rounds
with gas, instruction counting and timing enabled. LazyJIT totals add
setup and the six first calls within each process. Totals also include
verification, target and ORC setup, other VM work and, for LazyJIT,
execution of the first calls.

| Measurement | Build | IR | Passes | Code generation | Link and lookup | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| JIT setup | Original | 0.34 | 10.17 | 9.48 | 0.14 | 20.78 |
| JIT setup | Previous | 0.31 | 12.48 | 15.77 | 0.15 | 29.28 |
| JIT setup | New | 0.31 | 12.31 | 15.67 | 0.16 | 28.95 |
| LazyJIT total | Original | 0.50 | 12.13 | 3.77 | 0.48 | 19.64 |
| LazyJIT total | Previous | 0.57 | 20.75 | 8.31 | 0.59 | 32.94 |
| LazyJIT total | New | 0.52 | 13.16 | 6.57 | 0.52 | 23.46 |

Sharing the helpers saved most of its time in the LLVM passes.
For the indirect call alone, pass time fell from 4.50 to 2.28 ms.
The infrastructure now pays for both helpers even if no export is
ever called. This cost applies to modules with gas enabled and at
least one defined function.

Eager JIT still spends most of the additional setup time generating
machine code. In five exploratory rounds, an O1 pass pipeline reduced
setup time by 16% but increased steady-state sort time by 44%. Using
the lowest ORC code generation level reduced setup time by 38% and
made the sort take 3.90 times as long. We kept the existing defaults.

##### Machine code and module size

We summed the Mach-O `__text` sections of the objects emitted by ORC,
including the LazyJIT infrastructure and all batches. These sizes in
bytes exclude data, object headers and relocation records. Gas and
statistics were enabled. The sort modules use different digest
multipliers for each copy of the exported function. Each copy ran
on 256 pseudorandom values and returned its expected digest.

| Module | JIT original | JIT previous | JIT new | LazyJIT original | LazyJIT previous | LazyJIT new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six workloads | 4,052 | 7,044 | 7,044 | 9,420 | 18,196 | 13,248 |
| One sort | 824 | 2,436 | 2,436 | 1,984 | 4,456 | 4,560 |
| Four sorts | 3,104 | 8,388 | 8,388 | 7,732 | 17,616 | 16,004 |
| Sixteen sorts | 12,224 | 32,196 | 32,196 | 30,724 | 70,272 | 61,796 |

One sort adds 104 bytes on LazyJIT. Four and sixteen sorts amortize
the single copy of the helpers. Over the six possible build orders,
LazyJIT setup plus the first call to each sort went from 8.86 to
7.70 ms for one sort and from 100.06 to 81.07 ms for sixteen sorts.

Eager JIT size is unchanged from the previous build. For sixteen
sorts, code generation still took 70.35 ms against 21.42 ms on the
original runtime in six instrumented rounds. We compared SHA-256
digests across all four modules and four default profiles. All 16
eager JIT objects and all 16 universal AOT artifacts were identical to
the previous build. All 66 LazyJIT objects generated with gas off also
matched, including the infrastructure objects.

##### Startup and steady-state comparisons

The regular comparison used ten paired rounds of seven samples against
the previous build, twelve of seven against the original, and six of
five against the same build. We ran the four default profiles on all
four engines. The table gives independent medians in milliseconds and
median paired time ratios. The time columns come from the comparison
against the previous build. The last column comes from the separate
comparison against the original runtime.

| Measurement | Profile | Previous ms | New ms | vs previous | vs original |
| --- | --- | ---: | ---: | ---: | ---: |
| JIT setup | Gas | 26.80 | 27.20 | 1.009 | 1.448 |
| JIT setup | Both | 29.01 | 28.94 | 1.003 | 1.399 |
| LazyJIT setup | Gas | 1.43 | 1.84 | 1.278 | 1.294 |
| LazyJIT setup | Both | 1.40 | 1.86 | 1.336 | 1.269 |
| LazyJIT setup plus first sort | Gas | 9.08 | 8.06 | 0.866 | 1.366 |
| LazyJIT setup plus first sort | Both | 9.88 | 8.80 | 0.898 | 1.378 |
| LazyJIT setup plus six first calls | Neither | 11.19 | 11.11 | 1.014 | 0.998 |
| LazyJIT setup plus six first calls | Statistics | 13.98 | 13.77 | 0.986 | 1.031 |
| LazyJIT setup plus six first calls | Gas | 31.69 | 22.23 | 0.704 | 1.194 |
| LazyJIT setup plus six first calls | Both | 33.39 | 23.60 | 0.706 | 1.191 |

The six LazyJIT first calls alone took 0.676 times as long with gas
and 0.677 with both channels enabled. With setup included the paired
interquartile ranges were 0.696 to 0.710 and 0.698 to 0.708.
The new helper initially slowed the gas-only memory loop. Reusing
the page count for eligible loops brought the steady-state ratio to
0.69 with gas alone and 0.75 with both channels enabled.

None of the 96 steady-state cases had a lower quartile above 1.10
against either baseline or in the same-build control. The table gives
the median paired ratio across the six workloads against the original
runtime. The original build uses its historical counting rules.

| Engine | Neither | Statistics | Gas | Gas and statistics |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.99 | 0.98 | 0.70 | 0.79 |
| JIT | 1.00 | 1.00 | 0.77 | 0.85 |
| AOT | 1.00 | 1.00 | 0.79 | 0.86 |
| LazyJIT | 1.00 | 0.98 | 0.54 | 0.65 |

##### Shared budgets and validation

The 72 extra profile cases and 96 longer runs stayed below the
lower-quartile threshold. All 320 sort cases matched their expected
results and counters. The initial two-round interpreter comparison
flagged five gas-only cases. In 24 rounds of nine samples the median
ratios for those cases ranged from 0.99 to 1.02.

We ran 120 cases with four shared writers and 120 with four private
budgets. Six shared and one private case crossed the threshold. None
did so in 18 isolated rounds of nine samples using one runner and
all six orders of the previous build and two copies of the new build.

Before the early owner check, shared LazyJIT indirect calls took
1.15 times as long with gas and 1.16 with custom weights. The early
check reduced these ratios to 1.03 and 1.04. Shared gas-only sort
and SIMD still took 1.07 and 1.08 times as long. The same-build
ratios for those four workloads were within 1% of 1.00.

The countdown tests used two or four workers, four equal lengths
and three mixed lengths. All 1,536 groups spent their exact budgets
across 4,718,592 calls. We repeated the flagged cases over 18 rounds
with a fixed runner. All 432 additional groups matched their budgets.

Two LazyJIT workers making 1,024 calls of 128 iterations each showed
a repeatable regression. The highest worker p99 increased from 14.85
to 21.35 microseconds and group time rose from 2.39 to 3.48 ms.
Paired ratios were 1.38 and 1.42, against same-build ratios of 0.97
and 1.01. With four workers the corresponding ratios were 1.03 and
1.04. For two workers running 32 against 1,024 iterations the highest
p99 varied widely. The paired interquartile range was 1.03 to 10.31
while the median group time ratio was 0.99.

We tried calling the native shared charge function directly from
loops covered by one batch. Over all 24 orders of four builds this
reduced the two-worker 128-iteration group ratio to 0.68, but raised
single-threaded SIMD time to 2.21 with gas and 1.67 with both
channels enabled. Moving the owner check ahead of the total load at
inlined sites gave 1.16, 1.53 and 1.21 respectively. We kept both
experiments out of the build. The early owner check applies only to
the shared module helper.

The new tests cover independent opcode sequences in two cached
batches at O0 and O3, changed weights, an exposed counter, budget
exhaustion before an invalid load and reuse after memory growth.
Four LLVM tests and two common tests each passed 50 repetitions.
We ran 14 CTest targets with LLVM, seven without LLVM and 480
selected spec cases across six modes. Additional checks covered
59,064 weighted budgets across 144 AOT compiler configurations,
3,168 version and option combinations, 1,000 mixed execution groups
and 400 cross-thread callbacks. We checked the portable paths for
syntax only. The timings are specific to this macOS arm64 host.

#### LazyJIT shared gas charges in single-batch loops

We compared `0cd1693a8` with the previous build (`74a742a3a`), the
build before sharing the helpers (`96ace10e0`) and the original runtime
(`eaa304d3f`). These are macOS arm64 Release builds with Apple Clang 21,
LLVM 23.1.7 and LTO disabled. The results below apply to this host.

##### Scope of the change

A loop qualifies when a single batch covers its body and has no
conditional prefix. On macOS arm64, LazyJIT tries the exclusive update
first. If that fails and the writer state has no owner, it calls the
native shared update directly. The native function checks the full
128-bit cost before narrowing it. An owner with a handoff pending or
a failed debit still goes through the module helper. This keeps the
partial debit and instruction trap order intact. The retry policy,
AOT format and public API are unchanged.

In the earlier prototype LLVM emitted two copies of the SIMD loop
body. Moving the cost check into the native function and keeping
the existing exclusive test first let LLVM emit one copy. We counted
instructions in the emitted arm64 functions. The stack columns count
static load and store instructions addressing the stack pointer,
including saved registers. They do not measure dynamic spill traffic.

| SIMD with gas only | Instructions | Frame bytes | Stack accesses | Vector stack accesses |
| --- | ---: | ---: | ---: | ---: |
| Previous build | 170 | 272 | 59 | 7 |
| Direct call prototype | 261 | 384 | 93 | 15 |
| New build | 186 | 288 | 66 | 7 |

With all channels enabled, LazyJIT machine code grew from 13,248 to
13,280 bytes across the six workloads. For sixteen sorts it fell from
61,796 to 61,764 bytes. At identical output paths we matched SHA-256
digests for all 16 eager JIT objects, 16 universal AOT files and 66
LazyJIT objects without gas against the previous build.

##### Paired runs and tail latency

In the initial 18 rounds the two-worker countdown at 128 iterations
took 1.40 times as long as before sharing the helpers. The repeated
build control gave 1.01. We then used one runner to compare all 24
orders of three builds and a second run of the new build. Each worker
made 1,024 calls on a shared budget with gas alone enabled. We also
ran the single-threaded SIMD workload with eleven samples per round.
The time columns give independent medians in microseconds. Ratios are
medians of paired times relative to the previous build.

| Measurement | Previous | New | Ratio | Q1 to Q3 | Same build |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two workers, group | 3,381.19 | 1,700.83 | 0.495 | 0.465 to 0.529 | 1.038 |
| Two workers, highest p99 | 21.04 | 10.60 | 0.499 | 0.157 to 0.807 | 1.526 |
| Four workers, group | 8,680.19 | 7,252.44 | 0.833 | 0.817 to 0.849 | 1.012 |
| Four workers, highest p99 | 44.62 | 35.17 | 0.802 | 0.761 to 0.829 | 1.000 |
| SIMD with gas | 31.65 | 32.02 | 1.021 | 1.004 to 1.061 | 1.001 |
| SIMD with gas and statistics | 35.58 | 37.36 | 1.051 | 1.037 to 1.066 | 1.013 |

The new build finished the two-worker group sooner in all 24 rounds
against the previous build and 22 of 24 against `96ace10e0`. Its
paired ratio against the latter was 0.696. The highest p99 varied
considerably even between runs of the same binary. For two workers
running 32 against 1,024 iterations the highest p99 ratio was 0.889
against the previous build but 2.450 against `96ace10e0`. Group time
ratios were 1.004 and 1.022 respectively.

An independent 18-round comparison gave group ratios of 0.513 and
0.827 for two and four workers at 128 iterations. The highest p99
ratios were 0.746 and 0.803. We then ran 12 rounds at 13 lengths from
16 to 768. All 26 median group ratios were below one. The two-worker
highest p99 ratio at 144 iterations was 1.362, so we repeated that
region for 36 rounds with the previous build and two runs of the new
build. These are paired ratios against the previous build.

| Iterations | Two workers, group | Two workers, highest p99 | Four workers, group | Four workers, highest p99 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.534 | 0.790 | 0.839 | 0.810 |
| 136 | 0.588 | 1.137 | 0.833 | 0.819 |
| 144 | 0.672 | 1.337 | 0.842 | 0.830 |
| 152 | 0.662 | 0.742 | 0.828 | 0.854 |
| 160 | 0.683 | 0.565 | 0.825 | 0.883 |

At 144 iterations the two-worker highest p99 rose from 18.19 to
23.75 microseconds. Its paired interquartile range was 1.170 to 1.462,
with a same-build median ratio of 1.009. At 136 iterations the
interquartile range included one.

##### Shared updates and retries

We used separate diagnostic builds to count failed first strong
compare-and-exchange attempts. The counts exclude subsequent weak
exchanges. The delay columns count Arm YIELD hints, which do not
measure elapsed time. These are group medians over 18 rounds.

| Workers | Iterations | Previous failures | New failures | Previous hints | New hints |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 128 | 3,916.5 | 803.5 | 7,415,808 | 1,716,224 |
| 4 | 128 | 21,028.5 | 18,542.5 | 81,615,872 | 64,814,080 |
| 2 | 32 and 1,024 | 921.0 | 896.5 | 2,535,424 | 2,496,512 |
| 2 | 1,024 | 13,157.0 | 13,219.0 | 46,147,584 | 46,535,680 |

In 24 further diagnostic rounds at 144 iterations with two workers,
the median number of failed first attempts fell from 4,341 to 2,021.
The hint count fell from 7,702,528 to 4,325,376. These aggregate
counts cannot explain how the delays were distributed among calls.

We varied the timing and length of the initial waits in seven local
LazyJIT prototypes. In 16 rounds, halving the short delay to 1,024
hints reduced the two-worker highest p99 ratio to 0.607 at 144
iterations but raised it to 1.322 at 160. Waiting after one immediate
retry instead of two reduced that ratio to 0.254 at 144 iterations
but increased group time by 24%. These prototype ratios use the
new build as the baseline.

We also combined one immediate retry with three delays of 1,536
hints. Across all 24 orders of four builds, this prototype cut the
two-worker highest p99 at 144 iterations to 0.209 times the new
build. Group time rose to 1.229 there and 1.251 at 128. With one
worker running eight iterations and three running 1,024 each, the
short worker's p99 rose from 2.08 to 2.69 microseconds against
`74a742a3a` (paired ratio 1.296, interquartile range 1.175 to 1.377).
For the six workloads with four shared writers, this prototype's
median ratios against the new build ranged from 0.969 to 1.015
across gas, weighted gas and both channels. We retained the existing
retry policy.

##### Eager JIT code size

We tested five alternative ways to emit gas checks in eager JIT.
Each ran for eight rounds in shuffled order at the same optimization
level. With gas and statistics enabled, we measured the text section,
setup time and median warm execution time for sixteen sort functions.
We measured branches and SIMD separately in the six-workload module.
Ratios use the unmodified eager JIT as the baseline.

| Implementation | Text bytes | Setup | Sort | Branch | SIMD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 32,196 | 1.000 | 1.000 | 1.000 | 1.000 |
| Call the helper for every debit | 25,412 | 0.784 | 1.613 | 1.029 | 3.112 |
| Call the sum helper for two or more weights | 32,388 | 0.890 | 1.016 | 1.299 | 1.002 |
| Combine both changes | 25,476 | 0.719 | 1.618 | 1.410 | 3.114 |
| Add sum calls only at outer scope | 32,260 | 0.970 | 0.998 | 1.015 | 1.000 |
| Call the sum helper for four or more weights | 32,644 | 0.932 | 1.019 | 1.298 | 1.000 |

With only gas enabled, the combined change reduced text from 28,280
to 22,200 bytes but raised the sort time ratio to 2.283. We kept the
existing eager JIT code. For the six workloads its setup still took
1.433 times the original runtime with gas and 1.404 with both enabled.
LazyJIT setup plus six first calls took 1.156 and 1.154 times the
original, or 1.008 and 0.966 times the previous build.

##### Execution checks

The main matrix covers four engines, six workloads and four profiles.
The following are medians across the six warm workload ratios against
the original runtime. The original used different accounting rules.

| Engine | Neither | Statistics | Gas | Both |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 1.00 | 1.00 | 0.72 | 0.77 |
| JIT | 0.99 | 1.00 | 0.76 | 0.84 |
| LazyJIT | 1.00 | 0.99 | 0.54 | 0.66 |
| AOT | 1.00 | 1.00 | 0.78 | 0.85 |

No lower quartile exceeded 1.10 in the 96 warm comparisons against
the previous build, the original or the same build. The 72 additional
profile cases and 96 longer runs also passed this screen against the
previous build. In 18 isolated rounds the single-threaded LazyJIT SIMD
ratios were 1.026 with gas and 1.059 with both. Four workers sharing
a budget gave 0.779 and 0.741. The single-threaded memory ratio with
both enabled fell from 1.152 to 1.050 in a separate 24-round check.

Of 240 four-worker cases with shared or private budgets, four exceeded
the screen. None did so again in 18 isolated rounds. All 320 sort
cases matched their expected results and counters. The eight flagged
interpreter cases had median ratios from 0.972 to 1.009 on retest.
The main latency runs covered 1,536 groups and 4,718,592 calls.

We added repeated two-worker checks for a single-batch loop with exact
and short budgets. Fourteen unit targets passed with LLVM, seven
without it. Six focused tests passed 50 repetitions each. We also
checked 480 spec cases, 59,064 budget comparisons, 3,168 compatibility
settings, 1,000 mixed execution groups and 400 cross-thread callbacks.
The other platform paths received syntax checks only.

#### Contested LazyJIT calls and compiled retry code

We compared `0bcd2c03d` with its starting point (`7dcdbc654`), the build
before direct shared charges (`74a742a3a`) and the original runtime
(`eaa304d3f`). We used the same macOS arm64 Release configuration as
above. The retry schedule, gas limits and public API are unchanged.

##### Where two workers spend time

We recorded each LazyJIT invocation in a separate diagnostic build.
For each worker we recorded failed first exchanges, subsequent failed
weak exchanges, hint counts and elapsed time around the hint loops.
We ran 14 rounds with two and four workers making 1,024 calls each.
Five equal lengths, two mixed lengths and three builds gave 1,806,336
calls. The third build tried one immediate retry and three short
waits of 1,536 hints. None of the probes run in the production build.

The table uses two workers with equal lengths. Each value is a median
over 28 worker samples. A row covers 1,024 calls per worker. The last
three columns cover just the slowest 11 calls in each sample.

| Iterations | Direct charge | p50, µs | p99, µs | First misses | Sustained waits in tail | Wait time in tail, µs | Share of tail time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 136 | Before | 2.19 | 16.77 | 2,335.5 | 75 | 124.52 | 58% |
| 136 | After | 1.54 | 18.50 | 811.5 | 111 | 176.38 | 70% |
| 144 | Before | 2.33 | 15.48 | 2,416 | 64.5 | 111.67 | 55% |
| 144 | After | 1.67 | 21.29 | 1,240 | 123 | 191.95 | 71% |

At 144 iterations there were fewer collisions overall, but the slowest
calls spent more time in sustained waits. Failed weak exchanges in
these calls fell from 427 to 199.5. Starting the short waits earlier
brought p99 down to 4.40 microseconds but raised p50 to 3.29.
Reading the clock adds work, and measured waits can include time off
the CPU. We used uninstrumented builds to decide between policies.

Resetting the countdown to two after each sustained two-writer wait
reduced the highest worker p99 at 144 iterations to 0.480 times the
previous build. It raised group time to 1.213 at 160 iterations and
1.293 at 1,024. Checking for a departing writer after the first 2,048
hints reduced the p99 ratio to 0.837 at 144 but raised it to 1.200
at 192. Neither policy was adopted.

We ran all 24 orders of the two earlier builds, the new build and a
second copy of the new build. Each round used the largest worker p99
and the last worker's finish time. These are median paired ratios for
two workers. Group time includes 2,048 calls.

| Iterations | Group vs. before direct charges | Highest p99 vs. before direct charges | Highest p99 vs. previous | Same build p99 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.554 | 0.924 | 1.160 | 0.709 |
| 136 | 0.615 | 1.242 | 1.058 | 0.862 |
| 144 | 0.660 | 1.237 | 0.953 | 1.024 |
| 152 | 0.637 | 0.704 | 0.919 | 1.018 |
| 160 | 0.674 | 0.567 | 1.007 | 1.003 |

The p99 increase near 144 remains a concern. Against the build before
direct charges, the interquartile range at 144 was 0.981 to 1.393.
Against the previous build it was 0.884 to 1.050. Both include one.
Four-worker group ratios against the previous build ranged from
0.98 to 1.01 over the ten equal and mixed workloads.

##### Register use and retry code

In `0bcd2c03d`, a LazyJIT loop reloads the writer state when the
exclusive update fails. The writer count can change, but only the
owner can give up exclusivity while executing this charge. This lets
LLVM discard the first state value before checking the cost. Shared
updates pay for another relaxed load.

With gas alone, the SIMD frame shrank from 288 to 272 bytes. Static
stack accesses fell from 66 to 65, including seven vector accesses
in both builds. There are still six more scalar accesses than before
direct charges. The countdown loop frame shrank from 176 to 160 bytes.
In 24 paired rounds, single-threaded LazyJIT SIMD time was 0.965
times the previous build with gas and 0.940 with both channels. The
same-build ratios were 1.001 and 0.999.

In `5f9855ea8`, regular JIT and AOT keep the first exchange at the
charge site. After a miss they call a private helper to update the
caller's countdown, wait if necessary and reload the total. With
multiple direct call sites the helper stays out of line. A single
site still allows LLVM to inline the wait.

We tested the JIT change at `5f9855ea8` and AOT at `0bcd2c03d`.
The second change affected only LazyJIT. We generated modules with
one, four or sixteen different multiply and XOR loops. Each export
ran 8,192 iterations per call. The table uses the text section size
in bytes. JIT time ratios compare the new build
with the previous build across 12 rounds, alternating all six orders
of the previous build and two runs of the new build. Warm time is the
median across exports with one worker.

| Exports | Options | JIT before | JIT after | Native AOT before | Native AOT after | JIT setup ratio | JIT warm ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Gas | 944 | 944 | 984 | 984 | 1.026 | 0.993 |
| 1 | Both | 1,020 | 1,020 | 1,048 | 1,048 | 1.020 | 1.001 |
| 4 | Gas | 2,372 | 2,256 | 2,456 | 2,328 | 0.893 | 0.962 |
| 4 | Both | 2,640 | 2,448 | 2,712 | 2,520 | 0.908 | 1.000 |
| 16 | Gas | 7,748 | 7,120 | 7,832 | 7,192 | 0.822 | 1.000 |
| 16 | Both | 8,784 | 7,504 | 8,856 | 7,576 | 0.822 | 1.000 |

Moving every shared update out of the loop cut the gas-only JIT text
to 5,124 bytes for sixteen exports but raised warm time by 7.2% in a
separate trial. Sharing only the wait retained the inline update.
The benefit depends on the loop shape. With both channels the six
standard workloads and sixteen sorts still used 7,044 and 32,196
bytes of JIT text, respectively. With gas disabled, the standard
module and modules with one, four and sixteen sorts produced
8 JIT objects, 66 LazyJIT objects and 8 AOT modules. All matched
their previous SHA-256 hashes.

##### Execution checks

These are the medians across the six warm workload ratios against
the original runtime. It used different accounting rules.

| Engine | Neither | Statistics | Gas | Both |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.996 | 0.971 | 0.722 | 0.768 |
| JIT | 1.001 | 1.000 | 0.760 | 0.854 |
| LazyJIT | 0.997 | 0.977 | 0.540 | 0.661 |
| AOT | 1.005 | 0.997 | 0.799 | 0.850 |

Against the previous build, these medians ranged from 0.983 to 1.010.
No lower quartile exceeded 1.10 in any of the three sets of 96 warm
comparisons against the previous, original and same builds. Neither
the 72 additional profile cases nor the 96 longer runs exceeded
this threshold against the previous build.

One shared-budget and eight private-budget cases out of 240
four-worker comparisons exceeded this threshold. In 18 isolated
rounds their median ratios ranged from 0.959 to 1.016. The shared
JIT gas-only SIMD case went from 1.237 to 0.960, with a same-build
ratio of 0.986. Its JIT object matched the previous build byte for
byte. Shared LazyJIT SIMD ratios in the same retest were 0.977 with
gas and 0.936 with both.

On the six-workload module, JIT setup still took 1.434 times the
original with gas and 1.423 with both. Against the previous build
these ratios were 0.995 and 1.010. LazyJIT setup plus the six first
calls took 1.184 and 1.208 times the original, or 0.979 and 0.978
times the previous build.

All 320 sort cases matched the expected results and counters. The
two interpreter cases above the threshold had median ratios of
0.996 and 0.991 on retest. The latency suite covered 1,536 groups
and 4,718,592 calls. With four LazyJIT workers and one iteration per
call, the highest p99 ratio was 1.181. In 18 more rounds it was 1.017.
The mixed two-worker case with 32 and 1,024 iterations remained noisy.
Its highest p99 ratio had an interquartile range of 0.275 to 2.830
on retest, while the group time ratio was 0.995.

`LoopTailMetering` now checks every gas cutoff across two loops in one
function. It also tests four workers running 16 calls each, with a
weight of three and a shared total near the unsigned 64-bit maximum.
One run has the exact budget and another is one unit short.

Fourteen CTest targets passed with LLVM and seven without it. Six
focused tests passed 50 times each. We checked 480 spec cases across
six modes and 59,064 weighted budgets across 144 AOT configurations.
There were 3,168 version and option checks, 1,000 mixed execution
groups and 400 callbacks across threads. Both builds also ran all
exports in the multiply and XOR modules compiled by either version,
covering 48 combinations of producer, consumer, module, format and
options. The portable paths received syntax checks only.

#### JIT compilation time for metered loops

We compared `e6a32fc9b` with the previous build (`1de6ed528`) and
the original runtime (`eaa304d3f`) on macOS arm64. All three used
Apple Clang 21, LLVM 23.1.7 and Release builds with LTO off. The
original runtime used different charging rules. The comparison with
the previous build isolates this change. Both recent libraries report
`0.19.0-19-g22a41d15c`. We verified their SHA-256 hashes separately
and used the same Wasm input for all three builds.

##### Where startup time changed

In diagnostic builds we timed IR generation, LLVM passes and machine
code generation separately. The last interval starts at the ORC IR
transform callback and ends at the object transform callback. Setup
includes loading, validation and instantiation. It excludes VM creation
and the first call. Verification, target setup, linking and other work
are included in the total. The table reports independent medians in
milliseconds for the six-workload module over 12 rounds. We used each
of the six build orders twice.

| Options | Build | IR | Passes | Code generation | Setup |
| --- | --- | ---: | ---: | ---: | ---: |
| Gas | Original | 0.33 | 9.69 | 8.84 | 19.60 |
| Gas | Previous | 0.32 | 12.28 | 14.87 | 28.15 |
| Gas | New | 0.32 | 11.73 | 14.65 | 27.33 |
| Both | Original | 0.36 | 10.90 | 9.90 | 21.90 |
| Both | Previous | 0.33 | 12.84 | 16.38 | 30.31 |
| Both | New | 0.34 | 12.89 | 16.33 | 30.31 |

Machine code generation still accounts for most of the gap with the
original runtime. With gas alone the new build spent about 5.8 ms more
in code generation and 2.0 ms more in optimization. With both options
the differences were 6.4 ms and 2.0 ms. IR generation took less than
0.4 ms in all six measurements. With both options the previous and new
builds had nearly identical median setup times in the diagnostic run.

##### Which sums to share

We reused the existing sum helper for long groups of weights in the
preheader. Nested blocks can use the same insertion point. The compiler
also uses the helper for long groups at function scope immediately
before a loop. Each debit still selects the operations that ran.

We rejected several alternatives in exploratory runs against the
previous build. Each ratio below is a median of paired times.

- Calling the helper for every sum of two or more weights reduced
  gas-only setup time to 0.919 but increased warm sort time to 1.954
  and branch time to 1.723.
- Disabling loop unrolling reduced setup time to 0.869 with gas and
  0.895 with both. Warm sort time increased to 1.473 and 1.247.
- Moving the full debit and partial retry to a native function in
  a local JIT build increased branch time to 1.774 and 1.861.
- Allowing loops without a deferred tail to hoist sums made a loop
  that skips a long body take 1.527 and 1.561 times as long. Lowering
  the minimum span to 17 instructions increased gas-only time for a
  single iteration of a conditional loop to 1.249.

We checked the final build on ten short workloads including early
exits, skipped arithmetic, and conditional and nested loops with one,
two or sixteen iterations. Each workload called its function 4,096
times. Across the 20 gas-only and combined cases, median ratios ranged
from 0.964 to 1.009 in 12 rounds.

##### Setup and warm execution without probes

To vary module size, we used one, four or sixteen sort functions with
distinct checksum multipliers. Each sorted 256 values. For each module
we ran the previous build and two copies of the new build in all six
orders twice. Warm sort time uses the median across exports after
taking the median of nine samples per export. Text sizes are bytes
from the JIT object's `__text` section.

| Exports | Options | Previous text | New text | Setup ratio | Warm sort ratio |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Gas | 2,232 | 2,040 | 0.948 | 0.876 |
| 1 | Both | 2,436 | 2,436 | 0.968 | 0.960 |
| 4 | Gas | 7,416 | 6,648 | 0.890 | 0.862 |
| 4 | Both | 8,388 | 8,324 | 0.954 | 0.969 |
| 16 | Gas | 28,280 | 25,336 | 0.861 | 0.879 |
| 16 | Both | 32,196 | 31,940 | 0.932 | 0.961 |

For sixteen exports, the middle half of the setup ratios ranged from
0.844 to 0.881 with gas and from 0.917 to 0.942 with both. For the
six-workload module the gas-only text shrank from 6,520 to 6,392 bytes.
With both options it stayed at 7,044 bytes. The whole object grew by
8 and 120 bytes respectively, including data and metadata.

Across the four modules, all eight JIT objects and eight universal
AOT files with gas disabled matched the previous build byte for byte.
Of 132 LazyJIT objects, 122 matched exactly. The remaining ten matched
after masking the immediate bits of the process-local charge function
address on arm64.

The main matrix compared each engine and option set on six workloads.
The entries below are medians of the six warm time ratios. A value
below one means the new build took less time. Each pair used seven
samples per round, with ten rounds against the previous build and
twelve against the original. We also ran six rounds of five samples
with the new build on both sides.

| Baseline | Engine | Off | Statistics | Gas | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | Interpreter | 1.008 | 0.998 | 1.023 | 0.997 |
| Previous | JIT | 0.999 | 0.996 | 0.997 | 0.986 |
| Previous | LazyJIT | 0.998 | 0.998 | 0.999 | 0.997 |
| Previous | AOT | 1.002 | 0.998 | 0.977 | 0.991 |
| Original | Interpreter | 0.999 | 0.986 | 0.714 | 0.792 |
| Original | JIT | 1.000 | 0.997 | 0.738 | 0.842 |
| Original | LazyJIT | 1.003 | 0.976 | 0.537 | 0.656 |
| Original | AOT | 0.998 | 1.002 | 0.750 | 0.846 |

JIT setup on this module took 0.950 times the previous time with gas
and 0.984 with both. Relative to the original runtime, the ratios
were 0.992 with both options off, 1.096 with statistics alone, 1.375
with gas and 1.386 with both. LazyJIT setup plus six first calls took
1.158 and 1.198 times the original time in the two gas modes.

##### Rechecking the gas-only sort

The first change (`ab9b02728`) left both the total and prefix costs
live at a conditional exit without counting. Gas-only JIT sorting
took 1.186 times the previous time in the main matrix. An isolated
retest gave 1.037. In a further 24 rounds with all six workloads,
the ratio was 1.052. The sort was slower in 23 rounds.

We tried separate paths for the full cost and the taken prefix.
Splitting both header and body exits increased the gas-only sort
ratio to 1.295 in eight exploratory JIT rounds. Splitting only body
exits with precomputed sums brought it to 0.858 in a 24-round
comparison and 0.836 in the equivalent AOT run. We kept the latter
rule. This leaves the header on the existing path when counting
is disabled.

With the final change, the main matrix showed gas-only JIT ratios
of 0.863 for sorting and 0.739 for branching. With both options the
ratios were 0.971 and 0.868. The corresponding AOT results were
0.843 and 0.797 with gas, and 0.979 and 0.896 with both.

To check the result we ran the original build, the previous build
and two copies of the final build in all 24 orders, with 13 warm
samples per workload. The gas-only sort was faster than the previous
build in all 24 rounds for both JIT and AOT. The median ratios were
0.862 and 0.843. For JIT setup the ratios were 0.955 with gas and
0.992 with both. For the two copies of the final build the corresponding
setup ratios were 0.999 and 0.998.

None of the 96 warm cases against either baseline had a lower quartile
above 1.10. One same-build control did, an interpreter host call with
both options disabled. This threshold selects cases for retesting and
does not establish statistical significance.

The 72 additional profile cases, 96 longer runs and 120 shared-budget
cases stayed below that threshold. Two of 120 private-budget cases
crossed it. In 18 isolated rounds the median ratio for interpreter
host calls with both options fell from 1.307 to 1.070. For LazyJIT
host calls with statistics alone it fell from 1.156 to 0.978.
The interquartile ranges were 1.009 to 1.213 and 0.873 to 1.225.
Neither configuration uses the changed JIT and AOT gas paths.

All 320 sort cases matched the expected results and counters. Across
four input sizes and four data distributions, the median gas-only
sort ratios were 0.872 for JIT and 0.869 for AOT. With both options
the ratios were 0.955 and 0.958. Only the gas-only interpreter sort
on 256 random elements crossed the threshold. In 24 more rounds its
median ratio went from 1.195 to 1.034.

The latency suite ran 1,536 groups and 4,718,592 calls. None of the
168 comparisons crossed the threshold. Tail latency varied widely
for two LazyJIT workers running 32 and 1,024 iterations per call.
The ratio of the highest worker p99 was 1.014 with an interquartile
range of 0.334 to 3.289. In 18 more rounds it was 1.441 with a range
of 0.974 to 5.036. The group time ratio was 0.996 on retest. These
runs do not establish a change in p99.

##### Budget and execution checks

The new `LoopTailMetering` case enters an outer loop twice. The inner
loop can skip a global write or execute it several times. The test
checks every unit-cost limit through 40 or 106 instructions. Changing
the write weight to the maximum unsigned 64-bit value causes the
twenty-first attempted instruction to fail with the global unchanged.
Reducing the weight by five lets the call finish exactly at the limit.
A gas-only JIT run checks all 63 limits through one inner iteration,
including the first permitted write and the disabled counter.

In addition to 59,064 weighted budget checks across 144 AOT settings,
we compared 93,312 more budgets for this nested function across all
four engines. The 48 AOT settings covered six optimization levels,
two artifact formats, interruption on and off, and gas with or
without counting. For zero, one, three and eight inner iterations,
we tested every limit from zero to the weighted cost and also the
maximum limit. Each run checked the result code, count and gas used.

Fourteen CTest targets passed with LLVM and seven without it. Six
focused tests passed 50 times each. Checks also covered 480 spec
cases across six modes, 3,168 version and option combinations, 1,000
mixed execution groups and 400 cross-thread callbacks. The portable
paths received syntax checks only.

#### LLVM register pressure and scalar loads in metered loops

We compared `4372255f9` with `52208a6b1` and the pre-refactor build
`eaa304d3f`. The benchmark change is `de3f6f030`. All runs used the
same macOS arm64 machine, Apple Clang 21, LLVM 23.1.7, Release and
LTO disabled. Ratios divide candidate time by baseline time within
each round and take the median of those ratios. A value below one
means less time. The original runtime uses different billing rules.

##### What costs time in the backend

We replayed optimized JIT IR from `52208a6b1` through LLVM 23.1.7 on
macOS arm64. All inputs went through the same `simplifycfg,adce`
cleanup, followed by `llc -mcpu=native -O2 -relocation-model=pic`.
The table gives median wall time in milliseconds from ten shuffled
rounds of `-time-passes`. The last three columns are compile-only
experiments. They omit required behavior and were never executed.

| Module | Profile | Unchanged | Skip partial retry | Exclusive owner only | Replace i128 with i64 |
| --- | --- | ---: | ---: | ---: | ---: |
| Six workloads | Gas | 19.35 | 19.30 | 18.45 | 16.25 |
| Six workloads | Both | 22.15 | 21.15 | 20.55 | 19.25 |
| 16 sorts | Gas | 64.15 | 63.95 | 63.20 | 56.40 |
| 16 sorts | Both | 88.70 | 89.55 | 90.30 | 79.20 |

Bypassing the per-opcode retry left the shared update in place.
Forcing the exclusive path also removed the shared update. Neither
change reduced the number of spill slots in the six-workload module.
Narrowing the arithmetic reduced instruction selection from 6.70 to
5.50 ms and greedy register allocation from 2.55 to 2.00 ms with gas
alone. With both options they went from 7.25 to 5.95 ms and 3.30 to
2.60 ms. These standalone timings include a different pipeline from
the in-process JIT and cannot be added to its setup times.

In a separate pass we stopped after `prolog-epilog` and counted stack
objects marked as spill slots, excluding callee-saved registers. With
gas alone the six workloads went from 68 to 40 such slots in the
narrowing experiment. Static store and load references to those slots
fell from 70 and 128 to 42 and 75. The sort alone went from 27 to 17
slots. These counts describe the generated code. They do not measure
how often an instruction ran.

Replaying the previous and final code over 12 rounds gave the
following static counts for gas alone. The subset in parentheses
counts references in basic blocks containing a call to `charge_gas`.
Such a block can contain other work. The helper can handle shared
charges and failed inline checks, so these counts cannot distinguish
contended calls or attribute every spill to a call.

| Code | Spill slots | Stores | Loads |
| --- | ---: | ---: | ---: |
| Six workloads | 68 to 66 | 70 to 65 | 128 to 126 |
| Sort within that module | 27 to 27 | 29 to 26 (27 to 23) | 59 to 60 (50 to 50) |
| 16 load loops | 71 to 53 | 74 to 53 (74 to 49) | 114 to 102 (86 to 70) |

For the load module the instruction selector went from 8.9 to 8.6 ms,
the register allocator from 3.0 to 2.6 ms and total backend time from
25.1 to 24.1 ms. With both options the module retained 80 slots,
84 stores and 167 loads.

##### Computing the prefix only on a fault

The successful load needs the full group cost. Keeping the prefix
available on every iteration can keep another wide value live through
the loop. The compiler now computes one cost for the normal path in a
single-batch loop without instruction counting. If the bounds check
fails, the existing exit helper sums exactly the instructions through
the load. A taken back edge can add the previous tail to that range.
The debit still precedes the memory access. This change has no effect
on the opcode table format, the public API or the AOT version.

Screening included narrower sums with a slow path to recover exact
large costs, outlining more debits, and splitting load exits in longer
loops. A narrower variant made four sorts cheaper to compile, but
took 1.23 times as long on the gas-only branch case. Moving the
exclusive debit out of line made one constant-address load and store
loop almost three times slower. Splitting header loads in multi-batch
loops slowed some loops with two reads by about 10%. We retained the
inline debit and limited the split to one batch per iteration.

The first implementation (`bc28adc7e`) included instruction counting.
With both options enabled, `zero-store` in the AOT load module took
1.611 times as long as before. Over 24 permutations of the original,
previous and two candidate runs it took 1.680 times as long, with
quartiles 1.478 and 1.770. The two candidate runs gave 1.018. An
18-round check of the same function in different modules showed
why a single isolated loop is insufficient.

| Placement of `zero-store` | First implementation / previous |
| --- | ---: |
| Original order of 16 functions | 1.588 |
| Reversed order | 0.975 |
| Moved the first five functions to the end | 0.681 |
| Four exports only | 0.667 |
| One export only | 0.680 |

In the original order, native AOT `byte-twice` moved by 32 bytes
in the first implementation. Its 155 instructions matched after
ignoring symbolic branch destinations. The `zero-store` instruction
count changed from 171 to 174 in the disassembly. The final build
restored both offsets and both instruction sequences.

Excluding only constant addresses or only loops with a deferred tail
still left slow cases in the original or reversed order. The final
guard preserves the previous code when instruction counting is enabled.
On the 24-order recheck, AOT with both options gave 0.992 for
`zero-store` (quartiles 0.972 and 1.016) and 0.975 for `byte-twice`
(0.853 and 1.009). The same-build controls were 1.010 and 1.005.
These measurements establish sensitivity to the module layout. They
do not isolate a particular hardware cause.

Compiling to the same path gave byte-identical universal AOT artifacts
for all eight layouts with metering off, statistics only and both
options. The same three profiles matched on four other modules for
both JIT objects and universal AOT files. Of 132 LazyJIT objects,
122 matched directly. All 132 matched after masking the low 32 bits
of the native helper address in its arm64 call sequence.

##### Reading the same memory in different loops

The `--load-loops` matrix used 8,192 iterations and an exact limit.
Each comparison covered four engines, five profiles and 16 exports.
The previous-build run used 12 rounds of seven samples, the original
eight rounds of five and the same-build control six rounds of five.
There were 320 steady-state comparisons per baseline. Each cell below
is the median of eight per-export ratios. The first group contains
`plain` and `store`. The second contains `branch` and `twice`.

| Engine | Profile | First vs previous | Second vs previous | First vs original | Second vs original |
| --- | --- | ---: | ---: | ---: | ---: |
| JIT | Gas | 0.709 | 0.998 | 0.390 | 1.295 |
| JIT | Weighted | 0.708 | 1.002 | 0.391 | 1.314 |
| JIT | Both | 0.999 | 0.982 | 0.379 | 1.312 |
| AOT | Gas | 0.709 | 1.009 | 0.394 | 1.291 |
| AOT | Weighted | 0.701 | 1.001 | 0.400 | 1.290 |
| AOT | Both | 1.001 | 1.002 | 0.402 | 1.329 |

The 24-order recheck gave 0.709 for JIT and 0.711 for AOT in the
first group with gas alone. With both options, each gave 1.000.
No steady-state comparison to the previous build had a lower quartile
above 1.10. That screen flagged 60 comparisons to the original and
one same-build control (JIT `zero-twice` with both options). The loads
with a branch or a second read remain slower than the original build.
For this 16-export module the gas-only JIT setup ratio was 0.992
against the previous build and 1.325 against the original. The
corresponding AOT compile ratios were 0.991 and 1.172.

##### What changed for other workloads

For the original six-workload module we repeated the 12-round JIT
probe with all six build orders twice. Independent median times
in milliseconds include the following stages.

| Profile | Build | IR | Optimization | Machine code | Setup |
| --- | --- | ---: | ---: | ---: | ---: |
| Gas | Original | 0.310 | 9.393 | 8.561 | 18.925 |
| Gas | Previous | 0.317 | 11.118 | 13.822 | 25.962 |
| Gas | Final | 0.314 | 10.999 | 13.661 | 25.699 |
| Both | Original | 0.344 | 10.473 | 9.490 | 21.021 |
| Both | Previous | 0.319 | 12.226 | 15.571 | 28.902 |
| Both | Final | 0.319 | 12.095 | 15.557 | 28.738 |

The change saves little setup time on this module. Code generation
still took about 5.1 ms longer with gas and 6.1 ms longer with both
options than in the original runtime. With both options the JIT object
was identical to the previous one. Differences in that timing include
measurement noise.

The release comparison used ten rounds of seven samples against the
previous build, twelve of seven against the original and six of five
against itself. The table gives the median steady-state time ratio
across the six workloads. Each workload has equal weight.

| Baseline | Engine | Off | Statistics | Gas | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | Interpreter | 1.000 | 1.001 | 1.021 | 0.995 |
| Previous | JIT | 0.998 | 1.010 | 1.006 | 0.996 |
| Previous | LazyJIT | 1.001 | 0.997 | 1.000 | 1.009 |
| Previous | AOT | 0.997 | 1.005 | 1.006 | 1.003 |
| Original | Interpreter | 0.994 | 0.999 | 0.688 | 0.779 |
| Original | JIT | 0.995 | 1.001 | 0.748 | 0.844 |
| Original | LazyJIT | 0.998 | 0.990 | 0.539 | 0.668 |
| Original | AOT | 1.007 | 1.002 | 0.740 | 0.833 |

All 96 steady-state cases per baseline stayed below the 1.10 lower
quartile threshold. On the same-build control the interpreter with
gas alone gave 1.018. For JIT setup, gas alone gave 0.992 against the
previous build and 1.368 against the original. With both options the
ratios were 1.028 and 1.379. In a separate twelve-round comparison,
JIT setup with gas alone took 0.988, 0.978 and 0.979 times as long as
in the previous build for one, four and 16 sorts. Steady-state ratios
were 1.002, 0.996 and 1.020.

We also ran the six workloads in all 24 orders of the original,
previous and two final builds. For JIT setup the final-to-previous
ratios were 1.002 with gas alone and 1.001 with both options. Against
the original they were 1.359 and 1.380.

One smaller regression repeated across runs. With gas alone AOT
sorting in the six-workload module took 1.050 times as long as before,
1.043 in an 18-round recheck and 1.039 in the 24-order run (quartiles
1.016 and 1.056, same-build ratio 1.003). It still took 0.793 times
the original runtime. JIT gave 0.995 against the previous build.

To check whether the other functions explained the difference we
timed only the AOT sort in five modules, each in all 24 orders. The
input, sort and expected hash were the same in each build of a module.

| AOT module with gas alone | Final / previous | Same build |
| --- | ---: | ---: |
| Six functions in their original order | 1.051 | 0.993 |
| Sort and its input generator alone | 1.046 | 1.003 |
| Sort first among the exports | 1.040 | 1.003 |
| Sort last among the exports | 1.037 | 0.997 |
| Final checksum loop in a separate Wasm function | 1.006 | 1.008 |

Moving the checksum out of the sort changes the generated function
and adds a call. Its ratio is a diagnostic result. The regular
comparison retains the original workload. Look at register allocation
across successive loops within a function before changing the scope
of this optimization again.

The longer runs covered 96 cases with 65,536 iterations and 72
cases for counting, timing or custom weights. With four workers we
ran 120 cases on a shared budget and 120 on separate budgets. Four
non-gas cases crossed the screen. Over 18 recheck rounds the AOT
statistics-only memory case with a shared budget went from 1.207 to
1.051. The AOT and LazyJIT statistics-only host cases on separate
budgets went from 1.179 and 1.236 to 0.997 and 1.026. The interpreter
timing-only host case went from 1.128 to 1.024. None still had a
lower quartile above 1.10.

Of 320 sorting comparisons, four interpreter cases triggered a recheck.
Three used statistics only and one used gas only. Over 24 rounds
their ratios were 0.970 to 1.019, with no lower quartile above 1.10.

The latency matrix covered 1,536 groups and 4,718,592 calls. None
of the 168 metric comparisons crossed the same screen. The highest
worker p99 on LazyJIT with two workers and 128 iterations each
remains noisy. Its median ratio was 1.243, then 1.268 over an
18-round recheck with quartiles 0.493 and 2.368. The group time ratio
in the recheck was 1.031. The measurements do not establish a
consistent tail latency improvement or rule out a slowdown.

##### Metering and compatibility checks

`LLVMRegressionTest.LoadPrefixMetering` exercises two loops in the
interpreter, JIT, LazyJIT and universal AOT with counting on and off.
The first load can cross a page boundary on entry or after a successful
iteration. A `drop` costs UINT64_MAX minus 14. In the loop with a write,
the first `drop` and 14 unit charges exhaust the largest budget exactly
at the failing load. One unit less rejects the charge before reporting
the memory fault. A shorter limit rejects the deferred branch after
the write. Both the instruction count and the write are checked.

All 14 selected LLVM build test targets and seven interpreter-only
targets passed. Five LLVM and two counter tests each passed 50 repeats.
The six spec runners passed 480 selected cases. Validation also covered
59,064 budget checks over 144 AOT configurations, 93,312 checks over
48 nested-loop configurations, 3,168 compatibility cases, 1,000 mixed
runs and 400 callbacks. The portable paths passed syntax checks on this
host. There were no native timings on other platforms.

#### Fixed costs on the fallthrough of a loop body

We investigated the gas-only AOT sorting regression above on the same
macOS arm64 Release build with LLVM 23.1.7 and LTO disabled. The new
runtime is `55f1dafc9`. The previous build is `ef200d4fe`, and
`52208a6b1` predates the scalar load change. The original runtime
`eaa304d3f` uses different accounting rules.

##### Separating placement from the cost check

Before changing the compiler we repeated the five AOT comparisons.
Sorting in the original module took 1.031 times as long on
`ef200d4fe` as on `52208a6b1`. With the checksum in its own function
the ratio was 1.003. The insertion loop moves an element each time
the previous element is larger. There is a budget check after the
comparison, before the store.

For a separate native AOT experiment we kept the runtime fixed at
`ef200d4fe` and compiled the isolated sort from both revisions. We
padded the code before the function in four-byte steps so the same
instruction in the shift loop occupied all 16 offsets modulo 64.
At each offset we also tried a permutation of x19, x20 and x21 in
the function body. Each of 12 rounds ran all 64 combinations in
shuffled order and checked the result and gas.

Across offsets the median paired time ratio for the two unmodified
register assignments ranged from 1.028 to 1.049. Permuting those
registers in the slower version gave 0.984 to 1.009 against itself.
Neither experiment explained the gap. The runtime and benchmark
contain no padding or register assignments from this experiment.

The next experiments kept the original Wasm intact. Splitting the
nested loop header exit made AOT sorting with gas alone 1.465 times
as expensive. Comparing against a precomputed threshold in the body
gave the following ratios against `ef200d4fe`. Each candidate ran
for ten AOT and eight eager JIT rounds.

| Threshold check | AOT gas | AOT both | JIT gas | JIT both |
| --- | ---: | ---: | ---: | ---: |
| Signed 128-bit difference | 0.867 | 0.929 | 0.898 | 0.921 |
| Check the cost, then subtract in 64 bits | 0.921 | 1.007 | 0.954 | 0.979 |
| Check the cost, then narrow the difference | 0.878 | 1.010 | 0.951 | 0.934 |
| Select an exclusive upper bound | 0.934 | 1.020 | 0.994 | 1.011 |

We kept the signed comparison for a fixed body cost with a separate
exit path. In the optimized IR for the sort, the subtraction precedes
the outer loop. The first and subsequent iterations of the shift loop
use the same threshold. In the arm64 instructions the old check added
the cost and propagated the carry before comparing against the limit.
The new check compares directly and adds the low word only on success.
Header charges, taken exits, variable costs and shared updates retain
their previous checks.

The complete sort function matched byte for byte between the native
AOT disassembly and the timed universal artifact for each build.
An independent replay of the optimized IR with `llc -O3` shows more
spill slots in the new build. These are static counts after register
allocation, excluding callee-saved registers. They do not measure how
many memory accesses execute in a loop.

| Gas-only sort | Code bytes | Frame bytes | Spill slots | Stores | Loads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `52208a6b1` | 1,688 | 320 | 27 | 29 | 58 |
| `ef200d4fe` | 1,700 | 320 | 27 | 27 | 60 |
| `2a85eb2a9` | 1,736 | 336 | 29 | 29 | 69 |

##### Timings with the committed compiler

We timed just the AOT sort with gas alone in all 24 orders of
the three recent builds and a second copy of the new build. Each
round used 13 samples of eight sorts after the first call. Each
row compares the same input and guest code across builds. The new
build finished sooner than the previous one in all 24 rounds of
each row.

| Module | New / previous | Q1 to Q3 | Same build | New / `52208a6b1` |
| --- | ---: | ---: | ---: | ---: |
| Original order | 0.880 | 0.870 to 0.892 | 0.996 | 0.908 |
| Sort and input generator | 0.873 | 0.862 to 0.887 | 1.001 | 0.907 |
| Sort first | 0.882 | 0.872 to 0.886 | 1.000 | 0.915 |
| Sort last | 0.874 | 0.866 to 0.879 | 1.002 | 0.906 |
| Checksum in a separate function | 0.890 | 0.883 to 0.903 | 1.007 | 0.897 |

The main matrix also ran all six workloads together. It compared
against the previous build for ten rounds of seven samples, the
original runtime for 12 rounds of seven and the same build for six
rounds of five. Each cell is the median of six paired steady-state
ratios. All 96 cases ran in each comparison. Gas alone measures cost
without instruction counting or timing.

| Baseline | Engine | Off | Statistics | Gas | Gas and statistics |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | Interpreter | 1.002 | 1.001 | 1.019 | 0.999 |
| Previous | JIT | 0.996 | 0.997 | 1.001 | 0.996 |
| Previous | LazyJIT | 1.001 | 0.998 | 0.998 | 0.999 |
| Previous | AOT | 1.002 | 0.999 | 0.999 | 0.996 |
| Original | Interpreter | 0.985 | 0.986 | 0.750 | 0.773 |
| Original | JIT | 0.995 | 0.999 | 0.711 | 0.813 |
| Original | LazyJIT | 1.003 | 0.979 | 0.540 | 0.667 |
| Original | AOT | 0.999 | 1.003 | 0.687 | 0.808 |

The six-workload medians hide the change in sorting. We repeated
all six workloads in each of the 24 orders of the previous, original
and two copies of the new build. Each round used 13 warm samples.

| Sort | New / previous | Q1 to Q3 | Faster rounds | Same build | New / original |
| --- | ---: | ---: | ---: | ---: | ---: |
| JIT gas | 0.895 | 0.880 to 0.924 | 22 | 1.000 | 0.705 |
| JIT both | 0.922 | 0.918 to 0.937 | 22 | 0.996 | 0.725 |
| AOT gas | 0.872 | 0.867 to 0.879 | 24 | 0.997 | 0.705 |
| AOT both | 0.911 | 0.906 to 0.917 | 24 | 1.006 | 0.728 |

##### Compilation and execution time

JIT setup for the six workloads took 0.994 times as long as the
previous build with gas alone and 0.996 with both options. The
corresponding same-build ratios were 1.007 and 1.000. Compared
with the original runtime the ratios were 1.377 and 1.389.
AOT compilation was 0.987 and 1.007 times the previous build and
1.151 and 1.162 times the original. These measurements exclude VM
creation and keep compilation separate from steady execution.

We also tested 16 sorting functions in one module. The eager JIT
text section grew from 25,144 to 26,168 bytes with gas alone and
from 31,940 to 32,708 with both options. In 12 rounds the setup
ratios were 1.038 and 1.009. Over a further 24 rounds, setup with
gas alone took 1.026 times as long (quartiles 1.021 and 1.033).
With both options the ratio was 1.012 (1.004 and 1.024).
The warm sort ratios in those runs were 0.902 and 0.924.

We measured cumulative time on that module, using each export in
turn to sort the same 256 values. Each time includes one setup and
all calls through the indicated point, including the first call.
VM creation and input preparation are excluded. We verified the
return value on every call and the cumulative cost and instruction
count at seven checkpoints. All six orders of the previous build
and two copies of the new build ran four times.

| Total calls | Gas ratio | Faster rounds | Both ratio | Faster rounds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.010 | 9 | 1.007 | 10 |
| 16 | 1.010 | 9 | 1.007 | 10 |
| 256 | 1.002 | 11 | 1.004 | 11 |
| 512 | 0.995 | 13 | 1.002 | 11 |
| 1,024 | 0.980 | 19 | 0.994 | 15 |
| 2,048 | 0.966 | 22 | 0.983 | 17 |
| 4,096 | 0.950 | 22 | 0.970 | 19 |

With gas alone the upper quartile first fell below one at 1,024
calls. With both options that happened at 4,096. The crossover
depends on the module and input. At 4,096 calls the gas-only
median times were 180.8 and 171.9 ms, respectively.

##### Other workloads and shared budgets

For the comparisons below the screen selects cases with a lower
quartile above 1.10. It does not rule out smaller changes.

The sorting matrix varied four input distributions and four
lengths from 64 to 4,096, with five settings on four engines.
In ascending order the comparison exits before the shift, so
the new check does not run there. The table shows the median of
the four length ratios with gas alone, against the previous build.

| Engine | Ascending | Duplicates | Random | Reverse |
| --- | ---: | ---: | ---: | ---: |
| JIT | 1.042 | 0.884 | 0.875 | 0.892 |
| AOT | 1.006 | 0.875 | 0.859 | 0.906 |

In 24 more rounds on ascending inputs the gas-only ratios ranged
from 1.002 to 1.010 across the four lengths on JIT and from 1.001
to 1.010 on AOT. The initial JIT difference did not repeat at the
same size.

The longer run covered 96 cases at 65,536 iterations. Sorting
with gas alone took 0.904 times as long on JIT and 0.886 on AOT.
With both options the ratios were 0.921 and 0.895. In the 72
additional cases using counting, timing or custom weights, weighted
sort took 0.906 times as long on JIT and 0.884 on AOT.

The 320 scalar load cases used 8,192 iterations and exact budgets
when gas was enabled. None had a lower quartile above 1.10 against
the previous build. The 24-order recheck of 64 JIT and AOT cases
also stayed below this threshold. Generated files for eight module
layouts under four profiles matched all 32 previous universal AOT
artifacts. The four eager JIT IR files for the original layout also
matched. On the six-workload and scaled sorting modules, all eight
unmetered AOT files matched. Of 132 LazyJIT objects, 122 matched
byte for byte and all 132 matched after masking process addresses.

The previous difference from the original runtime remains. With
gas alone, the eight single-read and read-write loops had median
ratios of 0.396 on JIT and 0.395 on AOT. For the other eight loops
with a branch or second read, the ratios were 1.333 and 1.283.

The 120 shared and 120 independent budget cases used four workers.
Two independent budget cases crossed the screen. In 18 rounds the
AOT sort with all options off went from 1.177 to 1.048. LazyJIT
SIMD with custom weights went from 1.706 to 1.063. Its same-build
quartiles were 0.653 and 1.559. These short timings remain noisy.

We timed four workers sorting with one shared budget in all 24
orders of two runs per build. Each run included 13 warm samples.
We compared the median of the two runs for each build per round.
With gas alone, JIT gave 1.004 (quartiles 0.955 and 1.037) and AOT
1.017 (0.973 and 1.062). With both options JIT gave 0.992 and
AOT 0.983. The single-writer gain did not carry over consistently
to a contested counter.

For the interpreter, the gas-only sort ratio was 1.081 in the main
matrix and 1.089 in 18 more rounds (quartiles 0.940 and 1.118).
Using two runs per build in all 24 orders gave 0.950 (0.918 and
1.012). The two same-build controls were 1.023 and 1.055. With
both options the ratio was 1.002. The initial difference changed
direction in this test.

##### Retry time on macOS arm64

The first change to gas accounting, `2a85eb2a9`, also shifted code
in the native library. Eleven LazyJIT latency comparisons out of
168 metrics across all engines had a lower quartile above 1.10.
All eleven repeated over 18 rounds. With two workers running 1,024
iterations per call, the highest worker p99 rose from 35 to 96
microseconds even as the group completed in 0.742 times the time.
Reducing contention by waiting longer can improve throughput at the
expense of individual calls.

The native debit and retry code had the same bytes in both builds.
The `yield`, decrement and branch loop moved from offset 3,972 to
4,092 modulo 4,096. Varying the start of the debit or the wait loop
in four-byte steps modulo 64 did not reproduce the increase. We
then moved the wait loop across a 4 KiB boundary, keeping the
instructions and retry policy fixed. The four-worker p99 for
1,024 iterations went from about 70 microseconds at offset 4,084
to 95 at 4,088 and 94 at 4,092. At offset zero it was 69.

In a separate native test we timed the same three instructions at
32 consecutive offsets ending at 4,092. Each of 24 rounds shuffled
the offsets and three delay lengths. The last two positions alone
straddle the boundary. At 8,192 iterations the median time per
iteration was about 0.44 ns there and 0.22 ns elsewhere. These
results describe this host and compiler.

The final build places the wait loop in a 16-byte aligned function
called only for nonzero delays. In both the LLVM and interpreter-only
builds, the three instructions fit in one 16-byte region. The native
interpreter and LazyJIT share this function. The policy, gas counter,
ownership checks and generated eager JIT and AOT wait code are unchanged.

We ran the previous, first and final builds in all six orders three
times each. Each worker made 1,024 calls. The table gives the median
of the highest worker p99 in microseconds and the median paired time
ratios against the previous build. The short length applies to the
first worker and the long length to the others.

| Workers | Iterations | Previous | First | Final | Final p99 ratio | Final group time ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 1,024 each | 55.00 | 90.04 | 59.96 | 1.063 | 1.058 |
| 4 | 1,024 each | 70.86 | 94.15 | 71.38 | 0.987 | 1.012 |
| 4 | 32 each | 17.27 | 24.13 | 17.27 | 1.012 | 1.012 |
| 4 | 8 and 1,024 | 62.81 | 106.71 | 64.12 | 1.014 | 0.986 |

The first build again crossed the threshold on eleven metrics. The
final build crossed it on none of the 36 comparisons in this test.
The two-worker case remains noisy. With 1,024 iterations the p99
ratio had quartiles of 0.699 and 1.508. With 128 iterations the
median was 1.282 with quartiles of 0.412 and 3.001.

The full latency matrix on the final build covered 1,536 groups
and 4,718,592 calls. One of 168 metrics crossed the screen. With
two LazyJIT workers at 128 iterations, the first worker's p99 ratio
was 1.725. In an 18-round recheck it was 0.936, with quartiles
of 0.302 and 3.643. The group time ratio was 1.035.

##### Accounting at the limit

`LLVMRegressionTest.LoopTailMetering` starts a nested loop with
two units left at UINT64_MAX. A multiply and a global write consume
the remaining budget. With one unit left the multiply succeeds,
the attempted write is counted and the global stays unchanged.
A third case sets the cost of the write to UINT64_MAX with an
empty counter. The batch costs one more than the largest possible
limit. Only the multiply is charged.

A separate integer model checked 1,896 combinations of initial
total, limit, input and two weights. The input included zero and
multiple iterations. The weights covered exact fits and values
around 2^63 and 2^64. A guest function set up the initial total
through a weighted `i64.const`. The harness indexed the cost table
by WasmEdge's `OpCode` enumeration. Each of 12 runs checked the
interpreter, JIT, LazyJIT and AOT against the model. The runs varied
native and universal AOT, O0, O3 and Os, with counting on and off.
All 91,008 checks agreed on success or budget exhaustion, attempted
instructions and gas consumed.

All 14 selected LLVM build targets and seven interpreter-only targets
passed. Five LLVM and two counter tests passed 50 repeats each.
The six spec runners passed 480 cases. The other checks covered
59,064 weighted budgets, 93,312 nested loop budgets, 3,168 AOT
compatibility cases, 1,000 mixed runs and 400 callbacks. Portable
paths passed syntax checks on this host. There were no native
measurements on other architectures.

#### A load followed by a branch or a second read

On macOS arm64 the second debit accounted for much of the time in
the eight `branch` and `twice` cases of `--load-loops`. In a separate
JIT build we counted calls to `charge_gas` for one invocation of
each function. The table includes work outside the loop. Both gas
alone and gas with statistics gave the same call counts.

| 8,192 iterations | Helper calls at `686fc9cd6` | Helper calls at `b12002549` | Gas at unit cost |
| --- | ---: | ---: | ---: |
| `sum-plain` | 4 | 4 | 122,885 |
| `sum-store` | 5 | 5 | 147,461 |
| `sum-branch` | 8,196 | 5 | 155,653 |
| `sum-twice` | 8,196 | 5 | 163,845 |

Each loop still attempted 8,192 inline checks. On the first
iteration the compiler charges the header. On a back edge it
includes the previous tail in the same check. The final untaken
branch settles the last tail. This removes 8,191 helper calls
without assuming that the next load succeeds.

We also tried inlining the second check for an exclusive writer
and moving its fixed threshold outside the loop. In an eight-round
screen with seven samples per round, the median time ratios across
the eight cases were as follows. The reference was `686fc9cd6`.
All timing builds omitted the call counters.

| Mode | Inline second check | Inline with fixed threshold | Defer tail |
| --- | ---: | ---: | ---: |
| JIT, gas | 0.866 | 0.850 | 0.312 |
| JIT, all | 0.750 | 0.720 | 0.308 |
| AOT, gas | 0.909 | 0.896 | 0.296 |
| AOT, all | 0.788 | 0.774 | 0.310 |

##### Execution time and compilation cost

The final run used `b12002549` with the same release settings as the
previous round. We used `--load-loops --iterations 8192 --tight-limit`
and measured all 16 functions in each engine. Each of the three
comparisons covered 320 combinations. We used 12 rounds of seven
samples against `686fc9cd6`, eight rounds of five against the original
`eaa304d3f` and six rounds of five against the same build. Each cell
is the median of eight paired time ratios for the branch and two-read
loops. A smaller ratio means less time. The original build used
different gas rules.

| Reference | Engine | Off | Statistics | Gas | All | Weighted gas |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous | Interpreter | 1.010 | 1.013 | 1.014 | 1.000 | 0.983 |
| Previous | JIT | 1.000 | 1.005 | 0.308 | 0.296 | 0.308 |
| Previous | LazyJIT | 0.998 | 1.000 | 0.718 | 0.727 | 0.743 |
| Previous | AOT | 1.000 | 1.002 | 0.309 | 0.327 | 0.311 |
| Original | Interpreter | 1.005 | 0.973 | 0.697 | 0.757 | 0.700 |
| Original | JIT | 1.008 | 0.999 | 0.409 | 0.396 | 0.409 |
| Original | LazyJIT | 1.007 | 1.016 | 0.462 | 0.504 | 0.468 |
| Original | AOT | 1.002 | 1.036 | 0.409 | 0.384 | 0.412 |

Same-build medians for these loops ranged from 0.989 to 1.015.
For the eight other functions, plain reads and reads followed by a
store, the medians against the previous build ranged from 0.998 to
1.007 across engines with gas alone or all channels.

The extra paths increased the universal AOT module from 16,178 to
17,138 bytes with gas and from 17,451 to 18,164 bytes with all
channels. Compile time ratios were 1.007 and 1.043 respectively.
JIT setup ratios were 1.027 and 0.983. With metering off or statistics
alone, the eight AOT layouts and the JIT IR for the original layout
matched the previous build byte for byte.

We replayed the optimized JIT IR through LLVM and counted stack
slots used for spills, excluding saved registers. The module went
from 53 to 47 spill slots with gas and from 80 to 73 with all
channels. Static reloads rose from 102 to 111 with gas but fell
from 167 to 157 with all channels. These counts describe generated
code. A cold failure path can contribute to them without executing
during the measurement.

##### Repeating the results in different orders

We ran the original, previous and two copies of the candidate build
in all 24 orders. Each run took 13 samples per function after warmup.
The eight branch and two-read functions were faster than the previous
build in every round of each JIT and AOT configuration below. The
last three columns show medians across the eight functions.

| Mode | Against previous | Against original | Same build |
| --- | ---: | ---: | ---: |
| JIT, gas | 0.310 | 0.414 | 0.999 |
| JIT, all | 0.317 | 0.400 | 0.998 |
| AOT, gas | 0.310 | 0.411 | 1.002 |
| AOT, all | 0.300 | 0.385 | 0.999 |

The initial change in `ec1111c92` had a side effect in eager JIT.
With all channels enabled, `zero-plain` and `zero-store` took 1.493
and 1.525 times as long as the previous build. Both lost all 24
rounds. We captured the unlinked ORC objects. Both functions had
identical instruction words to the previous build, but their start
offsets modulo 64 moved from 24 and 60 to 12 and 48 respectively.

When a loop fits in one batch ending in `br_if`, `b12002549` also
uses the separate bounds failure path with counting enabled. The
generated `zero-plain` function shrank from 548 to 452 bytes.
`zero-store` kept the same 832 bytes of instructions and moved again.
The final ratios were 0.839 and 1.012 respectively. The interaction
with placement makes a speedup in one layout a poor predictor for
other layouts.

In universal AOT with all channels enabled, `zero-store` still rose
from 4.89 to 5.75 microseconds. Its paired ratio was 1.173 with
quartiles 1.153 and 1.194. The same-build ratio was 0.974. For
comparison, the ratio against the original runtime was 0.390.

We repeated eight module layouts in eager JIT and AOT, with gas alone
and with all channels. Each layout ran 18 rounds, balancing all six
orders of the previous build and two copies of the candidate. The
144 branch and two-read ratios ranged from 0.202 to 0.433. Five
other cases had a lower quartile above 1.10.

- With all channels, AOT `zero-store` took 1.165 times as long in
  the original order and 1.168 when the branch and two-read functions
  came first. The ratios were 1.026 in reverse order and 0.986 when
  exported alone.
- In reverse order, AOT `zero-plain` took 1.122 times as long with
  either gas setting. In a four-function module, JIT `zero-store`
  with gas alone took 1.143 times as long.

To test placement separately, we compiled the same module to native
AOT and replayed each version's LLVM IR. We varied the number of
unused instructions before `zero-store` so its entry visited every
four-byte offset modulo 64. We ran the 32 files in random order for
16 rounds on the same runtime. The replayed functions were 704 bytes
and had the same instruction words after masking call and address
operands. The native compiler emitted 684 bytes for the function.

At offsets 36 and 40, the entry positions in the two native builds,
the previous code took 4.79 and 5.83 microseconds. The candidate took
4.86 and 5.89 microseconds at the same offsets. Across 16 matched
positions the median paired ratio was 1.011. Placement alone can
produce a difference of this size in the replay. This does not
establish the exact cause in universal AOT. We kept the measured
regression and did not add padding to production code.

##### Separating instruction counting from timing

Fifteen of the original-build comparisons crossed the 1.10 lower
quartile threshold. All used statistics without gas. We repeated
the 16 functions in 24 balanced orders with counting alone, timing
alone and both. These are the ratios for `sum-plain`.

| Engine | Both vs original | Count vs original | Time vs original | Count vs previous |
| --- | ---: | ---: | ---: | ---: |
| JIT | 2.532 | 2.630 | 0.991 | 0.996 |
| LazyJIT | 4.536 | 4.671 | 0.995 | 1.000 |
| AOT | 2.514 | 2.624 | 1.002 | 0.999 |

The old compiled code counted 114,694 instructions. Both newer builds
counted 122,885. The difference is one `loop` per taken back edge.
The count-only slowdown predates this round. No warm case crossed
the threshold against the previous build in these three profiles.

The existing `descendingLoopGuard` can check memory bounds once for
a loop that tests a byte index at the top. `sum-plain` tests at the
bottom and scales an element index by four. To separate these two
properties we ran all four combinations with counting alone, then
repeated the same module with the guard disabled in a diagnostic
build. Each of the 18 rounds included both builds and a second copy
of the candidate. Only the top-tested byte index benefited from the
guard. Its ratios against the disabled guard were 0.611 for JIT,
0.672 for LazyJIT and 0.605 for AOT. The other nine ratios were
between 0.994 and 1.004. A bottom-tested loop always executes at
least once, so a zero starting index needs separate treatment.

##### Four workers and application workloads

Each worker executed 4,096 iterations. We ran six rounds with five
samples per round and an exact budget, once with separate statistics
contexts and once with one shared context. Each comparison covered
192 cases. None had a lower quartile above 1.10. Values below are
median time ratios for the eight branch and two-read loops against
the previous release build on the branch.

| Engine | Separate, gas | Separate, all | Shared, gas | Shared, all |
| --- | ---: | ---: | ---: | ---: |
| Interpreter | 0.973 | 0.998 | 0.950 | 1.004 |
| JIT | 0.495 | 0.496 | 0.533 | 0.506 |
| LazyJIT | 0.768 | 0.768 | 0.513 | 0.523 |
| AOT | 0.482 | 0.509 | 0.568 | 0.514 |

For the six application workloads, all four profiles ran on each
engine. The 96 warm cases stayed below the lower quartile threshold
in three comparisons. We ran ten rounds of seven samples against
the previous build, twelve of seven against the original and six
of five against the same build. The table gives each workload equal
weight. These ratios show little change from the previous round.

| Reference | Engine | Off | Statistics | Gas | All |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | Interpreter | 0.996 | 1.005 | 0.986 | 0.999 |
| Previous | JIT | 1.004 | 1.001 | 1.001 | 1.001 |
| Previous | LazyJIT | 0.990 | 0.994 | 0.999 | 0.997 |
| Previous | AOT | 0.994 | 1.001 | 1.000 | 0.995 |
| Original | Interpreter | 0.987 | 0.996 | 0.737 | 0.774 |
| Original | JIT | 0.999 | 1.002 | 0.711 | 0.807 |
| Original | LazyJIT | 0.999 | 0.986 | 0.534 | 0.648 |
| Original | AOT | 1.000 | 0.998 | 0.707 | 0.810 |

The long loops (65,536 iterations) and the 72 extra settings also
stayed below this threshold. With four workers, five interpreter
cases sharing a budget and three host cases using separate budgets
crossed it in the first run. We repeated these and 19 other cases
in all six orders of the previous build and two copies of the new
build, three times each. None crossed the threshold on repeat. The
five interpreter ratios ranged from 0.979 to 1.008 and the three
host ratios from 0.969 to 1.025. Some quartile ranges were wide
even between identical builds.

The 24-order confirmation for the six workloads gave medians
between 0.996 and 1.001 in eager JIT and AOT with gas alone or all
channels. Among 320 sort cases, six interpreter cases crossed the
threshold in the short initial run. Their 24-round ratios ranged
from 0.916 to 1.008.

The seven latency configurations covered 4,718,592 calls. None of
the 168 lower quartiles exceeded 1.10, but some medians were high.
With two workers running 1,024 iterations each, the highest worker
p99 in the interpreter was 1.330 times the previous value. An
18-round repeat gave 1.347 with quartiles 0.907 and 1.948. The group
time ratio was 1.006. With 8 and 1,024 iterations, the highest worker
p99 ratios for JIT and LazyJIT fell from 2.077 and 2.606 to 1.025 and
0.976 on repeat. The ranges remain too wide to rule out a change
in tail latency.

##### Correctness at the two exits

`LLVMRegressionTest.LoadPrefixMetering` now covers a second read that
crosses the page boundary on entry or after a back edge. With the
branch weight set to `UINT64_MAX - 17`, a limit of `UINT64_MAX - 1`
rejects the eighteenth instruction. At the maximum limit the second
read traps instead. Both attempts count 18 instructions when counting
is enabled. Other cases take a conditional exit, fault before the
branch or jump directly to the header without a separate tail.

We also compared each engine with a separate weighted instruction
trace. Five loops covered 27 inputs, including a header branch and a
tail branch that both target the same loop. For each input we tested
every integer limit from zero through the full cost and the maximum
64-bit limit. The model uses opcode table indices for the weights,
keeps the cost of the accepted prefix and counts the rejected attempt.
All four engines matched the error code, gas and instruction count in
116,016 comparisons each. The 48 configurations covered six optimization
levels, both AOT formats, interruptibility and instruction counting.

All 14 selected test targets with LLVM and seven without LLVM passed.
Five LLVM and two counter tests passed 50 repetitions each. The spec
selection passed 480 cases. The other checks covered 59,064 weighted
budgets, 93,312 nested loop budgets, 91,008 boundary checks, 3,168 AOT
compatibility cases, 1,000 mixed executions and 400 callbacks.

#### Scaled descending scans without gas

The next local round extends the proof of a bounded descending scan to an
optional address subtraction and 32-bit multiplication, a fixed-address
access, and a loop whose back edge uses `local.tee` and `br_if`. The
single entry check computes upper bounds for indexed and fixed addresses
separately. It accepts only a power-of-two stride, an aligned start and a
nonzero start for a bottom-tested loop. Earlier conditional exits retain
their branch counts. Both copies of the loop now share one exit for
fallthrough. If the proof fails, individual accesses keep their bounds
checks and the order of prior writes.

In the 16-function module, each of four `sum-*` loops runs 8,192 times.
The ratios below compare warm calls against the previous local revision
`76df78e59` in the `stats` configuration. Each result pairs 12 rounds
with seven samples per round. Values below one indicate less elapsed time.

| Engine | Sum | Sum and store | Early branch | Second read | Other 12 functions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 0.992 | 1.010 | 1.000 | 1.003 | 1.008 |
| JIT | 0.388 | 0.620 | 0.644 | 0.943 | 1.005 |
| LazyJIT | 0.215 | 0.671 | 0.956 | 0.756 | 0.990 |
| AOT | 0.384 | 0.590 | 0.632 | 0.944 | 1.003 |

The `off`, `gas`, `all`, and weighted configurations remained close
to a ratio of one on these loops. Within `stats`, a 24-order comparison
also separated instruction counting from time measurement. The
`sum-plain` count stayed at 122,885 on both recent revisions. The
pre-refactor compiler counted 114,694 because it omitted 8,191 taken
loop branches. Its gas accounting also used older rules, so warm
comparisons for this change use the immediately preceding revision.

A focused four-loop experiment varied whether the index represented
bytes or elements and whether the exit test was at the top or bottom.
For top-tested byte indices, the existing proof was already active.
The following ratios compare this revision with the previous revision
under instruction counting only. Each group has 18 paired rounds.

| Engine | Top bytes | Top scaled | Bottom bytes | Bottom scaled |
| --- | ---: | ---: | ---: | ---: |
| JIT | 0.972 | 0.384 | 0.608 | 0.379 |
| LazyJIT | 0.998 | 0.287 | 0.675 | 0.216 |
| AOT | 0.960 | 0.388 | 0.610 | 0.378 |

A separate 18-round comparison measured elapsed time from loading a
fresh 16-function module through repeated calls with `stats` enabled.
The JIT paid more at initialization. Its ratio for `sum-plain` was
1.141 before calls, 1.033 after 512 calls, and 0.955 after 1,024
calls. Calling all four `sum-*` functions per repetition crossed
below one between 256 and 512 repetitions. LazyJIT includes first
materialization in its first call. Its single-function ratio was
1.223 after one call and 0.933 after 64 calls. AOT excludes its
separate compilation step and was 0.993 after one single-function
call. These crossovers depend on the module, target, hardware and
call pattern.

The full 16-function matrix showed a JIT `stats` setup ratio of
1.177, a LazyJIT `sum-plain` first-call ratio of 1.369, an AOT
compilation ratio of 1.073, and a universal AOT size ratio of 1.051.
The extra work can outweigh the warm-call gain in short-lived or
rarely executed modules. An additional 12-round code generation
comparison at O0 and O3 is in the local evidence archive. At O3
with `stats`, the latest AOT compile ratio was 1.117 and the artifact
size ratio was 1.049. Uninstrumented O3 artifacts had equal sizes.
The O0 `off` artifacts changed because of the independent
LLVM 23 arm64 fix below.

During the independent input sweep, LLVM 23.1.7 on arm64 exposed an
existing O0 AOT error. A 32-bit product that wraps to zero was checked
against byte zero while the generated memory instruction accessed byte
2^32. This could fault before the pending instruction count was
recorded. Revision `d1ed1850c` initially disabled GlobalISel for an
arm64 LLVM 23 target machine at the lowest code generation level.
Revision `6182c0034` restored the normal selector and explicitly
retains the low 32 bits when a memory32 address is formed by a direct
multiply or left shift. The regression now exercises both operations
with instruction counting disabled and enabled. A wrapped store and
load at byte zero succeeds, with ten counted instructions when
counting is enabled. A real out-of-bounds store stops after five.

A focused 18-round O0 comparison found one remaining cost from the
corrected multiply address. With all statistics off, `sum-twice` took
1.499 times as long as the previous revision in the full 16-function
module, and 1.460 times as long in an isolated module. The
`unaligned-branch` result returned to 1.017 in the full module
after narrowing the workaround. With `stats` enabled,
`unaligned-twice` took 1.139 times as long in the full module but
0.998 times as long in an isolated module. The latter difference is
sensitive to function placement. O0 is not the release performance
setting used by the main comparison. Eight O3 universal AOT artifacts
across the full read and six-workload modules matched the earlier
revision byte for byte. Five JIT IR dumps also matched. The O0
`sum-twice` cost is still a regression for that build setting and
remains visible in the local report.

The corrected build passed an independent sweep of 138 functions
and 1,748 inputs across six optimization levels, universal and
native AOT outputs, and interruptible O3. In 24,472 compiled
combinations the four engines agreed on the exit code, exact
instruction count and zero gas. The resulting 64 KiB memory page
also matched byte for byte. The sweep covered scalar loads and
stores of 1, 2, 4 and 8 bytes, signed and unsigned extensions,
fixed addresses, static offsets, misaligned starts, wraparound,
and both loop exit shapes. This is local macOS arm64 evidence.
The existing portability check compiled five affected LLVM and
executor files with the architecture-specific statistics path
disabled. Runtime and performance verification on other CPUs
remains open.

#### Level 3 reference, LazyJIT weight sums and short loops

This local round fixed the comparison settings, tried four changes in
order and added the short loop module. Each comparison below uses
optimization level 3, `--tight-limit` and the original runtime
`eaa304d3f` as the reference, unless it names another revision. The
host is one macOS arm64 machine with LLVM 23.1.7 and a Release build
without LTO. The `environment.json` in each output directory records
the other settings.

| Step | Change | Result |
| --- | --- | --- |
| 1 | Read the memory size once for a loop nest and load the memory base before the bounds check | Not kept. Ascending sorts of 4,096 elements in `stats` stayed at 1.192 on JIT and 1.195 on AOT. LazyJIT moved from 1.758 to 1.663 |
| 2 | Keep a copy of the gas total in a function slot | Not kept. With a checked copy, the load loops with gas took 1.10 to 1.11 times as long on JIT and AOT. An unchecked copy is not safe and gained 1% to 3% in the median |
| 3 | `7619bd17d` lets LazyJIT share the sums of an inner loop | LazyJIT ascending sorts with gas took 0.364 to 0.591 times as long as with `05e27a159` |
| 4 | `012345951` adds the weights with a native function in LazyJIT | LazyJIT short loops with gas took 0.452 to 0.874 times as long as with `7619bd17d`. `split` and `straight` stayed near 0.98 |

The next table gives median warm-call ratios of `012345951` to the
original runtime. The six workloads and the load loops ran 12 rounds of
seven samples. On the compiled engines, the sorts ran eight rounds and
the short loops six rounds of five samples.

| Engine | Six workloads, gas | Six workloads, all | Load loops, gas | Load loops, all | Sorts, gas | Sorts, all | Short loops, gas | Short loops, all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interpreter | 0.717 | 0.780 | 0.730 | 0.773 | 0.752 | 0.799 | 0.698 | 0.765 |
| JIT | 0.685 | 0.806 | 0.411 | 0.392 | 0.734 | 0.727 | 1.160 | 1.191 |
| LazyJIT | 0.528 | 0.661 | 0.471 | 0.496 | 0.576 | 0.850 | 0.817 | 0.804 |
| AOT | 0.698 | 0.805 | 0.412 | 0.415 | 0.692 | 0.710 | 1.154 | 1.230 |

No lower quartile exceeded 1.10 in the 96 cases of the six workloads,
the 72 extra settings, the 96 long loop cases or any interpreter case.
Controls with two copies of the same build flagged none of the 96, 320,
240 and 285 cases, and one of 120 with a shared budget. These cases
crossed the threshold:

- Short loops: 60 of the 114 JIT and AOT cases with gas. LazyJIT had
  four of 95. These were `straight` at 1.184 and `small-arms-16` at
  1.121 with gas, `small-arms-16` at 1.138 with custom weights, and
  `arms-16` at 1.297 in `stats`.
- Sorts: 11 of 240, all in `stats`. LazyJIT took 1.222, 1.442, 1.781
  and 1.831 times as long for 64 to 4,096 ascending elements, and 1.11
  to 1.13 in four other cases. JIT took 1.141 and 1.211 for 1,024 and
  4,096 ascending elements. AOT took 1.218 for 4,096.
- Load loops: one of 320, LazyJIT `sum-twice` in `stats` at 1.121.
- Four workers with one shared budget: three of 120. The LazyJIT sort
  took 1.158 with gas, 1.201 with all channels and 1.164 with custom
  weights. `05e27a159` had the same three cases.
- Four workers with separate budgets: the JIT host case in `stats` at
  1.307. Its ratio in 40 more rounds was 1.244 with a lower quartile of
  1.032. Two copies of the same build gave 1.142 with a lower quartile
  of 1.029, so this harness cannot resolve the case.

Short loop ratios with gas against the original runtime:

| Case | JIT | LazyJIT | AOT |
| --- | ---: | ---: | ---: |
| `skip-1` | 2.056 | 0.861 | 1.991 |
| `skip-2` | 1.523 | 0.712 | 1.501 |
| `skip-16` | 0.439 | 0.278 | 0.483 |
| `take-1` | 1.593 | 0.934 | 1.547 |
| `take-2` | 1.160 | 0.773 | 1.154 |
| `take-16` | 0.692 | 0.637 | 0.651 |
| `arms-1` | 2.745 | 0.941 | 2.743 |
| `arms-2` | 2.515 | 0.910 | 2.384 |
| `arms-16` | 1.316 | 0.782 | 1.319 |
| `small-arms-1` | 1.468 | 1.051 | 1.388 |
| `small-arms-2` | 1.294 | 1.107 | 1.327 |
| `small-arms-16` | 1.603 | 1.121 | 1.611 |
| `small-take-1` | 0.870 | 0.717 | 0.907 |
| `small-take-2` | 0.742 | 0.601 | 0.776 |
| `small-take-16` | 0.644 | 0.482 | 0.643 |
| `early` | 0.800 | 0.694 | 0.791 |
| `exit` | 0.971 | 0.817 | 0.967 |
| `split` | 0.724 | 0.951 | 0.698 |
| `straight` | 0.723 | 1.184 | 0.750 |

Two causes remain in eager JIT and AOT. The weight sums of a loop are
helper calls at its entry, so a callee that leaves the loop early pays
for them in every call. A batch in an `if` or `else` arm also charges
through the out-of-line helper. Two experiments on `012345951` changed
these rules. They are not part of the revision. The table gives JIT
ratios with gas against `012345951`, and the range of each cost with
gas over the four modules.

| Experiment | `skip-1` | `take-1` | `arms-1` | Cases above 1.10 | JIT setup | AOT compile time | AOT bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inline sums in every batch | 0.465 | 0.599 | 0.549 | 13 | 1.185 to 1.357 | 1.064 to 1.235 | 1.028 to 1.111 |
| Also inline checks in nested batches | 0.447 | 0.594 | 0.411 | 26 | 1.209 to 1.412 | 1.054 to 1.322 | 1.070 to 1.145 |

With inline sums, `zero-plain` with all channels took 1.75 to 1.82
times as long on JIT and AOT. The second experiment added `split` with
gas at 1.57 to 1.59. Neither cause is known.

The native sum did not add a first-call cost. On the load loop module
in 16 rounds, the LazyJIT ratios to `7619bd17d` with gas were 0.937 for
setup, 0.984 with the first call and 1.024 with every first call. Two
copies of `7619bd17d` gave 0.984, 1.003 and 1.006.

One pair of LazyJIT load loops moved in opposite directions against
`7619bd17d` with all channels. `zero-twice` took 1.159 times as long and
`zero-plain` 0.787. The machine code of both loops is the same in the
two builds apart from stack offsets. Each loop has two timing modes,
and six builds with the same loop code select them differently.
Environment size, caller stack position, loop alignment and frame
shifts of 8 or 16 bytes did not select the mode. The median of the 16
load loops was 0.995 to 0.998.

The native sum ran on macOS arm64 only. Its half order for big-endian
hosts did not run. A build that swaps the halves passes all gas tests,
because a sum that the budget cannot pay falls back to the exact
charge. The totals stay correct and only the time grows. A build that
drops the carry fails `LoopTailMetering`. A build that skips the last
weight fails four LLVM regression tests. The LLVM, AOT, API, VM,
executor, driver and common test targets passed on `012345951`.

#### Unit costs, code placement and two upper bounds

This local round added `f45c8f962` and ran two probes that are not part
of a revision. The settings are those of the previous subsection.

##### Unit costs in the sum helper

The sum of a sequence is its size while each weight is one. Five
designs ran on the short loops. The table gives median ratios to
`637b721db` with gas.

| Design | JIT | AOT | JIT, custom weights | JIT setup | AOT bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constants in the artifact | 0.864 | 0.824 | Not valid | 0.747 | 0.866 |
| Flag in the context type, read by the helper | 0.788 | 0.889 | 1.030 | 1.055 | 1.083 |
| Flag in the context type, checked at each call | 0.892 | 0.845 | 1.025 | 1.101 | 1.046 |
| Flag in the context type, passed to the helper | 0.780 | 0.830 | 1.024 | 1.025 | 1.017 |
| `f45c8f962`: flag after the context type, passed to the helper | 0.852 | 0.754 | 1.046 | 1.047 | 1.023 |

Two more runs of the last row gave 0.801 and 0.793 on JIT and 0.835 and
0.845 on AOT, so the table does not rank the four run-time designs.
Other results decided:

- Constants give the bound for setup time and size. Such an artifact
  charges the wrong amount after a table is set.
- Each function loads the context type as one value. With the flag in
  that type, LazyJIT cases without gas code moved between 0.70 and
  1.18. With the flag after it they stayed between 0.94 and 1.06.
- A helper that reads the context gave the largest AOT files. LLVM
  passes the context to it by value.

Short loop ratios of `f45c8f962` with gas follow. A ratio to
`637b721db` is the median of three runs, one of them with the two
builds in swapped roles. A ratio to the original runtime is the
geometric mean of two runs.

| Case | JIT, to `637b721db` | AOT, to `637b721db` | JIT, to original | LazyJIT, to original | AOT, to original |
| --- | ---: | ---: | ---: | ---: | ---: |
| `skip-1` | 0.385 | 0.443 | 0.771 | 0.777 | 0.870 |
| `skip-2` | 0.393 | 0.466 | 0.629 | 0.635 | 0.685 |
| `skip-16` | 0.975 | 0.920 | 0.455 | 0.266 | 0.442 |
| `take-1` | 0.478 | 0.542 | 0.757 | 0.783 | 0.797 |
| `take-2` | 0.681 | 0.662 | 0.772 | 0.643 | 0.734 |
| `take-16` | 0.961 | 1.074 | 0.689 | 0.463 | 0.658 |
| `arms-1` | 0.516 | 0.522 | 1.409 | 0.914 | 1.369 |
| `arms-2` | 0.579 | 0.649 | 1.168 | 0.893 | 1.329 |
| `arms-16` | 0.925 | 0.954 | 1.238 | 0.763 | 1.216 |
| `small-arms-1` | 0.728 | 0.712 | 1.528 | 1.058 | 1.099 |
| `small-arms-2` | 0.801 | 0.842 | 1.399 | 1.104 | 1.077 |
| `small-arms-16` | 1.013 | 1.007 | 1.697 | 1.074 | 1.602 |
| `small-take-1` | 0.911 | 1.027 | 0.764 | 0.732 | 0.809 |
| `small-take-2` | 0.856 | 0.944 | 0.646 | 0.602 | 0.656 |
| `small-take-16` | 0.744 | 0.753 | 0.472 | 0.376 | 0.469 |
| `early` | 0.852 | 0.881 | 0.678 | 0.702 | 0.682 |
| `exit` | 0.714 | 0.739 | 0.670 | 0.772 | 0.645 |
| `split` | 0.997 | 1.027 | 0.836 | 0.971 | 0.672 |
| `straight` | 0.995 | 1.008 | 0.708 | 1.127 | 0.684 |

Against `637b721db`:

- The short loop medians with gas were 0.79 to 0.85 on JIT and 0.75 to
  0.85 on AOT over the three runs. With all channels they were 0.79 to
  0.81 and 0.75 to 0.78.
- With unit costs, one short loop case had a lower quartile above 1.10.
  JIT `small-take-1` with all channels took 1.21 to 1.22 in each run
  and 1.10 when it ran alone. Five other builds of the change gave 0.84
  to 0.95 for it, and AOT gave 0.91 to 0.94. The cause is not known.
- With custom weights the helper takes one more branch. The short loop
  medians were 1.04 to 1.05 on JIT and 1.04 to 1.07 on AOT. Six cases
  had a lower quartile above 1.10 in at least one of the three runs.
  AOT `skip-2` had it in two, at 1.10 to 1.13. The medians were 1.03
  for the sorts and 0.99 to 1.00 for the other two sets.
- The six workloads and the sorts had no case above 1.10 in 120 and
  240. The load loops had three in 320, which the next subsection
  covers.
- With gas, JIT setup took 1.014 to 1.068 times as long over the four
  modules. AOT compile time was 0.997 to 1.080 and AOT size 1.009 to
  1.023.
- LazyJIT code is the same in both builds. Its `take` cases and
  `small-take-16` with gas took 0.75 to 0.86 in each run. A build that
  only adds the word to the context gave 0.77 to 0.88 for them.

Against the original runtime:

- The short loop medians with gas were 1.160, 0.817 and 1.154 for JIT,
  LazyJIT and AOT at `012345951`. Two runs of `f45c8f962` gave 0.74 and
  0.79, 0.75 and 0.80, and 0.73 and 0.74.
- 35 and 45 of the 285 short loop cases were above 1.10 in the two
  runs. `012345951` had 64. Custom weights account for 20 and 23. The
  others are `arms` and `small-arms` cases with gas or with all
  channels, and LazyJIT `arms-16` in `stats` at 1.26 and 1.36. A batch
  in an `if` or `else` arm still charges through the out-of-line
  helper.
- None of the 120 cases of the six workloads was above 1.10. Two of
  the 320 load loop cases were. These are the interpreter `zero-branch`
  with all channels off at 1.177 and LazyJIT `sum-twice` in `stats` at
  1.122.
- Nine of the 240 sort cases were above 1.10, all in `stats`.

The LLVM, AOT, API, VM, executor, driver and common test targets passed
on `f45c8f962`. Seven changed builds ran these tests. Six failed at
least one test. They return the size plus one, set the flag for each
budget, read the flag from the first context word, report a state that
is always or never unit, or swap the helper branches. A build that
never sets the flag passed, because it changes only the time.

##### Cases that move without a code change

Single cases moved in three ways although their code was the same.

**From one process to the next.** Two copies of `f45c8f962` differed by
more than 5% in 17 of the 285 short loop cases, 14 of them with gas.
None had a lower quartile above 1.10. For AOT `small-arms-1` with gas,
one copy took 29.6 µs for each call and the other 47.8 µs in each
round. The fast copy was the baseline in one round and the candidate in
five. In 15 more single runs, 13 took 28 to 31 µs and two took 45 to
47 µs. Two runs of `f45c8f962` against the original runtime differed by
more than 10% in 37 of the 285 cases. JIT `small-arms-2` with gas gave
1.09 and 1.80.

**A loop that charges gas.** With all channels, `zero-plain` took 1.300
times as long as with `637b721db` on AOT and 1.159 on JIT. `zero-store`
took 1.428 on JIT and 0.778 on AOT. The AOT loop of `zero-plain` has
the same 16 instructions in both builds, with other registers and at
another address. It loads the gas total, adds to it and stores it once
in each iteration. Over five builds of this round it took 0.59 to
0.85 ns for each iteration. A copy of the loop outside the runtime gave
these times:

| Copy | Time for each iteration |
| --- | --- |
| As compiled, at 16 addresses 4 bytes apart | 0.47 ns and 0.80 ns in turn |
| With one more load of the total before the loop | 0.47 to 0.50 ns at each address |
| With the total in a register | 0.38 to 0.39 ns at seven of eight addresses, 0.44 ns at one |

The two times differ by a factor of 1.7. The inline sum experiment of
the previous subsection gave 1.75 to 1.82 for this loop.

**The interpreter with all channels off.** Four builds with the new
word took 1.12 to 1.16 times as long as `637b721db` on `zero-branch`,
and 1.03 to 1.11 on five other load loops. A build with only the
runtime part of the change gave 1.095 on `zero-branch`. The interpreter
source is the same in all of them, and the link puts the interpreter
496 bytes earlier. The position of the machine stack did not select the
time. Over 18 environment sizes, one iteration took 17.1 to 18.6 ns in
`637b721db` and 20.0 to 21.8 ns in the build with the runtime part.
Padding in the library text did select it. The first pad is before the
interpreter and the second is in the file with the branch helper:

| Load loop | `f45c8f962` to `637b721db` | 496 bytes, to `f45c8f962` | 496 and 52 bytes, to `f45c8f962` | 496 and 52 bytes, to `637b721db` |
| --- | ---: | ---: | ---: | ---: |
| `zero-branch` | 1.137 | 0.921 | 0.940 | 1.017 |
| `byte-branch` | 1.049 | 0.941 | 1.044 | 1.087 |
| `sum-branch` | 1.082 | 0.967 | 0.945 | 0.973 |
| `unaligned-twice` | 1.073 | 0.971 | 0.882 | 0.988 |
| `zero-twice` | 1.022 | 1.006 | 0.957 | 0.964 |

With both pads, 15 of the 16 load loops were within 4% of `637b721db`.
One source at three placements differed by up to 12%. These cases do
not show a cost of the change. A single case needs a second run and a
control with the same source before it counts as a cost.

##### Upper bound without explicit bounds checks

With instruction counting, compiled code checks the bounds of a
memory32 access before the access. A fault in a guard page alone would
lose the pending count. The probe removes these checks and charges each
batch in full. It is correct only while no access is out of bounds. A
real change must recover the pending count in the fault handler.

Sorts of ascending elements in `stats` against the original runtime,
for `f45c8f962` and then for the probe:

| Engine | 64 | 256 | 1,024 | 4,096 |
| --- | --- | --- | --- | --- |
| JIT | 1.010, 0.983 | 1.040, 0.993 | 1.124, 0.997 | 1.206, 0.987 |
| LazyJIT | 1.230, 1.012 | 1.510, 1.090 | 1.769, 1.128 | 1.714, 1.113 |
| AOT | 1.025, 0.975 | 1.042, 1.015 | 1.112, 1.008 | 1.207, 1.021 |

In `stats`, the probe had no sort case above 1.10 against the original
runtime, where `f45c8f962` has nine. The other LazyJIT sorts moved from
1.03 to 1.12 down to 0.99 to 1.07. The medians of the six workloads and
the load loops against `f45c8f962` were 0.99 to 1.01. JIT setup took
0.72 to 0.90 times as long, and AOT files were 0.79 to 0.97 times as
large.

With gas, the probe cannot isolate the checks:

- Gas only: the inner sort loop has no explicit check in `f45c8f962`,
  and the probe did not change its code. The medians were 0.97 to
  1.00, and single cases ran from 0.78 to 1.10.
- All channels: LazyJIT sorts took 0.79 to 0.93 times as long. JIT and
  AOT took 0.83 to 0.99 on the eight ascending cases and 1.09 to 1.24
  on the other 24. The sort of the six workloads took 1.33 and 1.36.
- Load loops: on JIT and AOT the `sum` cases took 0.58 to 0.93, and
  four `zero` cases with gas took 1.47 to 1.52.

The inner sort loop of the probe is the loop of `f45c8f962` without
its two checks, 28 instructions in place of 33. On AOT with 1,024
descending elements, one iteration took 0.24 ns with all channels off,
1.12 ns with gas, 1.15 ns with all channels and 1.39 ns in the probe.
Fewer instructions took more time. The loop loads and stores the gas
total twice in each iteration, so its time follows the two modes above
and not the instruction count.

##### One budget for four workers

A lease lets each worker take a part of the shared budget and charge
it without atomic updates. Separate budgets give its upper bound,
because they need no shared update. The table divides the time of four
workers on one statistics context by the time with one context for
each worker. Each cell is the median of the six workloads and their
range. The runs are those of `012345951` in the previous subsection.

| Profile | Interpreter | JIT | LazyJIT | AOT |
| --- | ---: | ---: | ---: | ---: |
| `off` | 1.0 | 1.0 | 1.0 | 1.0 |
| `stats` | 16.4 (15.0 to 18.8) | 6.2 (1.9 to 23.9) | 4.1 (1.4 to 25.1) | 6.2 (2.1 to 17.2) |
| Gas | 11.4 (5.9 to 13.5) | 15.5 (3.9 to 42.4) | 9.2 (3.4 to 21.2) | 16.1 (3.3 to 39.9) |
| All channels | 16.3 (13.8 to 18.2) | 21.4 (13.2 to 40.5) | 11.4 (8.1 to 27.6) | 18.3 (12.7 to 37.1) |
| Custom weights | 11.9 (6.6 to 14.5) | 15.4 (3.5 to 38.5) | 11.5 (4.0 to 21.3) | 15.1 (3.3 to 39.2) |

The original runtime gives 43.9, 33.0, 9.2 and 33.0 with gas. A lease
can gain at most these factors. The `stats` row shows that a shared
instruction counter has a cost of the same order.

The exclusive charge of compiled code fits a lease. It reads the total
through the gas pointer and the limit from the execution context. The
runtime can set these to a counter of the worker and to the end of its
part. The [leased budget](#a-leased-budget-for-shared-contexts) settled
the three open points:

- A charge can fail while other workers hold unused parts. Smaller
  parts near the limit do not make the limit exact, because a part
  that is out stays above zero. A worker must recall those parts and
  wait for them. Smaller parts make that recall rare.
- A reader of the total subtracts the unused parts under the lock of
  the ledger. It sees the spent total, and no worker gives a part back
  for a read.
- Refunds and direct charges act on the ledger under the same lock. A
  part returns before a host call. A mutable reference to the total
  recalls all parts and stops further ones.

#### A leased budget for shared contexts

This local round added the [ledger](#leased-gas-accounting). It compares
`b8c26cccb` with `f45c8f962`, each from a copy of its build tree. The
settings are those of the two previous subsections.

##### One worker

The table gives the median ratio of `b8c26cccb` to `f45c8f962` for each
set. The load loops and the short loops ran three times, once with the
two builds in the other roles. Their cells are the median of the three
medians. Two copies of `b8c26cccb` gave medians within 0.014 of 1 on
each set.

| Set | Profile | Interpreter | JIT | LazyJIT | AOT |
| --- | --- | ---: | ---: | ---: | ---: |
| Six workloads | `off` | 0.999 | 1.001 | 1.001 | 1.000 |
| Six workloads | `stats` | 0.984 | 0.999 | 1.003 | 1.000 |
| Six workloads | Gas | 1.025 | 0.999 | 0.989 | 0.984 |
| Six workloads | All channels | 0.962 | 0.990 | 0.987 | 0.996 |
| Six workloads | Custom weights | 1.015 | 0.997 | 0.989 | 0.998 |
| Load loops | `off` | 0.987 | 0.999 | 0.999 | 1.000 |
| Load loops | `stats` | 1.004 | 1.005 | 1.001 | 1.000 |
| Load loops | Gas | 0.938 | 1.000 | 0.995 | 1.005 |
| Load loops | All channels | 0.921 | 0.993 | 0.993 | 0.999 |
| Load loops | Custom weights | 1.005 | 1.001 | 0.999 | 1.005 |
| Sorts | `off` | | 0.998 | 1.000 | 1.009 |
| Sorts | `stats` | | 1.002 | 1.010 | 1.008 |
| Sorts | Gas | | 0.983 | 0.999 | 0.996 |
| Sorts | All channels | | 0.991 | 1.003 | 0.979 |
| Sorts | Custom weights | | 0.988 | 0.995 | 0.999 |
| Short loops | `off` | | 1.002 | 1.000 | 1.006 |
| Short loops | `stats` | | 1.001 | 1.003 | 1.000 |
| Short loops | Gas | | 0.958 | 0.869 | 0.929 |
| Short loops | All channels | | 0.985 | 0.867 | 0.989 |
| Short loops | Custom weights | | 0.914 | 0.881 | 0.913 |

The helper of compiled code now repeats the inline check before it
saves a register. Two medians were above the range of the control, both
for the six workloads in the interpreter: 1.025 with gas and 1.015 with
custom weights. Four more runs of that set gave 0.965 to 1.023 and
0.973 to 0.998. Only the host workload was above 1 in each run.

The host workload took 1.07 to 1.11 times as long with gas on the four
engines, and 1.09 to 1.15 with custom weights. Each host call removes
the cell of its caller and enrolls one at the return. One iteration of
the workload took 77 to 106 ns with gas, against 69 to 93 ns for
`f45c8f962`.

Eleven cases had a lower quartile above 1.10 in the first run and a
ratio above 1.10 in both repeats: seven short loops and four load
loops. The six workloads and the sorts had none. The control had one
case with a lower quartile above 1.10, the branch workload on AOT with
gas at 1.14.

- `take-16` and `take-2` with all channels took 1.28 to 1.63 and 1.22
  to 1.33 times as long on JIT. On AOT, `take-2` took 1.21 to 1.33
  times as long, and `take-16` 1.05, 1.37 and 1.42 in the three runs.
  The artifact of `f45c8f962` ran `take-16` in 179 to 189 µs in 18 of
  40 processes, in 226 to 246 µs in 12 and in 298 to 315 µs in ten. On
  the new runtime it gave 16, 19 and five. The artifact of `b8c26cccb`
  took 288 to 299 µs in all 40. At level 2 it took 261 to 277 µs in 15
  of 16 processes, and the old artifact took 225 to 285 µs in nine and
  334 to 376 µs in seven. These are the timing modes
  [above](#cases-that-move-without-a-code-change). The runtime does not
  select them. A helper with a frame took 317 to 337 µs at level 2.
- `small-take-16` took 1.32 to 1.35 times as long with gas and 1.28 to
  1.33 with all channels, on JIT and AOT. On AOT with all channels it
  took 1.4 times as long at levels 1 and 2, and the same time at level
  `s`. The cause is not known.
- AOT `zero-plain` took 1.11 to 1.16 times as long with gas and with
  custom weights, AOT `zero-store` 1.11 to 1.14 with gas, and JIT
  `zero-twice` 1.23 to 1.27 with all channels. Without the register
  names, the functions of `zero-plain` and `zero-twice` differ in the
  two builds only in the argument that the helper no longer takes.

##### Four workers

Four workers each made one call for a sample. The table divides the
time on one statistics context by the time with one context for each
worker, as the [table for `012345951`](#one-budget-for-four-workers)
does. Each cell is the median of the six workloads and their range.

| Profile | Interpreter | JIT | LazyJIT | AOT |
| --- | ---: | ---: | ---: | ---: |
| `off` | 1.0 | 1.0 | 1.0 | 1.0 (0.9 to 1.1) |
| `stats` | 18.1 (15.4 to 19.7) | 6.3 (2.3 to 29.1) | 4.4 (1.4 to 26.4) | 6.1 (2.3 to 21.5) |
| Gas | 1.0 (1.0 to 7.7) | 1.8 (1.4 to 10.7) | 1.6 (1.1 to 9.9) | 1.7 (1.2 to 9.1) |
| All channels | 17.7 (15.9 to 20.7) | 5.3 (2.0 to 37.5) | 4.2 (1.3 to 27.3) | 5.4 (1.7 to 21.8) |
| Custom weights | 1.0 (1.0 to 9.5) | 1.8 (1.3 to 11.1) | 1.6 (1.1 to 9.8) | 1.7 (1.3 to 9.8) |

In the same runs `f45c8f962` gave 12.3, 15.2, 9.5 and 15.9 with gas.
The rows with instruction counting keep the shared counter. The upper
end of each gas range is the host workload.

**Without host calls.** The gas medians were 1.0, 1.5, 1.2 and 1.3.
One budget added 6 to 21 µs to a sample on the compiled engines, and
the time did not grow with the call. A call of 8 to 71 µs thus took
1.1 to 2.6 times as long. With 16 times the iterations the same
workloads took 1.01 to 1.13 times as long, apart from `simd` on
LazyJIT with gas at 1.28. The sort has a fixed size and stayed at 1.16
to 1.39. Without `--tight-limit` the medians of the six workloads were
1.0, 1.5, 1.2 and 1.3 with gas. The first thread of a sample takes the
whole remainder while it is alone. The next threads recall it, and
each thread charges on the ledger until the recall ends. With the
tight limit, the last units of the budget are charged on the ledger
too.

**Host calls.** Each worker made 512 host calls. A call removes the
cell and enrolls one at the return. Each of these two ledger updates
walks the list of cells, and four workers make them at the rate of one
lock. A sample took 568 to 734 µs with gas or custom weights, against
56 to 84 µs with separate budgets. On one budget `f45c8f962` took 189
to 210 µs on the compiled engines and 526 to 547 µs in the interpreter.

A lock whose waiters read the word until it is free was tested while a
host call still kept its cell. A copy of that ledger outside the
runtime ran the host pattern in 74 to 95 µs in place of 155 to 177 µs.
In the runtime the host cells took 0.79 to 1.26 times as long as with
the present lock, 0.93 in the geometric mean of 16 cells. The change
was not kept, and the test was not repeated.

##### Checks

The common, executor, VM, AOT, LLVM, API and driver test targets
passed on `b8c26cccb`, and the six spec test targets passed with the
pinned suite. `StatisticsTest` passed 50 runs, the two fiber tests,
`CostLimit` and `SharedCostLimit` 20 runs, and the gas tests of the
LLVM target with `LazyJITTest` 20 runs. A ThreadSanitizer build of
`StatisticsTest` passed 30 runs without a report.

GCC 13.3.0 built the core library and the common and executor test
targets on x86-64 Linux, under emulation and without LLVM.
`StatisticsTest`, the two fiber tests, `CostLimit` and
`SharedCostLimit` passed 20 runs there. Clang 23.1.7 on macOS compiled
the 30 built source files that the branch changed with the warning set
of the Windows clang-cl job. It reported one error, in macOS-only code
of `eaa304d3f`.

These did not run: MSVC, clang-cl on Windows, GCC with LLVM, the other
test targets on Linux, x86-64 without emulation, a sanitizer build of
the fiber tests and a big-endian target. The fiber tests are compiled
only on macOS and with glibc.

### Regression coverage

| Existing test | What to verify |
| --- | --- |
| [StatisticsTest](../test/common/StatisticsTest.cpp) | Limit copies, overflow, shared charges, concurrent overflow checks, table isolation, the unit cost state and clear |
| [StatisticsTest.Lease](../test/common/StatisticsTest.cpp) | The spent total while a part is out, give back and withdraw, the part size, a recall, a refusal only with no part out, refunds, clear and the exposed total, a limit change with a part out, two cells on one thread, a recall by a thread that holds a part and no new part during a recall |
| [StatisticsTest.LeaseHostCalls](../test/common/StatisticsTest.cpp) | A host call that removes the cell and a return that enrolls it, a refused cost, a charge without a cell, the count of threads while one is in a host function and a part at a host call |
| [ExecutorRegressionTest.CostLimit](../test/executor/ExecutorRegressionTest.cpp) | Both interpreter arms and host charges with all eight flag combinations, host re-entry, a host function without a Wasm frame, a limit change during a host call, Wasm that a thread-local destructor runs and a fault in a host function below compiled code |
| [ExecutorFiberTest.CostLimitOnOneThread](../test/executor/ExecutorFiberTest.cpp) | Interpreter calls at their exact limits that stop in a host function and go on in one thread: the last one first, in turns, the first one first, and two calls of one executor |
| [ExecutorFiberTest.CostLimitAcrossThreads](../test/executor/ExecutorFiberTest.cpp) | An interpreter call at its exact limit that stops in a host function, goes on in a second thread and ends there or in the first one, and a call of a third thread after it |
| [ExecutorRegressionTest.SharedCostLimit](../test/executor/ExecutorRegressionTest.cpp) | Two threads on one limit: a wait in a host function and in `memory.atomic.wait`, direct charges, refunds, reads and clears from a host function, nested host functions, a reader during a loop, and log callbacks that clear, charge, wait or run Wasm |
| [LLVMRegressionTest.BranchMetering](../test/llvm/LLVMRegressionTest.cpp) | Branch targets, custom weights, traps and writes at the boundary across interpreter, JIT and LazyJIT |
| [LLVMRegressionTest.GasBatchMetering](../test/llvm/LLVMRegressionTest.cpp) | Partial debits, overflow, SIMD, writes, loads, conditional branches and branch tables across all four engines |
| [LLVMRegressionTest.LoopTailMetering](../test/llvm/LLVMRegressionTest.cpp) | Entry, multiple back edges, fallthrough, header and body exits with results, leaf calls, write boundaries, concurrent single-batch loops, two charged loops in one function, skipped and repeated nested writes, shared limits, mixed and repeated equal-length calls, partial charges with a nonzero initial total, batches above UINT64_MAX and weighted charges of two workers before the total is exposed across all four engines |
| [LLVMRegressionTest.BudgetHandoff](../test/llvm/LLVMRegressionTest.cpp) | Progress during a compiled loop, a second executor, direct charges and refunds, and a mutable reference retained across a clear |
| [LLVMRegressionTest.CrossEngineMetering](../test/llvm/LLVMRegressionTest.cpp) | One limit across two modules in different engines: direct and indirect calls at the exact limit, four workers at the limit and one unit short, an exception thrown in one engine and caught in the other, and a trap in the callee before an exact next call |
| [LazyJITTest.GasAcrossBatches](../test/llvm/LazyJITTest.cpp) | Distinct weighted prefixes, changed weights on cached code and failed charges with counting on and off at O0 and O3 |
| [LazyJITTest.CompileOnDemand](../test/llvm/LazyJITTest.cpp) | The function that an on-demand compilation calls before it compiles and before it waits for another thread, also while another thread clears the total |
| [LLVMRegressionTest.CountedMemoryLoops](../test/llvm/LLVMRegressionTest.cpp) | Top- and bottom-tested descending scans, scaled indices, fixed stores, early exits, wrapped indices, wide stores, offsets, growth, earlier writes and exact fault counts across all four engines, plus gas exhaustion before a fault and reuse after growth on LazyJIT |
| [LLVMRegressionTest.CountedScaledAddress](../test/llvm/LLVMRegressionTest.cpp) | Wrapped memory32 address in unoptimized arm64 AOT, complete instruction count and a genuine out-of-bounds store |
| [LLVMRegressionTest.LoadPrefixMetering](../test/llvm/LLVMRegressionTest.cpp) | Entry and back-edge faults on either load, conditional exits, direct back edges, skipped high-cost suffixes, write visibility and limits through UINT64_MAX with counting on or off |
| [LLVMRegressionTest.MemoryTrapMetering](../test/llvm/LLVMRegressionTest.cpp) | Atomic alignment, memory bounds and trap counts with gas on or off |
| [LLVMRegressionTest.MeteringRunsWithStatisticsOff](../test/llvm/LLVMRegressionTest.cpp) | One metered native artifact under all eight run-time combinations |
| [LLVMRegressionTest.MeteringCapabilities](../test/llvm/LLVMRegressionTest.cpp) | Native and universal capability combinations, version mismatch, gas refused in a version 4 artifact, separate executors and cross-module calls |
| [APIUnitTest.StatisticsSnapshot](../test/api/APIUnitTest.cpp) | Default callback, opt-out, successful and failed calls, failed start, clear and null contexts |
| [DriverToolTest.Statistics](../test/driver/DriverToolTest.cpp) | One final report on success, start failure and initializer failure, silent when disabled |
| [DriverToolTest.Run](../test/driver/DriverToolTest.cpp) | A lifted core export stops at a limit of three and succeeds at four |

Each change below was applied alone to `b8c26cccb`. The test then
failed, did not end, or ended with a fatal signal.

| Change | Test |
| --- | --- |
| A charge that does not fit fails while another thread holds a part | `Lease`, `LoopTailMetering` |
| `memory.atomic.wait` keeps the part while it waits | `SharedCostLimit` |
| A host call charges on the cell of its caller and keeps it | `SharedCostLimit`, `CostLimitOnOneThread`, `CostLimitAcrossThreads` |
| A charge on the ledger leaves the part of its own cell out | `LeaseHostCalls`, `Lease` |
| A read of the total counts unused parts as spent | `Lease`, `SharedCostLimit` |
| A direct charge loads and stores the total in two steps | `Lease`, `BudgetHandoff` |
| The part size follows the present number of threads | `Lease` |
| A lower limit recalls no part | `Lease` |
| A recall waits for the part of its own thread | `Lease` |
| A cell that gives its part back stays leased | `Lease`, `CrossEngineMetering` |
| A new cell takes a part during a recall or after the total is exposed | `Lease` |
| The executor does not register the logging hook | `SharedCostLimit` |
| LazyJIT keeps the part while it compiles on demand | `CompileOnDemand` |
| LazyJIT keeps the part while it waits for another compilation | `CompileOnDemand` |
| The cells of a thread are in a `thread_local` container | `CostLimit` |
| A removed cell still counts as a thread | `LeaseHostCalls`, `Lease` |
| A host call leaves the cell in the list of the budget | `LeaseHostCalls`, `CostLimit` |
| A refused host cost removes the cell | `LeaseHostCalls`, `CostLimit` |
| A host call leaves the cell on the stack of its thread | `CostLimit`, `CostLimitOnOneThread` |
| The interpreter keeps its cell after a call | `CostLimitAcrossThreads` |
| The landing after a fault in a host function only gives the part back | `CostLimit` |

One more change passed each test: the landing after a fault in a host
function takes no new cell. The scope of that activation then
withdraws the cell of an outer activation, if one is still on the
thread. No test reaches that state.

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

A local sweep of 118 functions compared descending memory scans, including
unaligned starts, non-power-of-two steps, large offsets, alternate
addresses and changes to the index. The sweep used universal AOT at
optimization levels 0, 3 and z and native AOT at 2 and at 3 with interrupt
polling. In 8,880 four-engine comparisons, status, attempted count and
all 65,536 bytes of memory matched. Gas remained disabled.

The build without LLVM also enforced the limit for all six tested files.
A C11 caller read time-only snapshots with logging enabled and disabled
in both builds.
The macOS library retained 742 exported symbols and added the three C
functions above.

A further 320 combinations paired the previous and current compilers
and runtimes with native and universal output, four sets of compiled
options and four runtime profiles. The runs covered limits 0, 4, 5 and 6
when gas was active. All 114 compiled selections, 186 interpreter
selections and 20 native version rejections matched expectations.

A countdown with three iterations and a total cost of 20 tested every
pair of compilers and runtimes from `f6f7e1f34`, `67fdb29a0` and
`c008f6f2b`. The matrix covered both artifact formats, all four sets of
compiler flags, all four runtime profiles and every limit from zero to
20 when gas was enabled. All 3,168 outcomes matched the expected return
status, enabled counters and version checks. There were 978 compiled
executions, 2,014 interpreter executions and 176 native rejections.
A further sweep compared 48,264 budget outcomes across four engines.
It included single-batch loops of one, three and 16 iterations. The 120
AOT configurations covered five modules, six optimization levels, two
artifact formats and both interruptibility settings.

Two concurrency tests passed 50 consecutive repetitions. A second executor
had to signal a spinning Wasm loop through shared memory. Direct debits,
refunds and a retained atomic reference were also exercised during
execution. The host re-entry test passed on the interpreter, JIT and
LazyJIT at both the exact limit and one unit below it. Another local
test made a host function spawn a thread, invoke a second export on the
same executor from that thread and wait for its return. All four engines
completed 50 pairs of calls. Each outer call succeeded with 14 units
and failed at the final `end` with 13 units.

A local test used four executors with one statistics context. Each group
ran version 4 AOT, version 5 AOT, the interpreter and either JIT or
LazyJIT concurrently. It exercised native and universal artifacts and
changed all opcode weights between groups. Each worker ran a countdown
with 4,096 iterations. The 600 exact-budget groups, including 200 with
zero weights and zero limit, all succeeded. Each of the 400 groups one
unit short had exactly one failure. All 1,000 totals and instruction
counts matched the reference.

### Further evaluation

- Preserve the disabled interpreter path from
  [#5400](https://github.com/WasmEdge/WasmEdge/pull/5400).
  Measure LazyJIT startup for modules with unused exports and different
  entry points. Repeat on native Linux x86-64 before generalizing the
  arm64 results.
- Choose how eager JIT and AOT charge batches in `if` or `else` arms
  and sums with custom weights. Inline sums and inline checks in nested
  batches help both. They cost setup time and artifact size. The cause
  of the `split` cost is not known.
- Find what selects the two timing modes of a loop that charges gas.
  One more load of the total before the loop removed the slow mode in
  a copy of `zero-plain`. A total in a register was faster in each
  mode. An earlier copy of the total in a function slot did not gain.
  Since the [leased budget](#a-leased-budget-for-shared-contexts),
  `take-16` takes the slow time in each process at level 3, and
  `take-2` and `small-take-16` take 1.2 to 1.4 times as long.
- Decide whether the fault handler recovers the pending instruction
  count. Compiled code then needs no explicit bounds check with
  instruction counting. The handler needs a map from the fault address
  to that count on each platform.
- Decide whether the compiled engines support a call that goes on out
  of order or in another thread after it waited in a host function, as
  the fibers of the Rust SDK do. They keep the executor, the stack and
  the execution context in thread-local variables. The interpreter
  writes the stack trace of a failure to a thread-local buffer too. The
  gas cells support such a call in the interpreter.
- Decide how a host call leaves the ledger. Each host call removes the
  cell of its caller and enrolls one at the return. Each of the two
  updates takes the lock and walks the list of cells to count the
  threads. With one worker a host call takes 7 to 15 ns more than in
  `f45c8f962`. Four workers with many host calls on one budget run at
  the rate of the ledger lock. They take 2.8 to 3.3 times as long as
  with `f45c8f962` on the compiled engines, and 1.2 to 1.4 times in the
  interpreter. A count of cells in place of threads would remove the
  walks. A lock whose waiters read before the exchange gave no clear
  gain in the runtime while a host call kept its cell.
- Give each thread its own instruction counter through the list of
  cells. `stats` and all channels keep the cost of the shared counter.
- Let the number of threads that sizes a part go down when threads
  leave. It stays at its highest value until `clear()`, and the first
  thread after a `clear()` takes the whole remainder until a second
  thread recalls it.
- Give the part back before the default logger writes, and before a
  sink that is installed directly with spdlog writes. Only the logging
  callback of WasmEdge does so, and a directly added sink that recalls
  with its lock held can stop two threads. A logging callback that runs
  Wasm on the same statistics context holds the part of that call until
  it returns.
- Check whether an embedder keeps the reference of `getTotalCostRef`
  during execution. Each charge is then a runtime call under the lock.
- Decide whether an artifact can fix unit costs at compile time. The
  runtime must then refuse a custom table for that artifact.
- Find the LazyJIT cost of the sort with four workers on one shared
  budget against the original runtime.
- Check which fixed-cost body checks benefit from a precomputed
  threshold on native Linux x86-64. Compare instruction scheduling,
  spill slots, JIT setup and execution on the same input. Keep the
  three 64-bit boundary cases and recheck shared budgets separately.
- Recheck constant-address reads and stores on more arm64 hosts.
  Vary module order and function placement. Keep the 128-bit sum
  and exact partial debit when comparing code generation strategies.
- Measure a recall under different levels of CPU load and
  oversubscription. A recall waits while a holder is descheduled, and
  while a holder is in a runtime call other than a host call or
  `memory.atomic.wait`, at most one bulk operation. Keep host re-entry
  in the concurrency tests.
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
| Gas ownership | [Ledger rules](#leased-gas-accounting), [binary compatibility](#aot-compatibility) | Reproduce with one and four workers. Record the AOT binary version, shared context, exact limit, accepted total and attempted count. |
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
