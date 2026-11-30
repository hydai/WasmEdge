# General Python embedding API

The SDK exposes Python objects and operations for the general capabilities
of the WasmEdge C API. Native functions, pointers, deletion operations and
the adapter ABI are private. The baseline is the WasmEdge 0.18.1 release
bundled in the platform wheels.

## Implementation status

| Available in this branch | Public interface |
| --- | --- |
| Parse, validate, serialize and inspect core modules | `Store.module_from_file`, `module_from_bytes`, `validate`, `Module.serialize`, `imports`, `exports` |
| Instantiate, register and call | `Store.instantiate`, `Store[name]`, `Instance.exports`, `Function.type`, typed calls with zero, one or multiple results |
| Define Python imports | `Store.host_module`, `HostModule.function`, `Store.register` with an optional alias, callback-scoped `Caller.memory` |
| Define state imported by guests | `HostModule.add_memory`, `add_global` and `add_table` with existing Python type descriptors |
| Register WASI and GGUF imports | `Store.register_wasi`, `WasiInstance.exit_code`, `Store.register_wasi_nn` with per-store model aliases |
| Exchange values | Signed integers, floats, 16-byte `v128`, copying memory access, mutable globals, nullable `funcref` table elements, tag reflection |
| Configure and measure execution | Frozen `Config`, core `Proposal` overrides, maximum memory pages, cumulative cost limit and immutable `Store.statistics` snapshots |

The [usage examples](README.md) and installed-wheel integration tests
exercise this surface. Reference-valued function parameters/results,
indexed reference types, shared and 64-bit host definitions, general
plugin registration, AOT compilation and native async are follow-on work.
Use `run_wasi` to run a command in a fresh VM, or explicitly register
WASI and WASI-NN alongside application-defined imports in a store.

## Calling a guest and defining a host import

A Python application can load a module once, look up a typed
export and invoke it repeatedly. Creating a second instance must preserve
the first instance's state and function handles. The test guest
uses Fibonacci base cases 0 and 1.

```python
from wasmedge import Store

with Store() as store:
    module = store.module_from_file("fib.wasm")
    first = store.instantiate(module)
    fib = first.exports["fib"]
    second = store.instantiate(module)
    assert fib(10) == second.exports["fib"](10) == 55
```

A host import has an explicit Wasm signature. The same Python `int` can be
an `i32` or an `i64`. The guest in this example imports `env.add` and exports
`double`, which invokes the imported function on two copies of its input.

```python
from wasmedge import Store, ValType

with Store() as store:
    env = store.host_module("env")

    @env.function("add", params=(ValType.I32, ValType.I32), results=(ValType.I32,))
    def add(left: int, right: int) -> int:
        return left + right

    store.register(env)
    module = store.module_from_file("uses_add.wasm")
    assert store.instantiate(module).exports["double"](21) == 42
```

`store.module_from_bytes(data)` is the in-memory counterpart. Both constructors
parse and produce a reusable `Module`. `store.validate(module)` is available
for applications that need validation diagnostics before instantiation.
`instantiate` validates using the store's configuration and returns an
independent `Instance`. A named instantiation also registers the instance for
subsequent guest imports through `store.instantiate(module, name="math")`.
`store.register(env, name="alias")` sets the import alias. Store
lookups and registration conflicts follow the runtime's name rules.
`instance.exports` resolves names lazily and raises `KeyError` for a missing
export. `module.imports` and `module.exports` describe the names, extern kinds
and types before instantiation. `function.type.params` and
`function.type.results` describe the invocation contract. These descriptors
are immutable Python snapshots. Encode Wasm names with UTF-8 and explicit
lengths, including embedded NUL.

## Native mapping and lifetime

| Python object or operation | Public WasmEdge 0.18.1 counterpart | Lifetime |
| --- | --- | --- |
| `Store(config=...)` | Store, Executor, optional Statistics and configuration | Python ownership root. Freeze a copy of configuration at construction. Keep statistics alive through executor destruction. |
| `module_from_file` / `module_from_bytes` / `validate` | LoaderParseFromFile/Bytes, ASTModule, ValidatorValidate | Own the AST. The source bytes need only survive parsing. Cache successful validation for this configuration. |
| `instantiate(module, name=...)` | ExecutorInstantiate for anonymous instances, ExecutorRegister for named ones | Own the instance returned on success. Resolve imports against this store. Handle a trap or termination from a Wasm start section before publishing an instance. |
| `host_module` / `register` | ModuleInstanceCreate, FunctionInstanceCreateBinding, ModuleInstanceAddFunction, ExecutorRegisterImport/WithAlias | A successful add transfers the function to the module. Registration freezes its exports in Python. The runtime also finalizes the module on its first host-function call. Pin providers and callbacks for every dependent instance. |
| `instance.exports[name]` / `function(*args)` | ModuleInstanceFind*, FunctionInstanceGetFunctionType, ExecutorInvoke | Exports borrow their instance and keep the ownership root reachable. Allocate output space using the signature's exact result count. |
| `memory.read(offset, length)` / `write(offset, data)` / `grow(pages)` | MemoryInstanceGetData/SetData/GrowPage | Copy bytes across the boundary. Check the memory range and Python allocation size before allocating. A completed read is a stable snapshot after guest growth. |

Host module export names share one namespace across functions, memories,
tables and globals. A successful native add transfers ownership to the host
module. Python exposes borrowed views and retains callback registrations until
the store closes. Finish defining exports before registration or the first
call to one of the module's host functions. Its memory, mutable globals and
table entries can still change through guest or host
operations. A function assigned to a table must belong to the same store.

The WasmEdge 0.18.1 host memory constructor takes a descriptor independent
of the executor configuration. For wasm32 memories the binding narrows the
declared maximum when necessary to enforce `Config.max_memory_pages` in both
host and guest calls. A minimum above that cap is rejected before allocation.
The returned Python view reflects the effective native type used by the linker.

The native Store registers names and borrows the registered instances. The
Python Store retains the resources it promises to keep usable. In the first
design, one store is the lifetime boundary for its modules, instances,
registrations and borrowed exports. Explicit `close()` is idempotent and
invalidates all children. Subsequent operations on them raise a closed-handle
error before entering C. A live export keeps its store alive across Python
garbage collection. Closing the store releases consumers before providers,
and the executor before statistics. Failed duplicate registration preserves
the existing name and its live exports. Registration or instantiation failure
releases partially owned resources exactly once. Cross-store registration
and use of handles are rejected. Explicit per-instance disposal and provider
replacement require dependency-aware ownership if exposed later.

This choice bounds resource retention by the store's lifetime. Applications
that create short-lived independent workloads can give each workload its own
store. Wasm start sections execute during instantiation. A module can run a
start section even if it has no exported `_start`. When a start section
terminates, check the native result and output pointer separately.
`ResultOK` accepts termination. General instantiation must only return an
`Instance` for a successfully created native instance. An early exit should
be reported as a distinct termination outcome. The existing command runner
continues to report guest exit status through `RunResult`.

[Store and executor contracts](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/include/api/wasmedge/wasmedge_execution.h#L143-L325)
· [Module and host-function contracts](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/include/api/wasmedge/wasmedge_instance.h)
· [Core start-section execution](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/lib/executor/instantiate/module.cpp#L142-L165)
· [Two-result C API test](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/test/api/APIUnitTest.cpp#L1873-L1892)

## Values, results and exceptions

| Wasm signature | Python contract |
| --- | --- |
| `i32`, `i64` | Accept an integer in the signed range for the width, reject overflow with `OverflowError`, return a signed Python `int`. This is a Python conversion policy for signless Wasm integer bits. Specify an explicit bit-pattern form before adding unsigned convenience conversions. |
| `f32`, `f64` | Accept Python floats and integers convertible to float. Round `f32` at the native boundary and return Python `float`. Cover infinities, NaN and signed zero. |
| Zero, one, multiple results | Return `None`, the single value, or an ordered tuple of values. Host callback results follow the same arity and conversion rules. Type or arity mismatch raises `TypeError`. |
| `v128` | Accept a buffer containing exactly 16 bytes and return immutable bytes in Wasm byte order. |
| Function and external references | Function signatures with reference parameters/results raise `NotImplementedError` before invocation. Nullable `funcref` table elements are represented by a same-store `Function` or `None`. |

Preserve the existing `WasmEdgeError` base class and native category, code and
operation for runtime failures. Reserve normal Python errors for bad arguments
and missing exports. A Python host exception should return to the initiating
Python call with its original traceback, including when a start section calls
an import during instantiation. A guest-generated trap remains distinguishable
from a Python exception. A failed call must leave the next invocation usable.

For example, `instance.exports["divide_pair"](9, 4)` could return `(2, 1)`
for a guest that exports the quotient and remainder as two `i32` results.
A memory export supports `memory.read(offset, length)` and
`memory.write(offset, data)`. A numeric or vector global exposes
`global_.value` subject to Wasm mutability. Tables expose indexed access,
size and growth for nullable function references. An `externref`
design must retain the referenced Python object while guest globals, tables
or calls can reach it, including after Python garbage collection.

## Adapter, callbacks and concurrency

The current private `ctypes` declarations suffice for the command runner.
General invocation crosses additional ABI boundaries. `WasmEdge_Value`
contains a platform-dependent 128-bit payload and the generation/accessor
functions pass structures by value. The native callback returns a
`WasmEdge_Result` structure. Compile a small private C adapter against the
exact shipped headers. It allocates aligned native value arrays, calls the
public value constructors/accessors, and implements the native callback for
`FunctionInstanceCreateBinding`. Its Python-facing ABI uses opaque handles,
fixed-width scalar slots, explicit lengths and output pointers.

The base wheel owns this adapter and links it to the same packaged runtime
used by the runner. The CUDA add-on continues to supply its plugin. Build
the adapter once per supported platform in release CI. Avoid a dependency on
`Python.h` or libpython so the base wheel can retain its `py3-none` platform
tag. Verify the shared-library dependencies, foreign struct calling conventions
and calls in an installed wheel on each platform. Include the adapter source
and matching header provenance for source builds. WASI and WASI-NN imports are opt-in for a
general store. The SDK duplicates stream descriptors for the store's lifetime
and tears down a partially initialized WASI module on registration failure.
The runner and store both hold the same process lock while selecting the NN
plugin, setting model preloads, constructing the VM or plugin module, and
clearing the preload list. Guest execution proceeds outside this lock.

Installed-wheel tests round-trip numeric arguments, vectors and multiple
results through `ExecutorInvoke` and a host callback on Linux x86_64 and
macOS arm64. The callback uses its native argument and result counts. The
adapter allocates and frees the value arrays within the native call.

A registration owns its Python callable, the `ctypes` callback thunk and
its native registration data. A calling frame offered to a callback that
requests it is valid only during that callback; frame-derived memory handles
expire with it. A native trampoline initializes an output status to failure
before entering Python. Validate and convert **all** results before marking
success. Catch Python exceptions, including conversion failures, inside the
callback and preserve the first exception in the active operation. Return a
native user error, then re-raise the Python exception when the outer C call
returns. Release that operation's saved exception and traceback.

Start with synchronous invocation and one active native operation per store.
Protect the transition into and out of the active state. Release the state
lock before calling native code or user Python. Concurrent calls, same-store
reentry and `close()` during an active call return a busy error. Frame-local
memory access from the callback uses the active operation. Distinct stores
can execute concurrently. Track callback errors on the owning operation because
callbacks entered from a native thread can receive a fresh Python thread
state. Native async, free-threaded CPython and subinterpreters need separate
lifecycle tests before they become supported combinations.

[Value layout](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/include/api/wasmedge/wasmedge_value.h#L22-L36)
· [Language binding trampoline](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/include/api/wasmedge/wasmedge_instance.h#L604-L684)
· [CPython callbacks](https://docs.python.org/3.15/library/ctypes.html#callback-functions)
· [Wheel tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/)

## Coverage and implementation order

The reference is the runtime in the wheels, **WasmEdge 0.18.1**. Its headers
declare 302 distinct `WasmEdge_*` functions, including conditional and
deprecated APIs. The SDK at `dc50785a6` declares 30 of those privately and
exposes four Python names. The counts describe the starting point. Coverage
of a capability requires a documented Python operation and an installed-wheel
test. The source checkout already has newer APIs, including the WAT toggle
and explicit table and memory instance limits; record them against the first
runtime release that ships them.

| C API family | Implemented | Follow-on work |
| --- | --- | --- |
| Version, strings/bytes, result codes and values | Length-aware names and buffers, scalar and vector conversion, native error details | Runtime version queries and reference-valued function calls |
| Loader, AST, validator and types | File and in-memory parsing, validation, serialization, immutable descriptors including limits and tag signatures | More detailed reference type descriptors |
| Executor, store, VM and module instances | Reusable instances, registration and lookup by name, typed calls, explicit WASI Preview 1 and WASI-NN imports, VM-based command runner | Additional host integrations |
| Host functions and calling frames | Typed Python imports, alias registration, callback-scoped memory and host-defined memories, globals and nullable funcref tables | Host-defined tags require runtime C API support |
| Externs and instance access | Copying memory I/O and growth, numeric and vector globals, nullable funcref table access and growth, tag reflection | Typed function references and Python-owned externrefs |
| Configuration, statistics, logging and plugins | Core proposal overrides, maximum memory pages, execution statistics and cumulative cost limits | Logger, plugin discovery, generic plugin modules and remaining engine options |
| Compiler, run modes and native async | Synchronous execution | AOT, additional modes, awaitable calls with cancellation and explicit ownership |
| Specialized surfaces | Tracked separately | Experimental hooks, native plugin authoring, CLI/RPC drivers, platform utilities, Component Model and standardized `wasm_*` C API |

[0.18.1 public headers](https://github.com/WasmEdge/WasmEdge/tree/0.18.1/include/api/wasmedge)
· [0.18.1 export allowlist](https://github.com/WasmEdge/WasmEdge/blob/0.18.1/.github/scripts/whitelist.symbols)
· [#633 VM tests](https://github.com/SAtacker/WasmEdge/blob/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/tests/test_vm.py#L26-L56)
· [#633 host tests](https://github.com/SAtacker/WasmEdge/blob/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/tests/test_host.py#L114-L131)

### Milestone acceptance

1. **Guest invocation.** Install a platform wheel, load `fib` from both a
   file and bytes, instantiate twice and retain the first function handle.
   Use an exported mutable counter to prove instance independence.
   Verify mixed numeric types, zero/one/multiple results, input overflow,
   missing export, parse/validation/link failures and traps. Run a second
   successful call after a trap. Exercise guest start-section termination
   without producing a phantom instance.
2. **Python imports.** Run the `env.add` guest. Drop the user's reference
   to the callable and force GC before invoking. Test a callback from a start
   section, a wrong result count, a raised exception with its traceback,
   callback-time close/reentry, and two stores failing concurrently with
   distinct exceptions. Exercise failure to register a duplicate name.
3. **State and capabilities.** Verify exact-end empty memory reads, bounds
   checks, host writes visible to the guest, growth through Wasm, and earlier
   byte snapshots after growth. Cover immutable globals, nullable funcref
   tables, provider/consumer lifetimes, tag signatures and proposal settings.
   Check cost limits both during initialization and during a function call.
   Later slices add plugin, AOT and async cancellation tests.

Run the existing Preview 1, model isolation and CPU/Metal/CUDA acceptance
paths as their hardware becomes available. The design review checked 18
representative native entry points in both existing base wheels, including
`ExecutorInvoke`, `FunctionInstanceCreateBinding` and `MemoryInstanceGetData`.
This establishes symbol availability. The installed-wheel tests in this branch cover the
three milestones above.
