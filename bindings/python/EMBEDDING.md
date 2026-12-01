# General Python embedding

The platform wheel includes the stable WasmEdge 0.18.1 core embedding
capabilities. Use `run_wasi` for a Preview 1 command, `Store` to link modules
and share imports, and `open_vm` to select the executor for an invocation.
`open_module` also loads an active guest and exposes its typed exports.
The C functions, native handles, value layout and deletion order are private.
See the [installation and GGUF examples](README.md) and the
[pinned C API](https://github.com/WasmEdge/WasmEdge/tree/0.18.1/include/api/wasmedge).

| Capability | Python interface |
| --- | --- |
| Runtime information and diagnostics | `runtime_version`, `get_log_level`, `set_log_level`, `capture_logs`, `ResultCode`, `WasmEdgeError` |
| Loading, validation and reflection | `Store.module_from_file`, `module_from_bytes`, `validate`, `Module.serialize`, `imports`, `exports` |
| Linking and execution | `Store.instantiate`, `register`, `unregister`, `modules`, `Instance.name`, `Instance.exports`, `Function.type`, `VM.instantiate`, `VM.registered_function`, `VM.bind_function` |
| Host functions, state and value types | `HostModule.function`, `add_memory`, `add_global`, `add_table`, `Caller`, `FuncType`, `ValType`, extern type descriptors |
| WASI and native plugin modules | `register_wasi`, `WasiInstance`, `register_wasi_nn`, `plugins`, `load_plugins`, `register_plugin` |
| Configuration and metering | `Config`, `WasmStandard`, `Proposal`, `instruction_costs`, `Statistics` |
| Compilation and execution modes | `compile_file`, `compile_bytes`, `compiler_available`, `RunMode`, `OptimizationLevel`, `OutputFormat` |
| Native async and cancellation | `Function.call_async`, `VM.run_async`, `Store.run_async`, `run_wasi_async`, `AsyncCall`, `await`, `wait`, `result`, `cancel` |

## Link a guest to Python

This example uses the guest in `tests/fixtures/host-call.wasm`. It imports
`env.add` and exports `double`. A host function declares its exact Wasm
signature. The optional `cost` is charged when cost measurement is enabled.

```python
from wasmedge import Store, ValType

def add_imports(store: Store) -> None:
    env = store.host_module("calculator", data={"calls": 0})

    @env.function(
        "add", params=(ValType.I32, ValType.I32), results=(ValType.I32,),
        with_caller=True, cost=3,
    )
    def add(caller, left, right):
        env.data["calls"] += 1
        return left + right

    store.register(env, name="env")

with Store() as store:
    add_imports(store)
    module = store.module_from_file("tests/fixtures/host-call.wasm")
    assert module.imports[0].name == "add"
    guest = store.instantiate(module, name="guest")
    assert guest.exports["double"](21) == 42
    assert store["env"].data["calls"] == 1
```

A parsed module can be validated, serialized and instantiated repeatedly.
Each instance has its own guest-defined state. `module.imports` and
`module.exports` describe extern kinds and types. `instance.exports` is a
name-to-handle mapping. Wasm names are length-aware UTF-8 strings.

You can parse a module once and give it to several stores or VMs, even
after closing the parsing store. Each destination uses its own imports
and limits. Use the same effective Wasm proposals and loader mode in the
destinations. Interpreter-parsed modules can also be opened with eager JIT.
To change the parsing policy, load the original Wasm bytes with that policy.

```python
from wasmedge import Store, open_module

with Store() as parser:
    module = parser.module_from_file("fib.wasm")

with Store() as worker:
    assert worker.instantiate(module).exports["fib"](10) == 55
with open_module(module) as guest:
    assert guest.exports["fib"](8) == 21
```

`caller.store` identifies the store executing the call. `caller.module_name` and
`caller.export_names` describe the calling module, which can be the host
module itself when Python calls a host function directly. Use
`caller.exports[name]` to look up a named export or `caller.memory(index)`
to access a linear memory by index. The frame and the memories, globals,
tables and tags borrowed through it expire on callback return and are
accessible only on its thread. Function references obtained through the
frame live with the store. A host callback can inspect a function's `type` and
call it synchronously, for example `caller.exports["transform"](value)`.
A function saved earlier from the same store also works. The nested call uses
the executor of the active calling frame, including when an async invocation
entered the callback. Use `other_vm.bind_function(function)` or
`other_vm.registered_function(module, name)` to select that VM explicitly
inside a callback. A Python exception from a nested host function reaches
the Python caller with its original traceback and can be handled there.

To report an application-specific native error, raise
`HostError(code, message)` from a host function. For example, a storage
callback can raise `HostError(17, "record is read-only")`. The native
caller receives user-error category 1 and code 17, and a Python caller
can catch the original `HostError` from a synchronous call, `await`, or
`result()`. Codes range from 0 through `0xffffff`. The user-error category
makes zero an error as well. Successful callbacks return their Wasm values.

A callback can request a normal early stop with `raise HostTermination()`.
This sends WasmEdge's native termination status (WASM category, code 1) and
ends the current invocation without producing Wasm return values. Python
embedding callers observe `WasmTerminationError` on a synchronous call,
through `await` or `result()`, or when a start section terminates. The host
signal does not assign a WASI process exit code.

For example, a host function that recognizes the end of a work queue can
stop guest execution even when the guest expects it to return an integer.

```python
from wasmedge import HostError, HostTermination, ValType

def install_queue(host, items):
    @host.function("next", results=(ValType.I32,))
    def next_item():
        if not items:
            raise HostTermination()
        return items.pop()

    @host.function("unreachable")
    def unreachable():
        raise HostError.from_wasm(0x040A, "unreachable instruction")
```

Use `HostError.from_wasm(code, message)` when the host implements a
documented 0.18.1 runtime failure. It sends WASM category 0 and preserves
the Python exception. Success, normal termination and the executor's
pending Wasm exception marker have separate semantics. Application-defined
codes belong to `HostError(code, message)`.

## Registration and ownership

A store retains its native instances, modules, callbacks and references.
Borrowed exports keep their store reachable. Closing a store invalidates
handles obtained from it. Use `store.modules` for a snapshot of import
names and `store.unregister("alias")` to free a name for future linking.
Existing guests keep their provider. A failed duplicate registration
preserves the current binding. Define host exports before registration or
the first call to a host function.

Use `destination.register(instance, name="alias")` to share a live
provider between stores. Each registry has its own import names. Both
registries see writes to the same exported memory, global and table.
Get handles from `destination["alias"]` for use after the source store
closes. The linked stores retain their underlying resources until the
last store closes, including after removing an alias. A new instantiation
of the same parsed `Module` creates fresh guest state.

Registration, linking, memory views and direct Python changes to guest
state need exclusive access across linked stores. Function invocation
through VMs can overlap. Synchronize access to shared mutable state in
guest code and Python callbacks. Close a store after its own calls and
borrowed memory views have finished. An idle peer can close independently.

A Wasm start section executes during instantiation. A trap can leave a
function or external reference in a host table, global or Python callback.
The store keeps the native instance backing that reference alive across
subsequent instantiations, including subsequent failures. It publishes a
named instance only after successful instantiation. An explicit WASI exit
during instantiation or a function call raises `WasmTerminationError` and
updates the corresponding `WasiInstance.exit_code`.

## Values and host state

| Wasm value | Python representation |
| --- | --- |
| `i32`, `i64` | Signed Python integer in range. Out-of-range arguments raise `OverflowError`. |
| `f32`, `f64` | Python float, with rounding to the Wasm width. |
| `v128` | A 16-byte input buffer and immutable bytes on return. |
| Nullable `funcref` | A function from this store or a linked open store, or `None`. |
| Nullable `externref` | A Python object, an `ExternRef` returned by native code in this store or a linked open store, or `None`. |

Zero results return `None`, one result returns its value and multiple results
return a tuple in declaration order. These conversions also apply to host
callbacks. For Python-owned external references, passing an object through
Wasm preserves its Python identity. The linked stores keep a strong reference until
the last one closes, including after the guest overwrites a table slot or global. An
externalized guest GC object can make an opaque round trip through a global,
table or host callback. When a guest function directly returns such an object,
0.18.1 can erase its dynamic GC type before Python receives the value.
A later guest cast or type test can therefore fail on that return path.

```python
from wasmedge import GlobalType, Limits, MemoryType, Store, TableType, ValType

with Store() as store:
    state = store.host_module("state")
    memory = state.add_memory("bytes", MemoryType(Limits(1, 3)))
    counter = state.add_global("count", GlobalType(ValType.I32, mutable=True), 0)
    item = {"id": 7}
    objects = state.add_table("items", TableType(ValType.EXTERNREF, Limits(2, 4)))
    objects[0] = item
    assert objects[0] is item
    with memory.view(8, 3) as data:
        data[:] = b"abc"
    assert memory.read(8, 3) == b"abc"
    store.register(state)
```

`memory.read()` returns a copy. `memory.view(offset, length)` gives Python a
live, writable `memoryview` over guest bytes. Pass `readonly=True` for a
read-only view. The buffer owner keeps the store alive and holds exclusive
access until all views, slices, buffer consumers and references to the
exporter have been released. If an object retained by the store keeps a view
(for example in `HostModule.data`), release it explicitly. Leave the `with` block and release any derived
views before calling the guest, growing memory or closing the store.
During host callbacks, use `caller.memory().read()` and `write()` so guest
execution can resume as soon as the callback returns.

Sizes and growth use 64 KiB pages for memory and element counts for tables.
`grow` returns the prior size. Tables support nullable function and external
references and accept an `initial` value at creation. Global writes respect
Wasm mutability. Exported tags expose their signatures.

A shared memory requires an explicit maximum, as in `Limits(1, 2, shared=True)`. Set
`is_64_bit=True` for a 64-bit memory or table descriptor. Enable the relevant
guest proposals when needed. The SDK caps host-defined memories, including memory64, at 65,536 pages
to match the 0.18.1 allocator on the wheel platforms. A lower `Config.max_memory_pages`
restricts host and guest growth and is reflected in host memory limits.
Shared tables are unsupported. The 0.18.1 C API exposes tag reflection
without host tag construction. Indexed and other GC reference types can be
reflected as `ValType.REF` or `REF_NULL`. Python calls and host definitions
requiring these types raise `NotImplementedError` before execution.

## WASI and plugins

`register_wasi` accepts the full `argv`, environment, directory mappings
and standard streams. `Preopen(path, read_only=True)` grants read-only
guest rights. The store retains duplicates of the supplied stream
descriptors. Use `wasi.duplicate_fd(guest_fd)` to obtain a caller-owned
POSIX descriptor and close it with `os.close` when finished.

```python
from wasmedge import Preopen, Store

with Store() as store:
    first = store.register_wasi(argv=["first"], preopens={"assets": Preopen(".", read_only=True)})
    store.unregister("wasi_snapshot_preview1")
    second = store.register_wasi(argv=["second"])
```

Register the new WASI instance before linking the next guest. Already
instantiated guests keep their original environment, exit status and open
files. This allows separate configurations without changing a live guest's
descriptor table. `register_wasi_nn(models=[...], accelerator=...)` supplies
the packaged GGML module with its own aliases. See the [GGUF walkthrough](README.md).

To update an existing guest between calls, reinitialize the WASI instance
to which it is linked. Supply the complete new configuration on each call.
Omitted arguments take the same defaults as `register_wasi`.

```python
with Store() as store:
    wasi = store.register_wasi(argv=["worker", "first"])
    guest = store.instantiate(store.module_from_file("worker.wasm"))
    guest.exports["process"]()
    wasi.reinitialize(argv=["worker", "second"], env={"BATCH": "2"})
    guest.exports["process"]()
```

The arguments, environment, standard streams and preopens change together
on success, and `exit_code` resets to zero. Descriptors outside the
standard stream and preopen slots retain their rights. If adding a
preopen would occupy another open descriptor, the update raises an error.
Duplicates obtained from `duplicate_fd` remain owned by the caller.
When the guest closes or moves a standard stream out of its reserved
slot, the SDK may retain its host descriptor until the store closes.
To grant a fresh set of capabilities, create a new WASI instance and
link a new guest to it. Close the old store when retiring the old guest.

Preflight checks run before the live environment changes. If a directory
disappears during the subsequent native update, the SDK removes partial
preopens and reports the error. The guest then has the new arguments,
environment and streams with zero preopens. A subsequent call can retry.

```python
from wasmedge import Store, load_plugins, plugins, runtime_version

version = runtime_version()
assert (version.major, version.minor, version.patch) == (0, 18, 1)
load_plugins()
logging_plugin = next(p for p in plugins() if p.name == "wasi_logging")
with Store() as store:
    logging = store.register_plugin(logging_plugin, "wasi:logging/logging", name="logging")
    assert "log" in logging.exports
```

`load_plugins()` searches native default paths. Pass a library or directory
to select an explicit path. It returns newly loaded descriptors, while
`plugins()` returns the current process-wide registry. Use `register_wasi_nn`
when a model requires the wheel's GGML backend selection and preloads.
If native default paths contain another WASI-NN plugin, register the packaged
backend before scanning those paths. The native registry keeps the first
plugin registered under a given name for the lifetime of the process.

```python
from wasmedge import LogLevel, Store, WasmEdgeError, capture_logs, set_log_level

set_log_level(LogLevel.WARNING)
with capture_logs() as log, Store() as store:
    try:
        store.module_from_bytes(b"invalid")
    except WasmEdgeError as error:
        print(error.operation, error.category, error.code)
    for record in log.drain():
        print(record.level, record.message)
```

Logging controls are process-wide. Enter capture before starting native
work. Each capture receives records from all SDK threads at the active
threshold. Leaving the last capture restores the default native sink when
native work finishes and preserves the threshold set through the SDK. The
SDK exposes its selected threshold through `get_log_level()`. The C API
has no getter for a sink installed by a separate embedder. Records
include a logger name, a Unix timestamp in seconds and a native thread ID.
Plugin output written directly to stdout or stderr follows the host streams.

Use `ResultCode(code, category=0)` to inspect a numeric status without
running a guest. Its truth value uses the native success predicate, which
also accepts normal termination. Its `message` property looks up the
runtime's description and returns `None` for an unassigned WASM code.
`HostError` and `HostTermination` report outcomes from a live callback.

## Configuration and statistics

`Config` is immutable. Choose a standard with `standard=WasmStandard.WASM_2`
or individual `enable_proposals` and `disable_proposals`. Standard selection
precedes explicit overrides. `config.has_proposal(proposal)` includes native
proposal dependencies. Memory pages, stack bytes (`max_stack_bytes`) and
WASI Unix-domain sockets (`allow_af_unix`) are independently configurable.

```python
from wasmedge import Config, Store, instruction_costs

schedule = instruction_costs({"i32.const": 2}, default=1)
config = Config(count_instructions=True, measure_time=True, cost_table=schedule)
with Store(config) as store:
    store.set_cost_limit(100_000)
    guest = store.instantiate(store.module_from_file("fib.wasm"))
    guest.exports["fib"](10)
    print(store.statistics)
    store.reset_statistics()
    store.set_cost_limit(None)
```

`instruction_costs` maps Wasm mnemonics to the runtime's instruction order.
A custom table or cost limit enables cost measurement. Set
`measure_cost=True` for the default schedule. `set_cost_table` changes an
existing schedule, and the cumulative limit covers guest instructions and
declared host function costs. Reset clears time and counters while
preserving the table and limit. `store.statistics` and
`run_wasi(..., config=config).statistics` are immutable snapshots or
`None` when measurement is disabled. An instruction rate requires both
instruction counting and time measurement.

## AOT and eager JIT

```python
from wasmedge import Config, OutputFormat, RunMode, Store, compile_file, open_module

artifact = compile_file("fib.wasm", "fib.aot.wasm", config=Config(output_format=OutputFormat.WASM))
with Store(Config(run_mode=RunMode.AOT)) as store:
    guest = store.instantiate(store.module_from_file(artifact))
    assert guest.exports["fib"](10) == 55

with open_module("tests/fixtures/host-call.wasm",
                 config=Config(run_mode=RunMode.JIT), configure_imports=add_imports) as guest:
    assert guest.exports["double"](21) == 42
```

`add_imports` is the function from the first example. It receives the owning
store before the VM loads the active guest, so it can also register WASI,
GGML models, native plugin modules or named Wasm dependencies. Dependencies
instantiated during setup for a JIT guest run in the interpreter. The
active VM performs eager JIT at instantiation. The same native workflow is
available to `run_wasi` through its `config` argument. The native VM tries
to register built-in plugin modules at construction and can log a duplicate
name when an explicit WASI-NN provider already owns that name. The guest
uses the explicit provider.

`compile_bytes` accepts a bytes-like object. Both compilers return a
`Path` and replace the destination after a successful build.
`OutputFormat.NATIVE` emits a host shared library. Native artifacts execute
host machine code and require a compatible target. `OutputFormat.WASM`
embeds native code in a universal Wasm file that also retains Wasm code.
`RunMode.AOT` enables loading native libraries and AOT sections. A plain
Wasm input still runs through the interpreter in this mode.

`compiler_available()` checks for LLVM. Requested compilation and JIT on a
runtime without LLVM raise `WasmEdgeError`. LLVM rejects the annotations
proposal. `optimization_level`, `generic_binary` and `interruptible` select
compiler options. Enable instruction/cost instrumentation at AOT compile
time when the compiled guest must report those measurements. `dump_ir=True`
writes native diagnostics under fixed names in the current working directory
(`wasm.ll`, `wasm-opt.ll` for AOT or `wasm-jit.ll` for JIT). Use a dedicated
working directory when collecting IR. If eager JIT fails during compilation
or linking, WasmEdge 0.18.1 can log the failure and run its interpreter. Its
stable ABI exposes the selected run mode but provides no per-function
confirmation of the generated engine.

### Several VMs sharing one store

Pass `store=` to `open_module` when guests should link to the same live
providers. A module can be parsed once and used by both VMs.

```python
from wasmedge import Config, Store, open_module

with Store() as shared:
    add_imports(shared)
    source = shared.module_from_file("tests/fixtures/host-call.wasm")
    with (open_module(source, store=shared) as first,
          open_module(source, store=shared, config=Config(count_instructions=True)) as second):
        assert first.exports["double"](20) == 40
        assert second.exports["double"](21) == 42
        assert shared["env"].data["calls"] == 2
        print(second.statistics)
```

Each VM inherits `shared.config` unless given its own configuration.
Use `open_vm` to execute registered functions before loading an anonymous
guest. Use `guest.vm` to select the VM created by `open_module`.
`vm.active_instance` gives the most recent anonymous guest. Before the first
one is instantiated it returns `None`. Registering a named module leaves
the current anonymous guest available.
`vm.instantiate` accepts a file, a bytes-like object or a parsed module.
Pass `name=` to make the resulting instance available for later imports.
To inspect or validate without instantiation, use `module = vm.load(source)`
and `vm.validate(module)`. These use the selected VM's loading settings
even when its store was created with different proposals.

```python
from wasmedge import Config, Store, open_vm

with Store() as shared, open_vm(store=shared, config=Config(measure_cost=True)) as vm:
    vm.instantiate("fib.wasm", name="math")
    fib = vm.registered_function("math", "fib")
    vm.set_cost_limit(100_000)
    assert fib(10) == 55
    assert vm.statistics.total_cost > 0
    vm.reset_statistics()
    assert vm.statistics.total_cost == 0
```

A function obtained from a table can also be called with an explicit VM
using `vm.bind_function(function)`. Both forms support `call_async`.
Calls through the selected VM, including `vm.run_async`, accumulate in its
statistics. Use `set_cost_table`, `set_cost_limit` and `reset_statistics`
between calls. Other VMs have their own counters and limits.

Functions on distinct VMs can execute concurrently against the same store.
Function calls on a single VM can also overlap. An unmetered VM allocates
executors on demand. A VM with statistics enabled has two invocation slots
by default. Call `vm.reserve_concurrency(n)` while it is idle to prepare
more. All slots use the same counters and cumulative cost limit. A call
that exceeds the available metered slots raises `StoreBusyError`.
Use a separate VM for simultaneous one-shot runs. Each one-shot run
needs exclusive access to its VM for preparation and metering.

An external store owns the VM, its active instance and escaped function
references until that store closes. With a private store, the context
manager closes it on exit. For eager JIT, use `open_module` and call the
active guest's exports. The registered-module and one-shot paths in
0.18.1 use the interpreter for ordinary Wasm inputs and can load AOT code.

## Async execution

```python
import asyncio
from wasmedge import Store

async def compute():
    with Store() as store:
        return await store.run_async("fib.wasm", "fib", 10)

assert asyncio.run(compute()) == 55
```

Use `store.run_async(source, export, *args)` for a fresh instance. It accepts
a path, a Wasm buffer, or a parsed `Module` with compatible loading settings.
The worker resolves the export signature and links imports to the store's
registered providers. The guest start section and the requested export run
in one native async operation. The store retains the resulting VM until
close so references published by guest code stay valid. Instruction counts
and costs accumulate across these invocations and ordinary function calls.
A combined instruction rate requires enough native timing data.

After `vm.run_async` finishes, use `vm.active_instance.exports` to continue
working with the same memory, globals and tables. A failure before a new
guest is instantiated preserves the previous guest. If the new guest was
instantiated and the requested export was missing or trapped, the new guest
is active. Earlier instance handles still refer to their original guests.

For an existing instance use `function.call_async(*args)` to preserve its
state. For a WASI command, `await run_wasi_async(path, **options)`
returns the same `RunResult` as `run_wasi`, including `proc_exit` status and
optional statistics. Arguments, streams, environment, model aliases and
accelerator selection use the command runner's conventions. Stream
descriptors and Wasm source buffers are captured at submission. File
loading, validation and execution can report errors through the handle.
Cancellation requested during preparation takes effect before guest execution.
The native one-shot workflow supports the interpreter and AOT artifacts.
For eager JIT use `open_module` followed by `function.call_async()`.

`AsyncCall` retains its native resources until its worker
finishes. `done()` reports completion, `wait(timeout)` returns a boolean and
`result(timeout)` returns the value or raises. Use `return_count(timeout)`
to inspect the number of Wasm results once the call finishes. A function
with no results returns a count of zero. A function returning a single
null reference has a count of one, even though both calls produce `None`
in Python. Failed calls also have a count of zero. Use `result()` to obtain
their exception. Both result methods raise `TimeoutError` when their wait
expires. Timeouts are in seconds and leave the work running. `cancel()` requests cooperative cancellation.
Cancelling a Python task awaiting a call also requests cancellation, and
dropping the last call handle requests it on collection. A running Python
host callback must return before the native engine can observe interruption.
For AOT and JIT, compile with `interruptible=True`. After cancellation, wait
for native completion before reusing or closing the store, for example with
`await asyncio.to_thread(call.wait)` in asynchronous cleanup. Python host
exceptions propagate through `await` or `result()`. Use `vm.registered_function(...).call_async(...)` for overlapping calls to
an existing registered instance.

## Release boundary

The Python contract targets the stable 0.18.1 core embedding ABI on
the Linux aarch64, Linux x86_64 and macOS Apple Silicon platform wheels.
Linux aarch64 includes the CPU GGML backend. Linux x86_64 CUDA needs
a compatible host NVIDIA driver and GPU. Apple GPU offload requires access
to a Metal device. Hardware-specific inference checks are described in
the [wheel design](DESIGN.md). Free-threaded CPython and subinterpreters are
outside the validated configuration.

The WAT input switch and the global table-element limit in the development
headers were added after 0.18.1. The released wheels accept compiled Wasm
modules. For a table defined by the Python host, use
`TableType(ValType.FUNCREF, Limits(minimum, maximum))` to bound that table.
This maximum applies to growth from both Python and the guest. Guest-defined
tables follow the limits enforced by the released runtime.

Component Model, the separate standardized `wasm_*` ABI, experimental
hooks and lazy JIT, native plugin authoring, platform utilities and CLI/RPC
drivers are outside this SDK's stable embedding scope.
