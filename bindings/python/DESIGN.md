# Python SDK design

## Scope

The SDK runs WASI Preview 1 commands from Python. Its first inference workload
is a GGUF language model used by a guest through the WASI-NN GGML backend.
The application supplies the compiled guest and model weights. The wheel
supplies WasmEdge and its native plugin. See the [installation instructions
and Python examples](README.md).

`run_wasi` creates a VM for one command. The caller supplies arguments,
an explicit environment, directory mappings, standard streams and any model
aliases. The guest owns the inference protocol and writes its output.
`proc_exit` returns a status to Python. A trap or runtime error raises
`WasmEdgeError`. Backend diagnostics and a guest's optional native GGML
streaming can reach the process streams directly.

The same distribution supports embedding core Wasm modules, inspecting
their imports and exports, calling functions synchronously or asynchronously,
compiling AOT artifacts and providing Python host functions. A store can also register
Preview 1 and the GGML module explicitly, using the same input validation
and plugin preload coordination as the command runner. See the
[stable 0.18.1 embedding coverage](EMBEDDING.md).

## C API boundary and lifetime

The public API uses Python values, context managers and exceptions. The command
runner calls the stable WasmEdge C API through private `ctypes` declarations.
The general embedding path also uses a bundled C11 adapter for calling conventions
that cross `WasmEdge_Value` by value, typed callbacks and reference identity. It
compiles against the verified release headers and links with the same bundled
runtime. It has no dependency on `Python.h` or libpython.

1. Parse the guest and inspect its imports. Activate WASI-NN when requested by
   the caller or imported by the guest. Resolve the runtime and selected
   plugin inside the installation. Check that the real plugin registered.
   Without it the VM can instantiate a mock module with the same import name.
2. Register a model alias against a readable host path before VM creation.
   `WasmEdge_PluginInitWASINN` writes a process-wide option which each new
   WASI-NN module snapshots. Serialize preload updates and VM construction,
   then clear the option before releasing the lock. Independent VMs can
   execute after leaving this critical section. A host application that also
   modifies the same native plugin registry outside the SDK would need
   additional coordination.
3. Enable WASI and initialize argv, environment, preopened directories and
   standard file descriptors. Temporary duplicate descriptors keep caller
   streams alive independently of the guest. Load, validate and instantiate
   the module. Invoke `_start` and obtain the guest status from the VM's WASI
   module. Release VM, AST, loader, configuration and temporary descriptors
   on all exit paths.
4. Let the guest load the named graph, compute and consume the output.
   Model paths resolved by preloading belong to the host. Guests that open
   model files themselves require an explicit WASI directory mapping.

[WasmEdge 0.18.1](https://github.com/WasmEdge/WasmEdge/releases/tag/0.18.1),
[plugin configuration](../../include/api/wasmedge/wasmedge_plugin.h),
[model preload](../../plugins/wasi_nn/wasinnenv.cpp) and
[command execution](../../lib/driver/runtimeTool.cpp).

## Wheel distribution

The base wheel contains the Python interface, one runtime and the standard
GGML plugin. The Linux x86_64 CUDA extra installs a second platform wheel alongside
the base distribution. Each plugin lives in a separate package directory.
Linux selects the plugin by explicit path before the first WASI-NN VM.
An application switching Linux backends must start a new process because
both plugins register under the same native name.

| Host | Package | Inference check |
| --- | --- | --- |
| Linux aarch64 CPU | Base wheel for glibc 2.31 or newer | Install the aarch64 wheel in a clean environment and generate text on the CPU. |
| Linux x86_64 CPU | Base wheel for glibc 2.31 or newer, GGML built without AVX, requires BMI2 | Install into a clean environment and generate output without a CUDA installation. |
| Linux x86_64 CUDA | Base wheel, matching CUDA plugin wheel and NVIDIA userspace dependencies | Resolve the driver from the host. Check for a named CUDA device, positive layer offload and generated text. |
| macOS 15 or newer, Apple Silicon CPU | Base arm64 wheel | Generate with zero model layers offloaded. Headless environments can disable Metal enumeration in the host before Python starts. |
| macOS 15 or newer, Apple Silicon Metal | Same arm64 wheel | Run on physical hardware and check the Metal device, positive layer offload and generated text. |

Wheel tags describe the platform and Python ABI. The CUDA extra selects the
Linux x86_64 GPU plugin. Both x86_64 plugins require BMI2. On aarch64 the
wheel pairs the manylinux core with the Ubuntu 20.04 GGML CPU plugin so
inference works on Armv8-A CPUs without SVE. The macOS
deployment floor follows the core library's Mach-O load command. The private
FFI uses the standard library so the wheels use the `py3-none` Python/ABI
tags, with `Requires-Python >=3.11` in their metadata.

Wheel builders pull exact WasmEdge release archives, verify SHA-256 before
extracting selected native files, set library lookup paths and include the
licenses. The CUDA plugin uses CUDA 12 libraries supplied by binary NVIDIA
packages and the host's driver. Its compressed wheel is approximately 339 MB.
Public distribution requires an index that accepts the artifact size.
`wasmedge-wasi` and `wasmedge-wasi-ggml-cuda` are the local distribution
names. Publishing is a separate release decision.

[Python wheel tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/),
[package extras](https://packaging.python.org/en/latest/specifications/dependency-specifiers/#extras)
and [PyPI upload limits](https://docs.pypi.org/project-management/storage-limits/).

## Acceptance

* Install built wheels into a fresh environment with binary-only dependency
  resolution. Exercise the installed package independently of the source tree.
* Run a Preview 1 fixture that checks argv, environment, preopened files,
  stdin, stdout, stderr and a nonzero exit. Separately verify trap propagation.
* Run the pinned GGML guest with `stories260K.gguf`, a fixed prompt and an
  eight-token generation budget. Verify a continuation distinct from the
  input and backend logs. The GPU checks also require measured layer offload.
* Exercise the general embedding surface against the installed wheel, including
  Python imports, reference identity, native async, computed costs, eager JIT
  and executable AOT artifacts.
* Run overlapping VMs that assign the same alias to different model files.
  Compare each outcome with its serial counterpart, including a load failure.

[Installed-wheel inference test](tests/acceptance.py),
[model fixture digest](../../test/plugins/wasi_nn/CMakeLists.txt) and
[model isolation test](tests/alias_isolation.py).

## Relationship to PR #633

The 2021 prototype used the public C ABI, exercised named guest exports and
allowed Wasm to call Python. Its tests for functions, memory, tables and
VM execution still provide good cross-language acceptance scenarios. This
SDK keeps those ideas. A Python store owns dependent handles, signatures
drive conversion, and native errors carry the operation and runtime code.
The platform wheel supplies the ABI adapter, runtime and GGML plugin together.
The public contract starts at Python 3.11 and is organized by embedding task.
See the [original PR](https://github.com/WasmEdge/WasmEdge/pull/633),
[VM examples](https://github.com/SAtacker/WasmEdge/blob/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/tests/test_vm.py)
and [host callback tests](https://github.com/SAtacker/WasmEdge/blob/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/tests/test_host.py).

### Reconfiguring a linked WASI instance

`WasiInstance.reinitialize` takes the same keyword arguments and defaults as
`Store.register_wasi`. It applies a complete environment to the existing
instance between guest calls. A linked guest sees the new arguments,
environment, standard streams and preopened directories on its next call.
The exit code starts at zero again. Open guest descriptors outside the
reserved slots and host-owned descriptors returned by `duplicate_fd`
retain their capabilities. To isolate a new guest from those capabilities,
link it to a fresh WASI instance.

The 0.18.1 native initializer leaves occupied descriptor slots in place and
reports no status. Stage and check the requested mappings before touching
the live instance, then replace the reserved slots under the store's
exclusive operation and verify the installed mappings. The SDK owns
duplicates of the host streams throughout the transition.

### Reporting a host error to the runtime

A callback returns ordinary Python values on success. Raising
`HostError(code, message)` sets the native user-error category and carries
the specified unsigned 24-bit code across the C callback boundary. The
Python invocation that initiated execution receives the original exception
with its traceback. This also applies to nested calls and async workers.
Ordinary Python exceptions retain their existing propagation behavior.

A callback can also request the runtime's normal early termination with
`raise HostTermination()`. A typed invocation then ends with
`WasmTerminationError` at the Python boundary because it has no return
values. For a failure defined by the runtime, `HostError.from_wasm(code)`
selects the native WASM category. The code must identify a failure in
0.18.1. Both categories preserve their numeric identity through native
execution.

### Reusing a parsed module

The parsed `Module` owns the native AST and the resources needed for
reflection and serialization. It can outlive the store that parsed it.
`Store.validate`, `Store.instantiate`, `Store.run_async` and `open_module`
accept the same object. Each destination supplies its own imports, mutable
instances, resource limits and statistics. It keeps the AST alive for
native objects derived from it, including references that escape a
trapping start function.

The 0.18.1 loader checks some proposals while parsing and can attach
native code for AOT. The destination must have the same effective proposal
set and a compatible loading mode. Eager JIT can use an interpreter-parsed
module. The first validation writes instruction metadata, so concurrent
access is synchronized during that step. Independent stores can execute
the validated module concurrently.

### Sharing an existing Store between VMs

`open_module(source, store=shared, config=...)` attaches a new native VM
to the caller's store. Its active guest has its own executor, configuration
and statistics and links to the store's registered instances. By default
the VM inherits the store's configuration. Each VM can use a different
execution mode or resource budget. Unbound calls from a host callback use the
executor of its active calling frame. Binding a function to a VM selects
that VM even in a nested callback.

The store retains attached VMs and the references their guests publish,
including after a start function traps. Registering or removing an import
name affects future linking. Existing guests retain their providers. The
store's normal operation guard covers attached guests and shared memory.
Opening a VM without an external store keeps the scoped lifetime described
in the embedding guide.

### Replacement contract for the 2021 Python binding

The comparison target is the public pybind11 module at PR #633 head
`8cfc06538a970bd405b5e377c75b6ff19dffa082` and the operations supported by
the released 0.18.1 C API. The acceptance criterion is observable embedding
behavior through Python 3.11+ interfaces. The original Python spellings and
native ownership handles are implementation details.

* Let the caller select a VM for a registered function, including when the
  VM has no active anonymous guest. Function signatures, exceptions, async
  cancellation and return counts follow the existing Function interface.
  Loading successive guests and changing the live cost table or budget must
  preserve the executor's counters and the state of existing instances.
* Allow two VMs to execute concurrently against one store. Each invocation
  routes callbacks, errors, interrupts and metering through its own executor.
  Closing or mutating a registry and borrowing a live Python memory view
  require exclusive access.
* Allow two independent stores to register the same native host module.
  Each keeps its own import names. The provider, its resources and references
  published into it must remain valid for existing consumers after
  unregistering an alias or closing the store that created the provider.
* Check legacy operations by family against the installed wheel, including
  status inspection, config, reflection, execution, host imports, values,
  WASI and compilation. Exercise register/run from files, buffers and ASTs,
  both with and without an active guest. Compare actual output, state and
  error propagation in addition to checking the exported Python names.

The historical integer function index migrates to a nullable function
instance reference, as required by the 0.18.1 value API. The comparison
covers the shipped host modules of that release.

### Migrating operations from PR #633

The comparison uses the [original binding declarations](https://github.com/WasmEdge/WasmEdge/blob/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/pywasmedge/src/WasmEdge.cpp)
and the [original examples and tests](https://github.com/WasmEdge/WasmEdge/tree/8cfc06538a970bd405b5e377c75b6ff19dffa082/bindings/python/tests).
The table gives the public entry points and the wheel tests that exercise them.

| Operations in #633 | Python 3 interface | Wheel tests |
| --- | --- | --- |
| Version components, log threshold, result status, code and message | `runtime_version()`, `get_log_level()`, `set_log_level()`, `ResultCode`, `HostError`, `HostTermination` | [services](tests/test_services.py), [host callbacks](tests/test_hosts.py) |
| Proposal and compiler settings, host registration, memory limits, measurement flags | `Config`, `has_proposal`, `register_wasi`, registry lookup and `unregister` | [compiler and configuration](tests/test_compiler.py), [WASI](tests/test_wasi.py) |
| Instruction count and rate, total cost, live cost table and limit | `store.statistics`, `vm.statistics`, `set_cost_table`, `set_cost_limit`, `reset_statistics` | [metering](tests/test_compiler.py), [async calls](tests/test_async.py) |
| Values, types, limits, function signatures and host callbacks | Python integers, floats, buffers, nullable function and object references, `ValType`, `FuncType`, `Limits`, `HostModule.function` | [values](tests/test_values.py), [host callbacks](tests/test_hosts.py) |
| Loader, validator, AST, imports and exports | `Store.module_from_file`, `module_from_bytes`, `validate`, `Module.imports`, `Module.exports` and their typed descriptors | [module loading and reflection](tests/test_embedding.py) |
| Store find, list and count by instance, name and external kind | `store.modules`, `store[name]`, `instance.exports`, mapping lookup, iteration, type filtering and `len` | [embedding](tests/test_embedding.py), [services](tests/test_services.py) |
| Host functions, globals, memories, tables and WASI import objects | `host_module`, `add_global`, `add_memory`, `add_table`, typed exports, `register_wasi`, `WasiInstance.reinitialize`, `exit_code` | [shared host objects](tests/test_hosts.py), [WASI](tests/test_wasi.py) |
| Executor instantiation, import and named-module registration, invocation | `Store.instantiate`, `register`, `VM.instantiate(..., name=...)`, `VM.bind_function` and typed calls | [host lifetimes](tests/test_hosts.py), [VM execution](tests/test_compiler.py) |
| VM with private or external store, active guest, registered calls, export signatures, WASI and statistics lookup | `open_vm`, `open_module`, `guest.vm`, `vm.active_instance`, `vm.store`, `vm.statistics`, `vm.registered_function`, `Function.type` | [VM execution](tests/test_compiler.py), [services](tests/test_services.py) |
| Run, register and stage guests from a file, buffer or AST | `VM.instantiate` followed by a typed call, optional `name=`, `VM.load`, `VM.validate`, `VM.run_async` | [VM execution](tests/test_compiler.py), [async calls](tests/test_async.py) |
| Async active, registered and one-shot execution, wait, timed wait, result arity, cancel and release | `Function.call_async`, `VM.run_async`, `AsyncCall.wait`, `result`, `return_count`, `cancel` and managed lifetime | [async calls](tests/test_async.py) |
| Compile Wasm to a file | `compile_file`, `compile_bytes`, `OutputFormat` and `OptimizationLevel` | [AOT compilation](tests/test_compiler.py) |

Use ordinary Python values at call sites and obtain their Wasm types from
the function signature. Use handles or `None` for `funcref`. A former
`AsyncDelete` call becomes releasing the Python handle after completion.
The examples in the [embedding guide](EMBEDDING.md) cover linking,
execution, metering and WASI updates.
