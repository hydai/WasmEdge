# Python SDK design

## Scope

The SDK runs WASI Preview 1 commands from Python. Its first inference workload
is a GGUF language model used by a guest through the WASI-NN GGML backend.
The application supplies the compiled guest and model weights. The wheel
supplies WasmEdge and its native plugin. See the [installation instructions
and Python example](README.md) for the public entry point.

`run_wasi` creates a VM for one command. The caller supplies arguments,
an explicit environment, directory mappings, standard streams and any model
aliases. The guest owns the inference protocol and writes its output.
`proc_exit` returns a status to Python. A trap or runtime error raises
`WasmEdgeError`. Backend diagnostics and a guest's optional native GGML
streaming can reach the process streams directly.

The same distribution supports embedding core Wasm modules, inspecting
their exports and providing Python host functions. A store can also register
Preview 1 and the GGML module explicitly, using the same input validation
and plugin preload coordination as the command runner. See the
[embedding design and implementation status](EMBEDDING.md).

## C API boundary and lifetime

The private binding declares the C functions used for this path with
`ctypes`. A Preview 1 command exports `_start: () -> ()`. This entry point
takes no Wasm values and needs no Python callback trampoline. Limiting the
first interface to commands avoids mirroring the platform-specific
`WasmEdge_Value` layout or defining a general host callback ABI.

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
GGML plugin. The Linux CUDA extra installs a second platform wheel alongside
the base distribution. Each plugin lives in a separate package directory.
Linux selects the plugin by explicit path before the first WASI-NN VM.
An application switching Linux backends must start a new process because
both plugins register under the same native name.

| Host | Package | Inference check |
| --- | --- | --- |
| Linux x86_64 CPU | Base wheel for glibc 2.31 or newer, GGML built without AVX, requires BMI2 | Install into a clean environment and generate output without a CUDA installation. |
| Linux x86_64 CUDA | Base wheel, matching CUDA plugin wheel and NVIDIA userspace dependencies | Resolve the driver from the host. Check for a named CUDA device, positive layer offload and generated text. |
| macOS 15 or newer, Apple Silicon CPU | Base arm64 wheel | Generate with zero model layers offloaded. Headless environments can disable Metal enumeration in the host before Python starts. |
| macOS 15 or newer, Apple Silicon Metal | Same arm64 wheel | Run on physical hardware and check the Metal device, positive layer offload and generated text. |

Wheel tags describe the platform and Python ABI; standard tags on Linux do
not encode CUDA availability. Both Linux plugins require BMI2. The macOS
deployment floor follows the core library's Mach-O load command. The private
FFI uses the standard library so the wheels use the `py3-none` Python/ABI
tags, with `Requires-Python >=3.11` in their metadata.

Wheel builders pull exact WasmEdge release archives, verify SHA-256 before
extracting selected native files, set library lookup paths and include the
licenses. The CUDA plugin uses CUDA 12 libraries supplied by binary NVIDIA
packages and the host's driver. Its compressed wheel is approximately 339 MB;
public distribution requires an index that accepts the artifact size.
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
* Run overlapping VMs that assign the same alias to different model files.
  Compare each outcome with its serial counterpart, including a load failure.

[Installed-wheel inference test](tests/acceptance.py),
[model fixture digest](../../test/plugins/wasi_nn/CMakeLists.txt) and
[model isolation test](tests/alias_isolation.py).

## Relationship to the 2021 prototype

PR #633 established the public C API as a useful integration boundary and
exercised Wasm guests from Python. Its export invocation and Python host
callback scenarios remain references for a future general embedding API.
The initial SDK puts WASI command execution and inference first.

[PR #633](https://github.com/WasmEdge/WasmEdge/pull/633)
