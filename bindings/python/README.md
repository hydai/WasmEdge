# WasmEdge Python SDK

Use the same platform wheel to run a WASI Preview 1 command, execute a GGUF
model through WASI-NN, or embed a core WebAssembly module in a Python
application. The wheel includes WasmEdge 0.18.1, the embedding adapter and
the GGML backend. Applications supply their compiled guests and model files.

## Install from the wheelhouse

Use CPython 3.11 or later. With the project's wheels in `./dist`, install
the base distribution on macOS 15+ arm64 or Linux x86_64 with glibc 2.31+.
The Linux GGML plugin requires BMI2.

```sh
python -m pip install --no-index --only-binary=:all: --find-links ./dist wasmedge-wasi==0.18.1
```

For CUDA on Linux x86_64, put the base and CUDA plugin wheels in the same
directory. The extra installs the matching NVIDIA CUDA 12 runtime and cuBLAS
wheels from the package index. The host must provide a compatible NVIDIA
driver (`libcuda.so.1`). For an offline installation, stage the NVIDIA
wheels and their dependencies in the wheelhouse and add `--no-index`.

```sh
python -m pip install --only-binary=:all: --find-links ./dist 'wasmedge-wasi[cuda]==0.18.1'
```

## Embed a core Wasm module

A store owns parsed modules and their instances. For a guest that exports
`fib(i32) -> i32`, keep the function and call it as often as needed.

```python
from wasmedge import Store

with Store() as store:
    module = store.module_from_file("fib.wasm")
    fib = store.instantiate(module).exports["fib"]
    assert fib(10) == 55
```

A module can also come from bytes. Use `module.imports` and `module.exports`
to inspect its Wasm interface, and `module.serialize()` to get Wasm bytes.
Each call to `store.instantiate(module)` creates independent guest state.
A named instance, created with `name="math"`, can satisfy imports in later
modules and is available as `store["math"]`.

A guest that imports `env.add` can call a Python function. This example uses
the `host-call.wasm` guest from the SDK's test fixtures.

```python
from wasmedge import Store, ValType

with Store() as store:
    env = store.host_module("env")

    @env.function("add", params=(ValType.I32, ValType.I32), results=(ValType.I32,))
    def add(left: int, right: int) -> int:
        return left + right

    store.register(env)
    module = store.module_from_file("host-call.wasm")
    assert store.instantiate(module).exports["double"](21) == 42
```

- Function arguments and results support signed `i32` and `i64`, `f32`,
  `f64` and 16-byte `v128` values. Calls return `None`, one value, or a
  tuple in Wasm result order. Python callback exceptions propagate to the
  initiating call, including when the guest calls the import during startup.
- Exported memories provide copying `read(offset, length)` and
  `write(offset, data)`, a `size` in 64 KiB pages and `grow(pages)` returning
  the previous size. Use `with_caller=True` on a host function to receive a
  `Caller` as its first argument. Its `caller.memory()` is usable on the
  callback thread until the callback returns.
- Read or update a global through `global_export.value`. A nullable
  `funcref` table accepts functions from the same store and `None`. Exports
  and import/export descriptors expose immutable type information, including
  limits and tag signatures.
- `Config` accepts core proposal overrides, a maximum memory page count,
  instruction/time/cost measurements and a cumulative cost limit. For
  example, use `Store(Config(count_instructions=True))` and read
  `store.statistics.instruction_count` after invocation. By default,
  `store.statistics` is `None`.
- Closing a store invalidates its exports. One operation can run at a time
  on each store. Overlapping calls, reentry and closing a busy store raise
  `StoreBusyError`. Independent stores can run concurrently.

The three core embedding milestones and the remaining C API families are
described in the [embedding design](EMBEDDING.md).

## Share host state with a guest

Use a host module to define the memory, globals and tables that a guest
imports. The example uses the bindings' `tests/fixtures/host-externs.wasm`
guest. Its `apply` function reads a byte from memory, adds the global, then
calls the function in table slot zero.

```python
from wasmedge import GlobalType, Limits, MemoryType, Store, TableType, ValType

with Store() as store:
    shared = store.host_module("shared")
    memory = shared.add_memory("bytes", MemoryType(Limits(1, 3)))
    bias = shared.add_global("bias", GlobalType(ValType.I32, mutable=True), -2)
    table = shared.add_table("ops", TableType(ValType.FUNCREF, Limits(1, 3)))

    @shared.function("inc", params=(ValType.I32,), results=(ValType.I32,))
    def inc(value: int) -> int:
        return value + 1

    memory.write(12, bytes([8]))
    table[0] = shared.exports["inc"]
    store.register(shared)
    guest = store.instantiate(store.module_from_file("tests/fixtures/host-externs.wasm"))
    assert guest.exports["apply"](12) == 7
    guest.exports["update"](12, 42)
    assert bias.value == 42 and memory.read(12, 1) == b"*"
```

Define all named exports before registering the host module or calling its
first function. Guest instances importing the same host module share its state. The returned handles stay valid until the
owning store closes. Tables start with null entries and accept functions from
the same store. Globals accept the same numeric and 16-byte vector values
as exported function calls.

Host memory and table definitions support unshared 32-bit limits. Memory
limits are measured in 64 KiB pages and table limits in elements. When
`Config.max_memory_pages` restricts a host memory, its reflected
`memory.type.limits.maximum` includes that cap. It applies to growth
from Python and Wasm.

## Run a GGUF model

The upstream GGML example guest takes a model alias and a prompt. It reads
the generation budget and number of GPU layers from its guest environment.
Other applications may expose these settings differently.

```python
from pathlib import Path

from wasmedge import Model, run_wasi

result = run_wasi(
    Path("wasmedge-ggml-basic.wasm"),
    args=["default", "Once upon a time, "],
    models=[Model(alias="default", path=Path("stories260K.gguf"))],
    env={"n_predict": "8", "n_gpu_layers": "0"},
)
print(result.exit_code)
```

For hardware acceleration, pass `accelerator="metal"` or
`accelerator="cuda"` and request GPU layers in the guest (for this example,
`env={"n_gpu_layers": "99", "n_predict": "8"}`). Linux selects one GGML
plugin per process. Start a fresh Python process to change from CPU to CUDA
or vice versa. Apple Silicon uses the same plugin for both. For CPU inference
in a headless macOS environment, set the **host** environment variable
`GGML_METAL_DEVICES=0` before starting Python. This disables Metal device
enumeration in the bundled llama.cpp.

For an ordinary WASI command, call `run_wasi(path, args=[...])`.
`preopens={"data": Path("./inputs")}` grants the guest access to that host
directory. Guest environment variables and directories are explicit.
`stdin`, `stdout` and `stderr` accept file descriptors or file objects with
`fileno()`. The caller retains ownership. The example guest enables native
GGML streaming, which writes to the host's stdout. Redirection of WASI
stdout applies to output written by the guest. A guest's `proc_exit(n)`
returns `RunResult(exit_code=n)`; a runtime failure raises `WasmEdgeError`.
Native errors expose the operation, category and code.

[GGML example guest](https://github.com/second-state/WasmEdge-WASINN-examples/tree/f66cd2bbcef56bb7199432b724febcaddc2b9e93/wasmedge-ggml/basic)

## Use WASI and GGUF in a Store

Register the host modules before instantiating the guest. This lets the same
guest import WASI, WASI-NN and functions from your own Python host modules.

```python
from wasmedge import Model, Store, WasmTerminationError

with Store() as store:
    wasi = store.register_wasi(
        argv=["app", "default", "Once upon a time, "],
        env={"n_predict": "8", "n_gpu_layers": "0"},
    )
    store.register_wasi_nn(models=[Model("default", "stories260K.gguf")])
    module = store.module_from_file("wasmedge-ggml-basic.wasm")
    try:
        store.instantiate(module).exports["_start"]()
    except WasmTerminationError:
        print("Guest exit status", wasi.exit_code)
```

`register_wasi(argv=...)` accepts the full guest argument list, including the
program name. With an empty list, WasmEdge 0.18.1 supplies an empty program
name. Pass `env`, `preopens`, `stdin`, `stdout` and `stderr` as for
`run_wasi`. The store retains its own copies of the stream descriptors.
Instances in one store share the WASI environment, including open guest files.
Use separate stores for independent environments.

An explicit guest `proc_exit` raises `WasmTerminationError` during either
instantiation or an exported call. `wasi.exit_code` starts at zero and
retains the most recent `proc_exit` status for that environment. An ordinary
return leaves that status intact. Guest traps raise `WasmEdgeError`.

`register_wasi_nn` accepts the same `models` and `accelerator` options as
`run_wasi`. Each store gets its own model aliases. A store can register each
standard module name once. Look them up as `store["wasi_snapshot_preview1"]`
and `store["wasi_ephemeral_nn"]`.

## Build and test the wheels

From `bindings/python` on the target platform, build the wheel from the
verified WasmEdge release archives. Set `WASMEDGE_RELEASE_CACHE` to reuse
downloaded archives. On macOS, wheel builders need the Apple command line
tools to relocate and sign the plugin. Wheel builders also need a C11 compiler;
Linux builders use `readelf` to check the adapter's glibc requirements.
Installing a platform wheel uses the prebuilt adapter.

```sh
python -m pip wheel --no-deps -w dist .
# Linux x86_64 CUDA add-on
python -m pip wheel --no-deps -w dist ./cuda
```

In a fresh virtual environment with the wheel installed, run the command
and inference tests. The fixture download verifies the guest and model by
SHA-256. After staging, the tests can run offline.

```sh
python -I -m unittest discover -s tests
python -I tests/acceptance.py --fixtures ./fixtures --download-only
python -I tests/acceptance.py --fixtures ./fixtures --accelerator cpu
python -I tests/alias_isolation.py --fixtures ./fixtures
```

Use `--accelerator metal` or `--accelerator cuda` on the corresponding
hardware. The acceptance test checks for generated text, a named device and
a positive count of offloaded layers on the GPU paths. The manual workflow
looks up the hardware runner labels in `WASMEDGE_PYTHON_METAL_RUNNER` and
`WASMEDGE_PYTHON_CUDA_RUNNER` repository variables.
