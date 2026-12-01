# WasmEdge Python SDK

Use the same platform wheel to run a WASI Preview 1 command, execute a GGUF
model through WASI-NN, or embed a core WebAssembly module in a Python
application. The wheel includes WasmEdge 0.18.1, the embedding adapter and
the GGML backend. Applications supply their compiled guests and model files.

## Install from the wheelhouse

Use CPython 3.11 or later. Place the wheels in `./dist`. The install
command below selects the wheel for your platform.

| Platform | Requirements | Packaged GGML backend |
| --- | --- | --- |
| Linux aarch64 | glibc 2.31 or newer | CPU |
| Linux x86_64 | glibc 2.31 or newer, BMI2 for GGML | CPU, optional CUDA add-on |
| macOS arm64 | macOS 15 or newer | CPU and Metal |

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

An asyncio application can use `await run_wasi_async(...)` with the same
arguments, model aliases and accelerator. The returned `RunResult` includes
the guest's exit status. To run an ordinary Wasm export from a file or buffer,
use `await store.run_async(source, "export_name", *args)`.

For hardware acceleration, pass `accelerator="metal"` or
`accelerator="cuda"` and request GPU layers in the guest (for this example,
`env={"n_gpu_layers": "99", "n_predict": "8"}`). Linux x86_64 selects one GGML
plugin per process. Start a fresh Python process to change from CPU to CUDA
or vice versa. Apple Silicon uses the same plugin for both. For CPU inference
in a headless macOS environment, set the **host** environment variable
`GGML_METAL_DEVICES=0` before starting Python. This disables Metal device
enumeration in the bundled llama.cpp.

For an ordinary command, call `run_wasi(path, args=[...])`. The guest receives
the filename as its first argument. Pass
`preopens={"data": Preopen("./inputs", read_only=True)}` for read-only input
directories, importing `Preopen` from `wasmedge`. A plain path grants the
default read/write directory rights. The caller supplies the guest environment.
`stdin`, `stdout` and `stderr` accept file descriptors or file objects with
`fileno()`. The caller retains ownership. The example guest enables native
GGML streaming, which writes to the host's stdout. Redirection of WASI
stdout applies to output written by the guest. A guest's `proc_exit(n)`
returns a `RunResult` with `exit_code == n`. Pass a measurement-enabled
`Config` to receive the final `result.statistics` snapshot. A runtime failure
raises `WasmEdgeError` with the operation, category and native code.

[GGML example guest](https://github.com/second-state/WasmEdge-WASINN-examples/tree/f66cd2bbcef56bb7199432b724febcaddc2b9e93/wasmedge-ggml/basic)

## Embed a core Wasm module

A store owns its module instances. For a guest that exports
`fib(i32) -> i32`, keep the function and call it as often as needed.

```python
from wasmedge import Store

with Store() as store:
    module = store.module_from_file("fib.wasm")
    fib = store.instantiate(module).exports["fib"]
    assert fib(10) == 55
```

For direct access to a guest buffer, borrow its exported memory for the
duration of a Python operation. For example, a file's `readinto` can fill
guest memory without an intermediate Python byte string.

```python
with Store() as store, open("input.bin", "rb") as source:
    wasm = store.instantiate(store.module_from_file("app.wasm"))
    with wasm.exports["memory"].view(0, 4096) as buffer:
        count = source.readinto(buffer)
    wasm.exports["consume"](count)
```

A module can also come from bytes. Use `module.imports` and `module.exports`
to inspect its Wasm interface, and `module.serialize()` to get Wasm bytes.
Each call to `store.instantiate(module)` creates independent guest state.
The same parsed module can outlive its parsing store and be reused across
stores and VMs with compatible Wasm proposals and loader settings.
A named instance, created with `name="math"`, can satisfy imports in later
modules and is available as `store["math"]`.

Typed calls accept Wasm integer, float, vector and nullable reference values.
Host functions, shared state, module registration, native plugins, cost
limits and awaitable calls use the same store ownership rules. AOT artifacts
can be built from Python. To execute with eager JIT, open the guest in a VM
with `open_module(path, config=Config(run_mode=RunMode.JIT))`.

See the [embedding guide](EMBEDDING.md) for Python imports, AOT and JIT
examples, reference lifetimes, async cancellation and the 0.18.1 limits.
The [PR #633 migration table](DESIGN.md#migrating-operations-from-pr-633)
maps historical operations to the current SDK and its tests.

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
`run_wasi`. Each store gets its own model aliases. Lookup uses `store["wasi_snapshot_preview1"]` and
`store["wasi_ephemeral_nn"]`. To give new guests a new environment, unregister
the corresponding name and register a new module. Existing guests retain
their original bindings and streams.

To update every guest already linked to the same WASI instance, call
`wasi.reinitialize(argv=..., env=..., preopens=..., stdout=...)`.
It takes a complete configuration. Files the guest has already opened
outside the reserved descriptor slots keep their rights.

## Build and test the wheels

From `bindings/python` on the target platform, build the wheel from the
verified WasmEdge release archives. Set `WASMEDGE_RELEASE_CACHE` to reuse
downloaded archives. On macOS, wheel builders need the Apple command line
tools to relocate and sign the plugin. Wheel builders also need a C11 compiler.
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
