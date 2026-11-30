# WasmEdge Python WASI SDK

Run a WASI Preview 1 application in a Python process. The platform wheel
includes WasmEdge 0.18.1 and its GGML backend for GGUF models. Supply a
compiled guest application and its model weights as local files.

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

## Build and test the wheels

From `bindings/python` on the target platform, build the wheel from the
verified WasmEdge release archives. Set `WASMEDGE_RELEASE_CACHE` to reuse
downloaded archives. On macOS, wheel builders need the Apple command line
tools to relocate and sign the plugin.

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
