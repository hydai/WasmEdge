# SPDX-License-Identifier: Apache-2.0
"""Run a real GGUF inference against an installed WasmEdge wheel."""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

GUEST = "wasmedge-ggml-basic.wasm"
WEIGHTS = "stories260K.gguf"
PROMPT = "Once upon a time, "
FIXTURES = {
    GUEST: (
        "https://raw.githubusercontent.com/second-state/WasmEdge-WASINN-examples/"
        "f66cd2bbcef56bb7199432b724febcaddc2b9e93/wasmedge-ggml/basic/" + GUEST,
        "e808cd04e8b21b7a48a18d091bd5f2bfb78da3bd990201c9d4b2c8c7f9e43725",
    ),
    WEIGHTS: (
        "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/" + WEIGHTS,
        "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d",
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def prepare_fixtures(directory, download):
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FIXTURES.items():
        path = directory / name
        if path.is_file():
            verify(path, expected)
        elif download:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / name
                with urllib.request.urlopen(url, timeout=120) as response:
                    with staged.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                verify(staged, expected)
                staged.replace(path)
        else:
            raise FileNotFoundError(f"{path} is missing. Stage fixtures with --download-only.")


def execute(directory, accelerator, api):
    from wasmedge import Model, Store, WasmTerminationError, run_wasi, run_wasi_async

    guest = directory / GUEST
    args = ["default", PROMPT]
    models = [Model(alias="default", path=directory / WEIGHTS)]
    env = {
        "enable_log": "true",
        "n_predict": "8",
        "n_gpu_layers": "0" if accelerator == "cpu" else "99",
    }
    if api in ("runner", "async"):
        options = dict(args=args, env=env, models=models, accelerator=accelerator)
        if api == "async":
            return run_wasi_async(guest, **options).result(timeout=150).exit_code
        return run_wasi(guest, **options).exit_code

    with Store() as store:
        wasi = store.register_wasi(argv=[guest.name, *args], env=env)
        store.register_wasi_nn(models=models, accelerator=accelerator)
        module = store.module_from_file(guest)
        try:
            store.instantiate(module).exports["_start"]()
        except WasmTerminationError:
            return wasi.exit_code
        return 0


def check_output(stdout, stderr, accelerator, api):
    response = re.search(r"^Response:\r?\n([^\r\n]+)", stdout, re.MULTILINE)
    if response is None:
        raise ValueError("guest produced no continuation after the Response header")
    generated = response[1].strip()
    if not generated or generated.startswith("[") or generated == PROMPT.strip():
        raise ValueError(f"expected generated text, got {generated!r}")

    output = stdout + "\n" + stderr
    offload = re.search(r"load_tensors: offloaded (\d+)/(\d+) layers to GPU", output)
    if accelerator == "cpu":
        if offload and int(offload[1]) != 0:
            raise ValueError(f"CPU run offloaded model layers: {offload[0]}")
        if not re.search(r"CPU(?:_Mapped)? model buffer size\s*=", output):
            raise ValueError("llama.cpp did not report a CPU model buffer")
        evidence = offload[0] if offload else "CPU model buffer"
    else:
        prefix = "MTL" if accelerator == "metal" else "CUDA"
        device = re.search(rf"using device ({prefix}\d+ \([^)]+\))", output)
        if not device or not offload or int(offload[1]) == 0:
            raise ValueError(f"expected a named {accelerator} device and positive GPU layer count")
        evidence = f"{device[1]}, {offload[0]}"
    print(f"{api} {accelerator}: {evidence}\nGenerated: {generated}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--download", action="store_true", help="fetch missing fixtures before inference")
    parser.add_argument("--download-only", action="store_true", help="stage and verify fixtures without inference")
    parser.add_argument("--api", choices=("runner", "store", "async", "both", "all"), default="all")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return execute(args.fixtures, args.accelerator, args.api)
    prepare_fixtures(args.fixtures, args.download or args.download_only)
    if args.download_only:
        return 0
    modes = {"both": ("runner", "store"), "all": ("runner", "store", "async")}
    for api in modes.get(args.api, (args.api,)):
        completed = subprocess.run(
            [sys.executable, "-I", __file__, "--worker", "--fixtures", str(args.fixtures),
             "--accelerator", args.accelerator, "--api", api],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            encoding="utf-8",
            errors="replace",
        )
        try:
            completed.check_returncode()
            check_output(completed.stdout, completed.stderr, args.accelerator, api)
        except (ValueError, subprocess.CalledProcessError):
            print(completed.stdout, file=sys.stderr)
            print(completed.stderr, file=sys.stderr)
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
