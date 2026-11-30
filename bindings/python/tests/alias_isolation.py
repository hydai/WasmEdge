"""Verify model alias isolation across command VMs and embedding stores."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from wasmedge import Model, Store, WasmEdgeError, WasmTerminationError, run_wasi, run_wasi_async


def check_alias_isolation(fixtures: Path) -> None:
    guest = fixtures / "wasmedge-ggml-basic.wasm"
    valid = fixtures / "stories260K.gguf"

    def invoke(api: str, weights: Path) -> tuple[str, int]:
        args = ["default", "Once upon a time, "]
        env = {"n_gpu_layers": "0", "n_predict": "2"}
        models = [Model(alias="default", path=weights)]
        try:
            if api in ("runner", "async"):
                if api == "async":
                    result = run_wasi_async(guest, args=args, env=env, models=models).result(30)
                else:
                    result = run_wasi(guest, args=args, env=env, models=models)
                return "exit", result.exit_code
            with Store() as store:
                wasi = store.register_wasi(argv=[guest.name, *args], env=env)
                store.register_wasi_nn(models=models)
                try:
                    store.instantiate(store.module_from_file(guest)).exports["_start"]()
                except WasmTerminationError:
                    return "exit", wasi.exit_code
                return "exit", 0
        except WasmEdgeError as exc:
            return "trap", exc.code

    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / "invalid.gguf"
        invalid.write_bytes(b"This is not a GGUF model.\n")
        success = invoke("runner", valid)
        failure = invoke("runner", invalid)
        if success != ("exit", 0) or failure == success:
            raise AssertionError(f"unexpected serial results: {success=}, {failure=}")

        barrier = Barrier(2, timeout=30)

        def run_together(api, weights):
            barrier.wait()
            return invoke(api, weights)

        with ThreadPoolExecutor(max_workers=2) as executor:
            for apis in (("runner", "runner"), ("store", "store"), ("runner", "store"), ("async", "async"), ("async", "store")):
                for paths, expected in [
                    ((valid, invalid), (success, failure)),
                    ((invalid, valid), (failure, success)),
                ]:
                    results = tuple(executor.map(run_together, apis, paths))
                    if results != expected:
                        raise AssertionError(f"{apis} model mismatch: {results} != {expected}")
    print("Concurrent runners and stores observed their own model mappings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    check_alias_isolation(parser.parse_args().fixtures)
