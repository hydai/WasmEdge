"""Verify that concurrent VMs load their own model under the same alias."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from wasmedge import Model, WasmEdgeError, run_wasi


def check_alias_isolation(fixtures: Path) -> None:
    guest = fixtures / "wasmedge-ggml-basic.wasm"
    valid = fixtures / "stories260K.gguf"

    def invoke(weights: Path) -> tuple[str, int]:
        try:
            result = run_wasi(
                guest,
                args=["default", "Once upon a time, "],
                env={"n_gpu_layers": "0", "n_predict": "2"},
                models=[Model(alias="default", path=weights)],
            )
        except WasmEdgeError as exc:
            return "trap", exc.code
        return "exit", result.exit_code

    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / "invalid.gguf"
        invalid.write_bytes(b"This is not a GGUF model.\n")
        success = invoke(valid)
        failure = invoke(invalid)
        if success != ("exit", 0) or failure == success:
            raise AssertionError(f"unexpected serial results: {success=}, {failure=}")

        barrier = Barrier(2, timeout=30)

        def run_together(weights: Path) -> tuple[str, int]:
            barrier.wait()
            return invoke(weights)

        with ThreadPoolExecutor(max_workers=2) as executor:
            for paths, expected in [
                ((valid, invalid), (success, failure)),
                ((invalid, valid), (failure, success)),
            ]:
                results = tuple(executor.map(run_together, paths))
                if results != expected:
                    raise AssertionError(f"per-VM model mismatch: {results} != {expected}")
    print("Both concurrent VMs observed their own model mapping.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    check_alias_isolation(parser.parse_args().fixtures)
