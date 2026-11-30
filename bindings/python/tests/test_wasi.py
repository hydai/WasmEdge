# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path

from wasmedge import WasmEdgeError, run_wasi

COMMAND = Path(__file__).parent / "fixtures" / "wasi-command.wasm"


class WasiCommandTests(unittest.TestCase):
    def test_args_env_preopens_stdio_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "sentinel").write_bytes(b"/file")
            with (
                tempfile.TemporaryFile() as stdin,
                tempfile.TemporaryFile() as stdout,
                tempfile.TemporaryFile() as stderr,
            ):
                stdin.write(b"from stdin")
                stdin.seek(0)
                result = run_wasi(
                    COMMAND,
                    args=["arg"],
                    env={"FIXTURE": "value"},
                    preopens={"data": directory},
                    stdin=stdin,
                    stdout=stdout,
                    stderr=stderr,
                )
                self.assertEqual(result.exit_code, 17)
                stdout.seek(0)
                self.assertEqual(stdout.read(), b"argFIXTURE=value/file")
                stderr.seek(0)
                self.assertEqual(stderr.read(), b"from stdin")

    def test_guest_trap(self):
        with self.assertRaises(WasmEdgeError) as caught:
            run_wasi(COMMAND, args=["!"])
        self.assertIsInstance(caught.exception.category, int)
        self.assertNotEqual(caught.exception.code, 0)
