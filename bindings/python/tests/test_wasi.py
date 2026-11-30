# SPDX-License-Identifier: Apache-2.0

import os
import select
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path

from wasmedge import (
    Store,
    StoreClosedError,
    WasiInstance,
    WasmEdgeError,
    WasmTerminationError,
    run_wasi,
    run_wasi_async,
)

COMMAND = Path(__file__).parent / "fixtures" / "wasi-command.wasm"
WASI = "wasi_snapshot_preview1"


class WasiCommandTests(unittest.TestCase):
    def check_command(self, invoke):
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
                code = invoke(
                    env={"FIXTURE": "value"},
                    preopens={"data": directory},
                    stdin=stdin,
                    stdout=stdout.fileno(),
                    stderr=stderr,
                )
                self.assertEqual(code, 17)
                stdout.seek(0)
                self.assertEqual(stdout.read(), b"argFIXTURE=value/file")
                stderr.seek(0)
                self.assertEqual(stderr.read(), b"from stdin")

    def test_args_env_preopens_stdio_and_nonzero_exit(self):
        def run_command(**options):
            return run_wasi(COMMAND, args=["arg"], **options).exit_code

        self.check_command(run_command)

    def test_async_wasi_command_and_early_exit(self):
        self.check_command(
            lambda **options: run_wasi_async(COMMAND, args=["arg"], **options)
            .result(5)
            .exit_code
        )
        terminating = COMMAND.with_name("terminating-start.wasm")
        self.assertEqual(run_wasi_async(terminating).result(5).exit_code, 17)
        with self.assertRaises(WasmEdgeError):
            run_wasi_async(COMMAND, args=["!"]).result(5)
        with self.assertRaisesRegex(WasmEdgeError, "expected a command export"):
            run_wasi_async(COMMAND.with_name("embedding.wasm")).result(5)

    def test_async_command_pins_streams_and_can_interrupt_a_start_section(self):
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader:
            with os.fdopen(write_fd, "wb") as writer:
                call = run_wasi_async(
                    COMMAND.with_name("wasi-async-start.wasm"), stdout=writer
                )
            try:
                self.assertTrue(select.select([reader], [], [], 5)[0])
                self.assertEqual(reader.read(1), b"!")
            finally:
                call.cancel()
            with self.assertRaises(CancelledError):
                call.result(5)
            self.assertEqual(reader.read(), b"")

    def test_store_command_handles_and_exit(self):
        def run_command(**options):
            with Store() as store:
                wasi = store.register_wasi(argv=("工具", "arg"), **options)
                self.assertIsInstance(wasi, WasiInstance)
                self.assertIs(store[WASI], wasi)
                instance = store.instantiate(store.module_from_file(COMMAND))
                with self.assertRaises(WasmTerminationError) as raised:
                    instance.exports["_start"]()
                self.assertEqual(raised.exception.operation, "invoke")
                memory = instance.exports["memory"]
                argv0 = int.from_bytes(memory.read(0, 4), "little")
                name = "工具".encode() + b"\0"
                self.assertEqual(memory.read(argv0, len(name)), name)
                self.assertEqual(wasi.exports["fd_close"](1), 0)
                code = wasi.exit_code
            with self.assertRaises(StoreClosedError):
                _ = wasi.exit_code
            return code

        self.check_command(run_command)

    def test_guest_trap(self):
        with self.assertRaises(WasmEdgeError) as caught:
            run_wasi(COMMAND, args=["!"])
        self.assertIsInstance(caught.exception.category, int)
        self.assertNotEqual(caught.exception.code, 0)

    def test_store_trap_and_exit_status_isolation(self):
        with Store() as first, Store() as second:
            first_wasi = first.register_wasi(argv=["first", "!"])
            second_wasi = second.register_wasi()
            command = first.instantiate(first.module_from_file(COMMAND))
            with self.assertRaises(WasmEdgeError) as trap:
                command.exports["_start"]()
            self.assertNotIsInstance(trap.exception, WasmTerminationError)
            terminating = COMMAND.with_name("terminating-start.wasm")
            with self.assertRaises(WasmTerminationError):
                second.instantiate(second.module_from_file(terminating))
            self.assertEqual(first_wasi.exit_code, 0)
            self.assertEqual(second_wasi.exit_code, 17)

    def test_failed_registration_releases_streams_and_can_retry(self):
        read_fd, write_fd = os.pipe()
        with (
            os.fdopen(read_fd, "rb", buffering=0) as reader,
            os.fdopen(write_fd, "wb", buffering=0) as writer,
            Store() as store,
        ):
            os.set_blocking(read_fd, False)
            with self.assertRaises(OSError):
                store.register_wasi(stdout=writer, stderr=-1)
            with self.assertRaises(KeyError):
                store[WASI]
            wasi = store.register_wasi()
            with self.assertRaises(WasmEdgeError):
                store.register_wasi(stdout=writer)
            self.assertIs(store[WASI], wasi)
            writer.close()
            self.assertEqual(reader.read(), b"")

    def test_register_wasi_preserves_existing_host_module(self):
        with Store() as store:
            host = store.host_module(WASI)
            store.register(host)
            with self.assertRaises(WasmEdgeError):
                store.register_wasi()
            self.assertIs(store[WASI], host)

    def test_store_owns_stream_duplicate_until_close(self):
        read_fd, write_fd = os.pipe()
        with (
            os.fdopen(read_fd, "rb", buffering=0) as reader,
            os.fdopen(write_fd, "wb", buffering=0) as writer,
        ):
            os.set_blocking(read_fd, False)
            with Store() as store:
                store.register_wasi(stdout=writer)
                writer.close()
                self.assertIsNone(reader.read())
            self.assertEqual(reader.read(), b"")
