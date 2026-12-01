# SPDX-License-Identifier: Apache-2.0

import os
import select
import tempfile
import unittest
from concurrent.futures import CancelledError
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from wasmedge import (
    Store,
    StoreBusyError,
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

    def test_reinitialize_updates_linked_guest_and_keeps_open_guest_files(self):
        with Store() as store, ExitStack() as files:

            def environment(label):
                directory = Path(files.enter_context(tempfile.TemporaryDirectory()))
                (directory / "sentinel").write_bytes(label.encode())
                stdin, stdout, stderr = (
                    files.enter_context(tempfile.TemporaryFile()) for _ in range(3)
                )
                stdin.write(label.encode())
                stdin.seek(0)
                return dict(
                    argv=["guest", label],
                    env={"LABEL": label},
                    preopens={"data": directory},
                    stdin=stdin,
                    stdout=stdout,
                    stderr=stderr,
                )

            first, second = environment("one"), environment("two")
            wasi = store.register_wasi(**first)
            guest = store.instantiate(store.module_from_file(COMMAND))
            start = guest.exports["_start"]
            with self.assertRaises(WasmTerminationError):
                start()
            self.assertEqual(wasi.exit_code, 17)
            opened = int.from_bytes(guest.exports["memory"].read(64, 4), "little")
            wasi.reinitialize(**second)
            self.assertEqual(wasi.exit_code, 0)
            self.assertIs(store[WASI], wasi)
            with os.fdopen(wasi.duplicate_fd(opened), "rb") as old:
                old.seek(0)
                self.assertEqual(old.read(), b"one")
            with self.assertRaises(WasmTerminationError):
                start()
            for options, label in ((first, b"one"), (second, b"two")):
                options["stdout"].seek(0)
                options["stderr"].seek(0)
                self.assertEqual(
                    options["stdout"].read(), label + b"LABEL=" + label * 2
                )
                self.assertEqual(options["stderr"].read(), label)
            wasi.reinitialize()
            with self.assertRaises(KeyError):
                wasi.duplicate_fd(3)
            with guest.exports["memory"].view(0, 1):
                with self.assertRaises(StoreBusyError):
                    wasi.reinitialize()
        with self.assertRaises(StoreClosedError):
            wasi.reinitialize()

    def test_reinitialize_releases_streams_and_preserves_renumbered_stream(self):
        read_fd, write_fd = os.pipe()
        with (
            os.fdopen(read_fd, "rb", buffering=0) as reader,
            os.fdopen(write_fd, "wb") as writer,
            Store() as store,
            tempfile.TemporaryDirectory() as tmp,
            tempfile.TemporaryFile() as other,
        ):
            os.set_blocking(read_fd, False)
            (Path(tmp) / "sentinel").write_bytes(b"first")
            wasi = store.register_wasi(
                argv=["guest", "one"],
                env={"X": "x"},
                preopens={"data": tmp},
                stdin=other,
                stdout=other,
                stderr=writer,
            )
            guest = store.instantiate(store.module_from_file(COMMAND))
            with self.assertRaises(WasmTerminationError):
                guest.exports["_start"]()
            opened = int.from_bytes(guest.exports["memory"].read(64, 4), "little")
            self.assertEqual(wasi.exports["fd_renumber"](2, opened), 0)
            writer.close()
            with self.assertRaises(OSError):
                wasi.reinitialize(stdout=other, stderr=-1)
            self.assertEqual(wasi.exit_code, 17)
            wasi.reinitialize()
            with os.fdopen(wasi.duplicate_fd(opened), "wb") as original:
                original.write(b"kept")
            self.assertEqual(reader.read(), b"kept")
            store.close()
            self.assertEqual(reader.read(), b"")

        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb", buffering=0) as reader, Store() as store:
            os.set_blocking(read_fd, False)
            with os.fdopen(write_fd, "wb") as writer:
                wasi = store.register_wasi(stdout=writer)
                for _ in range(3):
                    wasi.reinitialize(stdout=writer)
            self.assertIsNone(reader.read())
            wasi.reinitialize()
            self.assertEqual(reader.read(), b"")

    def test_shared_environment_keeps_streams_and_preopens_until_last_store(self):
        with Store() as owner, Store() as other, tempfile.TemporaryDirectory() as tmp:
            wasi = owner.register_wasi(preopens={"one": tmp})
            other.register(wasi)
            borrowed = other["wasi_snapshot_preview1"]
            borrowed.reinitialize(preopens={"one": tmp, "two": tmp})
            owner.close()
            fd = borrowed.duplicate_fd(4)
            os.close(fd)
            borrowed.reinitialize(argv=["worker"])
            with self.assertRaises(KeyError):
                borrowed.duplicate_fd(4)
            self.assertEqual(borrowed.exit_code, 0)
            with self.assertRaises(StoreClosedError):
                wasi.duplicate_fd(1)

    def test_reinitialize_failure_after_preflight_clears_partial_preopens(self):
        with Store() as store, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vanishing = root / "vanishing"
            vanishing.mkdir()
            wasi = store.register_wasi(preopens={"old": root})
            native_init = store._runtime.init_wasi

            def remove_directory_before_init(*args):
                if vanishing.exists():
                    vanishing.rmdir()
                return native_init(*args)

            with patch.object(
                store._runtime, "init_wasi", side_effect=remove_directory_before_init
            ):
                with self.assertRaisesRegex(WasmEdgeError, "could not map guest fd"):
                    wasi.reinitialize(preopens={"keep": root, "lost": vanishing})
            with self.assertRaises(KeyError):
                wasi.duplicate_fd(3)
            wasi.reinitialize(preopens={"new": root})
            fd = wasi.duplicate_fd(3)
            try:
                self.assertTrue(os.path.samefile(fd, root))
            finally:
                os.close(fd)

    def test_reinitialize_preflight_failure_keeps_existing_mapping(self):
        with Store() as store, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vanishing = root / "vanishing"
            vanishing.mkdir()
            wasi = store.register_wasi(preopens={"original": root})
            create = store._runtime.create_wasi

            def prepare_after_removal(*args):
                vanishing.rmdir()
                return create(*args)

            with patch.object(
                store._runtime, "create_wasi", side_effect=prepare_after_removal
            ):
                with self.assertRaisesRegex(WasmEdgeError, "could not map guest fd"):
                    wasi.reinitialize(preopens={"new": vanishing})
            fd = wasi.duplicate_fd(3)
            try:
                self.assertTrue(os.path.samefile(fd, root))
            finally:
                os.close(fd)

    def test_new_preopen_cannot_overwrite_guest_opened_slot(self):
        from wasmedge import _wasi

        with Store() as store, tempfile.TemporaryDirectory() as tmp:
            wasi = store.register_wasi()
            lookup = _wasi.native_fd

            def occupied(runtime, handle, number):
                if handle == wasi._handle and number == 3:
                    return 123
                return lookup(runtime, handle, number)

            with patch.object(_wasi, "native_fd", side_effect=occupied):
                with self.assertRaisesRegex(
                    WasmEdgeError, "occupies a new preopen slot"
                ):
                    wasi.reinitialize(preopens={"new": tmp})
            with self.assertRaises(KeyError):
                wasi.duplicate_fd(3)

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
