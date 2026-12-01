# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from wasmedge import (
    LogLevel,
    Preopen,
    ResultCode,
    Store,
    StoreClosedError,
    ValType,
    WasmEdgeError,
    capture_logs,
    get_log_level,
    runtime_version,
    set_log_level,
)

FIXTURES = Path(__file__).parent / "fixtures"


class RuntimeServiceTests(unittest.TestCase):
    def test_name_lifecycle_and_caller(self):
        frames = []
        with Store() as store:
            host = store.host_module("original", data={"offset": 1})

            @host.function(
                "add",
                params=(ValType.I32, ValType.I32),
                results=(ValType.I32,),
                with_caller=True,
            )
            def add(caller, left, right):
                frames.append((caller, caller.module_name, caller.export_names))
                self.assertIs(caller.store, store)
                return left + right + host.data["offset"]

            store.register(host, name="env")
            module = store.module_from_file(FIXTURES / "host-call.wasm")
            guest = store.instantiate(module, name="guest")
            store.register(guest, name="old")
            self.assertEqual(guest.exports["double"](10), 21)
            frame, name, exports = frames[-1]
            self.assertEqual(name, "guest")
            self.assertEqual(set(exports), {"memory", "double"})
            with self.assertRaises(StoreClosedError):
                _ = frame.export_names
            before = store.modules
            self.assertEqual(host.name, "original")
            store.unregister("env")
            self.assertIn("env", before)
            self.assertNotIn("env", store.modules)
            with self.assertRaises(KeyError):
                store.unregister("env")
            with self.assertRaises(WasmEdgeError):
                store.instantiate(module)
            fresh = store.host_module("env")
            fresh.function(
                "add", params=(ValType.I32, ValType.I32), results=(ValType.I32,)
            )(lambda a, b: a - b)
            store.register(fresh)
            self.assertEqual(store.instantiate(module).exports["double"](10), 0)
            self.assertEqual(store["old"].exports["double"](10), 21)
            store.unregister("guest")
            self.assertIs(store["old"], guest)

    def test_frame_exports_borrow_data_and_retain_function_references(self):
        retained = []
        with Store() as store:
            host = store.host_module("env")

            @host.function(
                "add",
                params=(ValType.I32, ValType.I32),
                results=(ValType.I32,),
                with_caller=True,
            )
            def add(caller, left, right):
                exports = caller.exports
                memory = exports["memory"]
                self.assertEqual(memory.read(0, 5), b"guest")
                target = exports["double"]
                self.assertEqual(target.type.results, (ValType.I32,))
                retained.append((exports, memory, target))
                return left + right

            store.register(host)
            mod = store.instantiate(store.module_from_file(FIXTURES / "host-call.wasm"))
            self.assertEqual(mod.exports["double"].call_async(9).result(5), 18)
            exports, memory, target = retained[0]
            with self.assertRaises(StoreClosedError):
                _ = len(exports)
            with self.assertRaises(StoreClosedError):
                memory.read(0, 1)
            self.assertEqual(target(3), 6)

    def test_wasi_replacement_and_read_only_directory(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as out:
            with Store() as store:
                wasi = store.register_wasi(
                    stdout=out, preopens={"assets": Preopen(root, read_only=True)}
                )
                fd = wasi.duplicate_fd(1)
                with os.fdopen(fd, "wb") as owned:
                    owned.write(b"guest stdout")
                with self.assertRaises(KeyError):
                    wasi.duplicate_fd(999)
                store.unregister("wasi_snapshot_preview1")
                second = store.register_wasi()
                self.assertIsNot(wasi, second)
                with self.assertRaises(KeyError):
                    second.duplicate_fd(3)
                directory_fd = wasi.duplicate_fd(3)
                try:
                    self.assertTrue(os.path.samefile(directory_fd, root))
                finally:
                    os.close(directory_fd)
            out.seek(0)
            self.assertEqual(out.read(), b"guest stdout")
        for readonly in (True, False):
            with self.subTest(
                readonly=readonly
            ), tempfile.TemporaryDirectory() as root, Store() as store:
                store.register_wasi(
                    preopens={"data": Preopen(root, read_only=readonly)}
                )
                guest = store.instantiate(
                    store.module_from_file(FIXTURES / "wasi-rights.wasm")
                )
                status = guest.exports["create_file"]()
                self.assertEqual(status == 0, not readonly)
                self.assertEqual((Path(root) / "entry").exists(), not readonly)

    def test_result_codes_use_native_success_and_messages(self):
        for code, ok, message in (
            (0, True, "success"),
            (1, True, "terminated"),
            (0x040A, False, "unreachable"),
        ):
            with self.subTest(code=code):
                status = ResultCode(code)
                self.assertEqual(bool(status), ok)
                self.assertEqual(status.message, message)
                self.assertEqual(str(status), message)
        user = ResultCode(0, category=1)
        self.assertFalse(user)
        self.assertEqual(user.message, "user defined error code")
        self.assertIsNone(ResultCode(0xFFFFFF).message)
        with self.assertRaises(OverflowError):
            ResultCode(1 << 24)
        with self.assertRaises(ValueError):
            ResultCode(0, category=2)

    def test_native_log_capture_and_version(self):
        version = runtime_version()
        self.assertEqual((version.major, version.minor, version.patch), (0, 18, 1))
        self.assertEqual(version.string, "0.18.1")
        with self.assertRaises(TypeError):
            set_log_level(4)
        self.addCleanup(set_log_level, LogLevel.INFO)
        with Store() as store, capture_logs() as outer:
            set_log_level(LogLevel.ERROR)
            self.assertIs(get_log_level(), LogLevel.ERROR)
            with capture_logs() as inner, self.assertRaises(WasmEdgeError):
                store.module_from_bytes(b"invalid")
            messages = inner.drain()
            self.assertTrue(messages)
            self.assertEqual(outer.drain(), messages)
            self.assertTrue(
                all(m.message and m.level == LogLevel.ERROR for m in messages)
            )
            self.assertTrue(all(m.timestamp > 0 for m in messages))
            set_log_level(LogLevel.OFF)
            with self.assertRaises(WasmEdgeError):
                store.module_from_bytes(b"invalid")
            self.assertEqual(outer.drain(), ())
            self.assertEqual(inner.drain(), ())

    def test_host_callback_cannot_replace_active_native_logger(self):
        with Store() as store:
            host = store.host_module("env")

            @host.function("capture")
            def start_capture():
                with capture_logs():
                    pass

            with self.assertRaisesRegex(WasmEdgeError, "native work is in progress"):
                host.exports["capture"]()
            with capture_logs():
                host.exports["capture"]()

    def test_generic_plugin_loading(self):
        # Use a fresh process because the native plugin registry persists across stores.
        program = """
from wasmedge import Store, load_plugins, plugins
import tempfile
with tempfile.TemporaryDirectory() as root:
    assert load_plugins(root) == ()
    try:
        load_plugins(root + "/missing")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing plugin path accepted")
load_plugins()
plugin = next(p for p in plugins() if p.name == "wasi_logging")
assert "wasi:logging/logging" in plugin.modules
assert load_plugins() == ()
with Store() as store:
    try:
        store.register_plugin(plugin, "missing")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown module accepted")
    logging = store.register_plugin(plugin, "wasi:logging/logging", name="logging")
    assert store["logging"] is logging and "log" in logging.exports
"""
        subprocess.run([sys.executable, "-B", "-c", program], check=True, timeout=30)
