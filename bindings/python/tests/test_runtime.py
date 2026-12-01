# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import ctypes as ct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, mock_open, patch

from wasmedge import Model, Store, WasmEdgeError, run_wasi
from wasmedge._capi import Runtime, String, new_vm, new_wasi_nn


class RuntimeTests(unittest.TestCase):
    def test_simultaneous_vm_creation_keeps_each_preload_list(self):
        entered = Event()
        release = Event()
        runtime = Mock()
        observed = []
        current = []

        def set_preloads(items, count):
            current[:] = list(items[:count])

        def create_vm(*args):
            if not observed:
                entered.set()
                self.assertTrue(release.wait(timeout=5))
            observed.append(list(current))
            return len(observed)

        runtime.set_preloads.side_effect = set_preloads
        runtime.vm_create.side_effect = create_vm
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(new_vm, runtime, [b"A"], True, False)
            self.assertTrue(entered.wait(timeout=5))
            second = pool.submit(new_vm, runtime, [b"B"], True, False)
            release.set()
            self.assertEqual(first.result(timeout=5), 1)
            self.assertEqual(second.result(timeout=5), 2)
        self.assertEqual(observed, [[b"A"], [b"B"]])
        self.assertEqual(current, [])

    def test_failed_vm_creation_resets_preload_and_frees_configuration(self):
        runtime = Mock()
        runtime.vm_create.return_value = None
        with self.assertRaisesRegex(WasmEdgeError, "create VM"):
            new_vm(runtime, [b"alias"], True, False)
        calls = runtime.set_preloads.call_args_list
        self.assertEqual(list(calls[0].args[0]), [b"alias"])
        self.assertEqual(list(calls[-1].args[0]), [])
        runtime.configure_delete.assert_called_once_with(
            runtime.configure_create.return_value
        )

    def test_failed_nn_module_creation_resets_preloads(self):
        runtime = Mock()
        runtime.plugin_create_module.return_value = None
        with self.assertRaises(WasmEdgeError):
            new_wasi_nn(runtime, [b"alias"], False)
        calls = runtime.set_preloads.call_args_list
        self.assertEqual(list(calls[0].args[0]), [b"alias"])
        self.assertEqual(list(calls[-1].args[0]), [])

    def test_nn_registration_is_explicit_and_preserves_existing_names(self):
        with Store() as store:
            name = "wasi_ephemeral_nn"
            with self.assertRaises(KeyError):
                store[name]
            with self.assertRaises(ValueError):
                store.register_wasi_nn(accelerator="invalid")
            nn = store.register_wasi_nn()
            self.assertIs(store[name], nn)
            self.assertIn("load_by_name", nn.exports)
            with self.assertRaises(WasmEdgeError):
                store.register_wasi_nn()
            self.assertIs(store[name], nn)

    def test_linux_plugin_reports_missing_bmi2(self):
        runtime = Runtime.__new__(Runtime)
        runtime.plugin = None
        runtime.root = Path("unused")
        with (
            patch("sys.platform", "linux"),
            patch("platform.machine", return_value="x86_64"),
            patch("builtins.open", mock_open(read_data="flags : fpu avx2\n")),
        ):
            with self.assertRaisesRegex(WasmEdgeError, "BMI2"):
                runtime.select_plugin(False)

    def test_linux_aarch64_rejects_cuda(self):
        with (
            patch("sys.platform", "linux"),
            patch("platform.machine", return_value="aarch64"),
            self.assertRaisesRegex(ValueError, "Linux x86_64"),
        ):
            run_wasi("unused.wasm", accelerator="cuda")

    def test_model_aliases_are_unique_and_paths_are_readable(self):
        with tempfile.NamedTemporaryFile() as weights:
            model = Model("default", weights.name)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                run_wasi("unused.wasm", models=[model, model])
        with self.assertRaises(FileNotFoundError):
            run_wasi("unused.wasm", models=[model])

    def test_identify_nn_import_reads_exact_length(self):
        runtime = Runtime.__new__(Runtime)
        runtime.import_count = Mock(return_value=1)
        runtime.imports = Mock()
        raw = ct.create_string_buffer(b"wasi_ephemeral_nn.trailing")
        runtime.import_name = Mock(return_value=String(17, raw))
        self.assertTrue(runtime.needs_nn(None))
        runtime.import_name.return_value = String.wrap(b"wasi_ephemeral_nn.extra")
        self.assertFalse(runtime.needs_nn(None))

    def test_duplicate_canonical_preopens(self):
        with tempfile.TemporaryDirectory() as host:
            for left, right in [
                ("data", "/data/"),
                ("data/lib/..", "data/."),
                ("a/../b", "/b"),
                ("../..", "/"),
                ("one/.hidden", "one"),
            ]:
                with self.subTest(left=left, right=right):
                    with self.assertRaisesRegex(ValueError, "duplicate WASI directory"):
                        run_wasi("unused.wasm", preopens={left: host, right: host})

    def test_invalid_env_and_stream_fail_before_vm_creation(self):
        with self.assertRaises(ValueError):
            run_wasi("unused.wasm", env={"a=b": "c"})
        with self.assertRaises(ValueError):
            run_wasi("unused.wasm", args=["a\0b"])
        with self.assertRaises(TypeError):
            run_wasi("unused.wasm", args=[None])
        with self.assertRaises(OSError):
            run_wasi("unused.wasm", stdout=-1)


if __name__ == "__main__":
    unittest.main()
