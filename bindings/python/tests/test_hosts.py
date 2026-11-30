# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import copy
import ctypes as ct
import gc
import traceback
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from wasmedge import (
    Store,
    StoreBusyError,
    StoreClosedError,
    ValType,
    WasmEdgeError,
    WasmTerminationError,
)

FIXTURES = Path(__file__).parent / "fixtures"
BINARY = FIXTURES / "host-call.wasm"
SIGNATURE = {"params": (ValType.I32, ValType.I32), "results": (ValType.I32,)}


class HostModuleTests(unittest.TestCase):
    def test_aliased_host_keeps_callable_and_preserves_existing_registration(self):
        with Store() as store:
            env = store.host_module("original")
            for duplicate in (copy.copy, copy.deepcopy):
                for owner in (store, env):
                    with self.assertRaises(TypeError):
                        duplicate(owner)

            @env.function("add", **SIGNATURE)
            def add(a, b):
                return a + b

            ref = weakref.ref(add)
            store.register(env, name="env")
            replacement = store.host_module("env")
            with self.assertRaises(WasmEdgeError):
                store.register(replacement)
            with self.assertRaises(WasmEdgeError):
                env.function("later")(lambda: None)
            del add, env
            gc.collect()
            self.assertIsNotNone(ref())
            module = store.module_from_file(BINARY)
            instance = store.instantiate(module, name="guest")
            double = instance.exports["double"]
            with self.assertRaises(WasmEdgeError):
                store.instantiate(module, name="guest")
            self.assertIs(store["guest"], instance)
            self.assertEqual(double(21), 42)
            self.assertEqual(store["env"].exports["add"](12, 30), 42)
        gc.collect()
        self.assertIsNone(ref())
        with self.assertRaises(StoreClosedError):
            double(42)

    def test_result_conversion_and_embedded_nul(self):
        with Store() as store:
            host = store.host_module("host")
            callback_result = (1, 2**40)

            @host.function("pair\0x", results=(ValType.I32, ValType.I64))
            def pair():
                return callback_result

            @host.function("pair")
            def noop():
                return None

            self.assertEqual(set(host.exports), {"pair", "pair\0x"})
            function = host.exports["pair\0x"]
            self.assertEqual(function(), callback_result)
            for invalid, error in [
                ((1,), TypeError),
                ((1, "bad"), TypeError),
                ((1, 2**64), OverflowError),
            ]:
                with self.subTest(invalid=invalid):
                    callback_result = invalid
                    with self.assertRaises(error):
                        function()
            callback_result = (3, 4)
            self.assertEqual(function(), (3, 4))
            self.assertIsNone(host.exports["pair"]())

    def test_exception_from_start_section(self):
        error = LookupError("Python start hook")
        with Store() as store:
            host = store.host_module("env")
            fail = True

            @host.function("add", **SIGNATURE)
            def add(left, right):
                if fail:
                    raise error
                return left + right

            store.register(host)
            module = store.module_from_file(FIXTURES / "host-start.wasm")
            try:
                store.instantiate(module, name="start")
            except LookupError as raised:
                self.assertIs(raised, error)
                self.assertIn(
                    "add",
                    [
                        frame.name
                        for frame in traceback.extract_tb(raised.__traceback__)
                    ],
                )
            else:
                self.fail("guest start section did not propagate the Python error")
            with self.assertRaises(KeyError):
                store["start"]
            fail = False
            self.assertIs(store.instantiate(module, name="start"), store["start"])

    def test_caller_memory_reentry_and_busy_close(self):
        with Store() as store, Store() as other, ThreadPoolExecutor(
            max_workers=1
        ) as executor:
            host = store.host_module("env")
            retained = []

            @host.function("add", **SIGNATURE, with_caller=True)
            def inspect_frame(caller, left, right):
                for duplicate in (copy.copy, copy.deepcopy):
                    with self.assertRaises(TypeError):
                        duplicate(caller)
                memory = caller.memory()
                self.assertEqual(memory.read(0, 5), b"guest")
                memory.write(0, b"saved")
                retained.extend((caller, memory))
                with self.assertRaises(StoreBusyError):
                    store.close()
                with self.assertRaises(StoreBusyError):
                    double(left)
                with self.assertRaises(StoreBusyError):
                    executor.submit(memory.read, 0, 1).result(timeout=5)
                with self.assertRaises(StoreBusyError):
                    executor.submit(store.close).result(timeout=5)
                with self.assertRaises(ValueError):
                    other.validate(module)
                return left + right

            store.register(host)
            module = store.module_from_file(BINARY)
            instance = store.instantiate(module)
            double = instance.exports["double"]
            self.assertEqual(double(21), 42)
            self.assertEqual(instance.exports["memory"].read(0, 5), b"saved")
            with self.assertRaises(StoreClosedError):
                retained[0].memory()
            with self.assertRaises(StoreClosedError):
                retained[1].read(0, 5)

    def test_native_termination_during_start(self):
        from wasmedge._capi import String

        with Store() as store:
            # A native WASI fixture supplies proc_exit to a general embedding store.
            with store._operation():
                strings = ct.POINTER(ct.c_char_p)
                create = store._runtime.declare(
                    "ModuleInstanceCreateWASI",
                    ct.c_void_p,
                    strings,
                    ct.c_uint32,
                    strings,
                    ct.c_uint32,
                    strings,
                    ct.c_uint32,
                )
                native = store._own(
                    create(None, 0, None, 0, None, 0), store._api.module_delete, "WASI"
                )
                result = store._api.register_host(
                    store._executor,
                    store._handle,
                    native,
                    String.wrap(b"wasi_snapshot_preview1"),
                )
                store._runtime.check("register test WASI module", result)
            command = store.module_from_file(FIXTURES / "terminating-start.wasm")
            with self.assertRaises(WasmTerminationError) as raised:
                store.instantiate(command, name="command")
            self.assertEqual(raised.exception.code, 1)
            with self.assertRaises(KeyError):
                store["command"]
            replacement = store.host_module("command")
            store.register(replacement)
            self.assertIs(store["command"], replacement)

    def test_exception_isolation_between_concurrent_stores(self):
        barrier = Barrier(2, timeout=10)

        def run(error):
            with Store() as store:
                host = store.host_module("env")

                @host.function("add", **SIGNATURE)
                def fail(left, right):
                    barrier.wait()
                    raise error

                store.register(host)
                double = store.instantiate(store.module_from_file(BINARY)).exports[
                    "double"
                ]
                with self.assertRaises(LookupError) as caught:
                    double(1)
                return caught.exception

        errors = [KeyError("one"), IndexError("two")]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(run, errors))
        for actual, expected in zip(results, errors, strict=True):
            self.assertIs(actual, expected)
