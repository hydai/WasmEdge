# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import gc
import math
import unittest
import weakref
from pathlib import Path

from wasmedge import (
    Config,
    ExternRef,
    GlobalType,
    Limits,
    Proposal,
    Store,
    TableType,
    ValType,
    WasmEdgeError,
)


GUEST = Path(__file__).parent / "fixtures" / "embedding-values.wasm"
KINDS = (ValType.V128, ValType.F32, ValType.F64)


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.addCleanup(self.store.close)
        host = self.store.host_module("env")
        self.host_result = lambda *args: args

        @host.function("echo", params=KINDS, results=KINDS)
        def echo(*args):
            return self.host_result(*args)

        self.store.register(host)
        self.exports = self.store.instantiate(
            self.store.module_from_file(GUEST)
        ).exports

    def test_float_and_vector_roundtrip_through_callback(self):
        call = self.exports["roundtrip"]
        vector = bytes(range(16))
        actual, rounded, negative_zero = call(memoryview(vector), 16777217, -0.0)
        self.assertEqual(actual, vector)
        self.assertEqual(rounded, 16777216.0)
        self.assertEqual(math.copysign(1, negative_zero), -1)
        _, nan, infinity = call(vector, math.nan, -math.inf)
        self.assertTrue(math.isnan(nan))
        self.assertEqual(infinity, -math.inf)
        _, negative_zero, nan = call(vector, -0.0, math.nan)
        self.assertEqual(math.copysign(1, negative_zero), -1)
        self.assertTrue(math.isnan(nan))

    def test_reject_bad_arguments_and_callback_results_then_reuse(self):
        call = self.exports["roundtrip"]
        vector = bytes(range(16))
        with self.assertRaises(ValueError):
            call(vector[:-1], 1, 2)
        with self.assertRaises(TypeError):
            call(vector, "1.0", 2)
        for invalid, error in [
            ((vector, 1), TypeError),
            ((vector, 1, object()), TypeError),
            ((b"x", 1, 2), ValueError),
        ]:
            with self.subTest(invalid=invalid):
                self.host_result = lambda *args: invalid
                with self.assertRaises(error):
                    call(vector, 1, 2)
        self.host_result = lambda *args: args
        self.assertEqual(call(vector, 1, 2), (vector, 1.0, 2.0))

    def test_reference_types_reflect_and_accept_null(self):
        param = self.exports["with_funcref"]
        result = self.exports["returns_externref"]
        self.assertEqual(param.type.params, (ValType.FUNCREF,))
        self.assertEqual(result.type.results, (ValType.EXTERNREF,))
        with self.assertRaises(TypeError):
            param(object())
        self.assertEqual(self.exports["entered"].value, 0)
        self.assertIsNone(param(None))
        self.assertIsNone(result())
        self.assertEqual(self.exports["entered"].value, 1)


class ReferenceTests(unittest.TestCase):
    def test_roundtrip_and_store_lifetimes(self):
        class Payload:
            pass

        kinds = (ValType.FUNCREF, ValType.EXTERNREF)
        with Store() as store, Store() as other:
            host = store.host_module("env")
            table = host.add_table(
                "objects", TableType(ValType.EXTERNREF, Limits(1, 2))
            )
            payload = Payload()
            weak = weakref.ref(payload)
            glob = host.add_global("obj", GlobalType(ValType.EXTERNREF, True), payload)
            function_glob = host.add_global(
                "target", GlobalType(ValType.FUNCREF, True), None
            )
            seen = []

            @host.function("echo", params=kinds, results=kinds)
            def echo(func, obj):
                seen.append(obj)
                return func, obj

            store.register(host)
            exports = store.instantiate(
                store.module_from_file(GUEST.with_name("reference-values.wasm"))
            ).exports
            call = exports["roundtrip"]
            target = exports["guest_ref"]()
            self.assertEqual(target(8), 9)
            result, value = call(target, payload)
            self.assertIs(value, payload)
            self.assertIs(seen.pop(), payload)
            self.assertEqual(result(9), 10)
            self.assertIs(glob.value, payload)
            self.assertIs(table[0], payload)
            self.assertEqual(function_glob.value(10), 11)
            self.assertEqual(call(None, None), (None, None))
            self.assertIsNone(glob.value)
            self.assertIsNone(table[0])
            self.assertIsNone(function_glob.value)
            owner = other.host_module("other")

            @owner.function("f")
            def f():
                pass

            with self.assertRaises(ValueError):
                call(owner.exports["f"], None)
            with self.assertRaises(ValueError):
                function_glob.value = owner.exports["f"]
            table[0] = []
            self.assertIs(call(None, table[0])[1], table[0])
            seen.clear()
            del payload, value
            gc.collect()
            self.assertIsNotNone(weak())
        gc.collect()
        self.assertIsNone(weak())

    def test_guest_externalized_objects_and_indexed_types(self):
        with Store(
            Config(enable_proposals={Proposal.GC, Proposal.FUNCTION_REFERENCES})
        ) as store, Store() as other:
            exports = store.instantiate(
                store.module_from_file(GUEST.with_name("reference-gc.wasm"))
            ).exports
            exports["make"](73)
            obj = exports["object"].value
            self.assertIsInstance(obj, ExternRef)
            self.assertEqual(exports["unbox"](obj), 73)
            host = other.host_module("foreign")
            with self.assertRaises(ValueError):
                host.add_global("foreign", GlobalType(ValType.EXTERNREF, False), obj)
            indexed = exports["indexed"]
            self.assertEqual(indexed.type.params, (ValType.REF_NULL,))
            self.assertEqual(indexed.type.results, (ValType.REF,))
            with self.assertRaises(NotImplementedError):
                indexed(None)
            self.assertEqual(exports["entered"].value, 0)

    def test_references_published_by_failed_start_sections(self):
        config = Config(enable_proposals={Proposal.GC, Proposal.FUNCTION_REFERENCES})
        with Store(config) as store:
            captured = []
            host = store.host_module("capture")

            @host.function("capture", params=(ValType.FUNCREF, ValType.EXTERNREF))
            def capture(func, obj):
                captured.append((func, obj))

            store.register(host, name="env")
            failed = store.module_from_file(GUEST.with_name("reference-start.wasm"))
            for name in (None, "failed"):
                with self.assertRaises(WasmEdgeError):
                    store.instantiate(failed, name=name)
            exports = store.instantiate(
                store.module_from_file(GUEST.with_name("reference-gc.wasm"))
            ).exports
            self.assertEqual(len(captured), 2)
            for func, obj in captured:
                self.assertEqual(func(4), 5)
                self.assertEqual(exports["unbox"](obj), 21)

    def test_host_cost(self):
        with Store(Config(measure_cost=True)) as store:
            host = store.host_module("meter")
            with self.assertRaises(OverflowError):
                host.function("negative", cost=-1)
            with self.assertRaises(OverflowError):
                host.function("huge", cost=2**64)

            @host.function("work", cost=57)
            def work():
                pass

            self.assertIsNone(host.exports["work"]())
            self.assertEqual(store.statistics.total_cost, 57)
