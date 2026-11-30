# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import math
import unittest
from pathlib import Path

from wasmedge import Store, ValType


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
        self.exports = self.store.instantiate(self.store.module_from_file(GUEST)).exports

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

    def test_reference_types_reflect_but_are_rejected_before_guest_runs(self):
        param = self.exports["with_funcref"]
        result = self.exports["returns_externref"]
        self.assertEqual(param.type.params, (ValType.FUNCREF,))
        self.assertEqual(result.type.results, (ValType.EXTERNREF,))
        with self.assertRaises(NotImplementedError):
            param(None)
        with self.assertRaises(NotImplementedError):
            result()
        self.assertEqual(self.exports["entered"].value, 0)
