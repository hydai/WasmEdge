# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import gc
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from wasmedge import (
    Config,
    FuncType,
    GlobalType,
    Limits,
    MemoryType,
    Proposal,
    RunMode,
    Store,
    StoreBusyError,
    StoreClosedError,
    TableType,
    TagType,
    ValType,
    WasmEdgeError,
)

FIXTURES = Path(__file__).parent / "fixtures"
GUEST = FIXTURES / "embedding.wasm"
FIB = FuncType((ValType.I32,), (ValType.I32,))


class EmbeddingTests(unittest.TestCase):
    def test_module_and_independent_instances(self):
        with Store() as store:
            module = store.module_from_file(GUEST)
            store.validate(module)
            loaded = store.module_from_bytes(bytearray(module.serialize()))
            self.assertEqual(module.imports, ())
            descriptors = {item.name: item.type for item in module.exports}
            self.assertEqual(module.exports, loaded.exports)
            self.assertEqual(descriptors["fib"], FIB)
            self.assertEqual(
                descriptors["memory"], MemoryType(Limits(1, 3, False, False))
            )
            self.assertEqual(descriptors["counter"], GlobalType(ValType.I32, True))
            self.assertEqual(
                descriptors["table"],
                TableType(ValType.FUNCREF, Limits(2, 4, False, False)),
            )
            first = store.instantiate(module, name="math")
            fib = first.exports["fib"]
            self.assertIs(store["math"], first)
            second = store.instantiate(module)
            self.assertEqual(fib.type, FIB)
            self.assertEqual(fib(10), 55)
            self.assertEqual(second.exports["fib"](10), 55)
            self.assertEqual(first.exports["increment"](), 1)
            self.assertEqual(first.exports["increment"](), 2)
            self.assertEqual(second.exports["increment"](), 1)
            self.assertEqual(set(first.exports), descriptors.keys())
            self.assertIsNone(first.exports["noop\0茶"]())
            self.assertEqual(
                first.exports["mixed"](-5, 2**48, 1.25, -2.0),
                (-2.0, -5, 1.25, 2**48),
            )
            with self.assertRaises(KeyError):
                _ = first.exports["noop"]
            with self.assertRaises(OverflowError):
                fib(2**31)
            with self.assertRaises(TypeError):
                fib()
            with self.assertRaises(WasmEdgeError) as trap:
                first.exports["trap"]()
            self.assertEqual(trap.exception.operation, "invoke")
            self.assertIsInstance(trap.exception.code, int)
            self.assertEqual(fib(6), 8)
            self.assertEqual(store.instantiate(loaded).exports["fib"](7), 13)
        with self.assertRaises(StoreClosedError):
            fib(2)
        store.close()

    def test_export_keeps_ownership_root_alive(self):
        def export():
            store = Store()
            return store.instantiate(store.module_from_file(GUEST)).exports["fib"]

        fib = export()
        gc.collect()
        self.assertEqual(fib(8), 21)

    def test_failure_stages(self):
        with Store() as store, Store() as other:
            with self.assertRaises(WasmEdgeError) as parse:
                store.module_from_bytes(b"bogus")
            self.assertEqual(parse.exception.operation, "parse module")
            # A function declares an i32 result and reaches its end with an empty stack.
            invalid = bytes.fromhex(
                "0061736d01000000 0105016000017f 03020100 0a040102000b"
            )
            parsed = store.module_from_bytes(invalid)
            with self.assertRaises(WasmEdgeError) as validation:
                store.validate(parsed)
            self.assertEqual(validation.exception.operation, "validate module")
            imports = store.module_from_file(FIXTURES / "host-call.wasm")
            self.assertEqual(
                [(i.module, i.name, i.kind, i.type) for i in imports.imports],
                [
                    (
                        "env",
                        "add",
                        "function",
                        FuncType((ValType.I32, ValType.I32), (ValType.I32,)),
                    )
                ],
            )
            with self.assertRaises(WasmEdgeError) as linking:
                store.instantiate(imports)
            self.assertEqual(linking.exception.operation, "instantiate")
            with self.assertRaises(WasmEdgeError) as other_linking:
                other.instantiate(imports)
            self.assertEqual(other_linking.exception.operation, "instantiate")
            self.assertEqual(
                store.instantiate(store.module_from_file(GUEST)).exports["fib"](2), 1
            )

    def test_share_module_after_parser_close_without_reparsing(self):
        def parse():
            with Store() as origin:
                module = origin.module_from_file(GUEST)
                return module, weakref.ref(origin)

        module, origin = parse()
        gc.collect()
        self.assertIsNone(origin())
        self.assertIn(b"fib", module.serialize())
        self.assertIn("fib", {exp.name for exp in module.exports})
        with (
            Store(Config(count_instructions=True, max_memory_pages=1)) as left,
            Store(Config(allow_af_unix=True)) as right,
            patch.object(Store, "_parse", side_effect=AssertionError("reparsed AST")),
            patch.object(
                type(module), "serialize", side_effect=AssertionError("serialized AST")
            ),
        ):
            left.validate(module)
            a = left.instantiate(module).exports
            b = right.instantiate(module).exports
            self.assertEqual(
                [a["increment"](), a["increment"](), b["increment"]()], [1, 2, 1]
            )
            self.assertEqual(a["grow"](1), -1)
            self.assertEqual(b["grow"](1), 1)
            self.assertEqual(right.run_async(module, "increment").result(5), 1)
            self.assertGreater(left.statistics.instruction_count, 0)

    def test_module_rejects_incompatible_parser_profiles(self):
        with Store(Config(enable_proposals={Proposal.SIMD})) as origin:
            module = origin.module_from_file(GUEST)
        for config in (
            Config(disable_proposals={Proposal.SIMD}),
            Config(run_mode=RunMode.AOT),
        ):
            with self.subTest(config=config), Store(config) as store:
                with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                    store.validate(module)
                with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                    store.instantiate(module)
                with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                    store.run_async(module, "fib", 10)
        with Store() as store:
            self.assertEqual(store.instantiate(module).exports["fib"](5), 5)

    def test_shared_module_allows_concurrent_callbacks_in_independent_stores(self):
        with Store() as origin:
            module = origin.module_from_file(FIXTURES / "host-call.wasm")
        gate = Barrier(2)

        def invoke(offset, use_async):
            with Store() as store:
                host = store.host_module("env")

                @host.function(
                    "add", params=(ValType.I32, ValType.I32), results=(ValType.I32,)
                )
                def add(a, b):
                    gate.wait(5)
                    return a + b + offset

                store.register(host)
                if use_async:
                    return store.run_async(module, "double", 10).result(5)
                return store.instantiate(module).exports["double"](10)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(invoke, 1, True)
            second = pool.submit(invoke, 2, False)
            self.assertEqual([first.result(10), second.result(10)], [21, 22])

    def test_failed_start_pins_shared_module_for_escaped_references(self):
        config = Config(enable_proposals={Proposal.GC, Proposal.FUNCTION_REFERENCES})
        with Store(config) as origin:
            module = origin.module_from_file(FIXTURES / "reference-start.wasm")
        ref = weakref.ref(module)
        with Store(config) as target:
            captured = []
            env = target.host_module("env")

            @env.function("capture", params=(ValType.FUNCREF, ValType.EXTERNREF))
            def capture(func, obj):
                captured.append(func)

            target.register(env)
            with self.assertRaises(WasmEdgeError):
                target.instantiate(module)
            del module
            gc.collect()
            self.assertIsNotNone(ref())
            self.assertEqual(captured[0](2), 3)
        gc.collect()
        self.assertIsNone(ref())

    def test_memory_bounds_and_growth(self):
        with Store() as store:
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            memory = exports["memory"]
            self.assertEqual(memory.size, 1)
            memory.write(65532, memoryview(b"a0b0c0d")[::2])
            snapshot = memory.read(65532, 4)
            self.assertEqual(snapshot, b"abcd")
            self.assertEqual(exports["read_byte"](65535), ord("d"))
            self.assertEqual(memory.read(65536, 0), b"")
            memory.write(65536, b"")
            for offset, length in [(65536, 1), (65537, 0), (1, 2**64 - 1)]:
                with self.assertRaises(IndexError):
                    memory.read(offset, length)
            with self.assertRaises(OverflowError):
                memory.write(-1, b"")
            self.assertEqual(exports["grow"](1), 1)
            self.assertEqual(memory.grow(1), 2)
            memory.write(65532, b"efgh")
            self.assertEqual(snapshot, b"abcd")
            self.assertEqual(memory.size, 3)
            with self.assertRaises(WasmEdgeError):
                memory.grow(1)
        with self.assertRaises(StoreClosedError):
            memory.read(0, 0)

    def test_zero_copy_memory_view_and_store_lease(self):
        with Store() as store:
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            memory = exports["memory"]
            grow = exports["grow"]
            load = exports["read_byte"]
            with memory.view(65532, 4) as root:
                self.assertIsInstance(root, memoryview)
                self.assertEqual(root.format, "B")
                root[:] = b"abcd"
                tail = root[2:]
                backing = tail.obj
                with self.assertRaises(StoreBusyError):
                    store.close()
                with self.assertRaises(StoreBusyError):
                    memory.grow(1)
                with self.assertRaises(StoreBusyError):
                    grow(1)
                with self.assertRaises(StoreBusyError):
                    grow.call_async(1)
            with self.assertRaises(ValueError):
                root.tobytes()
            tail[:] = b"XY"
            tail.release()
            with self.assertRaises(StoreBusyError):
                store.close()
            del backing
            self.assertEqual(load(65535), ord("Y"))
            self.assertEqual(memory.read(65532, 4), b"abXY")
            self.assertEqual(grow(1), 1)
            with memory.view(65532, 4, readonly=True) as view:
                self.assertTrue(view.readonly)
                self.assertEqual(view.tobytes(), b"abXY")
                with self.assertRaises(TypeError):
                    view[0] = 0
            limit = memory.size * 65536
            with memory.view(limit, 0) as empty:
                self.assertEqual(len(empty), 0)
            with self.assertRaises(IndexError):
                memory.view(limit, 1)
            with self.assertRaises(OverflowError):
                memory.view(-1, 0)
            with self.assertRaises(TypeError):
                memory.view(0, 1, readonly=1)
        with self.assertRaises(StoreClosedError):
            memory.view(0, 1)

    def test_derived_memory_view_keeps_store_and_releases_it(self):
        def borrow():
            store = Store()
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            return exports["memory"].view(4, 4)[1:], weakref.ref(store)

        view, store_ref = borrow()
        gc.collect()
        self.assertIsNotNone(store_ref())
        view[:] = b"xyz"
        self.assertEqual(view.tobytes(), b"xyz")
        view.release()
        gc.collect()
        self.assertIsNone(store_ref())

    def test_globals_and_funcref_table(self):
        with Store() as store, Store() as other:
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            counter = exports["counter"]
            counter.value = -2
            self.assertEqual(exports["increment"](), -1)
            self.assertEqual(counter.value, -1)
            with self.assertRaises(OverflowError):
                counter.value = 2**31
            fixed = exports["fixed"]
            self.assertEqual(fixed.value, -7)
            with self.assertRaises(TypeError):
                fixed.value = 100
            table = exports["table"]
            self.assertEqual(table[0](6), 8)
            self.assertIsNone(table[1])
            table[1] = exports["fib"]
            entry = table[1]
            table[1] = None
            self.assertEqual(entry(10), 55)
            self.assertIsNone(table[1])
            self.assertEqual(table.grow(2), 2)
            self.assertEqual(table.size, 4)
            self.assertIsNone(table[3])
            with self.assertRaises(IndexError):
                _ = table[4]
            with self.assertRaises(WasmEdgeError):
                table.grow(1)
            with self.assertRaises(ValueError):
                table[0] = other.instantiate(other.module_from_file(GUEST)).exports[
                    "fib"
                ]
            self.assertEqual(table[0](5), 5)
        with self.assertRaises(StoreClosedError):
            entry(1)

    def test_tag_reflection_and_configuration(self):
        tag = FIXTURES / "embedding-tag.wasm"
        with Store(
            Config(enable_proposals=frozenset({Proposal.EXCEPTION_HANDLING}))
        ) as store:
            module = store.module_from_file(tag)
            signature = TagType(FuncType((ValType.I32,), ()))
            self.assertEqual(module.exports[0].type, signature)
            self.assertEqual(
                store.instantiate(module).exports["signal"].type, signature
            )
        with Store(
            Config(disable_proposals=frozenset({Proposal.EXCEPTION_HANDLING}))
        ) as store:
            with self.assertRaises(WasmEdgeError):
                store.instantiate(store.module_from_file(tag))
        with self.assertRaises(ValueError):
            Config(enable_proposals={Proposal.SIMD}, disable_proposals={Proposal.SIMD})

    def test_statistics_and_store_limits(self):
        with Store() as store:
            self.assertIsNone(store.statistics)
        with Store(
            Config(
                count_instructions=True,
                measure_time=True,
                measure_cost=True,
                max_memory_pages=1,
            )
        ) as store:
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            before = store.statistics
            self.assertEqual(exports["fib"](8), 21)
            after = store.statistics
            self.assertGreater(after.instruction_count, before.instruction_count)
            self.assertGreater(after.total_cost, before.total_cost)
            self.assertGreater(after.instructions_per_second, 0)
            self.assertEqual(exports["grow"](1), -1)
        with Store(Config(cost_limit=0)) as store:
            with self.assertRaises(WasmEdgeError) as initialization:
                store.instantiate(store.module_from_file(GUEST))
            self.assertEqual(initialization.exception.operation, "instantiate")
        with Store(Config(cost_limit=32)) as store:
            exports = store.instantiate(store.module_from_file(GUEST)).exports
            with self.assertRaises(WasmEdgeError) as invocation:
                exports["fib"](10)
            self.assertEqual(invocation.exception.operation, "invoke")
            self.assertIsNone(store.statistics.instructions_per_second)
