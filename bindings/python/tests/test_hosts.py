# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import copy
import gc
import sys
import traceback
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from wasmedge import (
    Config,
    GlobalType,
    HostError,
    HostTermination,
    Instance,
    Limits,
    MemoryType,
    Proposal,
    RunMode,
    Store,
    StoreBusyError,
    StoreClosedError,
    TableType,
    ValType,
    WasmEdgeError,
    WasmTerminationError,
    compile_file,
    compiler_available,
    open_module,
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

    def test_guests_share_host_memory_global_and_function_table(self):
        with Store(Config(max_memory_pages=2)) as store:
            host = store.host_module("original")
            limits = Limits(1, 3)
            memory = host.add_memory("bytes", MemoryType(Limits(1)))
            bias = host.add_global("bias", GlobalType(ValType.I32, True), -2)
            ops = host.add_table("ops", TableType(ValType.FUNCREF, limits))
            self.assertEqual(memory.type, MemoryType(Limits(1, 2)))
            self.assertEqual(ops.type, TableType(ValType.FUNCREF, limits))
            self.assertIsNone(ops[0])

            @host.function("inc", params=(ValType.I32,), results=(ValType.I32,))
            def inc(value):
                return value + 1

            ops[0] = host.exports["inc"]
            store.register(host, name="shared")
            module = store.module_from_file(FIXTURES / "host-externs.wasm")
            first = store.instantiate(module).exports
            second = store.instantiate(module).exports
            memory.write(12, b"\x08")
            self.assertEqual(first["apply"](12), 7)
            first["update"](12, 20)
            self.assertEqual(memory.read(12, 1), b"\x14")
            self.assertEqual(bias.value, 20)
            self.assertEqual(second["apply"](12), 41)
            second["install_double"]()
            self.assertEqual(ops[0](6), 12)
            self.assertEqual(first["apply"](12), 80)
            self.assertEqual(second["grow"](1), 1)
            self.assertEqual(memory.size, 2)
            self.assertEqual(first["grow"](1), -1)
            with self.assertRaises(WasmEdgeError):
                memory.grow(1)
            with Store() as other:
                foreign = other.host_module("other")
                foreign.function("noop")(lambda: None)
                with self.assertRaises(ValueError):
                    ops[0] = foreign.exports["noop"]
            self.assertEqual(ops[0](5), 10)
        with self.assertRaises(StoreClosedError):
            memory.read(0, 0)
        with self.assertRaises(StoreClosedError):
            _ = bias.value
        with self.assertRaises(StoreClosedError):
            _ = ops[0]

    def test_live_imports_link_independent_registries_and_survive_either_close(self):
        with Store() as origin, Store() as worker:
            shared = origin.host_module("shared", data=[])
            mem = shared.add_memory("bytes", MemoryType(Limits(1, 3)))
            bias = shared.add_global("bias", GlobalType(ValType.I32, True), 0)
            table = shared.add_table("ops", TableType(ValType.FUNCREF, Limits(1, 3)))
            origin.register(shared)
            worker.register(shared)
            worker.register(worker.host_module("private"))
            self.assertNotIn("private", origin.modules)
            self.assertIs(worker["shared"].data, shared.data)
            worker["shared"].data = "updated"
            self.assertEqual(shared.data, "updated")

            guest = worker.instantiate(
                worker.module_from_file(FIXTURES / "host-externs.wasm")
            )
            guest.exports["install_double"]()
            guest.exports["update"](0, 9)
            self.assertEqual(mem.read(0, 1), b"\x09")
            self.assertEqual(bias.value, 9)
            with mem.view(0, 1), self.assertRaises(StoreBusyError):
                guest.exports["grow"](1)
            worker.unregister("shared")
            self.assertEqual(guest.exports["apply"](0), 36)
            worker.close()
            self.assertEqual(table[0](7), 14)
            with self.assertRaises(StoreClosedError):
                guest.exports["apply"](0)

        with Store() as first, Store() as second, Store() as third:
            one, two = object(), object()
            shared = first.host_module("shared")
            shared.add_global("object", GlobalType(ValType.EXTERNREF, True), one)
            other = third.host_module("third")
            other.add_global("object", GlobalType(ValType.EXTERNREF, True), two)
            second.register(shared)
            third.register(second["shared"])
            first.register(other)
            self.assertIs(third["shared"].exports["object"].value, one)
            self.assertIs(first["third"].exports["object"].value, two)
            first.close()
            second.close()
            exported = third["shared"].exports["object"]
            self.assertIs(exported.value, one)
            exported.value = two
            self.assertIs(exported.value, other.exports["object"].value)

    def test_foreign_vm_guest_is_a_destination_owned_registered_instance(self):
        with Store() as source, Store() as destination:
            with open_module(FIXTURES / "embedding.wasm", store=source) as guest:
                destination.register(guest, name="math")
                imported = destination["math"]
                self.assertIs(type(imported), Instance)
                self.assertEqual(imported.config, destination.config)
                self.assertEqual(imported.exports["increment"](), 1)
                self.assertEqual(guest.exports["increment"](), 2)
            source.close()
            self.assertEqual(imported.exports["increment"](), 3)
            self.assertEqual(imported.exports["fib"](10), 55)

    def test_idle_store_can_close_while_a_peer_holds_a_memory_view(self):
        owner, peer, worker = Store(), Store(), Store()
        with worker:
            shared = owner.host_module("shared")
            shared.add_memory("bytes", MemoryType(Limits(1, 2)))
            peer.register(shared)
            worker.register(shared)
            del shared
            unraisable = []
            with worker["shared"].exports["bytes"].view(0, 1) as view:
                owner.close()
                ref = weakref.ref(peer)
                with patch.object(sys, "unraisablehook", unraisable.append):
                    del peer
                    gc.collect()
                self.assertEqual(unraisable, [])
                self.assertIsNone(ref())
                view[0] = 66
            self.assertEqual(worker["shared"].exports["bytes"].read(0, 1), b"B")

    def test_shared_registry_collects_native_lifetimes_and_keeps_externref_identity(self):
        class Payload:
            pass

        value = Payload()
        retained = weakref.ref(value)
        owner, consumer = Store(), Store()
        shared = owner.host_module("env")
        original = shared.add_global("value", GlobalType(ValType.EXTERNREF, True), value)
        local = consumer.host_module("local")
        second = local.add_global("value", GlobalType(ValType.EXTERNREF, True), value)
        consumer.register(shared)
        del value, shared, original, owner
        gc.collect()
        self.assertIs(consumer["env"].exports["value"].value, second.value)
        self.assertIs(retained(), second.value)
        del local, second
        consumer.close()
        gc.collect()
        self.assertIsNone(retained())

    def test_shared_callbacks_use_calling_store_including_async_and_start(self):
        with Store() as origin, Store() as worker:
            observed = []
            problem = RuntimeError("shared callback failure")
            host = origin.host_module("env")

            @host.function("add", **SIGNATURE, with_caller=True)
            def add(caller, left, right):
                observed.append(caller.store)
                if left == 1:
                    raise problem
                return left + right

            worker.register(host)
            origin.close()
            guest = worker.instantiate(worker.module_from_file(BINARY))
            double = guest.exports["double"]
            self.assertEqual(double(9), 18)
            self.assertEqual(double.call_async(21).result(5), 42)
            self.assertEqual(worker.run_async(BINARY, "double", 20).result(5), 40)
            with self.assertRaises(RuntimeError) as caught:
                worker.instantiate(worker.module_from_file(FIXTURES / "host-start.wasm"))
            self.assertIs(caught.exception, problem)
            self.assertEqual(observed, [worker] * 4)

    def test_foreign_registration_failure_preserves_owners_and_release(self):
        origin, target = Store(), Store()
        with origin, target:
            shared = origin.host_module("env")
            local = target.host_module("env")
            target.register(local)
            with self.assertRaises(WasmEdgeError):
                target.register(shared)
            self.assertIs(target["env"], local)
            shared.function("noop")(lambda: None)
            ref = weakref.ref(shared)
            with self.assertRaises(ValueError):
                guest = target.instantiate(
                    target.module_from_file(FIXTURES / "embedding.wasm")
                )
                shared.add_global(
                    "foreign", GlobalType(ValType.FUNCREF, True), guest.exports["fib"]
                )
            target.unregister("env")
            target.register(shared)
            with self.assertRaises(WasmEdgeError):
                shared.function("late")(lambda: None)
            origin.close()
            del shared
        gc.collect()
        self.assertIsNone(ref())

    def test_host_extern_names_and_registration(self):
        with Store() as store:
            host = store.host_module("env")
            field = GlobalType(ValType.I64, False)
            tab = TableType(ValType.FUNCREF, Limits(0))
            mem = MemoryType(Limits(0))
            host.function("f")(lambda: None)
            with self.assertRaises(ValueError):
                host.add_memory("f", mem)
            fixed = host.add_global("g", field, -(2**63))
            with self.assertRaises(ValueError):
                host.function("g")(lambda: None)
            with self.assertRaises(ValueError):
                host.add_table("g", tab)
            self.assertEqual(fixed.value, -(2**63))
            with self.assertRaises(TypeError):
                fixed.value = 0
            store.register(host, name="alias")
            for add in (
                lambda: host.add_memory("m", mem),
                lambda: host.add_global("new", field, 0),
                lambda: host.add_table("t", tab),
            ):
                with self.assertRaises(WasmEdgeError):
                    add()
            self.assertEqual(set(store["alias"].exports), {"f", "g"})

    def test_native_add_failure_leaves_host_callable_and_registerable(self):
        with Store() as store:
            host = store.host_module("env")
            host.function("f", results=(ValType.I32,))(lambda: 42)
            function = host.exports["f"]
            self.assertEqual(function(), 42)
            for name, define in (
                ("memory", lambda: host.add_memory("memory", MemoryType(Limits(0)))),
                (
                    "table",
                    lambda: host.add_table(
                        "table", TableType(ValType.FUNCREF, Limits(0))
                    ),
                ),
                (
                    "global",
                    lambda: host.add_global("global", GlobalType(ValType.I32, True), 0),
                ),
                ("function", lambda: host.function("function")(lambda: None)),
            ):
                with self.subTest(name=name):
                    with self.assertRaises(WasmEdgeError) as error:
                        define()
                    self.assertIsInstance(error.exception.code, int)
                    self.assertNotEqual(error.exception.code, 0)
                    self.assertNotIn(name, host.exports)
            self.assertEqual(function(), 42)
            store.register(host)
            self.assertEqual(store["env"].exports["f"](), 42)

    def test_host_global_initial_values_and_failed_conversion(self):
        with Store() as store:
            host = store.host_module("env")
            field = GlobalType(ValType.I32, True)
            with self.assertRaises(TypeError):
                host.add_global("number", GlobalType(ValType.I32, 1), 0)
            with self.assertRaises(NotImplementedError):
                host.add_global("number", GlobalType(ValType.REF_NULL, True), None)
            with self.assertRaises(OverflowError):
                host.add_global("number", field, 2**31)
            self.assertEqual(
                host.add_global("number", field, -(2**31)).value, -(2**31)
            )
            vector_type = GlobalType(ValType.V128, True)
            with self.assertRaises(ValueError):
                host.add_global("vector", vector_type, b"too short")
            data = bytearray(range(16))
            vector = host.add_global("vector", vector_type, memoryview(data))
            data[0] = 255
            self.assertEqual(vector.value, bytes(range(16)))
            self.assertEqual(vector.type, vector_type)
            self.assertEqual(
                host.add_global("f32", GlobalType(ValType.F32, False), 16777217).value,
                16777216.0,
            )
            self.assertEqual(
                host.add_global("f64", GlobalType(ValType.F64, False), -1.5).value, -1.5
            )

    def test_invalid_host_limits_leave_export_name_available(self):
        with Store(Config(max_memory_pages=3)) as store:
            host = store.host_module("env")
            with self.assertRaises(ValueError):
                host.add_memory("m", MemoryType(Limits(4)))
            with self.assertRaises(ValueError):
                host.add_memory("m", MemoryType(Limits(2, 1)))
            with self.assertRaises(OverflowError):
                host.add_memory("m", MemoryType(Limits(-1)))
            with self.assertRaises(OverflowError):
                host.add_memory("m", MemoryType(Limits(0, 65537)))
            with self.assertRaises(OverflowError):
                host.add_table("t", TableType(ValType.FUNCREF, Limits(0, 2**32)))
            with self.assertRaises(ValueError):
                host.add_memory("m", MemoryType(Limits(0, shared=True)))
            with self.assertRaises(NotImplementedError):
                host.add_table(
                    "t", TableType(ValType.FUNCREF, Limits(0, 1, shared=True))
                )
            with self.assertRaises(NotImplementedError):
                host.add_table("t", TableType(ValType.I32, Limits(0)))
            self.assertEqual(
                host.add_table("t", TableType(ValType.FUNCREF, Limits(0))).size, 0
            )
            self.assertEqual(host.add_memory("m", MemoryType(Limits(0, 1))).grow(1), 0)

    def test_shared_and_64_bit_host_limits(self):
        config = Config(
            enable_proposals={
                Proposal.MEMORY64,
                Proposal.MULTIPLE_MEMORIES,
                Proposal.THREADS,
            }
        )
        with Store(config) as store:
            host = store.host_module("env")
            limits = Limits(1, 2, shared=True)
            shared = host.add_memory("atomic", MemoryType(limits))
            self.assertEqual(shared.type.limits, limits)
            shared.write(5, b"abc")
            self.assertEqual(shared.read(5, 3), b"abc")
            memory = host.add_memory("wide", MemoryType(Limits(1, is_64_bit=True)))
            self.assertEqual(memory.type.limits, Limits(1, 65536, is_64_bit=True))
            self.assertEqual(memory.grow(1), 1)
            memory.write(65536, b"z")
            self.assertEqual(memory.read(65536, 1), b"z")
            limits = Limits(1, 2**32 + 1, is_64_bit=True)
            payload = {}
            table = host.add_table(
                "large", TableType(ValType.EXTERNREF, limits), initial=payload
            )
            self.assertEqual(table.type.limits, limits)
            self.assertEqual(table.grow(1), 1)
            self.assertIs(table[0], payload)
            self.assertIs(table[1], payload)
            store.register(host)
            guest = store.instantiate(
                store.module_from_file(FIXTURES / "host-limits.wasm")
            ).exports
            self.assertIs(guest["get"](), payload)
            self.assertEqual(guest["load"](), ord("a") + ord("z"))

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
                with self.assertRaises(BufferError):
                    memory.view(0, 5)
                self.assertEqual(memory.read(0, 5), b"guest")
                memory.write(0, b"saved")
                retained.extend((caller, memory))
                with self.assertRaises(StoreBusyError):
                    store.register_wasi()
                with self.assertRaises(StoreBusyError):
                    store.close()
                with self.assertRaises(StoreBusyError):
                    double.call_async(left)
                with self.assertRaises(StoreBusyError):
                    executor.submit(double, left).result(timeout=5)
                with self.assertRaises(StoreBusyError):
                    executor.submit(memory.read, 0, 1).result(timeout=5)
                with self.assertRaises(StoreBusyError):
                    executor.submit(store.close).result(timeout=5)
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

    def test_nested_guest_calls_restore_frames_and_propagate_python_exceptions(self):
        problem = LookupError("nested callback failed")
        with Store() as store:
            trap = store.instantiate(
                store.module_from_file(FIXTURES / "embedding.wasm")
            ).exports["trap"]
            host = store.host_module("env")

            @host.function("add", **SIGNATURE, with_caller=True)
            def add(caller, left, right):
                recurse = caller.exports["double"]
                if left == 0:
                    raise problem
                if left == 1:
                    return recurse(0)
                if left == 2:
                    with self.assertRaises(LookupError) as caught:
                        recurse(1)
                    self.assertIs(caught.exception, problem)
                    with self.assertRaises(WasmEdgeError):
                        trap()
                    self.assertEqual(caller.memory().read(0, 5), b"guest")
                    return 10
                return recurse(left - 1) + right

            store.register(host)
            double = store.instantiate(store.module_from_file(BINARY)).exports["double"]
            for invoke in (double, lambda n: double.call_async(n).result(5)):
                self.assertEqual(invoke(4), 17)
                with self.assertRaises(LookupError) as caught:
                    invoke(1)
                self.assertIs(caught.exception, problem)
                self.assertEqual(invoke(2), 10)

    def test_host_error_code_range(self):
        error = HostError(0, "bad input")
        self.assertEqual(
            (error.category, error.code, error.message), (1, 0, "bad input")
        )
        for value, exc_type in (
            (-1, OverflowError),
            (1 << 24, OverflowError),
            (1.5, TypeError),
        ):
            with self.subTest(value=value):
                with self.assertRaises(exc_type):
                    HostError(value)
                with self.assertRaises(exc_type):
                    error.code = value
                self.assertEqual(error.code, 0)

    def test_host_error_reaches_native_executor_and_python_caller(self):
        with Store() as store:
            host = store.host_module("env")

            @host.function("add", **SIGNATURE, with_caller=True)
            def add(caller, left, right):
                if left == 2:
                    with self.assertRaises(HostError) as caught:
                        caller.exports["double"](0)
                    self.assertIs(caught.exception, problem)
                    return 42
                if left == 1:
                    return caller.exports["double"](0)
                raise problem

            store.register(host)
            module = store.module_from_file(BINARY)
            double = store.instantiate(module).exports["double"]
            runtime = store._runtime
            check = runtime.check
            statuses = []

            def observe(operation, status):
                if not runtime.result_ok(status):
                    statuses.append((runtime.category(status), runtime.code(status)))
                check(operation, status)

            with patch.object(runtime, "check", observe):
                for problem in (
                    HostError(0),
                    HostError(1),
                    HostError(7),
                    HostError(0xFFFFFF),
                    HostError.from_wasm(0x040A, "guest is unreachable"),
                    HostError.from_wasm(7),
                    LookupError("ordinary"),
                ):
                    code = problem.code if isinstance(problem, HostError) else 1
                    category = problem.category if isinstance(problem, HostError) else 1
                    for invoke in (
                        lambda: double(1),
                        lambda: double.call_async(1).result(5),
                        lambda: store.run_async(module, "double", 1).result(5),
                    ):
                        with self.subTest(category=category, code=code):
                            statuses.clear()
                            try:
                                invoke()
                            except Exception as exc:
                                self.assertIs(exc, problem)
                                self.assertIn(
                                    "add",
                                    [
                                        entry.name
                                        for entry in traceback.extract_tb(
                                            exc.__traceback__
                                        )
                                    ],
                                )
                            else:
                                self.fail("the host callback should fail")
                            self.assertEqual(statuses, [(category, code)] * 2)
                for problem in (HostError(0x123456), HostError.from_wasm(7)):
                    statuses.clear()
                    self.assertEqual(double(2), 42)
                    self.assertEqual(statuses, [(problem.category, problem.code)])

    def test_wasm_host_errors_require_reportable_native_codes(self):
        error = HostError.from_wasm(0x040A, "unreachable")
        self.assertEqual(
            (error.category, error.code, error.message), (0, 0x040A, "unreachable")
        )
        for invalid in (0, 1, 0x41A, 0xF0, 0xFFFFFF):
            with self.subTest(code=invalid):
                with self.assertRaises(ValueError):
                    HostError.from_wasm(invalid)
                with self.assertRaises(ValueError):
                    error.code = invalid
                self.assertEqual(error.code, 0x040A)
        for invalid, exc_type in (
            (1 << 24, OverflowError), (-1, OverflowError), (3.0, TypeError)
        ):
            with self.assertRaises(exc_type):
                HostError.from_wasm(invalid)

    def test_host_can_terminate_guest_and_start_section(self):
        with Store() as store:
            host = store.host_module("env")

            @host.function("add", **SIGNATURE, with_caller=True)
            def add(caller, left, right):
                if left == 3:
                    return left + right
                if left == 2:
                    with self.assertRaises(WasmTerminationError):
                        caller.exports["double"](0)
                    return 42
                if left == 1 and right == 1:
                    return caller.exports["double"](0)
                raise HostTermination()

            store.register(host)
            module = store.module_from_file(BINARY)
            double = store.instantiate(module).exports["double"]
            for invoke in (
                double,
                lambda n: double.call_async(n).result(5),
                lambda n: store.run_async(module, "double", n).result(5),
            ):
                for n in (0, 1):
                    with self.assertRaises(WasmTerminationError) as caught:
                        invoke(n)
                    self.assertEqual(
                        (caught.exception.category, caught.exception.code), (0, 1)
                    )
                self.assertEqual(invoke(2), 42)
                self.assertEqual(invoke(3), 6)
            with self.assertRaises(WasmTerminationError):
                host.exports["add"](0, 0)
            module = store.module_from_file(FIXTURES / "host-start.wasm")
            with self.assertRaises(WasmTerminationError) as start:
                store.instantiate(module, name="stopped")
            self.assertEqual(start.exception.operation, "instantiate")
            self.assertEqual((start.exception.category, start.exception.code), (0, 1))
            self.assertNotIn("stopped", store.modules)

    def test_vm_callbacks_stop_guest_before_the_next_instruction(self):
        guest = FIXTURES / "async.wasm"
        visits = []
        fault = HostError.from_wasm(0x040A)

        def imports(store):
            host = store.host_module("env")

            @host.function("gate", params=(ValType.I32,), results=(ValType.I32,))
            def gate(value):
                visits.append(value)
                if value == 1:
                    raise HostTermination()
                if value == 2:
                    raise fault
                return value

            store.register(host)

        with TemporaryDirectory() as directory:
            targets = [(RunMode.INTERPRETER, guest)]
            if compiler_available():
                artifact = compile_file(guest, Path(directory) / "compiled.wasm")
                targets.extend([(RunMode.JIT, guest), (RunMode.AOT, artifact)])
            for mode, source in targets:
                with self.subTest(mode=mode), open_module(
                    source, config=Config(run_mode=mode), configure_imports=imports
                ) as instance:
                    twice = instance.exports["twice"]
                    for invoke in (twice, lambda n: twice.call_async(n).result(5)):
                        visits.clear()
                        with self.assertRaises(WasmTerminationError):
                            invoke(1)
                        with self.assertRaises(HostError) as caught:
                            invoke(2)
                        self.assertIs(caught.exception, fault)
                        self.assertEqual(invoke(0), 3)
                        self.assertEqual(visits, [1, 2, 0, 3])

    def test_callback_native_unwind_preserves_python_exception_chains(self):
        with Store() as store:
            host = store.host_module("env")
            cause = KeyError("original cause")

            @host.function("add", **SIGNATURE, with_caller=True)
            def add(caller, left, right):
                if left:
                    return caller.exports["double"](0)
                if chain == "bare":
                    raise problem
                try:
                    raise cause
                except KeyError:
                    if chain == "explicit":
                        raise problem from cause
                    if chain == "suppressed":
                        raise problem from None
                    raise problem

            store.register(host)
            double = store.instantiate(store.module_from_file(BINARY)).exports["double"]
            for invoke in (double, lambda n: double.call_async(n).result(5)):
                for chain in ("bare", "explicit", "implicit", "suppressed"):
                    for problem in (HostError(23), ValueError("host failure")):
                        with self.assertRaises(type(problem)) as caught:
                            invoke(1)
                        self.assertIs(caught.exception, problem)
                        self.assertIs(
                            problem.__context__, None if chain == "bare" else cause
                        )
                        self.assertIs(
                            problem.__cause__, cause if chain == "explicit" else None
                        )
                        self.assertIs(
                            problem.__suppress_context__,
                            chain in ("explicit", "suppressed"),
                        )

    def test_guest_combines_python_callback_and_wasi(self):
        with Store() as store:
            wasi = store.register_wasi()
            env = store.host_module("env")
            received = []

            @env.function("status", results=(ValType.I32,))
            def status():
                received.append("called")
                return 42

            store.register(env)
            guest = store.instantiate(
                store.module_from_file(FIXTURES / "wasi-host.wasm")
            )
            with self.assertRaises(WasmTerminationError):
                guest.exports["_start"]()
            self.assertEqual(received, ["called"])
            self.assertEqual(wasi.exit_code, 42)

    def test_native_termination_during_start(self):
        with Store() as store:
            wasi = store.register_wasi()
            command = store.module_from_file(FIXTURES / "terminating-start.wasm")
            with self.assertRaises(WasmTerminationError) as raised:
                store.instantiate(command, name="command")
            self.assertEqual(raised.exception.code, 1)
            self.assertEqual(wasi.exit_code, 17)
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
