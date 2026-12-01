# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import asyncio
import gc
import time
import unittest
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread, get_ident
from unittest.mock import patch

from wasmedge import (
    AsyncCall,
    Config,
    GlobalType,
    Limits,
    MemoryType,
    Store,
    StoreBusyError,
    StoreClosedError,
    TableType,
    ValType,
    WasmEdgeError,
    instruction_costs,
    open_module,
    open_vm,
    run_wasi_async,
)

FIXTURES = Path(__file__).parent / "fixtures"


def gated_guest(store, gate):
    host = store.host_module("env")
    host.function("gate", params=(ValType.I32,), results=(ValType.I32,))(gate)
    store.register(host)
    return store.instantiate(store.module_from_file(FIXTURES / "async.wasm")).exports


class AsyncTests(unittest.TestCase):
    def test_outputs_failures_and_repeatable_results(self):
        with Store() as store:
            exports = store.instantiate(
                store.module_from_file(FIXTURES / "embedding.wasm")
            ).exports
            mixed = exports["mixed"]
            with self.assertRaises(TypeError):
                mixed.call_async(0)
            call = mixed.call_async(-1, 2**60, 0.5, 19.5)
            self.assertIsInstance(call, AsyncCall)
            self.assertTrue(call.wait(5))
            self.assertTrue(call.done())
            self.assertFalse(call.cancel())
            self.assertEqual(call.return_count(0), 4)
            self.assertEqual(call.result(0), (19.5, -1, 0.5, 2**60))
            self.assertEqual(call.result(), call.result(0))
            void = exports["noop\0茶"].call_async()
            self.assertEqual(void.return_count(5), 0)
            self.assertIsNone(void.result(0))
            trap = exports["trap"].call_async()
            self.assertEqual(trap.return_count(5), 0)
            with self.assertRaises(WasmEdgeError):
                trap.result(0)
            self.assertEqual(exports["fib"](8), 21)

    def test_return_count_tracks_native_arity_across_result_shapes(self):
        with Store() as store:
            host = store.host_module("env")
            ref = (ValType.EXTERNREF,)
            host.function("echo", params=ref, results=ref)(lambda value: value)
            echo = host.exports["echo"]
            for value in (None, ("a", "b")):
                call = echo.call_async(value)
                self.assertEqual(call.return_count(5), 1)
                self.assertIs(call.result(0), value)
            release = store._api.executor_delete

            def fail_after_release(executor):
                release(executor)
                raise RuntimeError("failed cleanup")

            with patch.object(store._api, "executor_delete", fail_after_release):
                failed = echo.call_async(None)
                self.assertEqual(failed.return_count(5), 0)
                with self.assertRaisesRegex(RuntimeError, "failed cleanup"):
                    failed.result(0)
            module = FIXTURES / "embedding.wasm"
            failed = store.run_async(module, "missing")
            self.assertEqual(failed.return_count(5), 0)
            with self.assertRaises(KeyError):
                failed.result(0)
            call = store.run_async(module, "mixed", 1, 2, 3, 4)
            self.assertEqual(call.return_count(5), 4)
        self.assertEqual(call.return_count(0), 4)
        self.assertEqual(call.result(0), (4, 1, 3, 2))
        command = run_wasi_async(FIXTURES / "terminating-start.wasm")
        self.assertEqual(command.return_count(5), 0)
        self.assertEqual(command.result(0).exit_code, 17)

    def test_reference_and_vector_results_keep_owners(self):
        with Store() as store:
            host = store.host_module("env")
            kinds = (ValType.FUNCREF, ValType.EXTERNREF, ValType.V128)
            host.function("echo", params=kinds, results=kinds)(lambda *args: args)
            host.function("number", results=(ValType.I32,))(lambda: 42)
            echo = host.exports["echo"]
            payload = object()
            vector = bytes(range(16))
            function, obj, returned = echo.call_async(
                host.exports["number"], payload, vector
            ).result(5)
            self.assertEqual(function(), 42)
            self.assertIs(obj, payload)
            self.assertEqual(returned, vector)
            self.assertEqual(
                echo.call_async(None, None, vector).result(5), (None, None, vector)
            )

    def test_attached_vms_overlap_and_route_callback_errors(self):
        with Store() as store, ThreadPoolExecutor(max_workers=2) as workers:
            env = store.host_module("env")
            memory = env.add_memory("buffer", MemoryType(Limits(1, 1)))

            @env.function(
                "gate", params=(ValType.I32,), results=(ValType.I32,), with_caller=True
            )
            def gate(caller, index):
                self.assertIs(caller.store, store)
                entered[index].set()
                if not release.wait(5):
                    raise TimeoutError("parallel guest never entered its callback")
                raise problems[index]

            store.register(env)
            code = store.module_from_file(FIXTURES / "async.wasm")
            with (
                open_module(code, store=store) as first,
                open_module(code, store=store) as second,
            ):
                for async_modes in ((False, False), (False, True), (True, True)):
                    with self.subTest(async_modes=async_modes):
                        entered, release = [Event(), Event()], Event()
                        problems = [ValueError("first"), KeyError("second")]
                        calls = []
                        try:
                            for index, (guest, use_async) in enumerate(
                                zip((first, second), async_modes)
                            ):
                                function = guest.exports["call"]
                                call = (
                                    function.call_async(index)
                                    if use_async
                                    else workers.submit(function, index)
                                )
                                calls.append(call)
                                self.assertTrue(entered[index].wait(5))
                            self.assertIs(store["env"], env)
                            for operation in (
                                store.close,
                                lambda: store.unregister("env"),
                                lambda: memory.view(0, 1),
                            ):
                                with self.assertRaises(StoreBusyError):
                                    operation()
                        finally:
                            release.set()
                        for call, error in zip(calls, problems):
                            with self.assertRaises(type(error)) as caught:
                                call.result(5)
                            self.assertIs(caught.exception, error)

    def test_cancelling_one_attached_vm_keeps_its_sibling_running(self):
        entered, release = [Event(), Event()], [Event(), Event()]

        def gate(index):
            entered[index].set()
            if not release[index].wait(5):
                raise TimeoutError("guest callback timed out")
            return 42

        with Store() as store:
            host = store.host_module("env")
            host.function("gate", params=(ValType.I32,), results=(ValType.I32,))(gate)
            store.register(host)
            code = store.module_from_file(FIXTURES / "async.wasm")
            with (
                open_module(code, store=store) as first,
                open_module(code, store=store) as second,
            ):
                spin = first.exports["spin"].call_async(0)
                try:
                    self.assertTrue(entered[0].wait(5))
                    other = second.exports["call"].call_async(1)
                    self.assertTrue(entered[1].wait(5))
                    self.assertTrue(spin.cancel())
                    release[0].set()
                    with self.assertRaises(CancelledError):
                        spin.result(5)
                    self.assertFalse(other.done())
                finally:
                    spin.cancel()
                    for event in release:
                        event.set()
                    spin.wait(5)
                self.assertEqual(other.result(5), 42)
                self.assertEqual(first.exports["call"](0), 42)

    def test_one_vm_concurrent_calls_share_a_budget_and_isolate_cancellation(self):
        entered = [Event() for _ in range(3)]
        releases = [Event() for _ in range(3)]
        problem = ValueError("third call")

        def gate(index):
            entered[index].set()
            if not releases[index].wait(5):
                raise TimeoutError("guest callback timed out")
            if index == 2:
                raise problem
            return 42

        def setup(store):
            host = store.host_module("env")
            host.function(
                "gate", params=(ValType.I32,), results=(ValType.I32,), cost=7
            )(gate)
            store.register(host)

        config = Config(cost_table=(), cost_limit=21)
        with Store() as shared, ThreadPoolExecutor(max_workers=1) as workers:
            for registry in (None, shared):
                with self.subTest(shared=registry is not None), open_vm(
                    store=registry, config=config, configure_imports=setup
                ) as vm:
                    for invalid, error in (
                        (0, ValueError),
                        (-1, OverflowError),
                        (True, TypeError),
                        (1.5, TypeError),
                    ):
                        with self.assertRaises(error):
                            vm.reserve_concurrency(invalid)
                    guest = vm.instantiate(FIXTURES / "async.wasm", name="guest")
                    call = vm.registered_function("guest", "call")
                    spin = guest.exports["spin"]
                    direct_host = vm.registered_function("env", "gate")
                    for event in (*entered, *releases):
                        event.clear()
                    vm.reserve_concurrency(3)
                    first = spin.call_async(0)
                    try:
                        self.assertTrue(entered[0].wait(5))
                        second = workers.submit(call, 1)
                        self.assertTrue(entered[1].wait(5))
                        third = direct_host.call_async(2)
                        self.assertTrue(entered[2].wait(5))
                        for operation in (
                            lambda: direct_host(2),
                            lambda: vm.reserve_concurrency(4),
                            lambda: vm.set_cost_limit(30),
                            lambda: vm.set_cost_table(()),
                            lambda: vm.run_async(FIXTURES / "async.wasm", "spin", 0),
                            vm.store.close,
                        ):
                            with self.assertRaises(StoreBusyError):
                                operation()
                        self.assertTrue(first.cancel())
                        releases[0].set()
                        with self.assertRaises(CancelledError):
                            first.result(5)
                        self.assertFalse(second.done())
                        releases[2].set()
                        with self.assertRaises(ValueError) as caught:
                            third.result(5)
                        self.assertIs(caught.exception, problem)
                    finally:
                        first.cancel()
                        for event in releases:
                            event.set()
                        first.wait(5)
                    self.assertEqual(second.result(5), 42)
                    self.assertEqual(vm.statistics.total_cost, 21)
                    with self.assertRaises(WasmEdgeError):
                        call(1)
                    vm.set_cost_limit(28)
                    self.assertEqual(call(1), 42)
                    self.assertEqual(vm.statistics.total_cost, 28)

    def test_default_metered_lanes_enforce_one_cumulative_limit(self):
        entered = [Event(), Event()]
        release = Event()

        def setup(store):
            env = store.host_module("env")

            @env.function(
                "gate", params=(ValType.I32,), results=(ValType.I32,), cost=7
            )
            def gate(index):
                if index < 2:
                    entered[index].set()
                    self.assertTrue(release.wait(5))
                return index

            store.register(env)

        with open_module(
            FIXTURES / "async.wasm",
            config=Config(cost_limit=21, cost_table=()),
            configure_imports=setup,
        ) as guest:
            twice = guest.exports["twice"]
            calls = []
            try:
                for index in range(2):
                    calls.append(twice.call_async(index))
                    self.assertTrue(entered[index].wait(5))
                with self.assertRaises(StoreBusyError):
                    twice.call_async(3)
            finally:
                release.set()
            outcomes = []
            for call in calls:
                try:
                    outcomes.append(("return", call.result(5)))
                except WasmEdgeError as error:
                    outcomes.append(("error", error.code))
            self.assertCountEqual(outcomes, [("return", 3), ("error", 0x03)])
            self.assertEqual(guest.statistics.total_cost, 21)

    def test_metered_vm_late_host_cancellation_does_not_stop_next_guest(self):
        entered, release = Event(), Event()

        def setup(store):
            env = store.host_module("env")

            @env.function("gate", results=(ValType.I32,), cost=1)
            def gate():
                entered.set()
                self.assertTrue(release.wait(5))
                return 42

            store.register(env)

        with open_vm(config=Config(cost_limit=2), configure_imports=setup) as vm:
            gate = vm.registered_function("env", "gate")
            call = gate.call_async()
            try:
                self.assertTrue(entered.wait(5))
                self.assertTrue(call.cancel())
            finally:
                release.set()
            # 0.18.1 completes a directly invoked host function already in Python.
            self.assertEqual(call.result(5), 42)
            self.assertEqual(gate(), 42)
            self.assertEqual(vm.statistics.total_cost, 2)

    def test_nested_callback_waits_on_an_independent_one_shot_only(self):
        started, entered, release = Event(), Event(), Event()
        with (
            Store() as store,
            open_vm(store=store) as outer,
            open_vm(store=store) as child,
            open_vm(store=store) as sibling,
        ):
            host = store.host_module("env")

            @host.function("gate", params=(ValType.I32,), results=(ValType.I32,))
            def gate(index):
                if index == 9:
                    entered.set()
                    self.assertTrue(release.wait(5))
                    return index
                self.assertTrue(started.wait(5))
                return child.registered_function("env", "nested")()

            @host.function("nested", results=(ValType.I32,))
            def nested():
                with self.assertRaises(StoreBusyError):
                    ancestor.result(0)
                self.assertFalse(independent.wait(0))
                release.set()
                return independent.result(5)

            store.register(host)
            module = FIXTURES / "async.wasm"
            for submit in (
                lambda: outer.registered_function("env", "gate").call_async(0),
                lambda: outer.run_async(module, "call", 0),
            ):
                for event in (started, entered, release):
                    event.clear()
                independent = sibling.run_async(module, "call", 9)
                try:
                    self.assertTrue(entered.wait(5))
                    ancestor = submit()
                    started.set()
                    self.assertEqual(ancestor.result(5), 9)
                finally:
                    release.set()
                    independent.wait(5)

    def test_vm_owns_transient_executor_until_native_cleanup_finishes(self):
        entered, release = Event(), Event()
        with open_module(FIXTURES / "embedding.wasm") as guest:
            store = guest.vm.store
            delete = store._api.executor_delete

            def gated_delete(executor):
                try:
                    entered.set()
                    self.assertTrue(release.wait(5))
                finally:
                    delete(executor)

            with patch.object(store._api, "executor_delete", gated_delete):
                call = guest.exports["fib"].call_async(8)
                try:
                    self.assertTrue(entered.wait(5))
                    with self.assertRaises(StoreBusyError):
                        store.close()
                finally:
                    release.set()
                self.assertEqual(call.result(5), 21)

    def test_unmetered_vm_admits_calls_on_demand(self):
        entered = [Event() for _ in range(4)]
        release = Event()

        def setup(store):
            host = store.host_module("env")

            @host.function("gate", params=(ValType.I32,), results=(ValType.I32,))
            def gate(index):
                entered[index].set()
                self.assertTrue(release.wait(5))
                return index

            store.register(host)

        with open_module(FIXTURES / "async.wasm", configure_imports=setup) as guest:
            calls = []
            try:
                for index, event in enumerate(entered):
                    calls.append(guest.exports["call"].call_async(index))
                    self.assertTrue(event.wait(5))
            finally:
                release.set()
            self.assertEqual([call.result(5) for call in calls], list(range(4)))

    def test_worker_start_failure_releases_store(self):
        start = Thread.start

        def interrupted(worker):
            start(worker)
            raise RuntimeError("interrupted starting worker")

        with Store() as store:
            exports = store.instantiate(
                store.module_from_file(FIXTURES / "embedding.wasm")
            ).exports
            increment = exports["increment"]
            with patch.object(Thread, "start", interrupted):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    increment.call_async()
            self.assertEqual(increment.call_async().result(5), 1)

    def test_store_lease_cancellation_and_reuse(self):
        entered, release = Event(), Event()
        caller = get_ident()

        def gate(value):
            if value == 0:
                self.assertNotEqual(get_ident(), caller)
            entered.set()
            self.assertTrue(release.wait(5))
            return value

        with Store() as store, Store() as other:
            exports = gated_guest(store, gate)
            spin = exports["spin"]
            other_exports = gated_guest(other, lambda value: value)
            call = spin.call_async(0)
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(call.done())
                self.assertFalse(call.wait(0))
                with self.assertRaises(TimeoutError):
                    call.result(0.001)
                with self.assertRaises(TimeoutError):
                    call.return_count(0.001)
                for operation in (lambda: spin.call_async(0), store.close):
                    with self.assertRaises(StoreBusyError):
                        operation()
                self.assertEqual(other_exports["call"].call_async(42).result(5), 42)
                self.assertTrue(call.cancel())
                self.assertFalse(call.cancel())
            finally:
                release.set()
            with self.assertRaises(CancelledError):
                call.result(5)
            self.assertEqual(call.return_count(0), 0)
            self.assertEqual(exports["call"](24), 24)
            self.assertEqual(exports["call"].call_async(42).result(5), 42)

    def test_cancel_interrupts_nested_call_on_active_executor(self):
        entered, resume = Event(), Event()
        visits = []

        def gate(value):
            visits.append(value)
            if value in (1, 2):
                entered.set()
                self.assertTrue(resume.wait(5))
                if value == 1:
                    return recurse(0)
                with self.assertRaises(WasmEdgeError):
                    recurse(0)
                with self.assertRaises(WasmEdgeError):
                    recurse(99)
            return value

        with Store() as store:
            exports = gated_guest(store, gate)
            recurse, twice = exports["call"], exports["twice"]
            for start in (
                twice.call_async,
                lambda v: store.run_async(FIXTURES / "async.wasm", "twice", v),
            ):
                for value in (1, 2):
                    entered.clear()
                    resume.clear()
                    call = start(value)
                    try:
                        self.assertTrue(entered.wait(5))
                        self.assertTrue(call.cancel())
                    finally:
                        resume.set()
                    with self.assertRaises(CancelledError):
                        call.result(5)
            self.assertEqual(visits, [1, 2, 1, 2])
            self.assertEqual(recurse(42), 42)

    def test_original_callback_exception_and_self_wait(self):
        class CallbackFailure(BaseException):
            pass

        problem = CallbackFailure()
        ready = Event()

        def gate(value):
            if value:
                self.assertTrue(ready.wait(5))
                with self.assertRaises(StoreBusyError):
                    call.return_count()
                call.result(1)
            raise problem

        with Store() as store:
            invoke = gated_guest(store, gate)["call"]
            with self.assertRaises(CallbackFailure) as raised:
                invoke.call_async(0).result(5)
            self.assertIs(raised.exception, problem)
            call = invoke.call_async(1)
            ready.set()
            with self.assertRaises(StoreBusyError):
                call.result(5)

    def test_abandoned_call_releases_store(self):
        entered, release = Event(), Event()

        def gate(value):
            entered.set()
            self.assertTrue(release.wait(5))
            return value

        with Store() as store:
            exports = gated_guest(store, gate)
            call = exports["spin"].call_async(0)
            try:
                self.assertTrue(entered.wait(5))
                observed = weakref.ref(call)
                del call
                gc.collect()
                self.assertIsNone(observed())
            finally:
                release.set()
            deadline = time.monotonic() + 5
            while True:
                try:
                    self.assertEqual(exports["call"](1), 1)
                    break
                except StoreBusyError:
                    if time.monotonic() >= deadline:
                        self.fail("abandoned invocation retained the store")
                    time.sleep(0.005)


class ModuleAsyncTests(unittest.TestCase):
    def test_file_bytes_and_ast_keep_typed_results_and_imports(self):
        path = FIXTURES / "embedding.wasm"
        with Store() as store, Store() as other:
            memory = store.instantiate(store.module_from_file(path)).exports["memory"]
            with memory.view(0, 1), self.assertRaises(StoreBusyError):
                store.run_async(path, "fib", 10)
            self.assertEqual(store.run_async(path, "fib", 10).result(5), 55)
            module = store.module_from_file(path)
            self.assertEqual(
                store.run_async(module, "mixed", -1, 9, 1.5, -0.5).result(5),
                (-0.5, -1, 1.5, 9),
            )
            self.assertEqual(other.run_async(module, "fib", 1).result(5), 1)
            mutable = bytearray(path.read_bytes())
            call = store.run_async(mutable, "noop\0茶")
            mutable.clear()
            self.assertIsNone(call.result(5))
            with self.assertRaises(KeyError):
                store.run_async(module, "absent").result(5)
            with self.assertRaises(WasmEdgeError):
                store.run_async(b"bad module", "main").result(5)
            with self.assertRaises(WasmEdgeError):
                store.run_async(FIXTURES / "host-call.wasm", "double", 2).result(5)
            self.assertEqual(store.modules, {})
            host = store.host_module("alias")
            host.function(
                "add", params=(ValType.I32, ValType.I32), results=(ValType.I32,)
            )(lambda x, y: x + y)
            store.register(host, name="env")
            self.assertEqual(
                store.run_async(FIXTURES / "host-call.wasm", "double", 5).result(5), 10
            )
            self.assertEqual(store.modules, {"env": host})

    def test_function_and_object_references_survive_other_vm_runs(self):
        with Store() as store:
            host = store.host_module("env")
            host.function(
                "echo",
                params=(ValType.FUNCREF, ValType.EXTERNREF),
                results=(ValType.FUNCREF, ValType.EXTERNREF),
            )(lambda f, obj: (f, obj))
            host.add_global("obj", GlobalType(ValType.EXTERNREF, True), None)
            host.add_global("target", GlobalType(ValType.FUNCREF, True), None)
            host.add_table("objects", TableType(ValType.EXTERNREF, Limits(1, 2)))
            store.register(host)
            mod = store.module_from_file(FIXTURES / "reference-values.wasm")
            function = store.run_async(mod, "guest_ref").result(5)
            obj = object()
            returned, returned_obj = store.run_async(
                mod, "roundtrip", function, obj
            ).result(5)
            self.assertIs(returned_obj, obj)
            self.assertEqual(function(7), 8)
            self.assertEqual(returned(42), 43)
        with self.assertRaises(StoreClosedError):
            returned(0)

    def test_cancel_interrupts_a_start_section_and_preserves_callback_errors(self):
        entered, release = Event(), Event()
        failure = ValueError("from native worker")

        def gate(value):
            if value == 7:
                entered.set()
                self.assertTrue(release.wait(5))
                return value
            raise failure

        with Store() as store:
            gated_guest(store, gate)
            call = store.run_async(FIXTURES / "async-start.wasm", "unused")
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(StoreBusyError):
                    store.close()
                self.assertTrue(call.cancel())
            finally:
                release.set()
            with self.assertRaises(CancelledError):
                call.result(5)
            with self.assertRaises(ValueError) as raised:
                store.run_async(FIXTURES / "async.wasm", "call", 0).result(5)
            self.assertIs(raised.exception, failure)

    def test_vm_one_shot_uses_live_costs_profile_and_callback_owner(self):
        source = FIXTURES / "host-call.wasm"
        costs = instruction_costs({"local.get": 2}, default=0)
        seen = []
        with Store() as store:
            host = store.host_module("env")

            @host.function(
                "add", params=(ValType.I32, ValType.I32), results=(ValType.I32,),
                with_caller=True,
            )
            def add(caller, left, right):
                seen.append(caller.store)
                return left + right

            store.register(host)
            config = Config(measure_cost=True)
            with open_vm(store=store, config=config) as vm:
                vm.set_cost_table(costs)
                vm.set_cost_limit(12)
                instance = vm.instantiate(source, name="math")
                double = vm.registered_function("math", "double")
                self.assertEqual(double(1), 2)
                self.assertEqual(vm.run_async(source.read_bytes(), "double", 3).result(5), 6)
                module = store.module_from_file(source)
                self.assertEqual(vm.run_async(module, "double", 4).result(5), 8)
                self.assertEqual(vm.statistics.total_cost, 12)
                with self.assertRaises(WasmEdgeError):
                    vm.run_async(source, "double", 10).result(5)
                vm.reset_statistics()
                self.assertEqual(instance.exports["double"](5), 10)
                self.assertEqual(vm.statistics.total_cost, 4)
            self.assertEqual(seen, [store] * 4)
            self.assertIsNone(store.statistics)

    def test_costs_share_the_store_budget_across_one_shot_vms(self):
        module = bytes.fromhex(
            "0061736d010000000105016000017f03020100070801046d61696e00000a06010400412a0b"
        )
        costs = instruction_costs({"i32.const": 7}, default=0)
        with Store(
            Config(cost_table=costs, count_instructions=True, cost_limit=14)
        ) as store:
            main = store.instantiate(store.module_from_bytes(module)).exports["main"]
            self.assertEqual(main(), 42)
            self.assertEqual(store.run_async(module, "main").result(5), 42)
            self.assertEqual(store.statistics.total_cost, 14)
            self.assertGreater(store.statistics.instruction_count, 0)
            for run in (
                main,
                lambda: main.call_async().result(5),
                lambda: store.run_async(module, "main").result(5),
            ):
                with self.assertRaises(WasmEdgeError):
                    run()
            store.reset_statistics()
            self.assertEqual(store.statistics.total_cost, 0)
            store.set_cost_limit(7)
            self.assertEqual(store.run_async(module, "main").result(5), 42)
            with self.assertRaises(WasmEdgeError):
                main()
            store.set_cost_limit(None)
            self.assertEqual(main(), 42)


class AwaitTests(unittest.IsolatedAsyncioTestCase):
    async def test_await_and_task_cancellation(self):
        entered, release = Event(), Event()

        def gate(value):
            if value == 0:
                entered.set()
                self.assertTrue(release.wait(5))
            return value

        with Store() as store:
            exports = gated_guest(store, gate)
            call = exports["call"].call_async(42)
            self.assertEqual(await call, 42)
            self.assertEqual(await call, 42)
            spinning = exports["spin"].call_async(0)
            waiter = asyncio.ensure_future(spinning)
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                await asyncio.sleep(0)
                waiter.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiter
                with self.assertRaises(StoreBusyError):
                    store.close()
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(spinning.wait, 5))
            with self.assertRaises(asyncio.CancelledError):
                await spinning
            self.assertEqual(await exports["call"].call_async(42), 42)
