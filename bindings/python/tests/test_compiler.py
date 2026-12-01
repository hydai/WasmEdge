# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wasmedge import (
    Config,
    GlobalType,
    Limits,
    MemoryType,
    OptimizationLevel,
    OutputFormat,
    Proposal,
    RunMode,
    Store,
    StoreBusyError,
    StoreClosedError,
    TableType,
    ValType,
    WasmTerminationError,
    WasmEdgeError,
    WasmStandard,
    compile_bytes,
    compile_file,
    compiler_available,
    instruction_costs,
    open_module,
    open_vm,
    run_wasi,
)
from wasmedge._capi import get_runtime
from wasmedge._compiler import _compiler_api

GUEST = Path(__file__).resolve().parent / "fixtures" / "embedding.wasm"
COMMAND = bytes.fromhex(
    "0061736d01000000 010401600000 03020100 070a01065f73746172740000 0a040102000b"
)
CONST = bytes.fromhex(
    "0061736d01000000 0105016000017f 03020100 070801046d61696e0000 0a06010400412a0b"
)


class CompilerTests(unittest.TestCase):
    def test_effective_standard_and_explicit_proposals(self):
        self.assertFalse(
            Config(standard=WasmStandard.WASM_1).has_proposal(Proposal.SIMD)
        )
        self.assertTrue(
            Config(standard=WasmStandard.WASM_2).has_proposal(Proposal.SIMD)
        )
        self.assertFalse(
            Config(
                standard=WasmStandard.WASM_3, disable_proposals={Proposal.SIMD}
            ).has_proposal(Proposal.SIMD)
        )
        cfg = Config(standard=WasmStandard.WASM_1, enable_proposals={Proposal.GC})
        self.assertTrue(cfg.has_proposal(Proposal.REFERENCE_TYPES))
        with self.assertRaises(TypeError):
            Config(run_mode="jit")
        with self.assertRaises(TypeError):
            Config(interruptible=1)
        with self.assertRaises(OverflowError):
            Config(max_stack_bytes=-1)

    def test_statistics_cost_schedule_and_reset(self):
        costs = instruction_costs({"i32.const": 7}, default=0)
        with self.assertRaisesRegex(ValueError, "unknown Wasm instruction"):
            instruction_costs({"bad mnemonic": 1})
        with Store(
            Config(count_instructions=True, cost_table=costs, cost_limit=8)
        ) as store:
            main = store.instantiate(store.module_from_bytes(CONST)).exports["main"]
            self.assertEqual(main(), 42)
            self.assertEqual(store.statistics.total_cost, 7)
            self.assertGreater(store.statistics.instruction_count, 0)
            with self.assertRaises(WasmEdgeError):
                main()
            store.reset_statistics()
            self.assertEqual(store.statistics.total_cost, 0)
            self.assertEqual(store.statistics.instruction_count, 0)
            self.assertEqual(main(), 42)
            store.set_cost_limit(None)
            store.set_cost_table(())
            self.assertEqual(main(), 42)
            self.assertEqual(store.statistics.total_cost, 7)
            store.set_cost_limit(7)
            store.set_cost_table(costs)
            with self.assertRaises(WasmEdgeError):
                main.call_async().result(5)
            store.reset_statistics()
            self.assertEqual(main.call_async().result(5), 42)
            self.assertEqual(store.statistics.total_cost, 7)
            with self.assertRaises(WasmEdgeError):
                main()
        with Store() as store:
            store.reset_statistics()
            self.assertIsNone(store.statistics)
            with self.assertRaises(ValueError):
                store.set_cost_limit(10)
        with self.assertRaises(OverflowError):
            Config(cost_table=(-1,))
        with self.assertRaises(ValueError):
            Config(cost_table=(0,) * 65537)

    def test_active_vm_shares_cost_limit_with_import_setup(self):
        config = Config(
            cost_table=instruction_costs({"i32.const": 7}, default=0), cost_limit=16
        )

        def setup(store):
            main = store.instantiate(store.module_from_bytes(CONST)).exports["main"]
            self.assertEqual(main(), 42)
            self.assertEqual(store.run_async(CONST, "main").result(5), 42)
            self.assertEqual(store.statistics.total_cost, 14)

        with open_module(CONST, config=config, configure_imports=setup) as guest:
            with self.assertRaises(WasmEdgeError):
                guest.exports["main"]()

    def test_compiler_absent_or_unsupported_configuration(self):
        api = _compiler_api(get_runtime())
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "module.wasm"
            with patch.object(api, "create", return_value=None):
                self.assertFalse(compiler_available())
                with self.assertRaisesRegex(WasmEdgeError, "no LLVM compiler"):
                    compile_bytes(CONST, artifact)
                with self.assertRaisesRegex(WasmEdgeError, "no LLVM compiler"):
                    with open_module(CONST, config=Config(run_mode=RunMode.JIT)):
                        pass
            config = Config(enable_proposals={Proposal.ANNOTATIONS})
            with self.assertRaisesRegex(WasmEdgeError, "annotations"):
                compile_bytes(CONST, artifact, config=config)
            self.assertFalse(artifact.exists())

    def test_interruptible_aot_and_jit_async_calls(self):
        if not compiler_available():
            self.skipTest("runtime built without LLVM")
        program = """
import sys
from concurrent.futures import CancelledError
from threading import Event
from wasmedge import Config, RunMode, ValType, open_module

entered = Event()
def imports(store):
    host = store.host_module("env")
    @host.function("gate", params=(ValType.I32,), results=(ValType.I32,))
    def gate(value):
        if value == 10:
            return echo(11) + 1
        entered.set()
        return value
    store.register(host)

cfg = Config(run_mode=RunMode[sys.argv[1]], interruptible=True)
with open_module(sys.argv[2], config=cfg, configure_imports=imports) as module:
    spin = module.exports["spin"]
    echo = module.exports["call"]
    assert echo(10) == echo.call_async(10).result(5) == 12
    for _ in range(2):
        entered.clear()
        call = spin.call_async(0)
        assert entered.wait(5)
        assert call.cancel()
        try:
            call.result(5)
        except CancelledError:
            pass
        else:
            raise AssertionError("spin completed without interruption")
        assert echo.call_async(42).result(5) == echo(42) == 42
"""
        guest = GUEST.with_name("async.wasm")
        with tempfile.TemporaryDirectory() as directory:
            artifact = compile_file(
                guest,
                Path(directory) / "compiled.wasm",
                config=Config(interruptible=True),
            )
            for mode, path in (("JIT", guest), ("AOT", artifact)):
                with self.subTest(mode=mode):
                    child = subprocess.run(
                        [sys.executable, "-c", program, mode, str(path)],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

    def test_aot_compile_and_invoke_both_formats(self):
        if not compiler_available():
            self.skipTest("runtime built without LLVM")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            universal = root / "guest.wasm"
            cfg = Config(
                optimization_level=OptimizationLevel.O2,
                generic_binary=True,
                interruptible=True,
            )
            self.assertEqual(compile_file(GUEST, universal, config=cfg), universal)
            native = root / ("math.dylib" if sys.platform == "darwin" else "math.so")
            compile_bytes(
                memoryview(GUEST.read_bytes()),
                native,
                config=Config(output_format=OutputFormat.NATIVE),
            )
            self.assertTrue(universal.read_bytes().startswith(b"\0asm"))
            self.assertFalse(native.read_bytes().startswith(b"\0asm"))
            with Store(Config(run_mode=RunMode.AOT)) as store:
                for artifact in (native, universal):
                    instance = store.instantiate(store.module_from_file(artifact))
                    self.assertEqual(instance.exports["fib"](10), 55)
            command = compile_bytes(COMMAND, root / "command.wasm")
            self.assertEqual(
                run_wasi(command, config=Config(run_mode=RunMode.AOT)).exit_code, 0
            )
            previous = native.read_bytes()
            with self.assertRaises(WasmEdgeError):
                compile_bytes(b"invalid", native)
            self.assertEqual(native.read_bytes(), previous)
            with self.assertRaises(WasmEdgeError):
                compile_file(root / "missing.wasm", native)
            self.assertEqual(native.read_bytes(), previous)
            self.assertEqual(set(root.iterdir()), {native, universal, command})

    def test_jit_registered_python_and_wasi_imports_share_guest_lifetime(self):
        if not compiler_available():
            self.skipTest("runtime built without LLVM")

        def setup(store):
            nonlocal wasi, saved
            host = store.host_module("python")

            @host.function("status", results=[ValType.I32])
            def status():
                if fail:
                    raise RuntimeError("Python failure")
                return 37

            store.register(host, name="env")
            wasi = store.register_wasi()
            saved = store

        wasi = saved = None
        fail = True
        with open_module(
            GUEST.with_name("wasi-host.wasm"),
            config=Config(run_mode=RunMode.JIT, count_instructions=True),
            configure_imports=setup,
        ) as module:
            with self.assertRaisesRegex(RuntimeError, "Python failure"):
                module.exports["_start"]()
            fail = False
            with self.assertRaises(WasmTerminationError):
                module.exports["_start"]()
            self.assertEqual(wasi.exit_code, 37)
            self.assertGreater(saved.statistics.instruction_count, 0)
        with self.assertRaises(StoreClosedError):
            _ = wasi.exit_code

    def test_wasi_statistics_snapshot_survives_vm_teardown(self):
        with tempfile.TemporaryDirectory() as directory:
            command = Path(directory) / "noop.wasm"
            command.write_bytes(COMMAND)
            result = run_wasi(
                command,
                config=Config(
                    count_instructions=True,
                    cost_table=instruction_costs({"end": 5}, default=0),
                ),
            )
            self.assertEqual(result.exit_code, 0)
            self.assertIsNone(run_wasi(command).statistics)
        self.assertGreater(result.statistics.instruction_count, 0)
        self.assertEqual(result.statistics.total_cost, 5)

    def test_open_parsed_module_in_independent_vms(self):
        with Store() as parser:
            module = parser.module_from_file(GUEST)
        api = _compiler_api(get_runtime())
        with (
            patch.object(api, "load_bytes", side_effect=AssertionError("reparsed bytes")),
            patch.object(api, "load_file", side_effect=AssertionError("reopened file")),
            open_module(module) as first,
            open_module(module, config=Config(count_instructions=True)) as second,
        ):
            self.assertEqual(first.exports["increment"](), 1)
            self.assertEqual(first.exports["increment"](), 2)
            self.assertEqual(second.exports["increment"](), 1)
        with self.assertRaises(ValueError), open_module(
            module, config=Config(run_mode=RunMode.AOT)
        ):
            self.fail("opened an interpreter AST with an AOT loader")

    def test_two_vms_share_store_providers_and_keep_escaped_references(self):
        with Store() as store:
            shared = store.host_module("shared")
            memory = shared.add_memory("bytes", MemoryType(Limits(1, 3)))
            bias = shared.add_global("bias", GlobalType(ValType.I32, mutable=True), 0)
            table = shared.add_table("ops", TableType(ValType.FUNCREF, Limits(1, 3)))
            store.register(shared)
            plugin_name = "wasi:logging/logging"
            store.register(shared, name=plugin_name)
            guest = store.module_from_file(GUEST.with_name("host-externs.wasm"))

            runtime = get_runtime()
            with (
                patch.object(runtime, "vm_create", wraps=runtime.vm_create) as create,
                open_module(guest, store=store) as first,
                open_module(guest, store=store) as second,
            ):
                self.assertEqual(
                    [call.args[1] for call in create.call_args_list],
                    [store._handle, store._handle],
                )
                store.register(first, name="first")
                store["first"].exports["update"](0, 3)
                self.assertEqual(bias.value, 3)
                self.assertEqual(memory.read(0, 1), b"\x03")
                second.exports["install_double"]()
                self.assertEqual(first.exports["apply"](0), 12)
                self.assertEqual(store[plugin_name], shared)
                store.register(shared, name="wasi_ephemeral_nn")
                with memory.view(0, 1), self.assertRaises(StoreBusyError):
                    with open_module(guest, store=store):
                        self.fail("opened a VM while its store had an outstanding view")
            saved = table[0]
            self.assertEqual(saved(7), 14)
            store.unregister("first")
            store.unregister("shared")
            with self.assertRaises(WasmEdgeError), open_module(guest, store=store):
                self.fail("a new VM resolved a removed provider")
            self.assertEqual(second.exports["apply"](0), 12)
            self.assertEqual(saved.call_async(6).result(5), 12)
        with self.assertRaises(StoreClosedError):
            saved(5)

    def test_shared_vm_callbacks_and_execution_settings(self):
        host_config = Config(count_instructions=True)
        vm_config = Config(
            cost_table=instruction_costs({"local.get": 1}, default=0), cost_limit=5
        )
        seen = []

        def add_imports(owner):
            self.assertIs(owner, store)
            env = owner.host_module("env")

            @env.function(
                "add",
                params=[ValType.I32, ValType.I32],
                results=[ValType.I32],
                with_caller=True,
            )
            def add(caller, left, right):
                seen.append(caller.store)
                return left + right

            owner.register(env)

        guest = GUEST.with_name("host-call.wasm")
        with Store(host_config) as store:
            with (
                open_module(
                    guest, store=store, config=vm_config, configure_imports=add_imports
                ) as limited,
                open_module(guest, store=store) as sibling,
            ):
                self.assertIs(limited.config, vm_config)
                self.assertIs(sibling.config, host_config)
                self.assertEqual(limited.exports["double"](5), 10)
                self.assertEqual(limited.exports["double"].call_async(9).result(5), 18)
                self.assertEqual(limited.statistics.total_cost, 4)
                with self.assertRaises(WasmEdgeError):
                    limited.exports["double"](4)
                self.assertEqual(sibling.exports["double"](7), 14)
                self.assertGreater(sibling.statistics.instruction_count, 0)
                self.assertEqual(store.statistics.instruction_count, 0)
                self.assertEqual(seen, [store, store, store])
        with self.assertRaises(StoreClosedError), open_module(guest, store=store):
            self.fail("opened a VM on a closed store")

    def test_select_vm_for_registered_exports_and_update_live_budget(self):
        cheap = instruction_costs({"i32.const": 2}, default=0)
        expensive = instruction_costs({"i32.const": 7}, default=0)
        config = Config(cost_table=cheap)
        with Store(config) as store:
            with (
                open_module(GUEST, store=store) as provider,
                open_vm(store=store, config=Config(cost_table=expensive)) as caller,
            ):
                store.register(provider, name="math")
                self.assertIs(caller.store, store)
                baseline = provider.statistics.total_cost
                inc = caller.registered_function("math", "increment")
                self.assertEqual(inc(), 1)
                self.assertEqual(caller.statistics.total_cost, 7)
                self.assertEqual(provider.statistics.total_cost, baseline)
                self.assertEqual(store.statistics.total_cost, 0)
                caller.set_cost_table(cheap)
                caller.set_cost_limit(9)
                self.assertEqual(inc.call_async().result(5), 2)
                self.assertEqual(caller.statistics.total_cost, 9)
                with self.assertRaises(WasmEdgeError):
                    inc()
                caller.set_cost_limit(None)
                self.assertEqual(inc.call_async().result(5), 3)
                self.assertEqual(provider.vm.registered_function("math", "increment")(), 4)
                self.assertEqual(provider.statistics.total_cost, baseline + 2)
                self.assertEqual(caller.statistics.total_cost, 11)
                caller.reset_statistics()
                self.assertEqual(caller.statistics.total_cost, 0)
                self.assertEqual(inc(), 5)
                self.assertEqual(caller.statistics.total_cost, 2)
                store.unregister("math")
                with self.assertRaises(KeyError):
                    caller.registered_function("math", "increment")
                with self.assertRaises(KeyError):
                    caller.registered_function("missing", "increment")
                caller.instantiate(CONST, name="math")
                self.assertEqual(caller.registered_function("math", "main")(), 42)
                self.assertEqual(inc(), 6)
        with self.assertRaises(StoreClosedError):
            inc()
        with self.assertRaises(StoreClosedError):
            caller.set_cost_limit(None)

    def test_vm_tracks_only_successful_anonymous_instantiation(self):
        with open_module(GUEST) as original:
            vm = original.vm
            self.assertIs(vm.active_instance, original)
            old_increment = original.exports["increment"]
            self.assertEqual(old_increment(), 1)
            named = vm.instantiate(CONST, name="math")
            self.assertEqual(named.exports["main"](), 42)
            self.assertIs(vm.active_instance, original)
            with self.assertRaises(WasmEdgeError):
                vm.instantiate(GUEST.with_name("host-call.wasm"))
            self.assertIs(vm.active_instance, original)
            active = vm.instantiate(GUEST)
            self.assertIs(vm.active_instance, active)
            self.assertEqual(active.exports["increment"](), 1)
            self.assertEqual(old_increment(), 2)
        with self.assertRaises(StoreClosedError):
            _ = vm.active_instance

    def test_one_shot_keeps_active_guest_state_and_executor(self):
        config = Config(cost_table=instruction_costs({"i32.const": 3}, default=0))
        with Store(Config(count_instructions=True)) as registry:
            for store in (None, registry):
                with (
                    self.subTest(private=store is None),
                    open_vm(store=store, config=config) as vm,
                ):
                    self.assertIsNone(vm.active_instance)
                    self.assertEqual(vm.run_async(GUEST, "increment").result(5), 1)
                    previous = vm.active_instance
                    self.assertIn("counter", previous.exports)
                    inc = previous.exports["increment"]
                    self.assertEqual(inc.type.results, (ValType.I32,))
                    spent = vm.statistics.total_cost
                    self.assertEqual(inc.call_async().result(5), 2)
                    self.assertEqual(vm.statistics.total_cost, spent + 3)
                    self.assertEqual(previous.exports["counter"].value, 2)
                    for source in (b"bad", GUEST.with_name("host-call.wasm")):
                        with self.assertRaises(WasmEdgeError):
                            vm.run_async(source, "missing").result(5)
                        self.assertIs(vm.active_instance, previous)
                    with self.assertRaises(WasmEdgeError):
                        vm.run_async(GUEST, "trap").result(5)
                    self.assertEqual(vm.active_instance.exports["increment"](), 1)
                    self.assertEqual(inc(), 3)
                    with self.assertRaises(KeyError):
                        vm.run_async(GUEST, "counter").result(5)
                    self.assertEqual(vm.active_instance.exports["counter"].value, 0)
            self.assertEqual(registry.statistics.instruction_count, 0)

    def test_one_shot_missing_export_preserves_native_start_order(self):
        with open_vm() as vm:
            env = vm.store.host_module("env")
            calls = []

            @env.function("add", params=[ValType.I32, ValType.I32], results=[ValType.I32])
            def add(left, right):
                calls.append((left, right))
                if len(calls) == 2:
                    raise ValueError("start failed")
                return left + right

            vm.store.register(env)
            start = GUEST.with_name("host-start.wasm")
            with self.assertRaises(KeyError):
                vm.run_async(start, "missing").result(5)
            first = vm.active_instance
            self.assertEqual(tuple(first.exports), ())
            with self.assertRaisesRegex(ValueError, "start failed"):
                vm.run_async(start, "missing").result(5)
            self.assertIs(vm.active_instance, first)
            self.assertEqual(calls, [(1, 2), (1, 2)])

    def test_vm_binds_anonymous_guest_function_without_registration(self):
        cost = instruction_costs({"i32.const": 5}, default=0)
        with Store() as store, Store() as other:
            initial = store.instantiate(store.module_from_file(GUEST))
            inc = initial.exports["increment"]
            self.assertEqual(inc(), 1)
            with open_vm(store=store, config=Config(cost_table=cost)) as vm:
                self.assertEqual(vm.bind_function(inc)(), 2)
                bound = vm.bind_function(inc)
                self.assertEqual(bound.call_async().result(5), 3)
                self.assertEqual(vm.statistics.total_cost, 10)
                self.assertEqual(inc(), 4)
                self.assertEqual(set(store.modules), set())
                foreign = other.instantiate(other.module_from_file(GUEST)).exports["increment"]
                with self.assertRaises(ValueError):
                    vm.bind_function(foreign)
                with self.assertRaises(TypeError):
                    vm.bind_function(initial)
        with self.assertRaises(StoreClosedError):
            vm.bind_function(inc)

    def test_vm_binding_in_callbacks_selects_executor_and_preserves_ancestor(self):
        cheap = Config(cost_table=instruction_costs({"i32.const": 2}, default=0))
        expensive = Config(cost_table=instruction_costs({"i32.const": 7}, default=0))
        failed = ValueError("nested callback")
        with (
            Store() as store,
            open_vm(store=store, config=cheap) as first,
            open_vm(store=store, config=expensive) as second,
        ):
            env = store.host_module("env")

            @env.function("add", params=[ValType.I32, ValType.I32], results=[ValType.I32])
            def add(left, right):
                if left == 1:
                    return second.registered_function("constants", "main")()
                if left == 3:
                    return inherited() + first_main() + second_call(4)
                if left == 4:
                    return first_main() + second_main()
                if left == 5:
                    raise failed
                with self.assertRaises(ValueError) as error:
                    second_call(5)
                self.assertIs(error.exception, failed)
                return left + right

            store.register(env)
            constants = second.instantiate(CONST, name="constants")
            inherited = constants.exports["main"]
            first_main = first.bind_function(inherited)
            second_main = second.bind_function(inherited)
            guest = GUEST.with_name("host-call.wasm")
            double = first.instantiate(guest).exports["double"]
            second_call = second.bind_function(double)
            second.reset_statistics()
            first.instantiate(GUEST.with_name("host-start.wasm"))
            self.assertEqual(second.statistics.total_cost, 7)
            for invoke, cost in (
                (double, 6),
                (lambda n: double.call_async(n).result(5), 6),
                (lambda n: first.run_async(guest, "double", n).result(5), 8),
            ):
                first.reset_statistics()
                second.reset_statistics()
                self.assertEqual(invoke(3), 168)
                self.assertEqual(first.statistics.total_cost, cost)
                self.assertEqual(second.statistics.total_cost, 7)
                self.assertEqual(invoke(6), 12)

    def test_vm_stages_loading_and_validation_with_its_own_profile(self):
        config = Config(disable_proposals={Proposal.SIMD})
        with Store() as store, open_vm(store=store, config=config) as vm:
            for source in (GUEST, GUEST.read_bytes()):
                parsed = vm.load(source)
                self.assertIn("increment", [export.name for export in parsed.exports])
                self.assertIs(vm.load(parsed), parsed)
                vm.validate(parsed)
                with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                    store.validate(parsed)
                self.assertEqual(vm.instantiate(parsed).exports["increment"](), 1)
            with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                vm.load(store.module_from_file(GUEST))
            # The function declares an i32 result but returns no value.
            invalid = vm.load(bytes.fromhex(
                "0061736d010000000105016000017f030201000a040102000b"
            ))
            with self.assertRaises(WasmEdgeError) as error:
                vm.validate(invalid)
            self.assertEqual(error.exception.operation, "validate module")

    def test_vm_instantiates_repeated_sources_after_registry_changes(self):
        with Store() as parser:
            cached = parser.module_from_file(GUEST)
        with open_vm(config=Config(count_instructions=True)) as vm:
            for source in (GUEST, GUEST.read_bytes(), cached):
                guest = vm.instantiate(source, name="math")
                self.assertEqual(vm.registered_function("math", "fib")(10), 55)
                self.assertEqual(guest.exports["increment"](), 1)
                with self.assertRaises(KeyError):
                    vm.registered_function("math", "counter")
                vm.store.unregister("math")
                self.assertEqual(guest.exports["increment"](), 2)
            self.assertGreater(vm.statistics.instruction_count, 0)
            self.assertEqual(vm.statistics, vm.store.statistics)
            with self.assertRaises(ValueError):
                vm.set_cost_table(())
        with self.assertRaises(StoreClosedError):
            vm.registered_function("math", "fib")

    def test_shared_vm_uses_its_parser_profile_and_preserves_failed_starts(self):
        cfg = Config(enable_proposals={Proposal.GC, Proposal.FUNCTION_REFERENCES})
        with Store(cfg) as parser:
            module = parser.module_from_file(GUEST.with_name("reference-start.wasm"))
        captured = []
        with Store(Config(disable_proposals={Proposal.SIMD})) as store:
            env = store.host_module("env")

            @env.function("capture", params=[ValType.FUNCREF, ValType.EXTERNREF])
            def capture(func, obj):
                captured.append(func)

            store.register(env)
            with self.assertRaisesRegex(ValueError, "matching Wasm proposals"):
                with open_module(module, store=store):
                    self.fail("opened an incompatible parsed module")
            for _ in range(2):
                with self.assertRaises(WasmEdgeError), open_module(
                    module, store=store, config=cfg
                ):
                    self.fail("trapping start published an active guest")
            self.assertEqual(len(captured), 2)
            store.instantiate(store.module_from_bytes(CONST))
            self.assertEqual([f(21) for f in captured], [22, 22])

    def test_vm_lifetime_and_jit_workflow(self):
        with open_module(CONST) as instance:
            main = instance.exports["main"]
            self.assertEqual(main(), 42)
        with self.assertRaises(StoreClosedError):
            main()
        with self.assertRaisesRegex(ValueError, "open_module"):
            Store(Config(run_mode=RunMode.JIT))
        if not compiler_available():
            self.skipTest("runtime built without LLVM")
        with tempfile.TemporaryDirectory() as directory:
            # The eager JIT emits wasm-jit.ll when it reaches LLVM native code generation.
            command = Path(directory) / "command.wasm"
            command.write_bytes(COMMAND)
            program = """
import sys
from pathlib import Path
from wasmedge import Config, RunMode, Store, open_module, run_wasi
config = Config(run_mode=RunMode.JIT, dump_ir=True, interruptible=True)
with open_module(sys.argv[1], config=config) as instance:
    assert instance.exports["fib"](11) == 89
ir = Path("wasm-jit.ll")
assert "target triple" in ir.read_text()
ir.unlink()
with Store() as parser:
    module = parser.module_from_file(sys.argv[1])
    with open_module(module, store=parser, config=config) as instance:
        assert instance.exports["fib"](10) == 55
        assert "target triple" in ir.read_text()
        ir.unlink()
    assert parser.instantiate(module).exports["fib"](10) == 55
with open_module(module, config=config) as instance:
    assert instance.exports["fib"](11) == 89
assert "target triple" in ir.read_text()
ir.unlink()
assert run_wasi(sys.argv[2], config=config).exit_code == 0
assert "target triple" in ir.read_text()
"""
            result = subprocess.run(
                [sys.executable, "-c", program, str(GUEST), str(command)],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
