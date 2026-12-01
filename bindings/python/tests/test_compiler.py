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
