// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- test/llvm/LazyJITTest.cpp - Lazy JIT compilation tests ------------===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains tests for the lazy JIT (per-function) compilation
/// feature. It verifies that:
/// 1. Lazy JIT mode can be enabled via configuration
/// 2. Functions are compiled on-demand rather than upfront
/// 3. The behavior is correct compared to eager compilation
///
//===----------------------------------------------------------------------===//

#include "llvm/lazyjit.h"
#include "common/configure.h"
#include "common/spdlog.h"
#include "common/types.h"
#include "runtime/callingframe.h"
#include "runtime/instance/module.h"
#include "vm/vm.h"
#include "llvm/compiler.h"
#include "llvm/jit.h"
#include <gtest/gtest.h>
#include <spdlog/sinks/base_sink.h>

#include <array>
#include <atomic>
#include <functional>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

namespace {

using namespace std::literals;
using namespace WasmEdge;

// (module
//   (type (;0;) (func (param i32 i32) (result i32)))
//   (type (;1;) (func (result i32)))
//   (type (;2;) (func (param i32) (result i32)))
//   (type (;3;) (func (param i32 i32 i32) (result i32)))
//   (export "add" (func 0))
//   (export "mul" (func 1))
//   (export "sub" (func 2))
//   (export "const42" (func 3))
//   (export "unused1" (func 4))
//   (export "unused2" (func 5))
//   (func (;0;) (type 0) (param i32 i32) (result i32)
//     local.get 0
//     local.get 1
//     i32.add
//   )
//   (func (;1;) (type 0) (param i32 i32) (result i32)
//     local.get 0
//     local.get 1
//     i32.mul
//   )
//   (func (;2;) (type 0) (param i32 i32) (result i32)
//     local.get 0
//     local.get 1
//     i32.sub
//   )
//   (func (;3;) (type 1) (result i32)
//     i32.const 42
//   )
//   (func (;4;) (type 2) (param i32) (result i32)
//     local.get 0
//     i32.const 100
//     i32.add
//   )
//   (func (;5;) (type 3) (param i32 i32 i32) (result i32)
//     local.get 0
//     local.get 1
//     i32.add
//     local.get 2
//     i32.mul
//   )
// )
const std::array<WasmEdge::Byte, 145> SimpleWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x17, 0x04, 0x60,
    0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f, 0x60, 0x01, 0x7f,
    0x01, 0x7f, 0x60, 0x03, 0x7f, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x07, 0x06,
    0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x07, 0x31, 0x06, 0x03, 0x61, 0x64,
    0x64, 0x00, 0x00, 0x03, 0x6d, 0x75, 0x6c, 0x00, 0x01, 0x03, 0x73, 0x75,
    0x62, 0x00, 0x02, 0x07, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x34, 0x32, 0x00,
    0x03, 0x07, 0x75, 0x6e, 0x75, 0x73, 0x65, 0x64, 0x31, 0x00, 0x04, 0x07,
    0x75, 0x6e, 0x75, 0x73, 0x65, 0x64, 0x32, 0x00, 0x05, 0x0a, 0x32, 0x06,
    0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, 0x07, 0x00, 0x20, 0x00,
    0x20, 0x01, 0x6c, 0x0b, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6b, 0x0b,
    0x04, 0x00, 0x41, 0x2a, 0x0b, 0x08, 0x00, 0x20, 0x00, 0x41, 0xe4, 0x00,
    0x6a, 0x0b, 0x0a, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x20, 0x02, 0x6c,
    0x0b};

// (module
//   (type (;0;) (func (param i32) (result i32)))
//   (export "fib" (func 0))
//   (func (;0;) (type 0) (param i32) (result i32)
//     local.get 0
//     i32.const 2
//     i32.lt_s
//     if (result i32) ;; label = @1
//       i32.const 1
//     else
//       local.get 0
//       i32.const 2
//       i32.sub
//       call 0
//       local.get 0
//       i32.const 1
//       i32.sub
//       call 0
//       i32.add
//     end
//   )
// )
const std::array<WasmEdge::Byte, 61> FibonacciWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
    0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07,
    0x01, 0x03, 0x66, 0x69, 0x62, 0x00, 0x00, 0x0a, 0x1e, 0x01, 0x1c,
    0x00, 0x20, 0x00, 0x41, 0x02, 0x48, 0x04, 0x7f, 0x41, 0x01, 0x05,
    0x20, 0x00, 0x41, 0x02, 0x6b, 0x10, 0x00, 0x20, 0x00, 0x41, 0x01,
    0x6b, 0x10, 0x00, 0x6a, 0x0b, 0x0b};

// The non-tail "+1" grows the native stack so the stack-limit check fires.
// (module
//   (type (;0;) (func (param i64) (result i64)))
//   (export "f" (func $f))
//   (func $f (;0;) (type 0) (param $n i64) (result i64)
//     local.get $n
//     i64.eqz
//     if (result i64) ;; label = @1
//       i64.const 0
//     else
//       local.get $n
//       i64.const 1
//       i64.sub
//       call $f
//       i64.const 1
//       i64.add
//     end
//   )
// )
const std::array<WasmEdge::Byte, 73> RecurseWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
    0x60, 0x01, 0x7e, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x07, 0x05,
    0x01, 0x01, 0x66, 0x00, 0x00, 0x0a, 0x17, 0x01, 0x15, 0x00, 0x20,
    0x00, 0x50, 0x04, 0x7e, 0x42, 0x00, 0x05, 0x20, 0x00, 0x42, 0x01,
    0x7d, 0x10, 0x00, 0x42, 0x01, 0x7c, 0x0b, 0x0b, 0x00, 0x13, 0x04,
    0x6e, 0x61, 0x6d, 0x65, 0x01, 0x04, 0x01, 0x00, 0x01, 0x66, 0x02,
    0x06, 0x01, 0x00, 0x01, 0x00, 0x01, 0x6e};

class HostAdd : public Runtime::HostFunction<HostAdd> {
public:
  Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t A, uint32_t B) {
    return A + B;
  }
};

class TestEnvModule : public Runtime::Instance::ModuleInstance {
public:
  TestEnvModule() : ModuleInstance("env") {
    addHostFunc("host_add", std::make_unique<HostAdd>());
  }
};

// Sink that calls a function for each message of the lazy JIT. It does not
// run the hook of the logging callback.
class LazyJITSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
  explicit LazyJITSink(std::function<void()> Fn) : Run(std::move(Fn)) {}

private:
  void sink_it_(const spdlog::details::log_msg &Msg) override {
    const std::string_view Text(Msg.payload.data(), Msg.payload.size());
    if (Text.find("[lazy-jit]"sv) != std::string_view::npos) {
      Run();
    }
  }
  void flush_() override {}

  std::function<void()> Run;
};

// Creates a VM with eager JIT.
std::unique_ptr<VM::VM> createEagerJITVM() {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  Conf.getCompilerConfigure().setOptimizationLevel(
      CompilerConfigure::OptimizationLevel::O1);
  return std::make_unique<VM::VM>(Conf);
}

// Creates a VM with eager JIT and a specific stack-size budget.
std::unique_ptr<VM::VM> createEagerJITVM(uint64_t MaxStackSize) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  Conf.getCompilerConfigure().setOptimizationLevel(
      CompilerConfigure::OptimizationLevel::O1);
  Conf.getRuntimeConfigure().setMaxStackSize(MaxStackSize);
  return std::make_unique<VM::VM>(Conf);
}

// Creates a VM with lazy JIT.
std::unique_ptr<VM::VM> createLazyJITVM() {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
  Conf.getCompilerConfigure().setOptimizationLevel(
      CompilerConfigure::OptimizationLevel::O1);
  return std::make_unique<VM::VM>(Conf);
}

// Creates a VM with lazy JIT and a specific native stack-size budget.
std::unique_ptr<VM::VM> createLazyJITVM(uint64_t MaxStackSize) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
  Conf.getCompilerConfigure().setOptimizationLevel(
      CompilerConfigure::OptimizationLevel::O1);
  Conf.getRuntimeConfigure().setMaxStackSize(MaxStackSize);
  return std::make_unique<VM::VM>(Conf);
}

TEST(LazyJITTest, Configuration) {
  // Test the lazy JIT configuration.
  //
  //   1.  Default disabled.
  //   2.  Enable disable.
  //   3.  Runtime configure independent.

  // Default disabled.
  {
    Configure Conf;
    EXPECT_EQ(Conf.getRuntimeConfigure().getRunMode(), RunMode::Interpreter);
  }

  // Enable disable.
  {
    Configure Conf;

    // Enable lazy JIT
    Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
    EXPECT_EQ(Conf.getRuntimeConfigure().getRunMode(), RunMode::LazyJIT);

    // Disable lazy JIT (back to interpreter)
    Conf.getRuntimeConfigure().setRunMode(RunMode::Interpreter);
    EXPECT_NE(Conf.getRuntimeConfigure().getRunMode(), RunMode::LazyJIT);
  }

  // Runtime configure independent.
  {
    RuntimeConfigure RConf1;
    RuntimeConfigure RConf2;

    RConf1.setRunMode(RunMode::LazyJIT);
    EXPECT_EQ(RConf1.getRunMode(), RunMode::LazyJIT);
    EXPECT_NE(RConf2.getRunMode(), RunMode::LazyJIT);
  }
}

TEST(LazyJITTest, Execution) {
  // Test execution under the lazy JIT.
  //
  //   1.  Correctness.
  //   2.  Repeat calls.
  //   3.  Fibonacci.
  //   4.  Call non existent.
  //   5.  Only some functions called.

  // Correctness.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // Test add function - should trigger lazy compilation
    std::vector<ValVariant> AddP = {10U, 5U};
    auto AddResult = VM->execute("add", AddP, Types);
    ASSERT_TRUE(AddResult);
    EXPECT_EQ((*AddResult)[0].first.get<uint32_t>(), 15U);

    // Test mul function - should trigger lazy compilation
    std::vector<ValVariant> MulP = {7U, 6U};
    auto MulResult = VM->execute("mul", MulP, Types);
    ASSERT_TRUE(MulResult);
    EXPECT_EQ((*MulResult)[0].first.get<uint32_t>(), 42U);

    // Test sub function - should trigger lazy compilation
    std::vector<ValVariant> SubP = {20U, 8U};
    auto SubResult = VM->execute("sub", SubP, Types);
    ASSERT_TRUE(SubResult);
    EXPECT_EQ((*SubResult)[0].first.get<uint32_t>(), 12U);

    // Test const42 function
    std::vector<ValVariant> EmptyP = {};
    std::vector<ValType> EmptyT = {};
    auto ConstResult = VM->execute("const42", EmptyP, EmptyT);
    ASSERT_TRUE(ConstResult);
    EXPECT_EQ((*ConstResult)[0].first.get<uint32_t>(), 42U);

    VM->cleanup();
  }

  // Repeat calls.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 0U);

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // First call - triggers lazy compilation
    std::vector<ValVariant> P1 = {10U, 5U};
    auto Result1 = VM->execute("add", P1, Types);
    ASSERT_TRUE(Result1);
    EXPECT_EQ((*Result1)[0].first.get<uint32_t>(), 15U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    // Second call - uses cached compiled code
    std::vector<ValVariant> P2 = {100U, 200U};
    auto Result2 = VM->execute("add", P2, Types);
    ASSERT_TRUE(Result2);
    EXPECT_EQ((*Result2)[0].first.get<uint32_t>(), 300U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    // Third call - different values
    std::vector<ValVariant> P3 = {1U, 1U};
    auto Result3 = VM->execute("add", P3, Types);
    ASSERT_TRUE(Result3);
    EXPECT_EQ((*Result3)[0].first.get<uint32_t>(), 2U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    VM->cleanup();
  }

  // Fibonacci.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(FibonacciWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32)};

    // Test fibonacci function with various inputs
    // fib(0) = 1, fib(1) = 1, fib(2) = 2, fib(3) = 3, fib(4) = 5, fib(5) =8
    std::vector<std::pair<uint32_t, uint32_t>> TestCases = {
        {0, 1}, {1, 1}, {2, 2}, {3, 3}, {4, 5}, {5, 8}, {10, 89}};

    for (const auto &[Input, Expected] : TestCases) {
      std::vector<ValVariant> Params = {Input};
      auto Result = VM->execute("fib", Params, Types);
      ASSERT_TRUE(Result) << "fib(" << Input << ") failed";
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), Expected)
          << "fib(" << Input << ") = " << Expected;
    }

    VM->cleanup();
  }

  // Call non existent.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    // Try to call a non-existent function
    std::vector<ValVariant> EmptyP = {};
    std::vector<ValType> EmptyT = {};
    auto Result = VM->execute("nonexistent", EmptyP, EmptyT);
    EXPECT_FALSE(Result);

    VM->cleanup();
  }

  // Only some functions called.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    auto *AddFunc = VM->getActiveModule()->findFuncExports("add");
    auto *MulFunc = VM->getActiveModule()->findFuncExports("mul");
    auto *SubFunc = VM->getActiveModule()->findFuncExports("sub");

    ASSERT_NE(AddFunc, nullptr);
    ASSERT_NE(MulFunc, nullptr);
    ASSERT_NE(SubFunc, nullptr);

    // Initially none should be compiled
    EXPECT_FALSE(AddFunc->isCompiledFunction());
    EXPECT_FALSE(MulFunc->isCompiledFunction());
    EXPECT_FALSE(SubFunc->isCompiledFunction());
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 0U);

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // Call 'add' should trigger compilation of function 0
    std::vector<ValVariant> AddP = {1U, 2U};
    auto AddResult = VM->execute("add", AddP, Types);
    ASSERT_TRUE(AddResult);
    EXPECT_EQ((*AddResult)[0].first.get<uint32_t>(), 3U);

    // Check state: add compiled, others not
    EXPECT_TRUE(AddFunc->isCompiledFunction());
    EXPECT_FALSE(MulFunc->isCompiledFunction());
    EXPECT_FALSE(SubFunc->isCompiledFunction());
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    // Call 'mul' should trigger compilation of function 1
    std::vector<ValVariant> MulP = {3U, 4U};
    auto MulResult = VM->execute("mul", MulP, Types);
    ASSERT_TRUE(MulResult);
    EXPECT_EQ((*MulResult)[0].first.get<uint32_t>(), 12U);

    // Check state: add and mul compiled, sub not
    EXPECT_TRUE(AddFunc->isCompiledFunction());
    EXPECT_TRUE(MulFunc->isCompiledFunction());
    EXPECT_FALSE(SubFunc->isCompiledFunction());
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 2U);

    // Call 'add' again should NOT increase compiled count (already compiled)
    std::vector<ValVariant> AddP2 = {5U, 6U};
    auto AddResult2 = VM->execute("add", AddP2, Types);
    ASSERT_TRUE(AddResult2);
    EXPECT_EQ((*AddResult2)[0].first.get<uint32_t>(), 11U);

    // Check state: add and mul compiled, sub not
    EXPECT_TRUE(AddFunc->isCompiledFunction());
    EXPECT_TRUE(MulFunc->isCompiledFunction());
    EXPECT_FALSE(SubFunc->isCompiledFunction());
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 2U);

    VM->cleanup();
  }
}

TEST(LazyJITTest, GasAcrossBatches) {
  // Test weighted charges across lazy compilation batches.
  //
  //   1.  Reject the final end of the first function.
  //   2.  Reject the multiply in a second batch at the same limit.
  //   3.  Change the weights and reuse both batches with a shared counter.

  using Level = CompilerConfigure::OptimizationLevel;
  for (auto Opt : {Level::O0, Level::O3}) {
    SCOPED_TRACE(static_cast<int>(Opt));
    for (bool Count : {false, true}) {
      SCOPED_TRACE(Count);
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
      Conf.getCompilerConfigure().setOptimizationLevel(Opt);
      Conf.getStatisticsConfigure().setCostMeasuring(true);
      Conf.getStatisticsConfigure().setInstructionCounting(Count);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(SimpleWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());

      auto &Stats = VM.getStatistics();
      auto Weights = Stats.getCostTable();
      Weights[static_cast<uint16_t>(OpCode::Local__get)] = 2;
      Weights[static_cast<uint16_t>(OpCode::I32__add)] = 3;
      Weights[static_cast<uint16_t>(OpCode::I32__mul)] = 7;
      Weights[static_cast<uint16_t>(OpCode::End)] = 1;
      Stats.setCostLimit(7);
      const auto Run = [&](std::string_view Name) {
        Stats.clear();
        return VM.execute(Name, {ValVariant(10U), ValVariant(5U)},
                          {ValType(TypeCode::I32), ValType(TypeCode::I32)});
      };

      // The addition fits but its end does not.
      auto Result = Run("add");
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Stats.getTotalCost(), 7U);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 4U : 0U);
      EXPECT_EQ(VM.getLazyCompiledFuncCount(), 1U);

      // Only the two local reads fit.
      Result = Run("mul");
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Stats.getTotalCost(), 4U);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 3U : 0U);
      EXPECT_EQ(VM.getLazyCompiledFuncCount(), 2U);

      // Revisit the first batch after the second has been linked.
      auto &Counter = Stats.getTotalCostRef();
      Weights[static_cast<uint16_t>(OpCode::I32__add)] = 8;
      Weights[static_cast<uint16_t>(OpCode::I32__mul)] = 2;
      Result = Run("add");
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Counter.load(), 4U);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 3U : 0U);
      Result = Run("mul");
      ASSERT_TRUE(Result);
      ASSERT_EQ(Result->size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 50U);
      EXPECT_EQ(Counter.load(), 7U);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 4U : 0U);
      EXPECT_EQ(VM.getLazyCompiledFuncCount(), 2U);
    }
  }
}

TEST(LazyJITTest, CompileOnDemand) {
  // Test the function that an on-demand compilation calls before it waits.
  //
  //   1.  Compile a batch.
  //   2.  Find the function compiled.
  //   3.  Wait for the compilation of another thread.
  //   4.  Compile a callee while another thread asks for every part.

  static std::atomic<uint32_t> Calls;
  static std::atomic<bool> Waited;
  Calls = 0;
  Waited = false;
  const auto Default = spdlog::default_logger();
  // Installs a logger that calls a function for each message of the lazy JIT.
  const auto Watch = [](std::function<void()> Fn) {
    auto Logger = std::make_shared<spdlog::logger>(
        "test", std::make_shared<LazyJITSink>(std::move(Fn)));
    Logger->set_level(spdlog::level::trace);
    spdlog::set_default_logger(std::move(Logger));
  };

  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
  Loader::Loader LoaderEngine(Conf);
  auto ModOrErr = LoaderEngine.parseWasmUnit(SimpleWasm);
  ASSERT_TRUE(ModOrErr);
  std::shared_ptr<AST::Module> Module(
      std::get<std::unique_ptr<AST::Module>>(*ModOrErr).release());
  Validator::Validator ValidatorEngine(Conf);
  ASSERT_TRUE(ValidatorEngine.validate(*Module));
  LLVM::LazyJITEngine Engine(Conf);
  auto Exec = Engine.prepare(Module);
  ASSERT_TRUE(Exec);
  ASSERT_TRUE(LoaderEngine.loadExecutable(*Module, std::move(*Exec)));
  Executor::Executor ExecutorEngine(Conf);
  Runtime::StoreManager Store;
  auto ModInst = ExecutorEngine.instantiateModule(Store, *Module);
  ASSERT_TRUE(ModInst);
  Engine.registerInstance(**ModInst, Module);
  const auto *Add = (*ModInst)->findFuncExports("add");
  const auto *Mul = (*ModInst)->findFuncExports("mul");
  ASSERT_NE(Add, nullptr);
  ASSERT_NE(Mul, nullptr);

  // The call comes before the batch is compiled.
  ASSERT_TRUE(Engine.compileOnDemand(Add, [] { ++Calls; }));
  EXPECT_EQ(Calls.load(), 1U);
  EXPECT_TRUE(Add->isCompiledFunction());

  // A compiled function needs no wait.
  ASSERT_TRUE(Engine.compileOnDemand(Add, [] { ++Calls; }));
  EXPECT_EQ(Calls.load(), 1U);

  // The first thread compiles until the second one has called the function.
  {
    std::atomic<bool> Compiling{false};
    std::atomic<bool> Resume{false};
    std::atomic<bool> Done{false};
    Watch([&] {
      Compiling = true;
      while (!Waited.load() && !Resume.load()) {
        std::this_thread::yield();
      }
    });
    std::thread Worker([&] {
      EXPECT_TRUE(Engine.compileOnDemand(Mul));
      Done = true;
    });
    while (!Compiling.load() && !Done.load()) {
      std::this_thread::yield();
    }
    EXPECT_TRUE(Compiling.load());
    EXPECT_TRUE(Engine.compileOnDemand(Add, [] { Waited = true; }));
    EXPECT_TRUE(Waited.load());
    Resume = true;
    Worker.join();
    spdlog::set_default_logger(Default);
    EXPECT_TRUE(Mul->isCompiledFunction());
  }

  // The thread that compiles holds no part, so the charge is refused at once.
  {
    // (module
    //   (type (func))
    //   (table 1 1 funcref)
    //   (elem (i32.const 0) func $late)
    //   (func (export "run") (param i32)
    //     local.get 0
    //     if
    //       i32.const 0
    //       call_indirect (type 0)
    //     end)
    //   (func $late))
    const std::array<WasmEdge::Byte, 67> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
        0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x03, 0x03, 0x02, 0x01, 0x00, 0x04,
        0x05, 0x01, 0x70, 0x01, 0x01, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75,
        0x6e, 0x00, 0x00, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x01,
        0x0a, 0x11, 0x02, 0x0c, 0x00, 0x20, 0x00, 0x04, 0x40, 0x41, 0x00, 0x11,
        0x00, 0x00, 0x0b, 0x0b, 0x02, 0x00, 0x0b};
    Configure Metered;
    Metered.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
    Metered.getStatisticsConfigure().setCostMeasuring(true);
    Metered.getStatisticsConfigure().setCostLimit(UINT64_C(1) << 20);
    VM::VM VM(Metered);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const auto Run = [&VM](uint32_t Indirect) {
      return VM.execute("run", {ValVariant(Indirect)},
                        {ValType(TypeCode::I32)});
    };
    // The first call compiles the caller without the callee.
    ASSERT_TRUE(Run(0));
    ASSERT_EQ(VM.getLazyCompiledFuncCount(), 1U);

    std::atomic<bool> Compiling{false};
    std::atomic<bool> Resume{false};
    std::atomic<bool> Done{false};
    Watch([&] {
      Compiling = true;
      while (!Resume.load()) {
        std::this_thread::yield();
      }
    });
    std::thread Worker([&] {
      EXPECT_TRUE(Run(1));
      Done = true;
    });
    while (!Compiling.load() && !Done.load()) {
      std::this_thread::yield();
    }
    EXPECT_TRUE(Compiling.load());
    // The ledger refuses a cost only when no part is out.
    EXPECT_FALSE(VM.getStatistics().addCost(UINT64_MAX));
    Resume = true;
    Worker.join();
    spdlog::set_default_logger(Default);
    EXPECT_EQ(VM.getLazyCompiledFuncCount(), 2U);
  }
}

TEST(LazyJITTest, EagerVsLazyMatch) {
  // Test the eager JIT against the lazy JIT.
  //
  //   1.  Results.
  //   2.  Fibonacci.

  // Results.
  {
    auto EagerVM = createEagerJITVM();
    auto LazyVM = createLazyJITVM();

    ASSERT_TRUE(EagerVM->loadWasm(SimpleWasm));
    ASSERT_TRUE(EagerVM->validate());
    ASSERT_TRUE(EagerVM->instantiate());

    ASSERT_TRUE(LazyVM->loadWasm(SimpleWasm));
    ASSERT_TRUE(LazyVM->validate());
    ASSERT_TRUE(LazyVM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // Test with various inputs
    std::vector<std::pair<uint32_t, uint32_t>> TestInputs = {
        {10, 5}, {0, 0}, {100, 200}, {7, 6}, {0, 100}};

    for (const auto &[A, B] : TestInputs) {
      std::vector<ValVariant> Params = {A, B};

      auto EagerAdd = EagerVM->execute("add", Params, Types);
      auto LazyAdd = LazyVM->execute("add", Params, Types);

      ASSERT_TRUE(EagerAdd);
      ASSERT_TRUE(LazyAdd);
      EXPECT_EQ((*EagerAdd)[0].first.get<uint32_t>(),
                (*LazyAdd)[0].first.get<uint32_t>())
          << "add(" << A << ", " << B << ") mismatch";

      auto EagerMul = EagerVM->execute("mul", Params, Types);
      auto LazyMul = LazyVM->execute("mul", Params, Types);

      ASSERT_TRUE(EagerMul);
      ASSERT_TRUE(LazyMul);
      EXPECT_EQ((*EagerMul)[0].first.get<uint32_t>(),
                (*LazyMul)[0].first.get<uint32_t>())
          << "mul(" << A << ", " << B << ") mismatch";
    }

    EagerVM->cleanup();
    LazyVM->cleanup();
  }

  // Fibonacci.
  {
    auto EagerVM = createEagerJITVM();
    auto LazyVM = createLazyJITVM();

    ASSERT_TRUE(EagerVM->loadWasm(FibonacciWasm));
    ASSERT_TRUE(EagerVM->validate());
    ASSERT_TRUE(EagerVM->instantiate());

    ASSERT_TRUE(LazyVM->loadWasm(FibonacciWasm));
    ASSERT_TRUE(LazyVM->validate());
    ASSERT_TRUE(LazyVM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32)};

    for (uint32_t N = 0; N <= 15; ++N) {
      std::vector<ValVariant> Params = {N};
      auto EagerResult = EagerVM->execute("fib", Params, Types);
      auto LazyResult = LazyVM->execute("fib", Params, Types);

      ASSERT_TRUE(EagerResult) << "Eager fib(" << N << ") failed";
      ASSERT_TRUE(LazyResult) << "Lazy fib(" << N << ") failed";
      EXPECT_EQ((*EagerResult)[0].first.get<uint32_t>(),
                (*LazyResult)[0].first.get<uint32_t>())
          << "fib(" << N << ") mismatch between eager and lazy JIT";
    }

    EagerVM->cleanup();
    LazyVM->cleanup();
  }
}

TEST(LazyJITTest, Instantiation) {
  // Test instantiation under the lazy JIT.
  //
  //   1.  Multiple instantiations.
  //   2.  Reinstantiate same VM.

  // Multiple instantiations.
  for (int Idx = 0; Idx < 3; ++Idx) {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValVariant> Params = {static_cast<uint32_t>(Idx),
                                      static_cast<uint32_t>(Idx * 10)};
    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};
    auto Result = VM->execute("add", Params, Types);

    ASSERT_TRUE(Result);
    EXPECT_EQ((*Result)[0].first.get<uint32_t>(),
              static_cast<uint32_t>(Idx + Idx * 10));

    VM->cleanup();
  }

  // Reinstantiate same VM.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValVariant> Params = {static_cast<uint32_t>(2),
                                      static_cast<uint32_t>(3)};
    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // Compile "add" lazily on the first instance.
    auto Result = VM->execute("add", Params, Types);
    ASSERT_TRUE(Result);
    EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 5U);
    const auto CompiledBefore = VM->getLazyCompiledFuncCount();
    EXPECT_GT(CompiledBefore, 0U);

    // Re-instantiate the same loaded module on the same VM. The engine must
    // rebind the persisted JIT state to the new module instance.
    ASSERT_TRUE(VM->instantiate());

    // The previously compiled function is restored to compiled mode...
    auto *AddFunc = VM->getActiveModule()->findFuncExports("add");
    ASSERT_NE(AddFunc, nullptr);
    EXPECT_TRUE(AddFunc->isCompiledFunction());

    // ...still executes correctly...
    Result = VM->execute("add", Params, Types);
    ASSERT_TRUE(Result);
    EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 5U);

    // ...and lazy compilation keeps working for functions not yet compiled.
    Result = VM->execute("mul", Params, Types);
    ASSERT_TRUE(Result);
    EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 6U);
    EXPECT_GT(VM->getLazyCompiledFuncCount(), CompiledBefore);
  }
}

TEST(LazyJITTest, Imports) {
  // Test imports under the lazy JIT.
  //
  //   1.  With imports.
  //   2.  Wasm imports wasm.

  {
    // (module
    //   (type (;0;) (func (param i32 i32) (result i32)))
    //   (import "env" "host_add" (func (;0;) (type 0)))
    //   (export "call_host" (func 1))
    //   (export "double_add" (func 2))
    //   (export "local_mul" (func 3))
    //   (func (;1;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     call 0
    //   )
    //   (func (;2;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     call 0
    //     local.get 0
    //     local.get 1
    //     call 0
    //     i32.add
    //   )
    //   (func (;3;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     i32.mul
    //   )
    // )
    std::array<WasmEdge::Byte, 117> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60,
        0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x02, 0x10, 0x01, 0x03, 0x65, 0x6e, 0x76,
        0x08, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x61, 0x64, 0x64, 0x00, 0x00, 0x03,
        0x04, 0x03, 0x00, 0x00, 0x00, 0x07, 0x26, 0x03, 0x09, 0x63, 0x61, 0x6c,
        0x6c, 0x5f, 0x68, 0x6f, 0x73, 0x74, 0x00, 0x01, 0x0a, 0x64, 0x6f, 0x75,
        0x62, 0x6c, 0x65, 0x5f, 0x61, 0x64, 0x64, 0x00, 0x02, 0x09, 0x6c, 0x6f,
        0x63, 0x61, 0x6c, 0x5f, 0x6d, 0x75, 0x6c, 0x00, 0x03, 0x0a, 0x22, 0x03,
        0x08, 0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x0b, 0x0f, 0x00, 0x20,
        0x00, 0x20, 0x01, 0x10, 0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x6a,
        0x0b, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6c, 0x0b};

    TestEnvModule HostMod;

    auto VM = createLazyJITVM();
    ASSERT_TRUE(VM->registerModule(HostMod));

    ASSERT_TRUE(VM->loadWasm(Wasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 0U);

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    // call_host delegates to the imported host_add; only the local wrapper
    // should be lazy-compiled, not the import.
    std::vector<ValVariant> P1 = {3U, 7U};
    auto R1 = VM->execute("call_host", P1, Types);
    ASSERT_TRUE(R1);
    EXPECT_EQ((*R1)[0].first.get<uint32_t>(), 10U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    // local_mul is a pure local function with no import usage.
    std::vector<ValVariant> P2 = {4U, 5U};
    auto R2 = VM->execute("local_mul", P2, Types);
    ASSERT_TRUE(R2);
    EXPECT_EQ((*R2)[0].first.get<uint32_t>(), 20U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 2U);

    // double_add calls host_add twice and adds the results.
    std::vector<ValVariant> P3 = {6U, 8U};
    auto R3 = VM->execute("double_add", P3, Types);
    ASSERT_TRUE(R3);
    EXPECT_EQ((*R3)[0].first.get<uint32_t>(), 28U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 3U);

    // Repeat call_host – count must not change (cached).
    std::vector<ValVariant> P4 = {100U, 200U};
    auto R4 = VM->execute("call_host", P4, Types);
    ASSERT_TRUE(R4);
    EXPECT_EQ((*R4)[0].first.get<uint32_t>(), 300U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 3U);

    VM->cleanup();
  }

  {
    // (module
    //   (type (;0;) (func (param i32 i32) (result i32)))
    //   (export "add" (func 0))
    //   (export "mul" (func 1))
    //   (func (;0;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     i32.add
    //   )
    //   (func (;1;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     i32.mul
    //   )
    // )
    std::array<WasmEdge::Byte, 56> MathLibWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01, 0x60,
        0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x00, 0x07, 0x0d,
        0x02, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, 0x03, 0x6d, 0x75, 0x6c, 0x00,
        0x01, 0x0a, 0x11, 0x02, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b,
        0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6c, 0x0b};
    // (module
    //   (type (;0;) (func (param i32 i32) (result i32)))
    //   (import "math" "add" (func (;0;) (type 0)))
    //   (import "math" "mul" (func (;1;) (type 0)))
    //   (export "add_and_square" (func 2))
    //   (export "sum_of_squares" (func 3))
    //   (func (;2;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 1
    //     call 0
    //     local.get 0
    //     local.get 1
    //     call 0
    //     call 1
    //   )
    //   (func (;3;) (type 0) (param i32 i32) (result i32)
    //     local.get 0
    //     local.get 0
    //     call 1
    //     local.get 1
    //     local.get 1
    //     call 1
    //     call 0
    //   )
    // )
    std::array<WasmEdge::Byte, 121> MathConsumerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01,
        0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x02, 0x17, 0x02, 0x04, 0x6d,
        0x61, 0x74, 0x68, 0x03, 0x61, 0x64, 0x64, 0x00, 0x00, 0x04, 0x6d,
        0x61, 0x74, 0x68, 0x03, 0x6d, 0x75, 0x6c, 0x00, 0x00, 0x03, 0x03,
        0x02, 0x00, 0x00, 0x07, 0x23, 0x02, 0x0e, 0x61, 0x64, 0x64, 0x5f,
        0x61, 0x6e, 0x64, 0x5f, 0x73, 0x71, 0x75, 0x61, 0x72, 0x65, 0x00,
        0x02, 0x0e, 0x73, 0x75, 0x6d, 0x5f, 0x6f, 0x66, 0x5f, 0x73, 0x71,
        0x75, 0x61, 0x72, 0x65, 0x73, 0x00, 0x03, 0x0a, 0x23, 0x02, 0x10,
        0x00, 0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x20, 0x00, 0x20, 0x01,
        0x10, 0x00, 0x10, 0x01, 0x0b, 0x10, 0x00, 0x20, 0x00, 0x20, 0x00,
        0x10, 0x01, 0x20, 0x01, 0x20, 0x01, 0x10, 0x01, 0x10, 0x00, 0x0b};

    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->registerModule("math", MathLibWasm));

    ASSERT_TRUE(VM->loadWasm(MathConsumerWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 0U);

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};

    std::vector<ValVariant> P1 = {3U, 4U};
    auto R1 = VM->execute("add_and_square", P1, Types);
    ASSERT_TRUE(R1);
    EXPECT_EQ((*R1)[0].first.get<uint32_t>(), 49U);
    uint32_t CountAfterFirst = VM->getLazyCompiledFuncCount();
    EXPECT_EQ(CountAfterFirst, 3U);

    std::vector<ValVariant> P2 = {3U, 4U};
    auto R2 = VM->execute("sum_of_squares", P2, Types);
    ASSERT_TRUE(R2);
    EXPECT_EQ((*R2)[0].first.get<uint32_t>(), 25U);
    uint32_t CountAfterSecond = VM->getLazyCompiledFuncCount();
    EXPECT_EQ(CountAfterSecond, 4U);

    std::vector<ValVariant> P3 = {10U, 20U};
    auto R3 = VM->execute("add_and_square", P3, Types);
    ASSERT_TRUE(R3);
    EXPECT_EQ((*R3)[0].first.get<uint32_t>(), 900U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), CountAfterSecond);

    std::vector<ValVariant> P4 = {5U, 12U};
    auto R4 = VM->execute("sum_of_squares", P4, Types);
    ASSERT_TRUE(R4);
    EXPECT_EQ((*R4)[0].first.get<uint32_t>(), 169U);
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), CountAfterSecond);

    VM->cleanup();
  }
}

TEST(LazyJITTest, ReferenceModuleNotReleased) {
  bool Destroyed = false;
  auto Deleter = [&Destroyed](AST::Module *M) {
    Destroyed = true;
    delete M;
  };

  Configure Conf;
  Loader::Loader LoaderEngine(Conf);
  auto ModOrErr = LoaderEngine.parseWasmUnit(SimpleWasm);
  ASSERT_TRUE(ModOrErr);
  auto &RawMod = std::get<std::unique_ptr<AST::Module>>(*ModOrErr);
  auto Module = std::shared_ptr<AST::Module>(RawMod.release(), Deleter);

  // Neither the cleanup nor the destruction of the VM releases the module.
  {
    auto VM = createLazyJITVM();
    ASSERT_TRUE(VM->registerModule("test", *Module));
    VM->cleanup();
    EXPECT_FALSE(Destroyed);
    ASSERT_TRUE(VM->registerModule("test", *Module));
  }
  EXPECT_FALSE(Destroyed);

  Module.reset();
  EXPECT_TRUE(Destroyed);
}

TEST(LazyJITTest, JITAddLookupFailure) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
  Conf.getCompilerConfigure().setOptimizationLevel(
      CompilerConfigure::OptimizationLevel::O1);

  Loader::Loader LoaderEngine(Conf);
  auto ModOrErr = LoaderEngine.parseWasmUnit(SimpleWasm);
  ASSERT_TRUE(ModOrErr);
  auto &Module = std::get<std::unique_ptr<AST::Module>>(*ModOrErr);

  Validator::Validator ValidatorEngine(Conf);
  auto ValRes = ValidatorEngine.validate(*Module);
  ASSERT_TRUE(ValRes);

  LLVM::Compiler Compiler(Conf);
  ASSERT_TRUE(Compiler.checkConfigure());

  auto CompileRes = Compiler.compileInfrastructure(*Module);
  ASSERT_TRUE(CompileRes);

  auto &LLData = *CompileRes;

  LLVM::JIT JIT(Conf);
  auto ExecRes = JIT.loadLazy(LLData);
  ASSERT_TRUE(ExecRes);

  auto JITLib = std::static_pointer_cast<LLVM::JITLibrary>(*ExecRes);

  std::vector<uint32_t> CompileLocals = {0};
  auto FuncCompileRes =
      Compiler.compileFunctions(std::move(LLData), *Module, CompileLocals);
  ASSERT_TRUE(FuncCompileRes);

  std::vector<uint32_t> InvalidIndices = {999};

  auto AddResult = JIT.add(*JITLib, *FuncCompileRes, InvalidIndices);
  EXPECT_FALSE(AddResult);
  EXPECT_EQ(AddResult.error(), ErrCode::Value::LazyCompilationError);
}

TEST(LazyJITTest, IntrinsicsReachable) {
  // (module
  //   (type (;0;) (func (result i32)))
  //   (type (;1;) (func (param i32) (result i32)))
  //   (memory (;0;) 1)
  //   (export "trap" (func 0))
  //   (export "grow" (func 1))
  //   (func (;0;) (type 0) (result i32)
  //     unreachable
  //   )
  //   (func (;1;) (type 1) (param i32) (result i32)
  //     local.get 0
  //     memory.grow
  //   )
  // )
  std::array<WasmEdge::Byte, 61> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02,
      0x60, 0x00, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x03,
      0x02, 0x00, 0x01, 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x0f, 0x02,
      0x04, 0x74, 0x72, 0x61, 0x70, 0x00, 0x00, 0x04, 0x67, 0x72, 0x6f,
      0x77, 0x00, 0x01, 0x0a, 0x0c, 0x02, 0x03, 0x00, 0x00, 0x0b, 0x06,
      0x00, 0x20, 0x00, 0x40, 0x00, 0x0b};

  // Both calls reach the runtime through the "intrinsics" table patched at
  // prepare time; an unresolved table pointer would crash.
  auto VM = createLazyJITVM();

  ASSERT_TRUE(VM->loadWasm(Wasm));
  ASSERT_TRUE(VM->validate());
  ASSERT_TRUE(VM->instantiate());

  std::vector<ValVariant> GrowParams = {1U};
  std::vector<ValType> GrowTypes = {ValType(TypeCode::I32)};
  auto GrowRes = VM->execute("grow", GrowParams, GrowTypes);
  ASSERT_TRUE(GrowRes);
  // memory.grow returns the previous size in pages.
  EXPECT_EQ((*GrowRes)[0].first.get<uint32_t>(), 1U);

  auto TrapRes = VM->execute("trap");
  ASSERT_FALSE(TrapRes);
  EXPECT_EQ(TrapRes.error(), ErrCode::Value::Unreachable);

  EXPECT_EQ(VM->getLazyCompiledFuncCount(), 2U);
}

TEST(LazyJITTest, Concurrent) {
  // Test concurrent calls under the lazy JIT.
  //
  //   1.  Same function.
  //   2.  Different functions.
  //   3.  Fibonacci.

  // Same function.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32),
                                  ValType(TypeCode::I32)};
    std::vector<std::thread> Threads;
    const size_t NumThreads = 8;
    Threads.reserve(NumThreads);

    for (size_t Idx = 0; Idx < NumThreads; ++Idx) {
      Threads.emplace_back([&VM, &Types, Idx]() {
        std::vector<ValVariant> Params = {static_cast<uint32_t>(Idx), 10U};
        auto Result = VM->execute("add", Params, Types);
        EXPECT_TRUE(Result);
        if (Result) {
          EXPECT_EQ((*Result)[0].first.get<uint32_t>(),
                    static_cast<uint32_t>(Idx + 10));
        }
      });
    }

    for (auto &T : Threads) {
      T.join();
    }
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    VM->cleanup();
  }

  // Different functions.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(SimpleWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types2 = {ValType(TypeCode::I32),
                                   ValType(TypeCode::I32)};
    std::vector<ValType> Types0 = {};

    std::vector<std::thread> Threads;
    Threads.emplace_back([&VM, &Types2]() {
      std::vector<ValVariant> Params = {10U, 20U};
      auto Result = VM->execute("add", Params, Types2);
      EXPECT_TRUE(Result);
      if (Result) {
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 30U);
      }
    });
    Threads.emplace_back([&VM, &Types2]() {
      std::vector<ValVariant> Params = {5U, 6U};
      auto Result = VM->execute("mul", Params, Types2);
      EXPECT_TRUE(Result);
      if (Result) {
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 30U);
      }
    });
    Threads.emplace_back([&VM, &Types2]() {
      std::vector<ValVariant> Params = {50U, 20U};
      auto Result = VM->execute("sub", Params, Types2);
      EXPECT_TRUE(Result);
      if (Result) {
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 30U);
      }
    });
    Threads.emplace_back([&VM, &Types0]() {
      std::vector<ValVariant> Params = {};
      auto Result = VM->execute("const42", Params, Types0);
      EXPECT_TRUE(Result);
      if (Result) {
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 42U);
      }
    });

    for (auto &T : Threads) {
      T.join();
    }
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 4U);

    VM->cleanup();
  }

  // Fibonacci.
  {
    auto VM = createLazyJITVM();

    ASSERT_TRUE(VM->loadWasm(FibonacciWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I32)};
    std::vector<std::thread> Threads;
    const size_t NumThreads = 8;
    Threads.reserve(NumThreads);

    for (size_t Idx = 0; Idx < NumThreads; ++Idx) {
      Threads.emplace_back([&VM, &Types, Idx]() {
        std::vector<ValVariant> Params = {static_cast<uint32_t>(Idx)};
        auto Result = VM->execute("fib", Params, Types);
        EXPECT_TRUE(Result);
        if (Result) {
          uint32_t Expected = 0;
          if (Idx == 0 || Idx == 1) {
            Expected = 1;
          } else {
            uint32_t Prev2 = 1;
            uint32_t Prev1 = 1;
            for (size_t Jdx = 2; Jdx <= Idx; ++Jdx) {
              Expected = Prev2 + Prev1;
              Prev2 = Prev1;
              Prev1 = Expected;
            }
          }
          EXPECT_EQ((*Result)[0].first.get<uint32_t>(), Expected);
        }
      });
    }

    for (auto &T : Threads) {
      T.join();
    }
    EXPECT_EQ(VM->getLazyCompiledFuncCount(), 1U);

    VM->cleanup();
  }
}

TEST(LazyJITTest, CallStackExhaustion) {
  // Test call stack exhaustion under the lazy JIT.
  //
  //   1.  Lazy JIT call stack exhaustion.
  //   2.  JIT call stack exhaustion on async thread.

  // Deep JIT recursion must trap with CallStackExhausted instead of overflowing
  // the native stack; f(20000) goes far past the 64 KiB budget.
  {
    auto VM = createLazyJITVM(UINT64_C(65536));

    ASSERT_TRUE(VM->loadWasm(RecurseWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I64)};
    std::vector<ValVariant> Params = {UINT64_C(20000)};
    auto Result = VM->execute("f", Params, Types);
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);

    VM->cleanup();
  }

  // The native stack limit also stays above the running thread's stack bottom,
  // so even an unbounded budget traps on an asyncExecute worker thread.
  {
    auto VM = createEagerJITVM(UINT64_MAX);

    ASSERT_TRUE(VM->loadWasm(RecurseWasm));
    ASSERT_TRUE(VM->validate());
    ASSERT_TRUE(VM->instantiate());

    std::vector<ValType> Types = {ValType(TypeCode::I64)};
    std::vector<ValVariant> Params = {UINT64_C(100000000)};
    auto Result = VM->asyncExecute("f", Params, Types).get();
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);

    VM->cleanup();
  }
}

} // namespace
