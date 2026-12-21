// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/test/llvm/LLVMRegressionTest.cpp - Regression tests ------===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains regression tests of the AOT and JIT compilation.
///
//===----------------------------------------------------------------------===//

#include "common/defines.h"
#include "common/filesystem.h"
#include "common/spdlog.h"
#include "executor/executor.h"
#include "loader/loader.h"
#include "validator/validator.h"
#include "vm/vm.h"
#include "llvm/codegen.h"
#include "llvm/compiler.h"
#include "llvm/jit.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace std::literals;
using namespace WasmEdge;

// (module
//   (type $t (;0;) (func (result i32)))
//   (memory (;0;) 5)
//   (global $g (;0;) (mut i32) i32.const 187)
//   (export "read" (func 0))
//   (func (;0;) (type $t) (result i32)
//     global.get $g
//   )
// )
const std::array<WasmEdge::Byte, 70> CrossModuleCalleeWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x05, 0x03, 0x01, 0x00, 0x05,
    0x06, 0x07, 0x01, 0x7f, 0x01, 0x41, 0xbb, 0x01, 0x0b, 0x07, 0x08, 0x01,
    0x04, 0x72, 0x65, 0x61, 0x64, 0x00, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00,
    0x23, 0x00, 0x0b, 0x00, 0x11, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x04, 0x04,
    0x01, 0x00, 0x01, 0x74, 0x07, 0x04, 0x01, 0x00, 0x01, 0x67};

// run_* compute read() * 10 + memory.grow(0): 1871 with separate contexts, 1875
// when the callee's 5-page memory leaks into the caller.
// (module
//   (type $t (;0;) (func (result i32)))
//   (import "callee" "read" (func $read (;0;) (type $t)))
//   (table (;0;) 1 funcref)
//   (memory (;0;) 1)
//   (global $g (;0;) (mut i32) i32.const 170)
//   (export "run_ref" (func 1))
//   (export "run_direct" (func 2))
//   (export "run_indirect" (func 3))
//   (elem (;0;) (i32.const 0) func $read)
//   (func (;1;) (type $t) (result i32)
//     ref.func $read
//     call_ref $t
//     i32.const 10
//     i32.mul
//     i32.const 0
//     memory.grow
//     i32.add
//   )
//   (func (;2;) (type $t) (result i32)
//     call $read
//     i32.const 10
//     i32.mul
//     i32.const 0
//     memory.grow
//     i32.add
//   )
//   (func (;3;) (type $t) (result i32)
//     i32.const 0
//     call_indirect (type $t)
//     i32.const 10
//     i32.mul
//     i32.const 0
//     memory.grow
//     i32.add
//   )
// )
const std::array<WasmEdge::Byte, 183> CrossModuleCallerWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
    0x00, 0x01, 0x7f, 0x02, 0x0f, 0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65,
    0x65, 0x04, 0x72, 0x65, 0x61, 0x64, 0x00, 0x00, 0x03, 0x04, 0x03, 0x00,
    0x00, 0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x05, 0x03, 0x01, 0x00,
    0x01, 0x06, 0x07, 0x01, 0x7f, 0x01, 0x41, 0xaa, 0x01, 0x0b, 0x07, 0x27,
    0x03, 0x07, 0x72, 0x75, 0x6e, 0x5f, 0x72, 0x65, 0x66, 0x00, 0x01, 0x0a,
    0x72, 0x75, 0x6e, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x02,
    0x0c, 0x72, 0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65, 0x63,
    0x74, 0x00, 0x03, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00,
    0x0a, 0x2d, 0x03, 0x0e, 0x00, 0xd2, 0x00, 0x14, 0x00, 0x41, 0x0a, 0x6c,
    0x41, 0x00, 0x40, 0x00, 0x6a, 0x0b, 0x0c, 0x00, 0x10, 0x00, 0x41, 0x0a,
    0x6c, 0x41, 0x00, 0x40, 0x00, 0x6a, 0x0b, 0x0f, 0x00, 0x41, 0x00, 0x11,
    0x00, 0x00, 0x41, 0x0a, 0x6c, 0x41, 0x00, 0x40, 0x00, 0x6a, 0x0b, 0x00,
    0x1a, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x07, 0x01, 0x00, 0x04, 0x72,
    0x65, 0x61, 0x64, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74, 0x07, 0x04, 0x01,
    0x00, 0x01, 0x67};

// Parses, validates, and JIT-compiles a module; the Loader needs the executor's
// intrinsics table, or intrinsic calls jump through a null table.
std::shared_ptr<AST::Module> compileToJIT(const Configure &Conf,
                                          Span<const Byte> Bytes) {
  Loader::Loader LoaderEngine(Conf, &Executor::Executor::Intrinsics);
  Validator::Validator ValidatorEngine(Conf);
  auto ModOrErr = LoaderEngine.parseModule(Bytes);
  if (!ModOrErr) {
    return nullptr;
  }
  std::shared_ptr<AST::Module> Mod{std::move(*ModOrErr)};
  if (!ValidatorEngine.validate(*Mod)) {
    return nullptr;
  }
  LLVM::Compiler Compiler(Conf);
  if (!Compiler.checkConfigure()) {
    return nullptr;
  }
  auto Data = Compiler.compile(*Mod);
  if (!Data) {
    return nullptr;
  }
  LLVM::JIT JIT(Conf);
  auto Exec = JIT.load(std::move(*Data));
  if (!Exec) {
    return nullptr;
  }
  if (!LoaderEngine.loadExecutable(*Mod, std::move(*Exec))) {
    return nullptr;
  }
  return Mod;
}

// Host function returning the first i32 of the calling frame's memory 0.
class CrossModuleReadMem0 : public Runtime::HostFunction<CrossModuleReadMem0> {
public:
  Expect<uint32_t> body(const Runtime::CallingFrame &Frame) {
    auto *MemInst = Frame.getMemoryByIndex(0);
    if (MemInst == nullptr) {
      return Unexpect(ErrCode::Value::HostFuncError);
    }
    const auto *Ptr = MemInst->getPointer<const uint32_t *>(0);
    if (Ptr == nullptr) {
      return Unexpect(ErrCode::Value::HostFuncError);
    }
    return *Ptr;
  }
};

class CrossModuleHostModule : public Runtime::Instance::ModuleInstance {
public:
  CrossModuleHostModule() : ModuleInstance("host") {
    addHostFunc("read0", std::make_unique<CrossModuleReadMem0>());
  }
};

// Owns a uniquely named file under the system temporary directory and removes
// it when the scope exits, including when an assertion returns early.
class ScopedTempFile {
public:
  explicit ScopedTempFile(std::string_view Stem,
                          std::string_view Extension = ""sv)
      : Path(std::filesystem::temp_directory_path() /
             u8path(std::string(Stem) + "-" +
                    std::to_string(std::hash<std::thread::id>{}(
                        std::this_thread::get_id())) +
                    std::string(Extension))) {}
  ScopedTempFile(const ScopedTempFile &) = delete;
  ScopedTempFile &operator=(const ScopedTempFile &) = delete;
  ~ScopedTempFile() noexcept {
    std::error_code EC;
    std::filesystem::remove(Path, EC);
  }

  const std::filesystem::path &get() const noexcept { return Path; }

private:
  std::filesystem::path Path;
};

TEST(LLVMRegressionTest, CompilerCheckConfigure) {
  {
    WasmEdge::Configure Conf;
    WasmEdge::LLVM::Compiler Compiler(Conf);
    auto Result = Compiler.checkConfigure();
    EXPECT_TRUE(Result);
  }
  {
    WasmEdge::Configure Conf;
    Conf.addProposal(Proposal::Annotations);
    WasmEdge::LLVM::Compiler Compiler(Conf);
    auto Result = Compiler.checkConfigure();
    EXPECT_FALSE(Result);
    EXPECT_EQ(Result.error(), WasmEdge::ErrCode::Value::InvalidAOTConfigure);
  }
}

TEST(LLVMRegressionTest, SharedLibraryRequiresAOTMode) {
  // (module
  //   (type (;0;) (func (result i32)))
  //   (export "f" (func 0))
  //   (func (;0;) (type 0) (result i32)
  //     i32.const 42
  //   )
  // )
  std::array<WasmEdge::Byte, 34> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x05, 0x01, 0x01, 0x66,
      0x00, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x2a, 0x0b};

  const ScopedTempFile Artifact("NativeRunModeTest", WASMEDGE_LIB_EXTENSION);
  const auto &Path = Artifact.get();

  {
    WasmEdge::Configure Conf;
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Native);
    Conf.getRuntimeConfigure().setRunMode(WasmEdge::RunMode::AOT);

    WasmEdge::Loader::Loader Loader(Conf);
    WasmEdge::Validator::Validator ValidatorEngine(Conf);
    WasmEdge::LLVM::Compiler Compiler(Conf);
    WasmEdge::LLVM::CodeGen CodeGen(Conf);

    auto Module = Loader.parseModule(Wasm);
    ASSERT_TRUE(Module);
    ASSERT_TRUE(ValidatorEngine.validate(**Module));
    auto Data = Compiler.compile(**Module);
    ASSERT_TRUE(Data);
    ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Path));
  }

  for (const auto Mode : {WasmEdge::RunMode::Interpreter,
                          WasmEdge::RunMode::JIT, WasmEdge::RunMode::LazyJIT}) {
    WasmEdge::Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(Mode);
    WasmEdge::VM::VM VM(Conf);
    auto Res = VM.loadWasm(Path);
    EXPECT_FALSE(Res);
    if (!Res) {
      EXPECT_EQ(Res.error(), WasmEdge::ErrCode::Value::MalformedMagic);
    }
    VM.cleanup();
  }

  {
    WasmEdge::Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(WasmEdge::RunMode::AOT);
    WasmEdge::VM::VM VM(Conf);
    EXPECT_TRUE(VM.loadWasm(Path));
    VM.cleanup();
  }
}

TEST(LLVMRegressionTest, MeteringRunsWithStatisticsOff) {
  // Test a metered native artifact (issue #5776).
  //
  //   1.  Run with each combination of statistics options.

  // (module
  //   (func (param i32 i32) (result i32)
  //     (i32.add (local.get 0) (local.get 1)))
  //   (func (export "sum") (result i32)
  //     (local i32 i32)
  //     (loop
  //       (local.set 1 (call 0 (local.get 1) (local.get 0)))
  //       (local.set 0 (i32.add (local.get 0) (i32.const 1)))
  //       (br_if 0 (i32.lt_u (local.get 0) (i32.const 10))))
  //     (local.get 1)))
  std::array<WasmEdge::Byte, 78> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x02, 0x60,
      0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f, 0x03, 0x03, 0x02,
      0x00, 0x01, 0x07, 0x07, 0x01, 0x03, 0x73, 0x75, 0x6d, 0x00, 0x01, 0x0a,
      0x29, 0x02, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, 0x1f, 0x01,
      0x02, 0x7f, 0x03, 0x40, 0x20, 0x01, 0x20, 0x00, 0x10, 0x00, 0x21, 0x01,
      0x20, 0x00, 0x41, 0x01, 0x6a, 0x21, 0x00, 0x20, 0x00, 0x41, 0x0a, 0x49,
      0x0d, 0x00, 0x0b, 0x20, 0x01, 0x0b};

  const ScopedTempFile Artifact("AOTMeteringTest", WASMEDGE_LIB_EXTENSION);
  {
    Configure Conf;
    Conf.getStatisticsConfigure().setInstructionCounting(true);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Native);
    Loader::Loader LoaderEngine(Conf);
    Validator::Validator ValidatorEngine(Conf);
    LLVM::Compiler Compiler(Conf);
    LLVM::CodeGen CodeGen(Conf);

    auto Module = LoaderEngine.parseModule(Wasm);
    ASSERT_TRUE(Module);
    ASSERT_TRUE(ValidatorEngine.validate(**Module));
    auto Data = Compiler.compile(**Module);
    ASSERT_TRUE(Data);
    ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Artifact.get()));
  }

  // Ten iterations of 17 instructions, then end, local.get and end.
  for (unsigned Mask = 0; Mask < 8; ++Mask) {
    SCOPED_TRACE(Mask);
    const bool Count = Mask & 1;
    const bool Cost = Mask & 2;
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(RunMode::AOT);
    auto &Options = Conf.getStatisticsConfigure();
    Options.setInstructionCounting(Count);
    Options.setCostMeasuring(Cost);
    Options.setTimeMeasuring(Mask & 4);
    if (!Cost) {
      Options.setCostLimit(0);
    }
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const auto *Func = VM.getActiveModule()->findFuncExports("sum");
    ASSERT_NE(Func, nullptr);
    ASSERT_TRUE(Func->isCompiledFunction());
    auto Res = VM.execute("sum");
    ASSERT_TRUE(Res);
    ASSERT_EQ(Res->size(), 1u);
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 45u);
    EXPECT_EQ(VM.getStatistics().getInstrCount(), Count ? 173U : 0U);
    EXPECT_EQ(VM.getStatistics().getTotalCost(), Cost ? 173U : 0U);
  }
}

TEST(LLVMRegressionTest, MeteringCapabilities) {
  // Test matching compiled instrumentation to the executor.
  //
  //   1.  Use native code only when it covers the requested counters.
  //   2.  Ignore unfamiliar charging rules in a universal artifact.
  //   3.  Refuse gas in a version 4 artifact.
  //   4.  Reject incompatible code passed to a separate executor.
  //   5.  Reject calls into an unmetered instance from a metered one.

  // The global initializer and the read function each cost two.
  for (const auto Format : {CompilerConfigure::OutputFormat::Wasm,
                            CompilerConfigure::OutputFormat::Native}) {
    for (unsigned Built = 0; Built < 4; ++Built) {
      SCOPED_TRACE(Built);
      const ScopedTempFile File("MeteringCapabilities" + std::to_string(Built),
                                Format == CompilerConfigure::OutputFormat::Wasm
                                    ? ".wasm"
                                    : WASMEDGE_LIB_EXTENSION);
      Configure Build;
      Build.getStatisticsConfigure().setInstructionCounting(Built & 1);
      Build.getStatisticsConfigure().setCostMeasuring(Built & 2);
      auto Mod = Loader::Loader(Build).parseModule(CrossModuleCalleeWasm);
      ASSERT_TRUE(Mod);
      ASSERT_TRUE(Validator::Validator(Build).validate(**Mod));
      auto Data = LLVM::Compiler(Build).compile(**Mod);
      ASSERT_TRUE(Data);
      Configure Output;
      Output.getCompilerConfigure().setOutputFormat(Format);
      ASSERT_TRUE(LLVM::CodeGen(Output).codegen(CrossModuleCalleeWasm,
                                                std::move(*Data), File.get()));

      for (unsigned Requested = 0; Requested < 4; ++Requested) {
        SCOPED_TRACE(Requested);
        Configure Run;
        Run.getRuntimeConfigure().setRunMode(RunMode::AOT);
        auto &Options = Run.getStatisticsConfigure();
        Options.setInstructionCounting(Requested & 1);
        Options.setCostMeasuring(Requested & 2);
        Options.setCostLimit(3);
        Options.setTimeMeasuring(true);
        VM::VM VM(Run);
        ASSERT_TRUE(VM.loadWasm(File.get()));
        ASSERT_TRUE(VM.validate());
        ASSERT_TRUE(VM.instantiate());
        const auto *Func = VM.getActiveModule()->findFuncExports("read");
        ASSERT_NE(Func, nullptr);
        EXPECT_EQ(Func->isCompiledFunction(), (Built & Requested) == Requested);
        if (Func->isCompiledFunction()) {
          const auto Capabilities =
              Func->getSymbol().getExecutable()->getMetering();
          EXPECT_EQ(Capabilities.getBinaryVersion(),
                    Built & 2 ? AOT::kBinaryVersion
                              : AOT::kLegacyBinaryVersion);
        }
        auto Res = VM.execute("read");
        if (Requested & 2) {
          ASSERT_FALSE(Res);
          EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
        } else {
          ASSERT_TRUE(Res);
          ASSERT_EQ(Res->size(), 1u);
          EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 187u);
        }
        EXPECT_EQ(VM.getStatistics().getInstrCount(), Requested & 1 ? 4U : 0U);
        EXPECT_EQ(VM.getStatistics().getTotalCost(), Requested & 2 ? 3U : 0U);
      }

      // Change the version in the final ULEB128 word, retaining both flags.
      if (Format == CompilerConfigure::OutputFormat::Wasm && Built == 3) {
        auto Bytes = Loader::Loader::loadFile(File.get());
        ASSERT_TRUE(Bytes);
        ASSERT_FALSE(Bytes->empty());
        Bytes->back() ^= 0x40U;
        Build.getRuntimeConfigure().setRunMode(RunMode::AOT);
        VM::VM VM(Build);
        ASSERT_TRUE(VM.loadWasm(*Bytes));
        ASSERT_TRUE(VM.validate());
        ASSERT_TRUE(VM.instantiate());
        const auto *Func = VM.getActiveModule()->findFuncExports("read");
        ASSERT_NE(Func, nullptr);
        EXPECT_TRUE(Func->isWasmFunction());
      }

      // A version 4 word with both flags keeps instruction counting and loses
      // gas.
      if (Format == CompilerConfigure::OutputFormat::Wasm && Built == 3) {
        const auto Word = AOT::Metering(true, true).encode();
        const AOT::Metering Legacy(Word, AOT::kLegacyBinaryVersion);
        EXPECT_TRUE(Legacy.supports(true, false));
        EXPECT_FALSE(Legacy.supports(false, true));
        EXPECT_FALSE(Legacy.supports(true, true));
        EXPECT_TRUE(
            AOT::Metering(Word, AOT::kBinaryVersion).supports(true, true));

        // Relabel the artifact: the version follows the section name.
        auto Bytes = Loader::Loader::loadFile(File.get());
        ASSERT_TRUE(Bytes);
        static constexpr std::array<Byte, 9> Name{0x08, 'w', 'a', 's', 'm',
                                                  'e',  'd', 'g', 'e'};
        const auto Pos =
            std::search(Bytes->begin(), Bytes->end(), Name.begin(), Name.end());
        ASSERT_LT(Name.size(), static_cast<size_t>(Bytes->end() - Pos));
        ASSERT_EQ(uint32_t{Pos[Name.size()]}, AOT::kBinaryVersion);
        Pos[Name.size()] = static_cast<Byte>(AOT::kLegacyBinaryVersion);

        // With gas requested the loader falls back to the interpreter.
        Build.getRuntimeConfigure().setRunMode(RunMode::AOT);
        VM::VM VM(Build);
        ASSERT_TRUE(VM.loadWasm(*Bytes));
        ASSERT_TRUE(VM.validate());
        ASSERT_TRUE(VM.instantiate());
        const auto *Func = VM.getActiveModule()->findFuncExports("read");
        ASSERT_NE(Func, nullptr);
        EXPECT_TRUE(Func->isWasmFunction());

        // Without statistics the function is compiled; an executor with gas
        // refuses it.
        Configure Unmetered;
        Unmetered.getRuntimeConfigure().setRunMode(RunMode::AOT);
        VM::VM Owner(Unmetered);
        ASSERT_TRUE(Owner.loadWasm(*Bytes));
        ASSERT_TRUE(Owner.validate());
        ASSERT_TRUE(Owner.instantiate());
        const auto *Compiled = Owner.getActiveModule()->findFuncExports("read");
        ASSERT_NE(Compiled, nullptr);
        ASSERT_TRUE(Compiled->isCompiledFunction());
        Statistics::Statistics Stats;
        Executor::Executor Metered(Build, &Stats);
        auto Res = Metered.invoke(Compiled, {}, {});
        ASSERT_FALSE(Res);
        EXPECT_EQ(Res.error(), ErrCode::Value::InvalidAOTConfigure);
      }
    }
  }

  // Hand an unmetered AST and its compiled function to another executor.
  Configure Plain;
  auto Callee = compileToJIT(Plain, CrossModuleCalleeWasm);
  ASSERT_NE(Callee, nullptr);
  Configure Metered;
  Metered.getStatisticsConfigure().setCostMeasuring(true);
  Statistics::Statistics Stats;
  Executor::Executor Exec(Metered, &Stats);
  Runtime::StoreManager Store;
  auto Rejected = Exec.instantiateModule(Store, *Callee);
  ASSERT_FALSE(Rejected);
  EXPECT_EQ(Rejected.error(), ErrCode::Value::InvalidAOTConfigure);
  Executor::Executor Owner(Plain);
  auto Instance = Owner.registerModule(Store, *Callee, "callee");
  ASSERT_TRUE(Instance);
  const auto *Read = (*Instance)->findFuncExports("read");
  ASSERT_NE(Read, nullptr);
  auto Res = Exec.invoke(Read, {}, {});
  ASSERT_FALSE(Res);
  EXPECT_EQ(Res.error(), ErrCode::Value::InvalidAOTConfigure);
  EXPECT_EQ(Stats.getTotalCost(), 0U);

  // Cross-module calls can also enter compiled code through the intrinsics.
  auto Caller = compileToJIT(Metered, CrossModuleCallerWasm);
  ASSERT_NE(Caller, nullptr);
  auto Mod = Exec.instantiateModule(Store, *Caller);
  ASSERT_TRUE(Mod);
  for (const auto Name : {"run_direct", "run_indirect", "run_ref"}) {
    SCOPED_TRACE(Name);
    const auto *Func = (*Mod)->findFuncExports(Name);
    ASSERT_NE(Func, nullptr);
    auto Result = Exec.invoke(Func, {}, {});
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::InvalidAOTConfigure);
  }
}

TEST(LLVMRegressionTest, BranchMetering) {
  // Test control flow and gas limits in each execution engine.
  //
  //   1.  Charge the executed branch and its delimiters once.
  //   2.  Charge loop headers and branch targets on each visit.
  //   3.  Stop before charging an instruction that exceeds the limit.
  //   4.  Commit only the effects of instructions within the budget.
  //   5.  Use the configured weights even at the uint64_t boundary.
  //   6.  Recompute loop costs between invocations and retry a partial batch.

  // (module
  //   (func (export "choose") (param i32) (result i32)
  //     local.get 0
  //     if (result i32) i32.const 1 else i32.const 2 end)
  //   (func (export "skip") (param i32)
  //     local.get 0 if nop end)
  //   (func (export "repeat") (param i32)
  //     loop
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "jump")
  //     block br 0 unreachable end)
  //   (func (export "early")
  //     return unreachable)
  //   (func (export "fail")
  //     nop unreachable)
  //   (global (export "g") (mut i32) (i32.const 0))
  //   (func (export "write") i32.const 1 global.set 0))
  const std::array<Byte, 169> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x03,
      0x08, 0x07, 0x00, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x06, 0x06, 0x01,
      0x7f, 0x01, 0x41, 0x00, 0x0b, 0x07, 0x3c, 0x08, 0x06, 0x63, 0x68, 0x6f,
      0x6f, 0x73, 0x65, 0x00, 0x00, 0x04, 0x73, 0x6b, 0x69, 0x70, 0x00, 0x01,
      0x06, 0x72, 0x65, 0x70, 0x65, 0x61, 0x74, 0x00, 0x02, 0x04, 0x6a, 0x75,
      0x6d, 0x70, 0x00, 0x03, 0x05, 0x65, 0x61, 0x72, 0x6c, 0x79, 0x00, 0x04,
      0x04, 0x66, 0x61, 0x69, 0x6c, 0x00, 0x05, 0x01, 0x67, 0x03, 0x00, 0x05,
      0x77, 0x72, 0x69, 0x74, 0x65, 0x00, 0x06, 0x0a, 0x40, 0x07, 0x0c, 0x00,
      0x20, 0x00, 0x04, 0x7f, 0x41, 0x01, 0x05, 0x41, 0x02, 0x0b, 0x0b, 0x08,
      0x00, 0x20, 0x00, 0x04, 0x40, 0x01, 0x0b, 0x0b, 0x0e, 0x00, 0x03, 0x40,
      0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x08,
      0x00, 0x02, 0x40, 0x0c, 0x00, 0x00, 0x0b, 0x0b, 0x04, 0x00, 0x0f, 0x00,
      0x0b, 0x04, 0x00, 0x01, 0x00, 0x0b, 0x06, 0x00, 0x41, 0x01, 0x24, 0x00,
      0x0b};

  for (auto Mode : {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Conf.getStatisticsConfigure().setInstructionCounting(true);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    const auto Run = [&](std::string_view Name, uint32_t Arg) {
      Stats.clear();
      return VM.execute(Name, {ValVariant(Arg)}, {ValType(TypeCode::I32)});
    };

    // Both arms visit else and end. An implicit else has only an end.
    for (uint32_t Cond : {0U, 1U}) {
      auto Result = Run("choose", Cond);
      ASSERT_TRUE(Result);
      ASSERT_EQ(Result->size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), Cond ? 1U : 2U);
      EXPECT_EQ(Stats.getInstrCount(), 6U);
      EXPECT_EQ(Stats.getTotalCost(), 6U);
      ASSERT_TRUE(Run("skip", Cond));
      EXPECT_EQ(Stats.getInstrCount(), 4U + Cond);
      EXPECT_EQ(Stats.getTotalCost(), 4U + Cond);
    }
    if (Mode != RunMode::Interpreter) {
      const auto *Func = VM.getActiveModule()->findFuncExports("choose");
      ASSERT_NE(Func, nullptr);
      EXPECT_TRUE(Func->isCompiledFunction());
    }

    // A branch visits its target. An explicit return skips the final end.
    ASSERT_TRUE(Run("repeat", 2));
    EXPECT_EQ(Stats.getInstrCount(), 14U);
    EXPECT_EQ(Stats.getTotalCost(), 14U);
    Stats.clear();
    ASSERT_TRUE(VM.execute("jump"));
    EXPECT_EQ(Stats.getTotalCost(), 4U);
    ASSERT_TRUE(VM.execute("early"));
    EXPECT_EQ(Stats.getTotalCost(), 5U);

    // Rejected charges do not change the total, including the trap path.
    for (uint64_t Limit : {0U, 4U, 5U, 6U, 7U}) {
      Stats.setCostLimit(Limit);
      auto Result = Run("choose", 0);
      if (Limit < 6) {
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
        EXPECT_EQ(Stats.getInstrCount(), Limit + 1);
        EXPECT_EQ(Stats.getTotalCost(), Limit);
      } else {
        EXPECT_TRUE(Result);
        EXPECT_EQ(Stats.getTotalCost(), 6U);
      }
    }
    Stats.clear();
    Stats.setCostLimit(2);
    auto Trap = VM.execute("fail");
    ASSERT_FALSE(Trap);
    EXPECT_EQ(Trap.error(), ErrCode::Value::Unreachable);
    EXPECT_EQ(Stats.getTotalCost(), 2U);

    // A refused global.set leaves the global unchanged. A refused end keeps the
    // write.
    const auto *Global = VM.getActiveModule()->findGlobalExports("g");
    ASSERT_NE(Global, nullptr);
    for (uint64_t Limit : {1U, 2U}) {
      Stats.clear();
      Stats.setCostLimit(Limit);
      auto Write = VM.execute("write");
      ASSERT_FALSE(Write);
      EXPECT_EQ(Write.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Stats.getTotalCost(), Limit);
      EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit - 1);
    }

    // A costly else and zero-cost instructions exercise both branch paths.
    Stats.setCostTable({});
    auto Table = Stats.getCostTable();
    Table[static_cast<uint16_t>(OpCode::Else)] = 7;
    Table[static_cast<uint16_t>(OpCode::End)] = 3;
    Stats.setCostLimit(13);
    for (uint32_t Cond : {0U, 1U}) {
      EXPECT_TRUE(Run("choose", Cond));
      EXPECT_EQ(Stats.getTotalCost(), 13U);
    }
    Stats.setCostLimit(UINT64_MAX);
    Table[static_cast<uint16_t>(OpCode::Else)] = UINT64_MAX;
    auto Overflow = Run("choose", 0);
    ASSERT_FALSE(Overflow);
    EXPECT_EQ(Overflow.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);
    auto Next = VM.execute("jump");
    ASSERT_FALSE(Next);
    EXPECT_EQ(Next.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);

    // The first two costs exceed uint64_t when accumulated together.
    Table[static_cast<uint16_t>(OpCode::Local__get)] = UINT64_MAX - 1;
    Table[static_cast<uint16_t>(OpCode::If)] = 2;
    auto Batch = Run("choose", 1);
    ASSERT_FALSE(Batch);
    EXPECT_EQ(Batch.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getInstrCount(), 2U);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX - 1);

    // Reuse the same compiled loop with different costs on each invocation.
    Stats.setCostTable({});
    Table = Stats.getCostTable();
    Table[static_cast<uint16_t>(OpCode::Loop)] = 5;
    Table[static_cast<uint16_t>(OpCode::Local__get)] = 7;
    Stats.setCostLimit(24);
    ASSERT_TRUE(Run("repeat", 2));
    EXPECT_EQ(Stats.getTotalCost(), 24U);
    Table[static_cast<uint16_t>(OpCode::Local__get)] = 8;
    auto Partial = Run("repeat", 2);
    ASSERT_FALSE(Partial);
    EXPECT_EQ(Partial.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getInstrCount(), 8U);
    EXPECT_EQ(Stats.getTotalCost(), 18U);
  }
}

TEST(LLVMRegressionTest, GasBatchMetering) {
  // Test gas batches across vector, numeric and trapping instructions.
  //
  //   1.  Stop at each prefix of a batch with unit costs.
  //   2.  Keep writes before a trap and reject writes after the limit.
  //   3.  Stop at a trapping load or conversion and check the last valid load.
  //   4.  Retry partial charges at both targets of a branch table.
  //   5.  Recover the accepted prefix when the batch sum overflows.
  //   6.  Skip the fallthrough cost and write on a taken branch.

  // (module
  //   (memory 1)
  //   (global (export "g") (mut i32) (i32.const 0))
  //   (func (export "mix")
  //     i32.const 1 i32x4.splat i32.const 3 i32x4.splat
  //     i32x4.mul i32x4.extract_lane 2
  //     i32.const 2 i32.rotl i32.const 1 i32.xor global.set 0
  //     i32.const 1 i32.const 0 i32.div_u drop)
  //   (data (i32.const 65534) "\ff\ff")
  //   (func (export "load") (param i32)
  //     local.get 0 i32.load16_s offset=1 i32.const 8 i32.add global.set 0)
  //   (func (export "guard") (param i32)
  //     block local.get 0 br_if 0 i32.const 9 global.set 0 end)
  //   (func (export "switch") (param i32) (result i32)
  //     block
  //       block
  //         local.get 0 br_table
  //           0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1
  //           0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1
  //           0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1
  //           0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 1
  //       end
  //       i32.const 0 return
  //     end
  //     i32.const 1 return)
  //   (func (export "convert") f32.const nan i32.trunc_f32_s drop))
  const std::array<Byte, 275> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
      0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03,
      0x06, 0x05, 0x00, 0x01, 0x01, 0x02, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01,
      0x06, 0x06, 0x01, 0x7f, 0x01, 0x41, 0x00, 0x0b, 0x07, 0x2d, 0x06, 0x01,
      0x67, 0x03, 0x00, 0x03, 0x6d, 0x69, 0x78, 0x00, 0x00, 0x04, 0x6c, 0x6f,
      0x61, 0x64, 0x00, 0x01, 0x05, 0x67, 0x75, 0x61, 0x72, 0x64, 0x00, 0x02,
      0x06, 0x73, 0x77, 0x69, 0x74, 0x63, 0x68, 0x00, 0x03, 0x07, 0x63, 0x6f,
      0x6e, 0x76, 0x65, 0x72, 0x74, 0x00, 0x04, 0x0a, 0xa9, 0x01, 0x05, 0x1e,
      0x00, 0x41, 0x01, 0xfd, 0x11, 0x41, 0x03, 0xfd, 0x11, 0xfd, 0xb5, 0x01,
      0xfd, 0x1b, 0x02, 0x41, 0x02, 0x77, 0x41, 0x01, 0x73, 0x24, 0x00, 0x41,
      0x01, 0x41, 0x00, 0x6e, 0x1a, 0x0b, 0x0c, 0x00, 0x20, 0x00, 0x2e, 0x01,
      0x01, 0x41, 0x08, 0x6a, 0x24, 0x00, 0x0b, 0x0d, 0x00, 0x02, 0x40, 0x20,
      0x00, 0x0d, 0x00, 0x41, 0x09, 0x24, 0x00, 0x0b, 0x0b, 0x63, 0x00, 0x02,
      0x40, 0x02, 0x40, 0x20, 0x00, 0x0e, 0x50, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00, 0x01, 0x00,
      0x01, 0x00, 0x01, 0x01, 0x0b, 0x41, 0x00, 0x0f, 0x0b, 0x41, 0x01, 0x0f,
      0x0b, 0x09, 0x00, 0x43, 0x00, 0x00, 0xc0, 0x7f, 0xa8, 0x1a, 0x0b, 0x0b,
      0x0a, 0x01, 0x00, 0x41, 0xfe, 0xff, 0x03, 0x0b, 0x02, 0xff, 0xff};

  Configure Conf;
  Conf.getStatisticsConfigure().setInstructionCounting(true);
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Wasm);
  const ScopedTempFile Artifact("GasBatchMetering", ".wasm");
  auto Mod = Loader::Loader(Conf).parseModule(Wasm);
  ASSERT_TRUE(Mod);
  ASSERT_TRUE(Validator::Validator(Conf).validate(**Mod));
  auto Data = LLVM::Compiler(Conf).compile(**Mod);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(
      LLVM::CodeGen(Conf).codegen(Wasm, std::move(*Data), Artifact.get()));

  for (auto Mode :
       {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT, RunMode::AOT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Conf.getRuntimeConfigure().setRunMode(Mode);
    VM::VM VM(Conf);
    if (Mode == RunMode::AOT) {
      ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    } else {
      ASSERT_TRUE(VM.loadWasm(Wasm));
    }
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    const auto *Global = VM.getActiveModule()->findGlobalExports("g");
    ASSERT_NE(Global, nullptr);

    // Check every rejection up to the write, including the last debit.
    for (uint64_t Limit = 0; Limit < 11; ++Limit) {
      SCOPED_TRACE(Limit);
      Stats.clear();
      Stats.setCostLimit(Limit);
      auto Result = VM.execute("mix");
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Stats.getTotalCost(), Limit);
      EXPECT_EQ(Stats.getInstrCount(), Limit + 1);
      EXPECT_EQ(Global->getValue().get<uint32_t>(), 0U);
    }

    // A rejected division leaves the write visible. An accepted one traps.
    Stats.setCostLimit(13);
    Stats.clear();
    auto Rejected = VM.execute("mix");
    ASSERT_FALSE(Rejected);
    EXPECT_EQ(Rejected.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 13U);
    EXPECT_EQ(Stats.getInstrCount(), 14U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 13U);
    Stats.setCostLimit(14);
    Stats.clear();
    auto Div = VM.execute("mix");
    ASSERT_FALSE(Div);
    EXPECT_EQ(Div.error(), ErrCode::Value::DivideByZero);
    EXPECT_EQ(Stats.getTotalCost(), 14U);
    EXPECT_EQ(Stats.getInstrCount(), 14U);

    // A crossing load traps after the debit. A valid one may reach the write.
    const auto Load = [&](uint32_t Address, uint64_t Limit) {
      Stats.clear();
      Stats.setCostLimit(Limit);
      return VM.execute("load", {ValVariant(Address)},
                        {ValType(TypeCode::I32)});
    };
    for (uint64_t Limit = 0; Limit <= 6; ++Limit) {
      SCOPED_TRACE(Limit);
      auto Crossing = Load(65534, Limit);
      ASSERT_FALSE(Crossing);
      EXPECT_EQ(Crossing.error(), Limit < 2
                                      ? ErrCode::Value::CostLimitExceeded
                                      : ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getTotalCost(), Limit < 2 ? Limit : 2U);
      EXPECT_EQ(Stats.getInstrCount(), Limit < 2 ? Limit + 1 : 2U);
      auto Last = Load(65533, Limit);
      ASSERT_EQ(static_cast<bool>(Last), Limit == 6);
      if (!Last) {
        EXPECT_EQ(Last.error(), ErrCode::Value::CostLimitExceeded);
      }
      EXPECT_EQ(Stats.getTotalCost(), Limit);
      EXPECT_EQ(Stats.getInstrCount(), Limit < 6 ? Limit + 1 : 6U);
      EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 5 ? 13U : 7U);
    }
    Stats.clear();
    auto Convert = VM.execute("convert");
    ASSERT_FALSE(Convert);
    EXPECT_EQ(Convert.error(), ErrCode::Value::InvalidConvToInt);
    EXPECT_EQ(Stats.getTotalCost(), 2U);
    EXPECT_EQ(Stats.getInstrCount(), 2U);

    // The target starts a second batch containing end, i32.const and return.
    for (uint32_t Index : {0U, 1U, 78U, 80U}) {
      SCOPED_TRACE(Index);
      for (uint64_t Limit = 4; Limit <= 7; ++Limit) {
        SCOPED_TRACE(Limit);
        Stats.clear();
        Stats.setCostLimit(Limit);
        auto Result =
            VM.execute("switch", {ValVariant(Index)}, {ValType(TypeCode::I32)});
        ASSERT_EQ(static_cast<bool>(Result), Limit == 7);
        if (Result) {
          ASSERT_EQ(Result->size(), 1U);
          EXPECT_EQ((*Result)[0].first.get<uint32_t>(),
                    Index < 80 ? Index % 2 : 1U);
        } else {
          EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
        }
        EXPECT_EQ(Stats.getTotalCost(), Limit);
        EXPECT_EQ(Stats.getInstrCount(), Limit < 7 ? Limit + 1 : 7U);
      }
    }

    // A wide sum must preserve zero-cost operations and SIMD opcode indices.
    Stats.clear();
    Stats.setCostTable({});
    auto Weights = Stats.getCostTable();
    Weights[static_cast<uint16_t>(OpCode::I32x4__mul)] = UINT64_MAX - 1;
    Weights[static_cast<uint16_t>(OpCode::I32__rotl)] = 2;
    Stats.setCostLimit(UINT64_MAX);
    auto Overflow = VM.execute("mix");
    ASSERT_FALSE(Overflow);
    EXPECT_EQ(Overflow.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX - 1);
    EXPECT_EQ(Stats.getInstrCount(), 8U);

    // An overflowing fallthrough cost matters only on the untaken path.
    Weights[static_cast<uint16_t>(OpCode::Block)] = 1;
    Weights[static_cast<uint16_t>(OpCode::Local__get)] = 1;
    Weights[static_cast<uint16_t>(OpCode::Br_if)] = 2;
    Weights[static_cast<uint16_t>(OpCode::I32__const)] = UINT64_MAX;
    Weights[static_cast<uint16_t>(OpCode::End)] = 3;
    const auto Guard = [&](uint32_t Cond) {
      Stats.clear();
      return VM.execute("guard", {ValVariant(Cond)}, {ValType(TypeCode::I32)});
    };
    ASSERT_TRUE(Guard(1));
    EXPECT_EQ(Stats.getTotalCost(), 10U);
    EXPECT_EQ(Stats.getInstrCount(), 5U);
    auto Fallthrough = Guard(0);
    ASSERT_FALSE(Fallthrough);
    EXPECT_EQ(Fallthrough.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 4U);
    EXPECT_EQ(Stats.getInstrCount(), 4U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 7U);
    Weights[static_cast<uint16_t>(OpCode::I32__const)] = 1;
    ASSERT_TRUE(Guard(0));
    EXPECT_EQ(Stats.getTotalCost(), 11U);
    EXPECT_EQ(Stats.getInstrCount(), 7U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 9U);
    if (Mode != RunMode::Interpreter) {
      for (const auto *Name : {"mix", "guard", "load", "switch", "convert"}) {
        const auto *Func = VM.getActiveModule()->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        EXPECT_TRUE(Func->isCompiledFunction()) << Name;
      }
    }
  }
}

TEST(LLVMRegressionTest, LoopTailMetering) {
  // Test charges on entry, backward branches and fallthrough.
  //
  //   1.  Distinguish an early back edge from the one following a write.
  //   2.  Check a call, its callee's final end and an unconditional back edge.
  //   3.  Join two paths at the end of a block before the back edge.
  //   4.  Join the then and else arms of an if before the back edge.
  //   5.  Charge a loop in one batch per iteration.
  //   6.  Exit through the header or body with a value on the stack.
  //   7.  Share a budget across concurrent loop invocations.
  //   8.  Check the total and the batch cost at the 64-bit limit.
  //   9.  Check partial charges with a shared counter.
  //  10.  Retry weighted concurrent charges near the maximum total.
  //  11.  Mix short and long invocations on an exposed counter.
  //  12.  Repeat equal-length calls near the maximum total.
  //  13.  Keep a wide batch cost intact before the shared charge.
  //  14.  Change the cost of a skipped write between calls.
  //  15.  Share a weighted countdown between two workers at the limit.
  //  16.  Retry contested charges at two loop sites in the same function.
  //  17.  Skip or repeat a weighted inner loop under a common outer header.
  //  18.  Charge inner loop exits with instruction counting disabled.
  //  19.  Share weighted charges before the total is exposed.

  // (module
  //   (global (export "g") (mut i32) (i32.const 0))
  //   (func $dec (export "dec") (param i32) (result i32)
  //     local.get 0 i32.const 1 i32.sub)
  //   (func (export "next") (param i32)
  //     loop
  //       local.get 0 i32.const 3 i32.eq
  //       if i32.const 2 local.set 0 br 1 end
  //       local.get 0 global.set 0
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "again") (param i32)
  //     block
  //       loop
  //         local.get 0 i32.eqz br_if 1
  //         local.get 0 call $dec local.set 0 br 0
  //       end
  //     end)
  //   (func (export "join") (param i32)
  //     loop
  //       block
  //         local.get 0 i32.const 2 i32.eq br_if 0
  //         i32.const 1 global.set 0
  //       end
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "arms") (param i32)
  //     loop
  //       local.get 0 i32.const 1 i32.and
  //       if local.get 0 global.set 0
  //       else local.get 0 i32.const 8 i32.add global.set 0 end
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "spin") (param i32)
  //     loop
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "exit") (param i32) (result i32)
  //     block (result i32)
  //       loop
  //         local.get 0 local.get 0 i32.eqz br_if 1
  //         drop local.get 0 global.set 0
  //         local.get 0 local.get 0 i32.const 2 i32.eq br_if 1
  //         drop i32.const 7 global.set 0
  //         local.get 0 i32.const 1 i32.sub local.set 0 br 0
  //       end
  //       unreachable
  //     end)
  //   (func (export "twin") (param i32) (local i32)
  //     local.get 0 local.set 1
  //     loop
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end
  //     loop
  //       local.get 1 i32.const 1 i32.sub local.tee 1 br_if 0
  //     end)
  //   (func (export "nested") (param i32) (local i32 i32)
  //     i32.const 2 local.set 1
  //     loop
  //       block
  //         loop
  //           block (result i32) local.get 0 i32.eqz end br_if 1
  //           local.get 2 i32.const 3 i32.mul local.get 0 i32.add
  //           local.get 2 i32.const 13 i32.shr_u i32.xor
  //           local.tee 2 global.set 0
  //           local.get 0 i32.const 1 i32.sub local.set 0 br 0
  //         end
  //       end
  //       local.get 2 i32.const 1 i32.rotl local.set 2
  //       local.get 1 i32.const 1 i32.sub local.tee 1 br_if 0
  //     end))
  const std::array<Byte, 405> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x00, 0x03, 0x0a, 0x09, 0x00,
      0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x01, 0x01, 0x06, 0x06, 0x01, 0x7f,
      0x01, 0x41, 0x00, 0x0b, 0x07, 0x46, 0x0a, 0x01, 0x67, 0x03, 0x00, 0x03,
      0x64, 0x65, 0x63, 0x00, 0x00, 0x04, 0x6e, 0x65, 0x78, 0x74, 0x00, 0x01,
      0x05, 0x61, 0x67, 0x61, 0x69, 0x6e, 0x00, 0x02, 0x04, 0x6a, 0x6f, 0x69,
      0x6e, 0x00, 0x03, 0x04, 0x61, 0x72, 0x6d, 0x73, 0x00, 0x04, 0x04, 0x73,
      0x70, 0x69, 0x6e, 0x00, 0x05, 0x04, 0x65, 0x78, 0x69, 0x74, 0x00, 0x06,
      0x04, 0x74, 0x77, 0x69, 0x6e, 0x00, 0x07, 0x06, 0x6e, 0x65, 0x73, 0x74,
      0x65, 0x64, 0x00, 0x08, 0x0a, 0xa2, 0x02, 0x09, 0x07, 0x00, 0x20, 0x00,
      0x41, 0x01, 0x6b, 0x0b, 0x20, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41, 0x03,
      0x46, 0x04, 0x40, 0x41, 0x02, 0x21, 0x00, 0x0c, 0x01, 0x0b, 0x20, 0x00,
      0x24, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b,
      0x0b, 0x15, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x45, 0x0d, 0x01,
      0x20, 0x00, 0x10, 0x00, 0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x0b, 0x1c,
      0x00, 0x03, 0x40, 0x02, 0x40, 0x20, 0x00, 0x41, 0x02, 0x46, 0x0d, 0x00,
      0x41, 0x01, 0x24, 0x00, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00,
      0x0d, 0x00, 0x0b, 0x0b, 0x22, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41, 0x01,
      0x71, 0x04, 0x40, 0x20, 0x00, 0x24, 0x00, 0x05, 0x20, 0x00, 0x41, 0x08,
      0x6a, 0x24, 0x00, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d,
      0x00, 0x0b, 0x0b, 0x0e, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41, 0x01, 0x6b,
      0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x2c, 0x00, 0x02, 0x7f, 0x03, 0x40,
      0x20, 0x00, 0x20, 0x00, 0x45, 0x0d, 0x01, 0x1a, 0x20, 0x00, 0x24, 0x00,
      0x20, 0x00, 0x20, 0x00, 0x41, 0x02, 0x46, 0x0d, 0x01, 0x1a, 0x41, 0x07,
      0x24, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x21, 0x00, 0x0c, 0x00, 0x0b,
      0x00, 0x0b, 0x0b, 0x20, 0x01, 0x01, 0x7f, 0x20, 0x00, 0x21, 0x01, 0x03,
      0x40, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x03,
      0x40, 0x20, 0x01, 0x41, 0x01, 0x6b, 0x22, 0x01, 0x0d, 0x00, 0x0b, 0x0b,
      0x44, 0x01, 0x02, 0x7f, 0x41, 0x02, 0x21, 0x01, 0x03, 0x40, 0x02, 0x40,
      0x03, 0x40, 0x02, 0x7f, 0x20, 0x00, 0x45, 0x0b, 0x0d, 0x01, 0x20, 0x02,
      0x41, 0x03, 0x6c, 0x20, 0x00, 0x6a, 0x20, 0x02, 0x41, 0x0d, 0x76, 0x73,
      0x22, 0x02, 0x24, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x21, 0x00, 0x0c,
      0x00, 0x0b, 0x0b, 0x20, 0x02, 0x41, 0x01, 0x77, 0x21, 0x02, 0x20, 0x01,
      0x41, 0x01, 0x6b, 0x22, 0x01, 0x0d, 0x00, 0x0b, 0x0b};

  Configure Conf;
  Conf.getStatisticsConfigure().setInstructionCounting(true);
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Wasm);
  const ScopedTempFile Artifact("LoopTailMetering", ".wasm");
  auto Mod = Loader::Loader(Conf).parseModule(Wasm);
  ASSERT_TRUE(Mod);
  ASSERT_TRUE(Validator::Validator(Conf).validate(**Mod));
  auto Data = LLVM::Compiler(Conf).compile(**Mod);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(
      LLVM::CodeGen(Conf).codegen(Wasm, std::move(*Data), Artifact.get()));

  for (const auto Mode :
       {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT, RunMode::AOT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Conf.getRuntimeConfigure().setRunMode(Mode);
    VM::VM VM(Conf);
    if (Mode == RunMode::AOT) {
      ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    } else {
      ASSERT_TRUE(VM.loadWasm(Wasm));
    }
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    auto *Global = VM.getActiveModule()->findGlobalExports("g");
    ASSERT_NE(Global, nullptr);
    const auto Run = [&](std::string_view Name, uint64_t Limit,
                         uint32_t Arg = 3, uint64_t Initial = 0) {
      Stats.clear();
      Stats.setCostLimit(Limit);
      if (Initial) {
        EXPECT_TRUE(Stats.addCost(Initial));
      }
      Global->getValue().emplace<uint32_t>(0U);
      return VM.execute(Name, {ValVariant(Arg)}, {ValType(TypeCode::I32)});
    };
    const auto Check = [&](std::string_view Name, uint64_t Length,
                           uint32_t Arg = 3) {
      SCOPED_TRACE(Name);
      SCOPED_TRACE(Arg);
      for (uint64_t Limit = 0; Limit <= Length; ++Limit) {
        SCOPED_TRACE(Limit);
        auto Result = Run(Name, Limit, Arg);
        ASSERT_EQ(static_cast<bool>(Result), Limit == Length);
        if (!Result) {
          EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
        }
        EXPECT_EQ(Stats.getTotalCost(), Limit);
        EXPECT_EQ(Stats.getInstrCount(), Limit < Length ? Limit + 1 : Length);
        if (Name == "join") {
          EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 8 ? 0U : 1U);
        }
        if (Name == "arms") {
          EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 7    ? 0U
                                                        : Limit < 24 ? 3U
                                                        : Limit < 37 ? 10U
                                                                     : 1U);
        }
        if (Name == "exit") {
          EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 9    ? 0U
                                                        : Limit < 17 ? Arg
                                                        : Limit < 30 ? 7U
                                                                     : 2U);
          if (Result) {
            ASSERT_EQ(Result->size(), 1U);
            EXPECT_EQ((*Result)[0].first.get<uint32_t>(), Arg < 2 ? 0U : 2U);
          }
        }
        if (Name == "next") {
          EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 16   ? 0U
                                                        : Limit < 29 ? 2U
                                                                     : 1U);
        }
      }
      const auto *Func = VM.getActiveModule()->findFuncExports(Name);
      ASSERT_NE(Func, nullptr);
      EXPECT_EQ(Func->isCompiledFunction(), Mode != RunMode::Interpreter);
    };

    // The first iteration skips the write. The last branch falls through.
    Check("next", 36);

    // Each call runs a four-instruction callee, including its end.
    Check("again", 43);

    // One iteration branches to the end of the inner block.
    Check("join", 42);

    // The odd counts take the then arm. The even count takes the else arm.
    Check("arms", 46);

    // Each batch includes the loop and its backward branch.
    Check("spin", 20);

    // Charge both exits on entry and after the deferred back edge.
    Check("exit", 8, 0);
    Check("exit", 29, 1);
    Check("exit", 16, 2);
    Check("exit", 37, 3);

    // Concurrent invocations share the exact limit or fall one unit short.
    const auto CheckShared = [&](std::string_view Name, uint32_t Iterations,
                                 uint64_t Weight = 1, uint32_t Calls = 1,
                                 uint32_t ShortCalls = 0,
                                 size_t WorkerCount = 4) {
      SCOPED_TRACE(Name);
      SCOPED_TRACE(Iterations);
      SCOPED_TRACE(Weight);
      SCOPED_TRACE(Calls);
      SCOPED_TRACE(ShortCalls);
      SCOPED_TRACE(WorkerCount);
      const uint64_t PerCall =
          Name == "spin" ? Iterations * 6ULL + 2
                         : Iterations * 12ULL + (Name == "twin" ? 5 : 7);
      const uint64_t Count = Calls * PerCall;
      for (const uint64_t Shortfall : {0U, 1U}) {
        std::vector<std::thread> Workers(WorkerCount);
        const uint64_t Total = (Workers.size() - 1) * Count +
                               (ShortCalls ? ShortCalls * 8U : Count);
        const uint64_t Initial = Weight == 1 ? 0 : UINT64_MAX - Total * Weight;
        Stats.clear();
        Stats.setCostLimit(Initial + Total * Weight - Shortfall);
        ASSERT_TRUE(Stats.addCost(Initial));
        std::atomic<size_t> Ready{0};
        std::atomic<size_t> Failed{0};
        for (size_t Index = 0; Index < Workers.size(); ++Index) {
          const bool Short = ShortCalls && Index == 0;
          Workers[Index] = std::thread([&, Short] {
            ++Ready;
            while (Ready.load() < Workers.size()) {
              std::this_thread::yield();
            }
            const uint32_t Repeats = Short ? ShortCalls : Calls;
            for (uint32_t I = 0; I < Repeats; ++I) {
              auto Result = VM.execute(Short ? std::string_view("spin") : Name,
                                       {ValVariant(Short ? 1U : Iterations)},
                                       {ValType(TypeCode::I32)});
              if (!Result) {
                EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
                ++Failed;
              }
            }
          });
        }
        for (auto &Worker : Workers) {
          Worker.join();
        }
        EXPECT_EQ(Failed.load(), Shortfall);
        EXPECT_EQ(Stats.getTotalCost(), Initial + (Total - Shortfall) * Weight);
        EXPECT_EQ(Stats.getInstrCount(), Total);
      }
    };
    CheckShared("again", 2048);
    CheckShared("spin", 2048);
    CheckShared("spin", 128, 1, 64, 0, 2);

    // The first header fits. The next one overflows after the back edge.
    Stats.setCostTable({});
    auto Weights = Stats.getCostTable();
    Weights[static_cast<uint16_t>(OpCode::Loop)] = UINT64_MAX - 1;
    Weights[static_cast<uint16_t>(OpCode::Br)] = 1;
    auto Result = Run("again", UINT64_MAX);
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 14U);

    // The branch itself now exceeds the remaining budget.
    Weights[static_cast<uint16_t>(OpCode::Br)] = 2;
    Result = Run("again", UINT64_MAX);
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX - 1);
    EXPECT_EQ(Stats.getInstrCount(), 13U);

    // The inner multiply and write spend the last two units.
    std::fill(Weights.begin(), Weights.end(), 0);
    Weights[static_cast<uint16_t>(OpCode::I32__mul)] = 1;
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = 1;
    ASSERT_TRUE(Run("nested", UINT64_MAX, 1, UINT64_MAX - 2));
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 62U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 1U);

    // Only the multiply fits when one unit remains.
    Result = Run("nested", UINT64_MAX, 1, UINT64_MAX - 1);
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 21U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 0U);

    // The batch itself exceeds the maximum budget even with an empty counter.
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = UINT64_MAX;
    Result = Run("nested", UINT64_MAX, 1);
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 1U);
    EXPECT_EQ(Stats.getInstrCount(), 21U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 0U);

    // Weighted workers share the limit near the maximum total.
    std::fill(Weights.begin(), Weights.end(), 3);
    CheckShared("again", 2048, 3);
    CheckShared("spin", 2048, 3);
    CheckShared("spin", 32, 3, 64);

    // A mutable reference keeps subsequent invocations on the shared path.
    std::fill(Weights.begin(), Weights.end(), 1);
    auto &Counter = Stats.getTotalCostRef();
    Check("spin", 20);
    EXPECT_EQ(Counter.load(), 20U);

    // One unit short rejects the final instruction without a partial charge.
    std::fill(Weights.begin(), Weights.end(), 3);
    CheckShared("again", 2048, 3);
    CheckShared("spin", 2048, 3);

    // Each short call charges eight instructions alongside the nested calls.
    CheckShared("again", 2048, 3, 1, 64);

    // Each worker repeatedly starts a new loop on the same budget.
    CheckShared("spin", 32, 3, 64);

    // The first batch exceeds 64 bits. Only the loop instruction fits.
    std::fill(Weights.begin(), Weights.end(), 1);
    Weights[static_cast<uint16_t>(OpCode::Loop)] = UINT64_MAX;
    auto Overflow = Run("spin", UINT64_MAX);
    ASSERT_FALSE(Overflow);
    EXPECT_EQ(Overflow.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Counter.load(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 2U);

    // Only the first write runs when the second branch is taken.
    std::fill(Weights.begin(), Weights.end(), 0);
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = UINT64_MAX;
    Weights[static_cast<uint16_t>(OpCode::Br_if)] = 1;
    ASSERT_TRUE(Run("exit", 1, 0));
    EXPECT_EQ(Stats.getTotalCost(), 1U);
    auto Rejected = Run("exit", UINT64_MAX, 2);
    ASSERT_FALSE(Rejected);
    EXPECT_EQ(Rejected.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 1U);
    EXPECT_EQ(Stats.getInstrCount(), 9U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 0U);
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = UINT64_MAX - 2;
    ASSERT_TRUE(Run("exit", UINT64_MAX, 2));
    EXPECT_EQ(Stats.getTotalCost(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 16U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 2U);

    // Two writers spend the remaining budget or miss the final debit by one.
    std::fill(Weights.begin(), Weights.end(), 3);
    CheckShared("spin", 128, 3, 64, 0, 2);

    // Check every cut point across both loops and then race weighted charges.
    std::fill(Weights.begin(), Weights.end(), 1);
    Check("twin", 41);
    std::fill(Weights.begin(), Weights.end(), 3);
    CheckShared("twin", 144, 3, 16);

    // Only the first outer iteration can reach the inner write.
    std::fill(Weights.begin(), Weights.end(), 1);
    Check("nested", 40, 0);
    Check("nested", 106, 3);
    std::fill(Weights.begin(), Weights.end(), 0);
    Weights[static_cast<uint16_t>(OpCode::Br_if)] = 1;
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = UINT64_MAX;
    ASSERT_TRUE(Run("nested", 4, 0));
    EXPECT_EQ(Counter.load(), 4U);
    EXPECT_EQ(Stats.getInstrCount(), 40U);
    auto Inner = Run("nested", UINT64_MAX, 1);
    ASSERT_FALSE(Inner);
    EXPECT_EQ(Inner.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Counter.load(), 1U);
    EXPECT_EQ(Stats.getInstrCount(), 21U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 0U);
    Weights[static_cast<uint16_t>(OpCode::Global__set)] = UINT64_MAX - 5;
    ASSERT_TRUE(Run("nested", UINT64_MAX, 1));
    EXPECT_EQ(Counter.load(), UINT64_MAX);
    EXPECT_EQ(Stats.getInstrCount(), 62U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), 1U);
  }

  // Charge only the executed prefix on an exit from the inner loop.
  Conf.getStatisticsConfigure().setInstructionCounting(false);
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  VM::VM GasOnly(Conf);
  ASSERT_TRUE(GasOnly.loadWasm(Wasm));
  ASSERT_TRUE(GasOnly.validate());
  ASSERT_TRUE(GasOnly.instantiate());
  auto &Stats = GasOnly.getStatistics();
  auto *Global = GasOnly.getActiveModule()->findGlobalExports("g");
  ASSERT_NE(Global, nullptr);
  for (uint64_t Limit = 0; Limit <= 62; ++Limit) {
    SCOPED_TRACE(Limit);
    Stats.clear();
    Stats.setCostLimit(Limit);
    Global->getValue().emplace<uint32_t>(0U);
    auto Result =
        GasOnly.execute("nested", {ValVariant(1U)}, {ValType(TypeCode::I32)});
    ASSERT_EQ(static_cast<bool>(Result), Limit == 62);
    if (!Result) {
      EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    }
    EXPECT_EQ(Stats.getTotalCost(), Limit);
    EXPECT_EQ(Stats.getInstrCount(), 0U);
    EXPECT_EQ(Global->getValue().get<uint32_t>(), Limit < 21 ? 0U : 1U);
  }
}

TEST(LLVMRegressionTest, InterruptibleMetering) {
  // Test metering in compiled code that can be interrupted.
  //
  //   1.  Take a pending stop at a loop header before the header is charged.
  //   2.  Refuse the same instruction as the interpreter at each gas limit.

  // Host function that requests a stop.
  class Stop : public Runtime::HostFunction<Stop> {
  public:
    Expect<void> body(const Runtime::CallingFrame &Frame) {
      Frame.getExecutor()->stop();
      return {};
    }
  };

  // (module
  //   (import "host" "stop" (func $stop))
  //   (func (export "spin") (param i32) (result i32) (local i32)
  //     block
  //       loop
  //         local.get 0 i32.eqz br_if 1
  //         local.get 1 local.get 0 i32.add local.set 1
  //         local.get 0 i32.const 1 i32.sub local.set 0
  //         br 0
  //       end
  //     end
  //     local.get 1)
  //   (func (export "halt") (param i32)
  //     call $stop
  //     loop
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end))
  const std::array<Byte, 114> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
      0x00, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x00, 0x02,
      0x0d, 0x01, 0x04, 0x68, 0x6f, 0x73, 0x74, 0x04, 0x73, 0x74, 0x6f, 0x70,
      0x00, 0x00, 0x03, 0x03, 0x02, 0x01, 0x02, 0x07, 0x0f, 0x02, 0x04, 0x73,
      0x70, 0x69, 0x6e, 0x00, 0x01, 0x04, 0x68, 0x61, 0x6c, 0x74, 0x00, 0x02,
      0x0a, 0x34, 0x02, 0x21, 0x01, 0x01, 0x7f, 0x02, 0x40, 0x03, 0x40, 0x20,
      0x00, 0x45, 0x0d, 0x01, 0x20, 0x01, 0x20, 0x00, 0x6a, 0x21, 0x01, 0x20,
      0x00, 0x41, 0x01, 0x6b, 0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x01,
      0x0b, 0x10, 0x00, 0x10, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41, 0x01, 0x6b,
      0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b};

  Configure Conf;
  Conf.getStatisticsConfigure().setInstructionCounting(true);
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Conf.getCompilerConfigure().setInterruptible(true);
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Wasm);
  const ScopedTempFile Artifact("InterruptibleMetering", ".wasm");
  auto Mod = Loader::Loader(Conf).parseModule(Wasm);
  ASSERT_TRUE(Mod);
  ASSERT_TRUE(Validator::Validator(Conf).validate(**Mod));
  auto Data = LLVM::Compiler(Conf).compile(**Mod);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(
      LLVM::CodeGen(Conf).codegen(Wasm, std::move(*Data), Artifact.get()));

  // Success, the result or the error, the count and the gas of each call.
  std::vector<std::array<uint64_t, 4>> Interpreted;
  for (const auto Mode :
       {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT, RunMode::AOT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("stop", std::make_unique<Stop>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    if (Mode == RunMode::AOT) {
      ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    } else {
      ASSERT_TRUE(VM.loadWasm(Wasm));
    }
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();

    // Only the call is charged. The interpreter checks at a taken branch.
    if (Mode != RunMode::Interpreter) {
      auto Result = VM.execute("halt", {ValVariant(UINT32_C(3))},
                               {ValType(TypeCode::I32)});
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::Interrupted);
      EXPECT_EQ(Stats.getInstrCount(), 1U);
      EXPECT_EQ(Stats.getTotalCost(), 1U);
    }

    // Unequal weights show which instructions a refused batch charged.
    {
      Stats.setCostTable({});
      auto Table = Stats.getCostTable();
      Table[static_cast<uint16_t>(OpCode::Loop)] = 5;
      Table[static_cast<uint16_t>(OpCode::Local__get)] = 3;
      Table[static_cast<uint16_t>(OpCode::Br_if)] = 7;
      Table[static_cast<uint16_t>(OpCode::Br)] = 2;
      Table[static_cast<uint16_t>(OpCode::End)] = 1;
      std::vector<std::array<uint64_t, 4>> Outcomes;
      for (uint64_t Limit = 0; Limit <= 100; ++Limit) {
        Stats.clear();
        Stats.setCostLimit(Limit);
        auto Result = VM.execute("spin", {ValVariant(UINT32_C(3))},
                                 {ValType(TypeCode::I32)});
        Outcomes.push_back(
            {Result ? UINT64_C(1) : UINT64_C(0),
             Result ? (*Result)[0].first.get<uint32_t>()
                    : static_cast<uint32_t>(Result.error().getEnum()),
             Stats.getInstrCount(), Stats.getTotalCost()});
      }
      EXPECT_EQ(Outcomes.back(), (std::array<uint64_t, 4>{1, 6, 47, 98}));
      if (Mode == RunMode::Interpreter) {
        Interpreted = Outcomes;
      } else {
        EXPECT_EQ(Outcomes, Interpreted);
      }
    }
  }
}

TEST(LLVMRegressionTest, ConcurrentBudgetWrites) {
  // Test concurrent writes while a compiled loop waits for a signal.
  //
  //   1.  Let a different executor run the function that ends the loop.
  //   2.  Charge and refund through the statistics API during the loop.
  //   3.  Expose the atomic total and retain it across a clear.

  // (module
  //   (memory 1 1 shared)
  //   (func (export "spin")
  //     loop
  //       i32.const 0 i32.atomic.load i32.eqz br_if 0
  //     end)
  //   (func (export "set") (param i32)
  //     i32.const 0 local.get 0 i32.atomic.store))
  const std::array<Byte, 74> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
      0x60, 0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x03, 0x03, 0x02, 0x00,
      0x01, 0x05, 0x04, 0x01, 0x03, 0x01, 0x01, 0x07, 0x0e, 0x02, 0x04,
      0x73, 0x70, 0x69, 0x6e, 0x00, 0x00, 0x03, 0x73, 0x65, 0x74, 0x00,
      0x01, 0x0a, 0x1b, 0x02, 0x0e, 0x00, 0x03, 0x40, 0x41, 0x00, 0xfe,
      0x10, 0x02, 0x00, 0x45, 0x0d, 0x00, 0x0b, 0x0b, 0x0a, 0x00, 0x41,
      0x00, 0x20, 0x00, 0xfe, 0x17, 0x02, 0x00, 0x0b};

  Configure Conf;
  Conf.addProposal(Proposal::Threads);
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Conf.getStatisticsConfigure().setInstructionCounting(true);
  Conf.getStatisticsConfigure().setCostLimit(UINT64_C(1) << 48);
  auto Mod = compileToJIT(Conf, Wasm);
  ASSERT_NE(Mod, nullptr);
  Statistics::Statistics Stats;
  Executor::Executor First(Conf, &Stats);
  Executor::Executor Second(Conf, &Stats);
  Runtime::StoreManager Store;
  auto Instance = First.instantiateModule(Store, *Mod);
  ASSERT_TRUE(Instance);
  const auto *Spin = (*Instance)->findFuncExports("spin");
  const auto *Set = (*Instance)->findFuncExports("set");
  ASSERT_NE(Spin, nullptr);
  ASSERT_NE(Set, nullptr);
  ASSERT_TRUE(Spin->isCompiledFunction());
  ASSERT_TRUE(Set->isCompiledFunction());
  const auto Signal = [&](uint32_t Value) {
    return Second.invoke(Set, {ValVariant(Value)}, {ValType(TypeCode::I32)});
  };
  const auto Run = [&](auto During, uint64_t Extra) {
    ASSERT_TRUE(Signal(0));
    Stats.clear();
    std::atomic<bool> Done{false};
    std::thread Worker([&] {
      EXPECT_TRUE(First.invoke(Spin, {}, {}));
      Done.store(true);
    });
    while (Stats.getTotalCost() == 0 && !Done.load()) {
      std::this_thread::yield();
    }
    During();
    EXPECT_TRUE(Signal(1));
    Worker.join();
    EXPECT_EQ(Stats.getTotalCost(), Stats.getInstrCount() + Extra);
  };

  // The spinning function cannot finish until the other executor runs.
  Run([] {}, 0);

  // Direct debits and refunds go to the ledger while the loop holds a part.
  Run(
      [&] {
        EXPECT_TRUE(Stats.addCost(17));
        EXPECT_TRUE(Stats.subCost(4));
      },
      13);

  // A retained reference may still write during the next invocation.
  std::atomic_uint64_t *Total = nullptr;
  Run(
      [&] {
        Total = &Stats.getTotalCostRef();
        Total->fetch_add(7);
      },
      7);
  ASSERT_NE(Total, nullptr);
  Run(
      [&] {
        for (unsigned I = 0; I < 2048; ++I) {
          Total->fetch_add(1);
        }
      },
      2048);
}

TEST(LLVMRegressionTest, CrossEngineMetering) {
  // Test one cost limit across two modules in different engines.
  //
  //   1.  Stop one worker at the exact limit across direct and indirect calls.
  //   2.  Share the exact limit among four workers or fall one unit short.
  //   3.  Throw in the callee and catch in the caller in a loop.
  //   4.  Trap in the callee, then charge the next call exactly.

  // (module
  //   (tag $e (export "e"))
  //   (func (export "dec") (param i32) (result i32)
  //     local.get 0 i32.const 1 i32.sub)
  //   (func (export "trap") unreachable)
  //   (func (export "throw") throw $e))
  const std::array<Byte, 78> CalleeWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x09, 0x02, 0x60,
      0x00, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x04, 0x03, 0x01, 0x00,
      0x00, 0x0d, 0x03, 0x01, 0x00, 0x00, 0x07, 0x1a, 0x04, 0x01, 0x65, 0x04,
      0x00, 0x03, 0x64, 0x65, 0x63, 0x00, 0x00, 0x04, 0x74, 0x72, 0x61, 0x70,
      0x00, 0x01, 0x05, 0x74, 0x68, 0x72, 0x6f, 0x77, 0x00, 0x02, 0x0a, 0x12,
      0x03, 0x07, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x0b, 0x03, 0x00, 0x00,
      0x0b, 0x04, 0x00, 0x08, 0x00, 0x0b};
  // (module
  //   (type $t (func (param i32) (result i32)))
  //   (import "m" "dec" (func $dec (type $t)))
  //   (import "m" "trap" (func $trap))
  //   (import "m" "throw" (func $throw))
  //   (import "m" "e" (tag $e))
  //   (table 1 funcref)
  //   (elem (i32.const 0) $dec)
  //   (func (export "direct") (param i32)
  //     loop local.get 0 call $dec local.tee 0 br_if 0 end)
  //   (func (export "indirect") (param i32)
  //     loop
  //       local.get 0 i32.const 0 call_indirect (type $t) local.tee 0 br_if 0
  //     end)
  //   (func (export "catch") (param i32)
  //     loop
  //       block $h try_table (catch $e $h) call $throw end end
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end)
  //   (func (export "trap") call $trap))
  const std::array<Byte, 186> CallerWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x02,
      0x23, 0x04, 0x01, 0x6d, 0x03, 0x64, 0x65, 0x63, 0x00, 0x00, 0x01, 0x6d,
      0x04, 0x74, 0x72, 0x61, 0x70, 0x00, 0x01, 0x01, 0x6d, 0x05, 0x74, 0x68,
      0x72, 0x6f, 0x77, 0x00, 0x01, 0x01, 0x6d, 0x01, 0x65, 0x04, 0x00, 0x01,
      0x03, 0x05, 0x04, 0x02, 0x02, 0x02, 0x01, 0x04, 0x04, 0x01, 0x70, 0x00,
      0x01, 0x07, 0x24, 0x04, 0x06, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00,
      0x03, 0x08, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x04,
      0x05, 0x63, 0x61, 0x74, 0x63, 0x68, 0x00, 0x05, 0x04, 0x74, 0x72, 0x61,
      0x70, 0x00, 0x06, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00,
      0x0a, 0x40, 0x04, 0x0d, 0x00, 0x03, 0x40, 0x20, 0x00, 0x10, 0x00, 0x22,
      0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x10, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41,
      0x00, 0x11, 0x00, 0x00, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x1a, 0x00,
      0x03, 0x40, 0x02, 0x40, 0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x10, 0x02,
      0x0b, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b,
      0x0b, 0x04, 0x00, 0x10, 0x01, 0x0b};

  Configure Conf;
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  // Parses and validates a module that the interpreter runs.
  const auto Interpreted =
      [&Conf](Span<const Byte> Bytes) -> std::shared_ptr<AST::Module> {
    auto Mod = Loader::Loader(Conf).parseModule(Bytes);
    if (!Mod || !Validator::Validator(Conf).validate(**Mod)) {
      return nullptr;
    }
    return std::shared_ptr<AST::Module>(std::move(*Mod));
  };

  // The callee, the caller, or both are compiled.
  for (const auto &Pair : {std::pair(true, false), std::pair(false, true),
                           std::pair(true, true)}) {
    const bool CompiledCallee = Pair.first;
    const bool CompiledCaller = Pair.second;
    SCOPED_TRACE(CompiledCallee);
    SCOPED_TRACE(CompiledCaller);
    auto CalleeMod = CompiledCallee ? compileToJIT(Conf, CalleeWasm)
                                    : Interpreted(CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = CompiledCaller ? compileToJIT(Conf, CallerWasm)
                                    : Interpreted(CallerWasm);
    ASSERT_NE(CallerMod, nullptr);
    Statistics::Statistics Stat;
    Executor::Executor Exec(Conf, &Stat);
    Runtime::StoreManager Store;
    auto Callee = Exec.registerModule(Store, *CalleeMod, "m");
    ASSERT_TRUE(Callee);
    auto Caller = Exec.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(Caller);
    const auto *Dec = (*Callee)->findFuncExports("dec");
    ASSERT_NE(Dec, nullptr);
    EXPECT_EQ(Dec->isCompiledFunction(), CompiledCallee);

    // Runs an export of the caller. Each loop makes 64 iterations.
    const auto Run = [&](std::string_view Name) {
      const auto *Func = (*Caller)->findFuncExports(Name);
      if (Func->getFuncType().getParamTypes().empty()) {
        return Exec.invoke(Func, {}, {});
      }
      return Exec.invoke(Func, {ValVariant(64U)}, {ValType(TypeCode::I32)});
    };
    // The exact limit passes. One unit less fails at the limit.
    const auto Exact = [&](std::string_view Name, uint64_t Cost) {
      SCOPED_TRACE(Name);
      const auto *Func = (*Caller)->findFuncExports(Name);
      ASSERT_NE(Func, nullptr);
      EXPECT_EQ(Func->isCompiledFunction(), CompiledCaller);
      Stat.clear();
      Stat.setCostLimit(UINT64_MAX);
      EXPECT_TRUE(Run(Name));
      EXPECT_EQ(Stat.getTotalCost(), Cost);
      Stat.clear();
      Stat.setCostLimit(Cost);
      EXPECT_TRUE(Run(Name));
      EXPECT_EQ(Stat.getTotalCost(), Cost);
      Stat.clear();
      Stat.setCostLimit(Cost - 1);
      auto Res = Run(Name);
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Stat.getTotalCost(), Cost - 1);
    };
    // Four workers start together and run the export once each.
    const auto Shared = [&](std::string_view Name, uint64_t Cost) {
      SCOPED_TRACE(Name);
      for (const uint64_t Shortfall : {0U, 1U}) {
        SCOPED_TRACE(Shortfall);
        Stat.clear();
        Stat.setCostLimit(4 * Cost - Shortfall);
        std::array<std::thread, 4> Workers;
        std::atomic<size_t> Ready{0};
        std::atomic<uint64_t> Failed{0};
        for (auto &Worker : Workers) {
          Worker = std::thread([&] {
            ++Ready;
            while (Ready.load() < Workers.size()) {
              std::this_thread::yield();
            }
            const auto Res = Run(Name);
            if (!Res) {
              EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
              ++Failed;
            }
          });
        }
        for (auto &Worker : Workers) {
          Worker.join();
        }
        EXPECT_EQ(Failed.load(), Shortfall);
        EXPECT_EQ(Stat.getTotalCost(), 4 * Cost - Shortfall);
      }
    };

    // An iteration costs 9 units directly and 10 through the table. The two
    // final ends add 2.
    Exact("direct", 578);
    Exact("indirect", 642);

    // Each worker needs the cost of one call.
    Shared("direct", 578);
    Shared("indirect", 642);

    // An iteration costs 11 units: the throw of the callee and the end of the
    // block that catches it are charged once each.
    Exact("catch", 706);
    Shared("catch", 706);

    // The call fits in a limit of one. The unreachable of the callee does not.
    Stat.clear();
    Stat.setCostLimit(UINT64_MAX);
    auto Trap = Run("trap");
    ASSERT_FALSE(Trap);
    EXPECT_EQ(Trap.error(), ErrCode::Value::Unreachable);
    EXPECT_EQ(Stat.getTotalCost(), 2U);
    Stat.clear();
    Stat.setCostLimit(1);
    auto Short = Run("trap");
    ASSERT_FALSE(Short);
    EXPECT_EQ(Short.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stat.getTotalCost(), 1U);
    Stat.clear();
    Stat.setCostLimit(578);
    EXPECT_TRUE(Run("direct"));
    EXPECT_EQ(Stat.getTotalCost(), 578U);
  }
}

TEST(LLVMRegressionTest, CountedMemoryLoops) {
  // Test memory bounds and counts in non-interruptible loops.
  //
  //   1.  Scan a valid range, including the empty range.
  //   2.  Preserve a write before an address wraps below zero.
  //   3.  Check the last byte of a wide store with a static offset.
  //   4.  Count normal and early exits from a scaled, bottom-tested loop.
  //   5.  Preserve faults on zero input and multiplication wraparound.
  //   6.  Check the stride before skipping bounds checks.
  //   7.  Check a fixed store before and after memory growth.
  //   8.  Check gas and trap order, then reuse the loop after memory growth.

  // (module
  //   (memory (export "mem") 1 2)
  //   (func (export "scan") (param i32)
  //     block
  //       loop
  //         local.get 0 i32.eqz br_if 1
  //         local.get 0 local.get 0 i32.store
  //         local.get 0 i32.const 4 i32.sub i32.load drop
  //         local.get 0 i32.const 4 i32.sub local.set 0 br 0
  //       end
  //     end)
  //   (func (export "grow")
  //     loop
  //       i32.const 1 memory.grow drop
  //       i32.const 65536 i32.const 7 i32.store
  //     end)
  //   (func (export "cross") (param i32)
  //     block
  //       loop
  //         local.get 0 i32.eqz br_if 1
  //         local.get 0 i64.const 1 i64.store offset=5
  //         local.get 0 i32.const 4 i32.sub local.set 0 br 0
  //       end
  //     end)
  //   (func (export "sum") (param i32) (result i32) (local i32)
  //     block
  //       loop
  //         local.get 1 local.get 0 i32.const 1 i32.sub i32.const 8 i32.mul
  //         i32.load i32.add local.set 1
  //         local.get 1 i32.const 17 i32.eq br_if 1
  //         local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //       end
  //     end
  //     local.get 1)
  //   (func (export "stride") (param i32)
  //     block
  //       loop
  //         local.get 0 i32.eqz br_if 1
  //         i32.const 8 local.get 0 i32.store
  //         local.get 0 i32.const 2 i32.sub i32.const 8 i32.mul
  //         i64.load offset=3 drop
  //         local.get 0 i32.const 2 i32.sub local.set 0 br 0
  //       end
  //     end)
  //   (func (export "mixed") (param i32)
  //     loop
  //       local.get 0 i32.const 1 i32.sub i32.const 4 i32.mul i32.load drop
  //       i32.const 65536 local.get 0 i32.store
  //       local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
  //     end))
  const std::array<Byte, 308> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
      0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03,
      0x07, 0x06, 0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x05, 0x04, 0x01, 0x01,
      0x01, 0x02, 0x07, 0x34, 0x07, 0x03, 0x6d, 0x65, 0x6d, 0x02, 0x00, 0x04,
      0x73, 0x63, 0x61, 0x6e, 0x00, 0x00, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00,
      0x01, 0x05, 0x63, 0x72, 0x6f, 0x73, 0x73, 0x00, 0x02, 0x03, 0x73, 0x75,
      0x6d, 0x00, 0x03, 0x06, 0x73, 0x74, 0x72, 0x69, 0x64, 0x65, 0x00, 0x04,
      0x05, 0x6d, 0x69, 0x78, 0x65, 0x64, 0x00, 0x05, 0x0a, 0xd5, 0x01, 0x06,
      0x26, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x45, 0x0d, 0x01, 0x20,
      0x00, 0x20, 0x00, 0x36, 0x02, 0x00, 0x20, 0x00, 0x41, 0x04, 0x6b, 0x28,
      0x02, 0x00, 0x1a, 0x20, 0x00, 0x41, 0x04, 0x6b, 0x21, 0x00, 0x0c, 0x00,
      0x0b, 0x0b, 0x0b, 0x13, 0x00, 0x03, 0x40, 0x41, 0x01, 0x40, 0x00, 0x1a,
      0x41, 0x80, 0x80, 0x04, 0x41, 0x07, 0x36, 0x02, 0x00, 0x0b, 0x0b, 0x1d,
      0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x45, 0x0d, 0x01, 0x20, 0x00,
      0x42, 0x01, 0x37, 0x03, 0x05, 0x20, 0x00, 0x41, 0x04, 0x6b, 0x21, 0x00,
      0x0c, 0x00, 0x0b, 0x0b, 0x0b, 0x2c, 0x01, 0x01, 0x7f, 0x02, 0x40, 0x03,
      0x40, 0x20, 0x01, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x08, 0x6c, 0x28,
      0x02, 0x00, 0x6a, 0x21, 0x01, 0x20, 0x01, 0x41, 0x11, 0x46, 0x0d, 0x01,
      0x20, 0x00, 0x41, 0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x20,
      0x01, 0x0b, 0x29, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x45, 0x0d,
      0x01, 0x41, 0x08, 0x20, 0x00, 0x36, 0x02, 0x00, 0x20, 0x00, 0x41, 0x02,
      0x6b, 0x41, 0x08, 0x6c, 0x29, 0x03, 0x03, 0x1a, 0x20, 0x00, 0x41, 0x02,
      0x6b, 0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x0b, 0x23, 0x00, 0x03, 0x40,
      0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x04, 0x6c, 0x28, 0x02, 0x00, 0x1a,
      0x41, 0x80, 0x80, 0x04, 0x20, 0x00, 0x36, 0x02, 0x00, 0x20, 0x00, 0x41,
      0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b};

  Configure Conf;
  Conf.getStatisticsConfigure().setInstructionCounting(true);
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Wasm);
  const ScopedTempFile Artifact("CountedMemoryLoops", ".wasm");
  auto Mod = Loader::Loader(Conf).parseModule(Wasm);
  ASSERT_TRUE(Mod);
  ASSERT_TRUE(Validator::Validator(Conf).validate(**Mod));
  auto Data = LLVM::Compiler(Conf).compile(**Mod);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(
      LLVM::CodeGen(Conf).codegen(Wasm, std::move(*Data), Artifact.get()));

  for (const auto Mode :
       {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT, RunMode::AOT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Conf.getRuntimeConfigure().setRunMode(Mode);
    VM::VM VM(Conf);
    if (Mode == RunMode::AOT) {
      ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    } else {
      ASSERT_TRUE(VM.loadWasm(Wasm));
    }
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    auto *Mem = VM.getActiveModule()->findMemoryExports("mem");
    ASSERT_NE(Mem, nullptr);
    const auto Run = [&](std::string_view Name, uint32_t Index) {
      Stats.clear();
      return VM.execute(Name, {ValVariant(Index)}, {ValType(TypeCode::I32)});
    };

    // A matching stride includes each loop header and each taken branch.
    ASSERT_TRUE(Run("scan", 0));
    EXPECT_EQ(Stats.getInstrCount(), 7U);
    ASSERT_TRUE(Run("scan", 8));
    EXPECT_EQ(Stats.getInstrCount(), 41U);
    EXPECT_EQ(Mem->getDataPtr()[4], 4U);
    EXPECT_EQ(Mem->getDataPtr()[8], 8U);
    const auto *Func = VM.getActiveModule()->findFuncExports("scan");
    ASSERT_NE(Func, nullptr);
    EXPECT_EQ(Func->isCompiledFunction(), Mode != RunMode::Interpreter);

    // The first store succeeds. The following load wraps and traps.
    {
      auto Result = Run("scan", 1);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 12U);
      EXPECT_EQ(Mem->getDataPtr()[1], 1U);
    }

    // A store starting at 65529 crosses the first page by one byte.
    {
      auto Result = Run("cross", 65524);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 8U);
      EXPECT_EQ(Mem->getDataPtr()[65529], 0U);
    }

    // The loop falls through after two iterations or exits after one load.
    {
      std::fill_n(Mem->getDataPtr(), 12, 0);
      Mem->getDataPtr()[0] = 3;
      Mem->getDataPtr()[8] = 5;
      auto Sum = Run("sum", 2);
      ASSERT_TRUE(Sum);
      EXPECT_EQ((*Sum)[0].first.get<uint32_t>(), 8U);
      EXPECT_EQ(Stats.getInstrCount(), 43U);
      Mem->getDataPtr()[8] = 17;
      auto Early = Run("sum", 2);
      ASSERT_TRUE(Early);
      EXPECT_EQ((*Early)[0].first.get<uint32_t>(), 17U);
      EXPECT_EQ(Stats.getInstrCount(), 18U);
    }

    // Zero wraps before the first read. A large product wraps to address zero.
    {
      auto Zero = Run("sum", 0);
      ASSERT_FALSE(Zero);
      EXPECT_EQ(Zero.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 9U);
      auto Wrapped = Run("sum", 0x20000001U);
      ASSERT_FALSE(Wrapped);
      EXPECT_EQ(Wrapped.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 28U);
    }

    // A misaligned index traps after the first store.
    {
      ASSERT_TRUE(Run("stride", 4));
      EXPECT_EQ(Stats.getInstrCount(), 45U);
      EXPECT_EQ(Mem->getDataPtr()[8], 2U);
      auto Result = Run("stride", 1);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 14U);
      EXPECT_EQ(Mem->getDataPtr()[8], 1U);
    }

    // The indexed read fits, but the fixed store needs a second page.
    {
      auto Result = Run("mixed", 2);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getInstrCount(), 11U);
    }

    // Grow before the store, then enter the same scan with a larger range.
    Stats.clear();
    ASSERT_TRUE(VM.execute("grow"));
    EXPECT_EQ(Stats.getInstrCount(), 9U);
    EXPECT_EQ(Mem->getDataPtr()[65536], 7U);
    ASSERT_TRUE(Run("mixed", 2));
    EXPECT_EQ(Stats.getInstrCount(), 34U);
    EXPECT_EQ(Mem->getDataPtr()[65536], 1U);
    ASSERT_TRUE(Run("scan", 65536));
    EXPECT_EQ(Stats.getInstrCount(), 7U + 16384U * 17U);
    EXPECT_EQ(Stats.getTotalCost(), 0U);
  }

  // A short budget takes precedence over the out-of-bounds load.
  Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  for (bool Count : {false, true}) {
    SCOPED_TRACE(Count);
    Conf.getStatisticsConfigure().setInstructionCounting(Count);
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    for (uint64_t Limit : {11U, 12U}) {
      Stats.clear();
      Stats.setCostLimit(Limit);
      auto Result =
          VM.execute("scan", {ValVariant(1U)}, {ValType(TypeCode::I32)});
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), Limit == 11
                                    ? ErrCode::Value::CostLimitExceeded
                                    : ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Stats.getTotalCost(), Limit);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 12U : 0U);
    }
    Stats.clear();
    ASSERT_TRUE(VM.execute("grow"));
    EXPECT_EQ(Stats.getTotalCost(), 9U);
    Stats.clear();
    Stats.setCostLimit(7U + 16384U * 17U);
    ASSERT_TRUE(
        VM.execute("scan", {ValVariant(65536U)}, {ValType(TypeCode::I32)}));
    EXPECT_EQ(Stats.getTotalCost(), 7U + 16384U * 17U);
    EXPECT_EQ(VM.getLazyCompiledFuncCount(), 2U);
  }
}

TEST(LLVMRegressionTest, LoadPrefixMetering) {
  // Test gas and instruction counts at a loop header load.
  //
  //   1.  Trap on entry before an expensive drop or a write.
  //   2.  Stop on the second load with a single batch per iteration.
  //   3.  Charge the deferred branch and the next load after a write.
  //   4.  Fault on a second read on entry or after a back edge.
  //   5.  Skip the tail on a taken branch or a failed first read.
  //   6.  Stop within a loop that fits in a single batch ending in br_if.

  // (module
  //   (memory (export "mem") 1)
  //   (func (export "read") (param i32)
  //     loop
  //       local.get 0 i32.load drop
  //       local.get 0 i32.const 4 i32.add local.set 0 br 0
  //     end)
  //   (func (export "write") (param i32)
  //     loop
  //       local.get 0 i32.load drop
  //       i32.const 0 i32.const 7 i32.store
  //       local.get 0 i32.const 4 i32.add local.set 0 br 0
  //     end)
  //   (func (export "twice") (param i32)
  //     loop
  //       local.get 0 i32.load drop local.get 0 i32.load offset=4 drop
  //       local.get 0 i32.const 4 i32.add local.set 0 br 0
  //     end)
  //   (func (export "branch") (param i32)
  //     block
  //       loop
  //         local.get 0 i32.load br_if 1
  //         local.get 0 i32.const 4 i32.add local.set 0 br 0
  //       end
  //     end)
  //   (func (export "repeat") (param i32)
  //     loop
  //       local.get 0 i32.load
  //       local.get 0 i32.const 4 i32.add local.set 0 br_if 0
  //     end))
  const std::array<Byte, 202> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x01, 0x7f, 0x00, 0x03, 0x06, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05,
      0x03, 0x01, 0x00, 0x01, 0x07, 0x30, 0x06, 0x03, 0x6d, 0x65, 0x6d, 0x02,
      0x00, 0x04, 0x72, 0x65, 0x61, 0x64, 0x00, 0x00, 0x05, 0x77, 0x72, 0x69,
      0x74, 0x65, 0x00, 0x01, 0x05, 0x74, 0x77, 0x69, 0x63, 0x65, 0x00, 0x02,
      0x06, 0x62, 0x72, 0x61, 0x6e, 0x63, 0x68, 0x00, 0x03, 0x06, 0x72, 0x65,
      0x70, 0x65, 0x61, 0x74, 0x00, 0x04, 0x0a, 0x7a, 0x05, 0x14, 0x00, 0x03,
      0x40, 0x20, 0x00, 0x28, 0x02, 0x00, 0x1a, 0x20, 0x00, 0x41, 0x04, 0x6a,
      0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x1b, 0x00, 0x03, 0x40, 0x20, 0x00,
      0x28, 0x02, 0x00, 0x1a, 0x41, 0x00, 0x41, 0x07, 0x36, 0x02, 0x00, 0x20,
      0x00, 0x41, 0x04, 0x6a, 0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x1a, 0x00,
      0x03, 0x40, 0x20, 0x00, 0x28, 0x02, 0x00, 0x1a, 0x20, 0x00, 0x28, 0x02,
      0x04, 0x1a, 0x20, 0x00, 0x41, 0x04, 0x6a, 0x21, 0x00, 0x0c, 0x00, 0x0b,
      0x0b, 0x18, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x28, 0x02, 0x00,
      0x0d, 0x01, 0x20, 0x00, 0x41, 0x04, 0x6a, 0x21, 0x00, 0x0c, 0x00, 0x0b,
      0x0b, 0x0b, 0x13, 0x00, 0x03, 0x40, 0x20, 0x00, 0x28, 0x02, 0x00, 0x20,
      0x00, 0x41, 0x04, 0x6a, 0x21, 0x00, 0x0d, 0x00, 0x0b, 0x0b};

  for (bool Count : {false, true}) {
    SCOPED_TRACE(Count);
    Configure Conf;
    Conf.getStatisticsConfigure().setInstructionCounting(Count);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Wasm);
    const ScopedTempFile Artifact("LoadPrefixMetering", ".wasm");
    auto Mod = Loader::Loader(Conf).parseModule(Wasm);
    ASSERT_TRUE(Mod);
    ASSERT_TRUE(Validator::Validator(Conf).validate(**Mod));
    auto Data = LLVM::Compiler(Conf).compile(**Mod);
    ASSERT_TRUE(Data);
    ASSERT_TRUE(
        LLVM::CodeGen(Conf).codegen(Wasm, std::move(*Data), Artifact.get()));

    for (auto Mode :
         {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT, RunMode::AOT}) {
      SCOPED_TRACE(static_cast<int>(Mode));
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      if (Mode == RunMode::AOT) {
        ASSERT_TRUE(VM.loadWasm(Artifact.get()));
      } else {
        ASSERT_TRUE(VM.loadWasm(Wasm));
      }
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto *Mem = VM.getActiveModule()->findMemoryExports("mem");
      ASSERT_NE(Mem, nullptr);
      auto &Stats = VM.getStatistics();
      Stats.setCostTable({});
      auto Weights = Stats.getCostTable();
      std::fill(Weights.begin(), Weights.end(), 1);
      Weights[static_cast<uint16_t>(OpCode::Drop)] = UINT64_MAX - 14;
      const auto Check = [&](std::string_view Name, uint32_t Address,
                             uint64_t Limit, uint64_t Attempts,
                             ErrCode::Value Error) {
        SCOPED_TRACE(Name);
        SCOPED_TRACE(Limit);
        Stats.clear();
        Stats.setCostLimit(Limit);
        auto Result =
            VM.execute(Name, {ValVariant(Address)}, {ValType(TypeCode::I32)});
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), Error);
        EXPECT_EQ(Stats.getTotalCost(), Limit);
        EXPECT_EQ(Stats.getInstrCount(), Count ? Attempts : 0U);
        const auto *Func = VM.getActiveModule()->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        EXPECT_EQ(Func->isCompiledFunction(), Mode != RunMode::Interpreter);
      };

      // The first load straddles the page boundary.
      Check("write", 65533, 2, 3, ErrCode::Value::CostLimitExceeded);
      Check("write", 65533, 3, 3, ErrCode::Value::MemoryOutOfBounds);
      EXPECT_EQ(Mem->getDataPtr()[0], 0U);

      // Only the first iteration reaches the drop.
      Check("read", 65532, UINT64_MAX - 4, 12,
            ErrCode::Value::CostLimitExceeded);
      Check("read", 65532, UINT64_MAX - 3, 12,
            ErrCode::Value::MemoryOutOfBounds);

      // Stop at the back edge, then just before or exactly at the load.
      Check("write", 65532, UINT64_MAX - 4, 12,
            ErrCode::Value::CostLimitExceeded);
      EXPECT_EQ(Mem->getDataPtr()[0], 7U);
      Check("write", 65532, UINT64_MAX - 1, 15,
            ErrCode::Value::CostLimitExceeded);
      Check("write", 65532, UINT64_MAX, 15, ErrCode::Value::MemoryOutOfBounds);

      // The second load crosses the page on the first or second iteration.
      std::fill(Weights.begin(), Weights.end(), 1);
      Check("twice", 65532, 5, 6, ErrCode::Value::CostLimitExceeded);
      Check("twice", 65532, 6, 6, ErrCode::Value::MemoryOutOfBounds);
      Check("twice", 65528, 11, 12, ErrCode::Value::CostLimitExceeded);
      Weights[static_cast<uint16_t>(OpCode::Br)] = UINT64_MAX - 17;
      Check("twice", 65528, UINT64_MAX - 1, 18,
            ErrCode::Value::CostLimitExceeded);
      Check("twice", 65528, UINT64_MAX, 18, ErrCode::Value::MemoryOutOfBounds);

      // Take the exit on the second iteration or fault before testing it.
      std::fill(Weights.begin(), Weights.end(), 1);
      Mem->getDataPtr()[0] = 0;
      Mem->getDataPtr()[4] = 1;
      Check("branch", 0, 9, 10, ErrCode::Value::CostLimitExceeded);
      Check("branch", 0, 13, 14, ErrCode::Value::CostLimitExceeded);
      Check("branch", 65532, 12, 13, ErrCode::Value::CostLimitExceeded);
      Check("branch", 65532, 13, 13, ErrCode::Value::MemoryOutOfBounds);
      Check("branch", 0, 15, 16, ErrCode::Value::CostLimitExceeded);
      Stats.clear();
      Stats.setCostLimit(16);
      ASSERT_TRUE(
          VM.execute("branch", {ValVariant(0U)}, {ValType(TypeCode::I32)}));
      EXPECT_EQ(Stats.getTotalCost(), 16U);
      EXPECT_EQ(Stats.getInstrCount(), Count ? 16U : 0U);

      // A valid first load takes the back edge. A fault skips the branch.
      Check("repeat", 4, 10, 11, ErrCode::Value::CostLimitExceeded);
      Check("repeat", 65533, 2, 3, ErrCode::Value::CostLimitExceeded);
      Check("repeat", 65533, 3, 3, ErrCode::Value::MemoryOutOfBounds);
    }
  }
}

TEST(LLVMRegressionTest, MemoryTrapMetering) {
  // Test instruction counts at memory faults with and without gas.
  //
  //   1.  Preserve alignment checks before a memory32 atomic access.
  //   2.  Include an out-of-bounds store in the attempted count.
  //   3.  Refuse a wait on a memory that is not shared before its address.
  //   4.  Check a 64-bit wait address that wraps with the offset.

  // (module
  //   (memory 1 1 shared)
  //   (func (export "atomic") (param i32)
  //     local.get 0 i32.atomic.load drop)
  //   (func (export "write") (param i32)
  //     local.get 0 i32.const 1 i32.store))
  const std::array<Byte, 69> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x01, 0x7f, 0x00, 0x03, 0x03, 0x02, 0x00, 0x00, 0x05, 0x04, 0x01, 0x03,
      0x01, 0x01, 0x07, 0x12, 0x02, 0x06, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63,
      0x00, 0x00, 0x05, 0x77, 0x72, 0x69, 0x74, 0x65, 0x00, 0x01, 0x0a, 0x15,
      0x02, 0x09, 0x00, 0x20, 0x00, 0xfe, 0x10, 0x02, 0x00, 0x1a, 0x0b, 0x09,
      0x00, 0x20, 0x00, 0x41, 0x01, 0x36, 0x02, 0x00, 0x0b};

  // (module
  //   (memory 1)
  //   (func (export "wait") (param i32) (result i32)
  //     local.get 0 i32.const 0 i64.const 0 memory.atomic.wait32))
  const std::array<Byte, 51> WaitWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
      0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x05, 0x03,
      0x01, 0x00, 0x01, 0x07, 0x08, 0x01, 0x04, 0x77, 0x61, 0x69, 0x74,
      0x00, 0x00, 0x0a, 0x0e, 0x01, 0x0c, 0x00, 0x20, 0x00, 0x41, 0x00,
      0x42, 0x00, 0xfe, 0x01, 0x02, 0x00, 0x0b};

  // (module
  //   (memory i64 1)
  //   (func (export "wait") (param i64) (result i32)
  //     local.get 0 i32.const 0 i64.const 0 memory.atomic.wait32 offset=8))
  const std::array<Byte, 51> WideWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
      0x60, 0x01, 0x7e, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x05, 0x03,
      0x01, 0x04, 0x01, 0x07, 0x08, 0x01, 0x04, 0x77, 0x61, 0x69, 0x74,
      0x00, 0x00, 0x0a, 0x0e, 0x01, 0x0c, 0x00, 0x20, 0x00, 0x41, 0x00,
      0x42, 0x00, 0xfe, 0x01, 0x02, 0x08, 0x0b};

  for (auto Mode : {RunMode::Interpreter, RunMode::JIT, RunMode::LazyJIT}) {
    SCOPED_TRACE(static_cast<int>(Mode));
    for (bool Gas : {false, true}) {
      SCOPED_TRACE(Gas);
      Configure Conf;
      Conf.addProposal(Proposal::Threads);
      Conf.getRuntimeConfigure().setRunMode(Mode);
      Conf.getStatisticsConfigure().setInstructionCounting(true);
      Conf.getStatisticsConfigure().setCostMeasuring(Gas);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto &Stats = VM.getStatistics();
      const auto Check = [&](std::string_view Name, uint32_t Address,
                             ErrCode::Value Error, uint64_t Count) {
        Stats.clear();
        auto Result =
            VM.execute(Name, {ValVariant(Address)}, {ValType(TypeCode::I32)});
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), Error);
        EXPECT_EQ(Stats.getInstrCount(), Count);
        EXPECT_EQ(Stats.getTotalCost(), Gas ? Count : 0U);
        if (Mode != RunMode::Interpreter) {
          const auto *Func = VM.getActiveModule()->findFuncExports(Name);
          ASSERT_NE(Func, nullptr);
          EXPECT_TRUE(Func->isCompiledFunction());
        }
      };

      // The unaligned address is also out of bounds.
      Check("atomic", 65537, ErrCode::Value::UnalignedAtomicAccess, 2);
      Check("atomic", 65536, ErrCode::Value::MemoryOutOfBounds, 2);

      // The store straddles the page boundary.
      Check("write", 65535, ErrCode::Value::MemoryOutOfBounds, 3);

      // The second address is also out of bounds.
      VM::VM Plain(Conf);
      ASSERT_TRUE(Plain.loadWasm(WaitWasm));
      ASSERT_TRUE(Plain.validate());
      ASSERT_TRUE(Plain.instantiate());
      for (const uint32_t Address : {UINT32_C(0), UINT32_C(65536)}) {
        auto Result = Plain.execute("wait", {ValVariant(Address)},
                                    {ValType(TypeCode::I32)});
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), ErrCode::Value::SharedMemoryExpected);
      }

      // The memory is not shared. The sum of the address and 8 is zero.
      {
        VM::VM Wide(Conf);
        ASSERT_TRUE(Wide.loadWasm(WideWasm));
        ASSERT_TRUE(Wide.validate());
        ASSERT_TRUE(Wide.instantiate());
        auto Result = Wide.execute("wait", {ValVariant(UINT64_MAX - 7)},
                                   {ValType(TypeCode::I64)});
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), ErrCode::Value::MemoryOutOfBounds);
        EXPECT_EQ(Wide.getStatistics().getInstrCount(), 4U);
        EXPECT_EQ(Wide.getStatistics().getTotalCost(), Gas ? 4U : 0U);
      }
    }
  }
}

// Only the Linux link keeps an undefined symbol; lld rejects it on the others.
#if WASMEDGE_OS_LINUX
TEST(LLVMRegressionTest, WasmOutputIgnoresExternalSymbols) {
  // On x86_64, the max inlined into function 1 becomes a call to the external
  // fmaxf, which must not replace the address of function 0 (issue #5521).
  // (module
  //   (func (export "max") (param f32 f32) (result f32)
  //     (f32.max (local.get 0) (local.get 1)))
  //   (func (param f32 f32) (result f32)
  //     (call 0 (local.get 0) (local.get 1))))
  std::array<WasmEdge::Byte, 51> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x07, 0x01,
      0x60, 0x02, 0x7d, 0x7d, 0x01, 0x7d, 0x03, 0x03, 0x02, 0x00, 0x00,
      0x07, 0x07, 0x01, 0x03, 0x6d, 0x61, 0x78, 0x00, 0x00, 0x0a, 0x12,
      0x02, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x97, 0x0b, 0x08, 0x00,
      0x20, 0x00, 0x20, 0x01, 0x10, 0x00, 0x0b};

  const ScopedTempFile Artifact("AOTExternalSymbolTest", ".wasm"sv);
  {
    Configure Conf;
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Wasm);
    Loader::Loader LoaderEngine(Conf);
    Validator::Validator ValidatorEngine(Conf);
    LLVM::Compiler Compiler(Conf);
    LLVM::CodeGen CodeGen(Conf);

    auto Module = LoaderEngine.parseModule(Wasm);
    ASSERT_TRUE(Module);
    ASSERT_TRUE(ValidatorEngine.validate(**Module));
    auto Data = Compiler.compile(**Module);
    ASSERT_TRUE(Data);
    ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Artifact.get()));
  }

  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::AOT);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Artifact.get()));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  const auto *Func = VM.getActiveModule()->findFuncExports("max");
  ASSERT_NE(Func, nullptr);
  ASSERT_TRUE(Func->isCompiledFunction());
  const std::array<ValVariant, 2> Args{ValVariant(1.5F), ValVariant(2.5F)};
  const std::array<ValType, 2> ArgTypes{ValType(TypeCode::F32),
                                        ValType(TypeCode::F32)};
  auto Res = VM.execute("max", Args, ArgTypes);
  ASSERT_TRUE(Res);
  ASSERT_EQ(Res->size(), 1u);
  EXPECT_EQ((*Res)[0].first.get<float>(), 2.5F);
  VM.cleanup();
}
#endif

TEST(LLVMRegressionTest, CrossModuleCalls) {
  // Test calls across modules.
  //
  //   1.  Cross module call uses callee context.
  //   2.  Cross module tail call uses callee context.
  //   3.  Cross module return call constant space.
  //   4.  Cross module two instances keep own state.
  //   5.  Cross module host func sees callee memory.
  //   6.  Cross module struct new owned by callee.
  //   7.  Cross module throw uses callee tags.
  //   8.  Cross module gas metering spans call.
  //   9.  Cross module recursion shares stack limit.
  //   10. Cross module interpreter trap attribution.

  // Compiled and lazy JIT cross-module call_ref, call, and call_indirect must
  // run the callee with its own context and restore the caller's on return.
  {
    const auto Names = {"run_ref"sv, "run_direct"sv, "run_indirect"sv};
    {
      Configure Conf;
      // Declared before the instances that reference their compiled code.
      auto CalleeMod = compileToJIT(Conf, CrossModuleCalleeWasm);
      ASSERT_NE(CalleeMod, nullptr);
      auto CallerMod = compileToJIT(Conf, CrossModuleCallerWasm);
      ASSERT_NE(CallerMod, nullptr);

      Executor::Executor ExecEngine(Conf);
      Runtime::StoreManager Store;
      // CalleeInst is declared first so the dependent caller tears down first.
      auto CalleeInstOrErr =
          ExecEngine.registerModule(Store, *CalleeMod, "callee");
      ASSERT_TRUE(CalleeInstOrErr);
      auto CalleeInst = std::move(*CalleeInstOrErr);
      const auto *ReadFn = CalleeInst->findFuncExports("read");
      ASSERT_NE(ReadFn, nullptr);
      ASSERT_TRUE(ReadFn->isCompiledFunction());
      auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
      ASSERT_TRUE(CallerInstOrErr);
      auto CallerInst = std::move(*CallerInstOrErr);

      for (const auto Name : Names) {
        const auto *Run = CallerInst->findFuncExports(Name);
        ASSERT_NE(Run, nullptr) << Name;
        ASSERT_TRUE(Run->isCompiledFunction()) << Name;
        auto R = ExecEngine.invoke(Run, {}, {});
        ASSERT_TRUE(R) << Name;
        ASSERT_EQ(R->size(), 1u) << Name;
        EXPECT_EQ((*R)[0].first.get<uint32_t>(), 1871u)
            << Name << " did not keep the two modules' contexts apart";
      }
    }
    // Lazy JIT resolves calls through its own per-function symbol cache.
    {
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.registerModule("callee"sv, CrossModuleCalleeWasm));
      ASSERT_TRUE(VM.loadWasm(CrossModuleCallerWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      for (const auto Name : Names) {
        auto R = VM.execute(Name);
        ASSERT_TRUE(R) << Name;
        ASSERT_EQ(R->size(), 1u) << Name;
        EXPECT_EQ((*R)[0].first.get<uint32_t>(), 1871u)
            << Name << " did not keep the two modules' contexts apart";
      }
    }
  }

  // Cross-module return_call_ref and return_call_indirect must run the callee
  // with its own context and give the caller's caller back its own.
  {
    // (module
    //   (type $t (func (param i32) (result i32)))
    //   (type $r (func (result i32)))
    //   (memory 5)
    //   (global $g (mut i32) i32.const 187)
    //   (global $peer (export "peer") (mut (ref null $t)) ref.null $t)
    //   (func (export "f") (type $t) (param i32) (result i32)
    //     global.get $g
    //     i32.const 187
    //     i32.ne
    //     if
    //       i32.const 1
    //       return
    //     end
    //     local.get 0
    //     i32.eqz
    //     if
    //       i32.const 0
    //       return
    //     end
    //     local.get 0
    //     i32.const 1
    //     i32.sub
    //     global.get $peer
    //     return_call_ref $t)
    //   (func (export "c") (type $r)
    //     global.get $g)
    //   (func (export "probe") (type $r)
    //     global.get $g
    //     i32.const 10
    //     i32.mul
    //     i32.const 0
    //     memory.grow
    //     i32.add))
    std::array<WasmEdge::Byte, 126> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f, 0x03, 0x04, 0x03, 0x00,
        0x01, 0x01, 0x05, 0x03, 0x01, 0x00, 0x05, 0x06, 0x0d, 0x02, 0x7f, 0x01,
        0x41, 0xbb, 0x01, 0x0b, 0x63, 0x00, 0x01, 0xd0, 0x00, 0x0b, 0x07, 0x18,
        0x04, 0x04, 0x70, 0x65, 0x65, 0x72, 0x03, 0x01, 0x01, 0x66, 0x00, 0x00,
        0x01, 0x63, 0x00, 0x01, 0x05, 0x70, 0x72, 0x6f, 0x62, 0x65, 0x00, 0x02,
        0x0a, 0x34, 0x03, 0x20, 0x00, 0x23, 0x00, 0x41, 0xbb, 0x01, 0x47, 0x04,
        0x40, 0x41, 0x01, 0x0f, 0x0b, 0x20, 0x00, 0x45, 0x04, 0x40, 0x41, 0x00,
        0x0f, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x23, 0x01, 0x15, 0x00, 0x0b,
        0x04, 0x00, 0x23, 0x00, 0x0b, 0x0c, 0x00, 0x23, 0x00, 0x41, 0x0a, 0x6c,
        0x41, 0x00, 0x40, 0x00, 0x6a, 0x0b};
    // (module
    //   (type $t (func (param i32) (result i32)))
    //   (type $r (func (result i32)))
    //   (import "callee" "f" (func $f (type $t)))
    //   (import "callee" "peer" (global $peer (mut (ref null $t))))
    //   (import "callee" "c" (func $c (type $r)))
    //   (import "callee" "probe" (func $probe (type $r)))
    //   (table 1 funcref)
    //   (memory 1)
    //   (global $g (mut i32) i32.const 170)
    //   (elem (i32.const 0) func $probe)
    //   (elem declare func $a $f $c)
    //   (func $a (type $t) (param i32) (result i32)
    //     global.get $g
    //     i32.const 170
    //     i32.ne
    //     if
    //       i32.const 2
    //       return
    //     end
    //     local.get 0
    //     i32.eqz
    //     if
    //       i32.const 0
    //       return
    //     end
    //     local.get 0
    //     i32.const 1
    //     i32.sub
    //     ref.func $f
    //     return_call_ref $t)
    //   (func (export "run_ref") (type $t) (param i32) (result i32)
    //     ref.func $a
    //     global.set $peer
    //     local.get 0
    //     ref.func $f
    //     return_call_ref $t)
    //   (func $b (type $r)
    //     ref.func $c
    //     return_call_ref $r)
    //   (func (export "run_return") (type $r)
    //     call $b
    //     i32.const 10
    //     i32.mul
    //     i32.const 0
    //     memory.grow
    //     i32.add)
    //   (func (export "run_indirect") (type $r)
    //     i32.const 0
    //     return_call_indirect (type $r)))
    std::array<WasmEdge::Byte, 237> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x02, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7f, 0x02, 0x36, 0x04, 0x06,
        0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x01, 0x66, 0x00, 0x00, 0x06, 0x63,
        0x61, 0x6c, 0x6c, 0x65, 0x65, 0x04, 0x70, 0x65, 0x65, 0x72, 0x03, 0x63,
        0x00, 0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x01, 0x63, 0x00,
        0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x05, 0x70, 0x72, 0x6f,
        0x62, 0x65, 0x00, 0x01, 0x03, 0x06, 0x05, 0x00, 0x00, 0x01, 0x01, 0x01,
        0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x05, 0x03, 0x01, 0x00, 0x01, 0x06,
        0x07, 0x01, 0x7f, 0x01, 0x41, 0xaa, 0x01, 0x0b, 0x07, 0x27, 0x03, 0x07,
        0x72, 0x75, 0x6e, 0x5f, 0x72, 0x65, 0x66, 0x00, 0x04, 0x0a, 0x72, 0x75,
        0x6e, 0x5f, 0x72, 0x65, 0x74, 0x75, 0x72, 0x6e, 0x00, 0x06, 0x0c, 0x72,
        0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00,
        0x07, 0x09, 0x0d, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x02, 0x03, 0x00,
        0x03, 0x03, 0x00, 0x01, 0x0a, 0x4b, 0x05, 0x20, 0x00, 0x23, 0x01, 0x41,
        0xaa, 0x01, 0x47, 0x04, 0x40, 0x41, 0x02, 0x0f, 0x0b, 0x20, 0x00, 0x45,
        0x04, 0x40, 0x41, 0x00, 0x0f, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2,
        0x00, 0x15, 0x00, 0x0b, 0x0c, 0x00, 0xd2, 0x03, 0x24, 0x00, 0x20, 0x00,
        0xd2, 0x00, 0x15, 0x00, 0x0b, 0x06, 0x00, 0xd2, 0x01, 0x15, 0x01, 0x0b,
        0x0c, 0x00, 0x10, 0x05, 0x41, 0x0a, 0x6c, 0x41, 0x00, 0x40, 0x00, 0x6a,
        0x0b, 0x07, 0x00, 0x41, 0x00, 0x13, 0x01, 0x00, 0x0b};

    Configure Conf;
    auto CalleeMod = compileToJIT(Conf, CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;
    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "callee");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);
    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    struct Case {
      std::string_view Name;
      std::vector<ValVariant> Args;
      std::vector<ValType> ArgTypes;
      uint32_t Expected;
    };
    // run_ref gives 0 with both globals kept apart, run_return 1871 with the
    // caller's 1-page memory, and run_indirect 1875 with the callee's 5 pages.
    const std::array<Case, 3> Cases{
        Case{"run_ref"sv, {ValVariant(uint32_t(8U))}, {TypeCode::I32}, 0u},
        Case{"run_return"sv, {}, {}, 1871u},
        Case{"run_indirect"sv, {}, {}, 1875u}};
    for (const auto &C : Cases) {
      const auto *Func = CallerInst->findFuncExports(C.Name);
      ASSERT_NE(Func, nullptr) << C.Name;
      ASSERT_TRUE(Func->isCompiledFunction()) << C.Name;
      auto R = ExecEngine.invoke(Func, C.Args, C.ArgTypes);
      ASSERT_TRUE(R) << C.Name;
      ASSERT_EQ(R->size(), 1u) << C.Name;
      EXPECT_EQ((*R)[0].first.get<uint32_t>(), C.Expected) << C.Name;
    }
  }

  // A return_call to an imported compiled function must run in constant space,
  // under the JIT and under the lazy JIT.
  {
    // (module
    //   (type $t (;0;) (func (param i32) (result i32)))
    //   (table (;0;) 1 funcref)
    //   (export "tab" (table 0))
    //   (export "f" (func 0))
    //   (func (;0;) (type $t) (param i32) (result i32)
    //     local.get 0
    //     i32.eqz
    //     if (result i32) ;; label = @1
    //       i32.const 42
    //     else
    //       local.get 0
    //       i32.const 1
    //       i32.sub
    //       i32.const 0
    //       return_call_indirect (type $t)
    //     end
    //   )
    // )
    std::array<WasmEdge::Byte, 77> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
        0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x04, 0x04,
        0x01, 0x70, 0x00, 0x01, 0x07, 0x0b, 0x02, 0x03, 0x74, 0x61, 0x62,
        0x01, 0x00, 0x01, 0x66, 0x00, 0x00, 0x0a, 0x17, 0x01, 0x15, 0x00,
        0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x2a, 0x05, 0x20, 0x00, 0x41,
        0x01, 0x6b, 0x41, 0x00, 0x13, 0x00, 0x00, 0x0b, 0x0b, 0x00, 0x0b,
        0x04, 0x6e, 0x61, 0x6d, 0x65, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74};
    // (module
    //   (type $t (;0;) (func (param i32) (result i32)))
    //   (import "m" "f" (func $f (;0;) (type $t)))
    //   (import "m" "tab" (table (;0;) 1 funcref))
    //   (export "run" (func 2))
    //   (elem (;0;) declare func $g)
    //   (func $g (;1;) (type $t) (param i32) (result i32)
    //     local.get 0
    //     return_call $f
    //   )
    //   (func (;2;) (type $t) (param i32) (result i32)
    //     i32.const 0
    //     ref.func $g
    //     table.set 0
    //     local.get 0
    //     call $g
    //   )
    // )
    std::array<WasmEdge::Byte, 101> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x02, 0x11, 0x02, 0x01, 0x6d, 0x01, 0x66, 0x00,
        0x00, 0x01, 0x6d, 0x03, 0x74, 0x61, 0x62, 0x01, 0x70, 0x00, 0x01, 0x03,
        0x03, 0x02, 0x00, 0x00, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00,
        0x02, 0x09, 0x05, 0x01, 0x03, 0x00, 0x01, 0x01, 0x0a, 0x15, 0x02, 0x06,
        0x00, 0x20, 0x00, 0x12, 0x00, 0x0b, 0x0c, 0x00, 0x41, 0x00, 0xd2, 0x01,
        0x26, 0x00, 0x20, 0x00, 0x10, 0x01, 0x0b, 0x00, 0x14, 0x04, 0x6e, 0x61,
        0x6d, 0x65, 0x01, 0x07, 0x02, 0x00, 0x01, 0x66, 0x01, 0x01, 0x67, 0x04,
        0x04, 0x01, 0x00, 0x01, 0x74};
    const std::array<ValVariant, 1> Args{ValVariant(uint32_t(100000U))};
    const std::array<ValType, 1> ArgTypes{ValType(TypeCode::I32)};
    {
      Configure Conf;
      auto CalleeMod = compileToJIT(Conf, CalleeWasm);
      ASSERT_NE(CalleeMod, nullptr);
      auto CallerMod = compileToJIT(Conf, CallerWasm);
      ASSERT_NE(CallerMod, nullptr);

      Executor::Executor ExecEngine(Conf);
      Runtime::StoreManager Store;
      auto CalleeInstOrErr = ExecEngine.registerModule(Store, *CalleeMod, "m");
      ASSERT_TRUE(CalleeInstOrErr);
      auto CalleeInst = std::move(*CalleeInstOrErr);
      auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
      ASSERT_TRUE(CallerInstOrErr);
      auto CallerInst = std::move(*CallerInstOrErr);

      const auto *Run = CallerInst->findFuncExports("run");
      ASSERT_NE(Run, nullptr);
      ASSERT_TRUE(Run->isCompiledFunction());
      auto R = ExecEngine.invoke(Run, Args, ArgTypes);
      ASSERT_TRUE(R);
      ASSERT_EQ(R->size(), 1u);
      EXPECT_EQ((*R)[0].first.get<uint32_t>(), 42u);
    }
    // The lazy JIT resolves the imported callee through its own symbol cache.
    {
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(RunMode::LazyJIT);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.registerModule("m"sv, CalleeWasm));
      ASSERT_TRUE(VM.loadWasm(CallerWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto R = VM.execute("run"sv, Args, ArgTypes);
      ASSERT_TRUE(R);
      ASSERT_EQ(R->size(), 1u);
      EXPECT_EQ((*R)[0].first.get<uint32_t>(), 42u);
    }
  }

  // Two instances of one compiled module, called through call_ref, must each
  // read their own global.
  {
    // (module
    //   (type (;0;) (func (result i32)))
    //   (global $g (;0;) (mut i32) i32.const 0)
    //   (export "g" (global $g))
    //   (export "read" (func $read))
    //   (func $read (;0;) (type 0) (result i32)
    //     global.get $g
    //   )
    // )
    std::array<WasmEdge::Byte, 71> SharedWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x06, 0x06, 0x01, 0x7f, 0x01,
        0x41, 0x00, 0x0b, 0x07, 0x0c, 0x02, 0x01, 0x67, 0x03, 0x00, 0x04, 0x72,
        0x65, 0x61, 0x64, 0x00, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x23, 0x00,
        0x0b, 0x00, 0x14, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x07, 0x01, 0x00,
        0x04, 0x72, 0x65, 0x61, 0x64, 0x07, 0x04, 0x01, 0x00, 0x01, 0x67};
    // (module
    //   (type $t (;0;) (func (result i32)))
    //   (import "inst_a" "read" (func $ra (;0;) (type $t)))
    //   (import "inst_b" "read" (func $rb (;1;) (type $t)))
    //   (export "run" (func $run))
    //   (elem (;0;) declare func $ra $rb)
    //   (func $run (;2;) (type $t) (result i32)
    //     ref.func $ra
    //     call_ref $t
    //     i32.const 1000
    //     i32.mul
    //     ref.func $rb
    //     call_ref $t
    //     i32.add
    //   )
    // )
    std::array<WasmEdge::Byte, 115> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x02, 0x1d, 0x02, 0x06, 0x69, 0x6e, 0x73, 0x74, 0x5f,
        0x61, 0x04, 0x72, 0x65, 0x61, 0x64, 0x00, 0x00, 0x06, 0x69, 0x6e, 0x73,
        0x74, 0x5f, 0x62, 0x04, 0x72, 0x65, 0x61, 0x64, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x02, 0x09,
        0x06, 0x01, 0x03, 0x00, 0x02, 0x00, 0x01, 0x0a, 0x11, 0x01, 0x0f, 0x00,
        0xd2, 0x00, 0x14, 0x00, 0x41, 0xe8, 0x07, 0x6c, 0xd2, 0x01, 0x14, 0x00,
        0x6a, 0x0b, 0x00, 0x1b, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x0e, 0x03,
        0x00, 0x02, 0x72, 0x61, 0x01, 0x02, 0x72, 0x62, 0x02, 0x03, 0x72, 0x75,
        0x6e, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74};

    Configure Conf;

    auto SharedMod = compileToJIT(Conf, SharedWasm);
    ASSERT_NE(SharedMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    auto InstAOrErr = ExecEngine.registerModule(Store, *SharedMod, "inst_a");
    ASSERT_TRUE(InstAOrErr);
    auto InstA = std::move(*InstAOrErr);
    auto InstBOrErr = ExecEngine.registerModule(Store, *SharedMod, "inst_b");
    ASSERT_TRUE(InstBOrErr);
    auto InstB = std::move(*InstBOrErr);
    ASSERT_NE(InstA.get(), InstB.get())
        << "registering the same compiled module twice must produce two "
           "distinct instances";

    auto *GlobalA = InstA->findGlobalExports("g");
    ASSERT_NE(GlobalA, nullptr);
    GlobalA->setValue(ValVariant(uint32_t(111U)));
    auto *GlobalB = InstB->findGlobalExports("g");
    ASSERT_NE(GlobalB, nullptr);
    GlobalB->setValue(ValVariant(uint32_t(222U)));

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *Run = CallerInst->findFuncExports("run");
    ASSERT_NE(Run, nullptr);
    ASSERT_TRUE(Run->isCompiledFunction());
    auto R = ExecEngine.invoke(Run, {}, {});
    ASSERT_TRUE(R);
    ASSERT_EQ(R->size(), 1u);
    EXPECT_EQ((*R)[0].first.get<uint32_t>(), 111222u)
        << "the two instances of the identical compiled module did not keep "
           "their own global state apart";
  }

  // A host function called by a compiled cross-module callee must see the
  // callee's memory in its CallingFrame.
  {
    // (module
    //   (type $t (;0;) (func (result i32)))
    //   (import "host" "read0" (func $read0 (;0;) (type $t)))
    //   (memory (;0;) 1)
    //   (export "probe" (func $probe))
    //   (func $probe (;1;) (type $t) (result i32)
    //     call $read0
    //   )
    //   (data (;0;) (i32.const 0) "\22\22\22\00")
    // )
    std::array<WasmEdge::Byte, 101> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x02, 0x0e, 0x01, 0x04, 0x68, 0x6f, 0x73, 0x74, 0x05,
        0x72, 0x65, 0x61, 0x64, 0x30, 0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x05,
        0x03, 0x01, 0x00, 0x01, 0x07, 0x09, 0x01, 0x05, 0x70, 0x72, 0x6f, 0x62,
        0x65, 0x00, 0x01, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x10, 0x00, 0x0b, 0x0b,
        0x0a, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x04, 0x22, 0x22, 0x22, 0x00, 0x00,
        0x1c, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x0f, 0x02, 0x00, 0x05, 0x72,
        0x65, 0x61, 0x64, 0x30, 0x01, 0x05, 0x70, 0x72, 0x6f, 0x62, 0x65, 0x04,
        0x04, 0x01, 0x00, 0x01, 0x74};
    // (module
    //   (type $t (;0;) (func (result i32)))
    //   (import "callee" "probe" (func $probe (;0;) (type $t)))
    //   (memory (;0;) 1)
    //   (export "run" (func $run))
    //   (elem (;0;) declare func $probe)
    //   (func $run (;1;) (type $t) (result i32)
    //     ref.func $probe
    //     call_ref $t
    //   )
    //   (data (;0;) (i32.const 0) "\11\11\11\00")
    // )
    std::array<WasmEdge::Byte, 108> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x02, 0x10, 0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65,
        0x65, 0x05, 0x70, 0x72, 0x6f, 0x62, 0x65, 0x00, 0x00, 0x03, 0x02, 0x01,
        0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75,
        0x6e, 0x00, 0x01, 0x09, 0x05, 0x01, 0x03, 0x00, 0x01, 0x00, 0x0a, 0x08,
        0x01, 0x06, 0x00, 0xd2, 0x00, 0x14, 0x00, 0x0b, 0x0b, 0x0a, 0x01, 0x00,
        0x41, 0x00, 0x0b, 0x04, 0x11, 0x11, 0x11, 0x00, 0x00, 0x1a, 0x04, 0x6e,
        0x61, 0x6d, 0x65, 0x01, 0x0d, 0x02, 0x00, 0x05, 0x70, 0x72, 0x6f, 0x62,
        0x65, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74};

    Configure Conf;

    auto CalleeMod = compileToJIT(Conf, CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    CrossModuleHostModule HostMod;
    ASSERT_TRUE(ExecEngine.registerModule(Store, HostMod));

    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "callee");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *Run = CallerInst->findFuncExports("run");
    ASSERT_NE(Run, nullptr);
    ASSERT_TRUE(Run->isCompiledFunction());
    auto R = ExecEngine.invoke(Run, {}, {});
    ASSERT_TRUE(R);
    ASSERT_EQ(R->size(), 1u);
    EXPECT_EQ((*R)[0].first.get<uint32_t>(), 0x00222222U)
        << "the host function saw the caller's memory instead of the callee's";
  }

  // A cross-module struct.new_default must use the callee's type section, where
  // type 1 differs from the caller's, and be owned by the callee.
  {
    // (module
    //   (type $T (;0;) (struct (field i32)))
    //   (type $S (;1;)
    //     (struct (field $tag (mut i32)) (field $next (ref null $T))))
    //   (type $MkTy (;2;) (func (result (ref $S))))
    //   (export "make" (func $make))
    //   (func $make (;0;) (type $MkTy) (result (ref $S))
    //     struct.new_default $S
    //   )
    // )
    std::array<WasmEdge::Byte, 97> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x11, 0x03,
        0x5f, 0x01, 0x7f, 0x00, 0x5f, 0x02, 0x7f, 0x01, 0x63, 0x00, 0x00,
        0x60, 0x00, 0x01, 0x64, 0x01, 0x03, 0x02, 0x01, 0x02, 0x07, 0x08,
        0x01, 0x04, 0x6d, 0x61, 0x6b, 0x65, 0x00, 0x00, 0x0a, 0x07, 0x01,
        0x05, 0x00, 0xfb, 0x01, 0x01, 0x0b, 0x00, 0x2d, 0x04, 0x6e, 0x61,
        0x6d, 0x65, 0x01, 0x07, 0x01, 0x00, 0x04, 0x6d, 0x61, 0x6b, 0x65,
        0x04, 0x0d, 0x03, 0x00, 0x01, 0x54, 0x01, 0x01, 0x53, 0x02, 0x04,
        0x4d, 0x6b, 0x54, 0x79, 0x0a, 0x0e, 0x01, 0x01, 0x02, 0x00, 0x03,
        0x74, 0x61, 0x67, 0x01, 0x04, 0x6e, 0x65, 0x78, 0x74};
    // (module
    //   (type $AFiller (;0;) (func))
    //   (type $Collide (;1;) (struct (field (mut i32)) (field (mut i32))))
    //   (type $T_caller (;2;) (struct (field i32)))
    //   (type $S_caller (;3;)
    //     (struct (field (mut i32)) (field (ref null $T_caller))))
    //   (type $MkTy (;4;) (func (result (ref $S_caller))))
    //   (import "callee" "make" (func $make (;0;) (type $MkTy)))
    //   (table (;0;) 1 funcref)
    //   (export "run" (func $run))
    //   (elem (;0;) (i32.const 0) func $make)
    //   (func $run (;1;) (type $MkTy) (result (ref $S_caller))
    //     i32.const 0
    //     call_indirect (type $MkTy)
    //   )
    // )
    std::array<WasmEdge::Byte, 160> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1a, 0x05, 0x60,
        0x00, 0x00, 0x5f, 0x02, 0x7f, 0x01, 0x7f, 0x01, 0x5f, 0x01, 0x7f, 0x00,
        0x5f, 0x02, 0x7f, 0x01, 0x63, 0x02, 0x00, 0x60, 0x00, 0x01, 0x64, 0x03,
        0x02, 0x0f, 0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x04, 0x6d,
        0x61, 0x6b, 0x65, 0x00, 0x04, 0x03, 0x02, 0x01, 0x04, 0x04, 0x04, 0x01,
        0x70, 0x00, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01,
        0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x09, 0x01,
        0x07, 0x00, 0x41, 0x00, 0x11, 0x04, 0x00, 0x0b, 0x00, 0x42, 0x04, 0x6e,
        0x61, 0x6d, 0x65, 0x01, 0x0c, 0x02, 0x00, 0x04, 0x6d, 0x61, 0x6b, 0x65,
        0x01, 0x03, 0x72, 0x75, 0x6e, 0x04, 0x2d, 0x05, 0x00, 0x07, 0x41, 0x46,
        0x69, 0x6c, 0x6c, 0x65, 0x72, 0x01, 0x07, 0x43, 0x6f, 0x6c, 0x6c, 0x69,
        0x64, 0x65, 0x02, 0x08, 0x54, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x72,
        0x03, 0x08, 0x53, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x72, 0x04, 0x04,
        0x4d, 0x6b, 0x54, 0x79};

    Configure Conf;

    auto CalleeMod = compileToJIT(Conf, CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "callee");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *Run = CallerInst->findFuncExports("run");
    ASSERT_NE(Run, nullptr);
    ASSERT_TRUE(Run->isCompiledFunction());
    auto R = ExecEngine.invoke(Run, {}, {});
    ASSERT_TRUE(R);
    ASSERT_EQ(R->size(), 1u);

    const auto *Inst = (*R)[0]
                           .first.get<RefVariant>()
                           .getPtr<Runtime::Instance::StructInstance>();
    ASSERT_NE(Inst, nullptr);
    EXPECT_EQ(Inst->getModule(), CalleeInst.get())
        << "the struct created by the callee's struct.new_default is not "
           "owned by the callee module";
    EXPECT_NE(Inst->getModule(), CallerInst.get())
        << "the struct is owned by the caller instead of the callee";
    EXPECT_EQ(Inst->getField(0).get<uint32_t>(), 0u);
    EXPECT_TRUE(Inst->getField(1).get<RefVariant>().isNull())
        << "the default-initialized concrete reference field did not resolve "
           "to a null bottom type through the callee's own type section";
  }

  // A compiled throw must resolve its tag in the throwing module: tag 1 is $b1
  // in the callee but the caller's own $a1.
  {
    // (module
    //   (type $v (;0;) (func))
    //   (tag $b0 (;0;) (type $v))
    //   (tag $b1 (;1;) (type $v))
    //   (export "throw1" (func $throw1))
    //   (export "b1" (tag 1))
    //   (func $throw1 (;0;) (type $v)
    //     throw $b1
    //   )
    // )
    std::array<WasmEdge::Byte, 85> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01,
        0x60, 0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x0d, 0x05, 0x02, 0x00,
        0x00, 0x00, 0x00, 0x07, 0x0f, 0x02, 0x06, 0x74, 0x68, 0x72, 0x6f,
        0x77, 0x31, 0x00, 0x00, 0x02, 0x62, 0x31, 0x04, 0x01, 0x0a, 0x06,
        0x01, 0x04, 0x00, 0x08, 0x01, 0x0b, 0x00, 0x21, 0x04, 0x6e, 0x61,
        0x6d, 0x65, 0x01, 0x09, 0x01, 0x00, 0x06, 0x74, 0x68, 0x72, 0x6f,
        0x77, 0x31, 0x04, 0x04, 0x01, 0x00, 0x01, 0x76, 0x0b, 0x09, 0x02,
        0x00, 0x02, 0x62, 0x30, 0x01, 0x02, 0x62, 0x31};
    // (module
    //   (type $v (;0;) (func))
    //   (type (;1;) (func (result i32)))
    //   (import "callee" "b1" (tag $ib1 (;0;) (type $v)))
    //   (import "callee" "throw1" (func $throw1 (;0;) (type $v)))
    //   (tag $a1 (;1;) (type $v))
    //   (export "run" (func 1))
    //   (elem (;0;) declare func $throw1)
    //   (func (;1;) (type 1) (result i32)
    //     block $on_b1
    //       block $on_any
    //         try_table (catch $ib1 $on_b1) (catch_all $on_any) ;; label = @3
    //           ref.func $throw1
    //           call_ref $v
    //         end
    //         i32.const 0
    //         return
    //       end
    //       i32.const 2
    //       return
    //     end
    //     i32.const 1
    //   )
    // )
    std::array<WasmEdge::Byte, 164> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
        0x00, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x02, 0x1e, 0x02, 0x06, 0x63, 0x61,
        0x6c, 0x6c, 0x65, 0x65, 0x02, 0x62, 0x31, 0x04, 0x00, 0x00, 0x06, 0x63,
        0x61, 0x6c, 0x6c, 0x65, 0x65, 0x06, 0x74, 0x68, 0x72, 0x6f, 0x77, 0x31,
        0x00, 0x00, 0x03, 0x02, 0x01, 0x01, 0x0d, 0x03, 0x01, 0x00, 0x00, 0x07,
        0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01, 0x09, 0x05, 0x01, 0x03,
        0x00, 0x01, 0x00, 0x0a, 0x1f, 0x01, 0x1d, 0x00, 0x02, 0x40, 0x02, 0x40,
        0x1f, 0x40, 0x02, 0x00, 0x00, 0x01, 0x02, 0x00, 0xd2, 0x00, 0x14, 0x00,
        0x0b, 0x41, 0x00, 0x0f, 0x0b, 0x41, 0x02, 0x0f, 0x0b, 0x41, 0x01, 0x0b,
        0x00, 0x36, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x09, 0x01, 0x00, 0x06,
        0x74, 0x68, 0x72, 0x6f, 0x77, 0x31, 0x03, 0x12, 0x01, 0x01, 0x02, 0x00,
        0x05, 0x6f, 0x6e, 0x5f, 0x62, 0x31, 0x01, 0x06, 0x6f, 0x6e, 0x5f, 0x61,
        0x6e, 0x79, 0x04, 0x04, 0x01, 0x00, 0x01, 0x76, 0x0b, 0x0a, 0x02, 0x00,
        0x03, 0x69, 0x62, 0x31, 0x01, 0x02, 0x61, 0x31};

    Configure Conf;

    auto CalleeMod = compileToJIT(Conf, CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "callee");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *Run = CallerInst->findFuncExports("run");
    ASSERT_NE(Run, nullptr);
    ASSERT_TRUE(Run->isCompiledFunction());
    auto R = ExecEngine.invoke(Run, {}, {});
    ASSERT_TRUE(R);
    ASSERT_EQ(R->size(), 1u);
    EXPECT_EQ((*R)[0].first.get<uint32_t>(), 1u)
        << "the callee's throw did not resolve its tag in the callee's module";
  }

  // The callee's instructions must charge the same gas budget as the caller's,
  // so a limit one below the measured total must fail.
  {
    Configure Conf;
    Conf.getStatisticsConfigure().setCostMeasuring(true);

    auto CalleeMod = compileToJIT(Conf, CrossModuleCalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CrossModuleCallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    uint64_t FullCost = 0;
    {
      Statistics::Statistics Stat;
      Executor::Executor ExecEngine(Conf, &Stat);
      Runtime::StoreManager Store;

      auto CalleeInstOrErr =
          ExecEngine.registerModule(Store, *CalleeMod, "callee");
      ASSERT_TRUE(CalleeInstOrErr);
      auto CalleeInst = std::move(*CalleeInstOrErr);
      auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
      ASSERT_TRUE(CallerInstOrErr);
      auto CallerInst = std::move(*CallerInstOrErr);

      const auto *RunDirect = CallerInst->findFuncExports("run_direct");
      ASSERT_NE(RunDirect, nullptr);
      auto R = ExecEngine.invoke(RunDirect, {}, {});
      ASSERT_TRUE(R);
      ASSERT_EQ(R->size(), 1u);
      EXPECT_EQ((*R)[0].first.get<uint32_t>(), 1871u);

      FullCost = Stat.getTotalCost();
      EXPECT_GT(FullCost, 0u)
          << "gas metering did not run across the cross-module call";
    }

    // Executor::Executor() re-seeds the cost limit from its Configure, so set
    // the second run's limit here rather than on the Statistics constructor.
    Conf.getStatisticsConfigure().setCostLimit(FullCost - 1);
    {
      Statistics::Statistics Stat;
      Executor::Executor ExecEngine(Conf, &Stat);
      Runtime::StoreManager Store;

      auto CalleeInstOrErr =
          ExecEngine.registerModule(Store, *CalleeMod, "callee");
      ASSERT_TRUE(CalleeInstOrErr);
      auto CalleeInst = std::move(*CalleeInstOrErr);
      auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
      ASSERT_TRUE(CallerInstOrErr);
      auto CallerInst = std::move(*CallerInstOrErr);

      const auto *RunDirect = CallerInst->findFuncExports("run_direct");
      ASSERT_NE(RunDirect, nullptr);
      auto R = ExecEngine.invoke(RunDirect, {}, {});
      ASSERT_FALSE(R) << "a cost limit one below the measured cross-module "
                         "total should have been enforced";
      EXPECT_EQ(R.error(), ErrCode::Value::CostLimitExceeded);
    }
  }

  // Cross-module recursion shares one stack budget: 300 round trips exceed
  // 256 KiB though each hop fits.
  {
    // (module
    //   (type $t (;0;) (func (param i64) (result i64)))
    //   (table (;0;) 1 funcref)
    //   (export "tab" (table 0))
    //   (export "g" (func 0))
    //   (func (;0;) (type $t) (param i64) (result i64)
    //     local.get 0
    //     i32.const 0
    //     call_indirect (type $t)
    //   )
    // )
    std::array<WasmEdge::Byte, 65> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
        0x60, 0x01, 0x7e, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x04, 0x04,
        0x01, 0x70, 0x00, 0x01, 0x07, 0x0b, 0x02, 0x03, 0x74, 0x61, 0x62,
        0x01, 0x00, 0x01, 0x67, 0x00, 0x00, 0x0a, 0x0b, 0x01, 0x09, 0x00,
        0x20, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0b, 0x00, 0x0b, 0x04,
        0x6e, 0x61, 0x6d, 0x65, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74};
    // (module
    //   (type $t (;0;) (func (param i64) (result i64)))
    //   (import "callee" "g" (func $g (;0;) (type $t)))
    //   (import "callee" "tab" (table (;0;) 1 funcref))
    //   (export "f" (func $f))
    //   (elem (;0;) (i32.const 0) func $f)
    //   (func $f (;1;) (type $t) (param i64) (result i64)
    //     local.get 0
    //     i64.eqz
    //     if (result i64) ;; label = @1
    //       i64.const 0
    //     else
    //       local.get 0
    //       i64.const 1
    //       i64.sub
    //       call $g
    //       i64.const 1
    //       i64.add
    //     end
    //   )
    // )
    std::array<WasmEdge::Byte, 112> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
        0x01, 0x7e, 0x01, 0x7e, 0x02, 0x1b, 0x02, 0x06, 0x63, 0x61, 0x6c, 0x6c,
        0x65, 0x65, 0x01, 0x67, 0x00, 0x00, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65,
        0x65, 0x03, 0x74, 0x61, 0x62, 0x01, 0x70, 0x00, 0x01, 0x03, 0x02, 0x01,
        0x00, 0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x01, 0x09, 0x07, 0x01, 0x00,
        0x41, 0x00, 0x0b, 0x01, 0x01, 0x0a, 0x17, 0x01, 0x15, 0x00, 0x20, 0x00,
        0x50, 0x04, 0x7e, 0x42, 0x00, 0x05, 0x20, 0x00, 0x42, 0x01, 0x7d, 0x10,
        0x00, 0x42, 0x01, 0x7c, 0x0b, 0x0b, 0x00, 0x14, 0x04, 0x6e, 0x61, 0x6d,
        0x65, 0x01, 0x07, 0x02, 0x00, 0x01, 0x67, 0x01, 0x01, 0x66, 0x04, 0x04,
        0x01, 0x00, 0x01, 0x74};

    Configure Conf;
    Conf.getRuntimeConfigure().setMaxStackSize(UINT64_C(256) << 10);

    auto CalleeMod = compileToJIT(Conf, CalleeWasm);
    ASSERT_NE(CalleeMod, nullptr);
    auto CallerMod = compileToJIT(Conf, CallerWasm);
    ASSERT_NE(CallerMod, nullptr);

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "callee");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *F = CallerInst->findFuncExports("f");
    ASSERT_NE(F, nullptr);
    ASSERT_TRUE(F->isCompiledFunction());

    const std::array<ValType, 1> ArgTypes{ValType(TypeCode::I64)};
    const std::array<ValVariant, 1> ShallowArgs{ValVariant(UINT64_C(5))};
    auto Shallow = ExecEngine.invoke(F, ShallowArgs, ArgTypes);
    ASSERT_TRUE(Shallow);
    EXPECT_EQ((*Shallow)[0].first.get<uint64_t>(), UINT64_C(5));

    const std::array<ValVariant, 1> DeepArgs{ValVariant(UINT64_C(300))};
    auto Deep = ExecEngine.invoke(F, DeepArgs, ArgTypes);
    ASSERT_FALSE(Deep);
    EXPECT_EQ(Deep.error(), ErrCode::Value::CallStackExhausted);
  }

  // A cross-module interpreter stack trace must attribute each frame to its own
  // module, not to the top (callee) module.
  {
    // (module
    //   (type (;0;) (func (result i32)))
    //   (export "f" (func $f))
    //   (func $g (;0;) (type 0) (result i32)
    //     unreachable
    //   )
    //   (func $f (;1;) (type 0) (result i32)
    //     call $g
    //   )
    // )
    std::array<WasmEdge::Byte, 55> CalleeWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01,
        0x60, 0x00, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x00, 0x07, 0x05,
        0x01, 0x01, 0x66, 0x00, 0x01, 0x0a, 0x0a, 0x02, 0x03, 0x00, 0x00,
        0x0b, 0x04, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x0e, 0x04, 0x6e, 0x61,
        0x6d, 0x65, 0x01, 0x07, 0x02, 0x00, 0x01, 0x67, 0x01, 0x01, 0x66};
    // (module
    //   (type (;0;) (func (result i32)))
    //   (import "trapper2" "f" (func $f (;0;) (type 0)))
    //   (export "run" (func 1))
    //   (func (;1;) (type 0) (result i32)
    //     call $f
    //   )
    // )
    std::array<WasmEdge::Byte, 65> CallerWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01,
        0x60, 0x00, 0x01, 0x7f, 0x02, 0x0e, 0x01, 0x08, 0x74, 0x72, 0x61,
        0x70, 0x70, 0x65, 0x72, 0x32, 0x01, 0x66, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01,
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x0b, 0x04,
        0x6e, 0x61, 0x6d, 0x65, 0x01, 0x04, 0x01, 0x00, 0x01, 0x66};

    Configure Conf;

    // Parsed and validated without compiling, so both run interpreted.
    Loader::Loader LoaderEngine(Conf);
    Validator::Validator ValidatorEngine(Conf);
    auto CalleeModOrErr = LoaderEngine.parseModule(CalleeWasm);
    ASSERT_TRUE(CalleeModOrErr);
    std::shared_ptr<AST::Module> CalleeMod{std::move(*CalleeModOrErr)};
    ASSERT_TRUE(ValidatorEngine.validate(*CalleeMod));
    auto CallerModOrErr = LoaderEngine.parseModule(CallerWasm);
    ASSERT_TRUE(CallerModOrErr);
    std::shared_ptr<AST::Module> CallerMod{std::move(*CallerModOrErr)};
    ASSERT_TRUE(ValidatorEngine.validate(*CallerMod));

    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;

    auto CalleeInstOrErr =
        ExecEngine.registerModule(Store, *CalleeMod, "trapper2");
    ASSERT_TRUE(CalleeInstOrErr);
    auto CalleeInst = std::move(*CalleeInstOrErr);

    auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
    ASSERT_TRUE(CallerInstOrErr);
    auto CallerInst = std::move(*CallerInstOrErr);

    const auto *Run = CallerInst->findFuncExports("run");
    ASSERT_NE(Run, nullptr);

    auto R = ExecEngine.invoke(Run, {}, {});
    ASSERT_FALSE(R);

    auto Trace = Executor::Executor::getRecordedStackTrace();
    bool SawCaller = false;
    bool SawCallee = false;
    for (const auto &E : Trace) {
      if (E.Module == CallerInst.get()) {
        SawCaller = true;
      }
      if (E.Module == CalleeInst.get()) {
        SawCallee = true;
      }
    }
    EXPECT_TRUE(SawCaller)
        << "cross-module interpreter frame was not attributed "
           "to the caller module";
    EXPECT_TRUE(SawCallee);
  }
}

// A trap in a frameless cross-module compiled callee must be attributed to the
// callee's module.
TEST(LLVMRegressionTest, CrossModuleFramelessTrapAttribution) {
  // (module
  //   (type (;0;) (func (result i32)))
  //   (export "boom" (func 0))
  //   (func (;0;) (type 0) (result i32)
  //     unreachable
  //   )
  // )
  std::array<WasmEdge::Byte, 36> CalleeWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x08, 0x01, 0x04, 0x62,
      0x6f, 0x6f, 0x6d, 0x00, 0x00, 0x0a, 0x05, 0x01, 0x03, 0x00, 0x00, 0x0b};
  // (module
  //   (type $t (;0;) (func (result i32)))
  //   (import "trapper" "boom" (func $boom (;0;) (type $t)))
  //   (table (;0;) 1 funcref)
  //   (export "run" (func 1))
  //   (elem (;0;) (i32.const 0) func $boom)
  //   (func (;1;) (type $t) (result i32)
  //     i32.const 0
  //     call_indirect (type $t)
  //   )
  // )
  std::array<WasmEdge::Byte, 94> CallerWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7f, 0x02, 0x10, 0x01, 0x07, 0x74, 0x72, 0x61, 0x70, 0x70,
      0x65, 0x72, 0x04, 0x62, 0x6f, 0x6f, 0x6d, 0x00, 0x00, 0x03, 0x02, 0x01,
      0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72,
      0x75, 0x6e, 0x00, 0x01, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01,
      0x00, 0x0a, 0x09, 0x01, 0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0b,
      0x00, 0x14, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x07, 0x01, 0x00, 0x04,
      0x62, 0x6f, 0x6f, 0x6d, 0x04, 0x04, 0x01, 0x00, 0x01, 0x74};

  Configure Conf;

  auto CalleeMod = compileToJIT(Conf, CalleeWasm);
  ASSERT_NE(CalleeMod, nullptr);
  auto CallerMod = compileToJIT(Conf, CallerWasm);
  ASSERT_NE(CallerMod, nullptr);

  Executor::Executor ExecEngine(Conf);
  Runtime::StoreManager Store;

  auto CalleeInstOrErr =
      ExecEngine.registerModule(Store, *CalleeMod, "trapper");
  ASSERT_TRUE(CalleeInstOrErr);
  auto CalleeInst = std::move(*CalleeInstOrErr);
  const auto *Boom = CalleeInst->findFuncExports("boom");
  ASSERT_NE(Boom, nullptr);
  ASSERT_TRUE(Boom->isCompiledFunction());

  auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
  ASSERT_TRUE(CallerInstOrErr);
  auto CallerInst = std::move(*CallerInstOrErr);

  const auto *Run = CallerInst->findFuncExports("run");
  ASSERT_NE(Run, nullptr);
  ASSERT_TRUE(Run->isCompiledFunction());

  auto R = ExecEngine.invoke(Run, {}, {});
  ASSERT_FALSE(R);

  auto Trace = Executor::Executor::getRecordedStackTrace();
  if (Trace.empty()) {
    // Walking a compiled frame needs unwind information that the generated
    // code registers only on some platforms.
    GTEST_SKIP() << "no compiled frame was walkable on this platform";
  }
  bool SawCallee = false;
  for (const auto &E : Trace) {
    if (E.Module == CalleeInst.get()) {
      SawCallee = true;
    }
  }
  EXPECT_TRUE(SawCallee)
      << "frameless cross-module trap was not attributed to the callee module";
}

TEST(LLVMRegressionTest, TmpValuesLoopKeepsNativeStackFlat) {
  // Temporaries of runtime calls in a loop must not grow the native stack per
  // iteration (issue #4636); calls to the interpreted callee take the fallback.
  // (module
  //   (func (export "one") (result i32) (i32.const 1)))
  std::array<WasmEdge::Byte, 36> CalleeWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, 0x6f,
      0x6e, 0x65, 0x00, 0x00, 0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x01, 0x0b};

  // (module
  //   (type $s (struct (field (mut i32)) (field (mut i64))))
  //   (type $a (array (mut i32)))
  //   (type $v (func (result i32)))
  //   (import "callee" "one" (func $one (type $v)))
  //   (table 1 funcref) (elem (i32.const 0) func $one) (elem declare func $one)
  //   (tag $e (param i32))
  //   (func (export "run") (param $n i32) (result i32)
  //     (local $i i32) (local $sum i32)
  //     (local $o (ref null $s)) (local $arr (ref null $a))
  //     (loop $l
  //       (local.set $o (struct.new $s (i32.const 0) (i64.const 0)))
  //       (struct.set $s 0 (local.get $o) (i32.const 1))
  //       (local.set $sum (i32.add (local.get $sum)
  //         (struct.get $s 0 (local.get $o))))
  //       (local.set $arr (array.new_fixed $a 2 (i32.const 0) (i32.const 0)))
  //       (array.set $a (local.get $arr) (i32.const 0) (i32.const 1))
  //       (array.fill $a (local.get $arr) (i32.const 1) (i32.const 1)
  //         (i32.const 1))
  //       (local.set $sum (i32.add (local.get $sum)
  //         (array.get $a (local.get $arr) (i32.const 1))))
  //       (drop (array.new $a (i32.const 0) (i32.const 1)))
  //       (local.set $sum (i32.add (local.get $sum)
  //         (block $h (result i32)
  //           (try_table (catch $e $h) (throw $e (i32.const 1)))
  //           (i32.const 0))))
  //       (local.set $sum (i32.add (local.get $sum)
  //         (call_indirect (type $v) (i32.const 0))))
  //       (local.set $sum (i32.add (local.get $sum)
  //         (call_ref $v (ref.func $one))))
  //       (br_if $l (i32.lt_u
  //         (local.tee $i (i32.add (local.get $i) (i32.const 1)))
  //         (local.get $n))))
  //     (local.get $sum)))
  std::array<WasmEdge::Byte, 237> CallerWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x17, 0x05, 0x5f,
      0x02, 0x7f, 0x01, 0x7e, 0x01, 0x5e, 0x7f, 0x01, 0x60, 0x00, 0x01, 0x7f,
      0x60, 0x01, 0x7f, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x02, 0x0e, 0x01,
      0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x03, 0x6f, 0x6e, 0x65, 0x00,
      0x02, 0x03, 0x02, 0x01, 0x04, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x0d,
      0x03, 0x01, 0x00, 0x03, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00,
      0x01, 0x09, 0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x03, 0x00,
      0x01, 0x00, 0x0a, 0x94, 0x01, 0x01, 0x91, 0x01, 0x03, 0x02, 0x7f, 0x01,
      0x63, 0x00, 0x01, 0x63, 0x01, 0x03, 0x40, 0x41, 0x00, 0x42, 0x00, 0xfb,
      0x00, 0x00, 0x21, 0x03, 0x20, 0x03, 0x41, 0x01, 0xfb, 0x05, 0x00, 0x00,
      0x20, 0x02, 0x20, 0x03, 0xfb, 0x02, 0x00, 0x00, 0x6a, 0x21, 0x02, 0x41,
      0x00, 0x41, 0x00, 0xfb, 0x08, 0x01, 0x02, 0x21, 0x04, 0x20, 0x04, 0x41,
      0x00, 0x41, 0x01, 0xfb, 0x0e, 0x01, 0x20, 0x04, 0x41, 0x01, 0x41, 0x01,
      0x41, 0x01, 0xfb, 0x10, 0x01, 0x20, 0x02, 0x20, 0x04, 0x41, 0x01, 0xfb,
      0x0b, 0x01, 0x6a, 0x21, 0x02, 0x41, 0x00, 0x41, 0x01, 0xfb, 0x06, 0x01,
      0x1a, 0x20, 0x02, 0x02, 0x7f, 0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x41,
      0x01, 0x08, 0x00, 0x0b, 0x41, 0x00, 0x0b, 0x6a, 0x21, 0x02, 0x20, 0x02,
      0x41, 0x00, 0x11, 0x02, 0x00, 0x6a, 0x21, 0x02, 0x20, 0x02, 0xd2, 0x00,
      0x14, 0x02, 0x6a, 0x21, 0x02, 0x20, 0x01, 0x41, 0x01, 0x6a, 0x22, 0x01,
      0x20, 0x00, 0x49, 0x0d, 0x00, 0x0b, 0x20, 0x02, 0x0b};

  Configure Conf;
  // The callee is parsed and validated without compiling, so it runs
  // interpreted.
  Loader::Loader LoaderEngine(Conf);
  Validator::Validator ValidatorEngine(Conf);
  auto CalleeModOrErr = LoaderEngine.parseModule(CalleeWasm);
  ASSERT_TRUE(CalleeModOrErr);
  std::shared_ptr<AST::Module> CalleeMod{std::move(*CalleeModOrErr)};
  ASSERT_TRUE(ValidatorEngine.validate(*CalleeMod));
  auto CallerMod = compileToJIT(Conf, CallerWasm);
  ASSERT_NE(CallerMod, nullptr);

  Executor::Executor ExecEngine(Conf);
  Runtime::StoreManager Store;
  auto CalleeInstOrErr = ExecEngine.registerModule(Store, *CalleeMod, "callee");
  ASSERT_TRUE(CalleeInstOrErr);
  auto CalleeInst = std::move(*CalleeInstOrErr);
  auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
  ASSERT_TRUE(CallerInstOrErr);
  auto CallerInst = std::move(*CallerInstOrErr);

  const auto *Run = CallerInst->findFuncExports("run");
  ASSERT_NE(Run, nullptr);
  ASSERT_TRUE(Run->isCompiledFunction());

  // A leak of 240 bytes per iteration would need 24 MB of stack.
  const std::array<ValVariant, 1> Args{ValVariant(uint32_t(100000U))};
  const std::array<ValType, 1> ArgTypes{ValType(TypeCode::I32)};
  auto R = ExecEngine.invoke(Run, Args, ArgTypes);
  ASSERT_TRUE(R);
  ASSERT_EQ(R->size(), 1u);
  EXPECT_EQ((*R)[0].first.get<uint32_t>(), 500000u);
}

TEST(LLVMRegressionTest, MultiValueTailCall) {
  // Test multi-value tail calls.
  //
  //   1. Tail calls and ordinary calls return nine values of each type.
  //   2. Indirect and reference calls preserve all three traps.
  //   3. Calls to compiled and interpreted imports return nine values.

  // (module
  //   (type $t
  //     (func (param i32)
  //       (result i64 i64 i64 i64 i64 i64 i64 i64 i64)))
  //   (table 2 funcref)
  //   (elem (i32.const 0) func $indirect)
  //   (elem declare func $ref)
  //   (func $base (type $t)
  //     (i64.const 1)
  //     (i64.const 2)
  //     (i64.const 3)
  //     (i64.const 4)
  //     (i64.const 5)
  //     (i64.const 6)
  //     (i64.const 7)
  //     (i64.const 8)
  //     (i64.const 9))
  //   (func $direct (export "tail_direct") (type $t)
  //     (if
  //       (result i64 i64 i64 i64 i64 i64 i64 i64 i64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call $direct (i32.sub (local.get 0) (i32.const 1))))))
  //   (func $indirect (export "tail_indirect") (type $t)
  //     (if
  //       (result i64 i64 i64 i64 i64 i64 i64 i64 i64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_indirect (type $t)
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (i32.const 0)))))
  //   (func $ref (export "tail_ref") (type $t)
  //     (if
  //       (result i64 i64 i64 i64 i64 i64 i64 i64 i64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_ref $t
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (ref.func $ref)))))
  //   (func (export "run_direct") (type $t)
  //     (call $direct (local.get 0))
  //     drop
  //     (i64.const 99))
  //   (func (export "run_indirect") (type $t)
  //     (call_indirect (type $t) (local.get 0) (i32.const 0))
  //     drop
  //     (i64.const 99))
  //   (func (export "run_ref") (type $t)
  //     (call_ref $t (local.get 0) (ref.func $ref))
  //     drop
  //     (i64.const 99))
  //   (func (export "null_indirect") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 1)))
  //   (func (export "oob") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 2)))
  //   (func (export "null_ref") (type $t)
  //     (return_call_ref $t (local.get 0) (ref.null $t))))
  const std::array<Byte, 388> MultiValueI64Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1a, 0x02, 0x60,
      0x01, 0x7f, 0x09, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e,
      0x60, 0x00, 0x09, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e,
      0x03, 0x0b, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x02, 0x07, 0x71, 0x09, 0x0b, 0x74,
      0x61, 0x69, 0x6c, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x01,
      0x0d, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x02, 0x08, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x72, 0x65,
      0x66, 0x00, 0x03, 0x0a, 0x72, 0x75, 0x6e, 0x5f, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x04, 0x0c, 0x72, 0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x05, 0x07, 0x72, 0x75, 0x6e, 0x5f,
      0x72, 0x65, 0x66, 0x00, 0x06, 0x0d, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x69,
      0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x07, 0x03, 0x6f, 0x6f,
      0x62, 0x00, 0x08, 0x08, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x72, 0x65, 0x66,
      0x00, 0x09, 0x09, 0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x02, 0x03,
      0x00, 0x01, 0x03, 0x0a, 0x9d, 0x01, 0x0a, 0x14, 0x00, 0x42, 0x01, 0x42,
      0x02, 0x42, 0x03, 0x42, 0x04, 0x42, 0x05, 0x42, 0x06, 0x42, 0x07, 0x42,
      0x08, 0x42, 0x09, 0x0b, 0x14, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20,
      0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x12, 0x01, 0x0b,
      0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00, 0x10, 0x00,
      0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x00, 0x13, 0x00, 0x00, 0x0b,
      0x0b, 0x16, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00, 0x10, 0x00,
      0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2, 0x03, 0x15, 0x00, 0x0b, 0x0b,
      0x0a, 0x00, 0x20, 0x00, 0x10, 0x01, 0x1a, 0x42, 0xe3, 0x00, 0x0b, 0x0d,
      0x00, 0x20, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x1a, 0x42, 0xe3, 0x00,
      0x0b, 0x0c, 0x00, 0x20, 0x00, 0xd2, 0x03, 0x14, 0x00, 0x1a, 0x42, 0xe3,
      0x00, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x01, 0x13, 0x00, 0x00, 0x0b,
      0x09, 0x00, 0x20, 0x00, 0x41, 0x02, 0x13, 0x00, 0x00, 0x0b, 0x08, 0x00,
      0x20, 0x00, 0xd0, 0x00, 0x15, 0x00, 0x0b, 0x00, 0x2b, 0x04, 0x6e, 0x61,
      0x6d, 0x65, 0x01, 0x1e, 0x04, 0x00, 0x04, 0x62, 0x61, 0x73, 0x65, 0x01,
      0x06, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x02, 0x08, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x03, 0x03, 0x72, 0x65, 0x66, 0x04, 0x04,
      0x01, 0x00, 0x01, 0x74};

  // (module
  //   (type $t
  //     (func (param i32)
  //       (result f64 f64 f64 f64 f64 f64 f64 f64 f64)))
  //   (table 2 funcref)
  //   (elem (i32.const 0) func $indirect)
  //   (elem declare func $ref)
  //   (func $base (type $t)
  //     (f64.const 1)
  //     (f64.const 2)
  //     (f64.const 3)
  //     (f64.const 4)
  //     (f64.const 5)
  //     (f64.const 6)
  //     (f64.const 7)
  //     (f64.const 8)
  //     (f64.const 9))
  //   (func $direct (export "tail_direct") (type $t)
  //     (if
  //       (result f64 f64 f64 f64 f64 f64 f64 f64 f64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call $direct (i32.sub (local.get 0) (i32.const 1))))))
  //   (func $indirect (export "tail_indirect") (type $t)
  //     (if
  //       (result f64 f64 f64 f64 f64 f64 f64 f64 f64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_indirect (type $t)
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (i32.const 0)))))
  //   (func $ref (export "tail_ref") (type $t)
  //     (if
  //       (result f64 f64 f64 f64 f64 f64 f64 f64 f64)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_ref $t
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (ref.func $ref)))))
  //   (func (export "run_direct") (type $t)
  //     (call $direct (local.get 0))
  //     drop
  //     (f64.const 99))
  //   (func (export "run_indirect") (type $t)
  //     (call_indirect (type $t) (local.get 0) (i32.const 0))
  //     drop
  //     (f64.const 99))
  //   (func (export "run_ref") (type $t)
  //     (call_ref $t (local.get 0) (ref.func $ref))
  //     drop
  //     (f64.const 99))
  //   (func (export "null_indirect") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 1)))
  //   (func (export "oob") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 2)))
  //   (func (export "null_ref") (type $t)
  //     (return_call_ref $t (local.get 0) (ref.null $t))))
  const std::array<Byte, 469> MultiValueF64Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1a, 0x02, 0x60,
      0x01, 0x7f, 0x09, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c,
      0x60, 0x00, 0x09, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c, 0x7c,
      0x03, 0x0b, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x02, 0x07, 0x71, 0x09, 0x0b, 0x74,
      0x61, 0x69, 0x6c, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x01,
      0x0d, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x02, 0x08, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x72, 0x65,
      0x66, 0x00, 0x03, 0x0a, 0x72, 0x75, 0x6e, 0x5f, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x04, 0x0c, 0x72, 0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x05, 0x07, 0x72, 0x75, 0x6e, 0x5f,
      0x72, 0x65, 0x66, 0x00, 0x06, 0x0d, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x69,
      0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x07, 0x03, 0x6f, 0x6f,
      0x62, 0x00, 0x08, 0x08, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x72, 0x65, 0x66,
      0x00, 0x09, 0x09, 0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x02, 0x03,
      0x00, 0x01, 0x03, 0x0a, 0xee, 0x01, 0x0a, 0x53, 0x00, 0x44, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x40, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x40,
      0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, 0x44, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x14, 0x40, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x18, 0x40, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x40,
      0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x40, 0x44, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x22, 0x40, 0x0b, 0x14, 0x00, 0x20, 0x00, 0x45,
      0x04, 0x01, 0x20, 0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b,
      0x12, 0x01, 0x0b, 0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20,
      0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x00, 0x13,
      0x00, 0x00, 0x0b, 0x0b, 0x16, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20,
      0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2, 0x03, 0x15,
      0x00, 0x0b, 0x0b, 0x10, 0x00, 0x20, 0x00, 0x10, 0x01, 0x1a, 0x44, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xc0, 0x58, 0x40, 0x0b, 0x13, 0x00, 0x20, 0x00,
      0x41, 0x00, 0x11, 0x00, 0x00, 0x1a, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00,
      0xc0, 0x58, 0x40, 0x0b, 0x12, 0x00, 0x20, 0x00, 0xd2, 0x03, 0x14, 0x00,
      0x1a, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x58, 0x40, 0x0b, 0x09,
      0x00, 0x20, 0x00, 0x41, 0x01, 0x13, 0x00, 0x00, 0x0b, 0x09, 0x00, 0x20,
      0x00, 0x41, 0x02, 0x13, 0x00, 0x00, 0x0b, 0x08, 0x00, 0x20, 0x00, 0xd0,
      0x00, 0x15, 0x00, 0x0b, 0x00, 0x2b, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01,
      0x1e, 0x04, 0x00, 0x04, 0x62, 0x61, 0x73, 0x65, 0x01, 0x06, 0x64, 0x69,
      0x72, 0x65, 0x63, 0x74, 0x02, 0x08, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x03, 0x03, 0x72, 0x65, 0x66, 0x04, 0x04, 0x01, 0x00, 0x01,
      0x74};

  // (module
  //   (type $t
  //     (func (param i32)
  //       (result v128 v128 v128 v128 v128 v128 v128 v128 v128)))
  //   (table 2 funcref)
  //   (elem (i32.const 0) func $indirect)
  //   (elem declare func $ref)
  //   (func $base (type $t)
  //     (v128.const i64x2 1 0)
  //     (v128.const i64x2 2 0)
  //     (v128.const i64x2 3 0)
  //     (v128.const i64x2 4 0)
  //     (v128.const i64x2 5 0)
  //     (v128.const i64x2 6 0)
  //     (v128.const i64x2 7 0)
  //     (v128.const i64x2 8 0)
  //     (v128.const i64x2 9 0))
  //   (func $direct (export "tail_direct") (type $t)
  //     (if
  //       (result v128 v128 v128 v128 v128 v128 v128 v128 v128)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call $direct (i32.sub (local.get 0) (i32.const 1))))))
  //   (func $indirect (export "tail_indirect") (type $t)
  //     (if
  //       (result v128 v128 v128 v128 v128 v128 v128 v128 v128)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_indirect (type $t)
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (i32.const 0)))))
  //   (func $ref (export "tail_ref") (type $t)
  //     (if
  //       (result v128 v128 v128 v128 v128 v128 v128 v128 v128)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_ref $t
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (ref.func $ref)))))
  //   (func (export "run_direct") (type $t)
  //     (call $direct (local.get 0))
  //     drop
  //     (v128.const i64x2 99 0))
  //   (func (export "run_indirect") (type $t)
  //     (call_indirect (type $t) (local.get 0) (i32.const 0))
  //     drop
  //     (v128.const i64x2 99 0))
  //   (func (export "run_ref") (type $t)
  //     (call_ref $t (local.get 0) (ref.func $ref))
  //     drop
  //     (v128.const i64x2 99 0))
  //   (func (export "null_indirect") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 1)))
  //   (func (export "oob") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 2)))
  //   (func (export "null_ref") (type $t)
  //     (return_call_ref $t (local.get 0) (ref.null $t))))
  const std::array<Byte, 578> MultiValueV128Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1a, 0x02, 0x60,
      0x01, 0x7f, 0x09, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b,
      0x60, 0x00, 0x09, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b, 0x7b,
      0x03, 0x0b, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x02, 0x07, 0x71, 0x09, 0x0b, 0x74,
      0x61, 0x69, 0x6c, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x01,
      0x0d, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x02, 0x08, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x72, 0x65,
      0x66, 0x00, 0x03, 0x0a, 0x72, 0x75, 0x6e, 0x5f, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x04, 0x0c, 0x72, 0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x05, 0x07, 0x72, 0x75, 0x6e, 0x5f,
      0x72, 0x65, 0x66, 0x00, 0x06, 0x0d, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x69,
      0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x07, 0x03, 0x6f, 0x6f,
      0x62, 0x00, 0x08, 0x08, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x72, 0x65, 0x66,
      0x00, 0x09, 0x09, 0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x02, 0x03,
      0x00, 0x01, 0x03, 0x0a, 0xdb, 0x02, 0x0a, 0xa4, 0x01, 0x00, 0xfd, 0x0c,
      0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c,
      0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c,
      0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c,
      0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x0c,
      0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x0b, 0x14, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01,
      0x20, 0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x12, 0x01,
      0x0b, 0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00, 0x10,
      0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x00, 0x13, 0x00, 0x00,
      0x0b, 0x0b, 0x16, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00, 0x10,
      0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2, 0x03, 0x15, 0x00, 0x0b,
      0x0b, 0x19, 0x00, 0x20, 0x00, 0x10, 0x01, 0x1a, 0xfd, 0x0c, 0x63, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x0b, 0x1c, 0x00, 0x20, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00,
      0x1a, 0xfd, 0x0c, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x1b, 0x00, 0x20, 0x00,
      0xd2, 0x03, 0x14, 0x00, 0x1a, 0xfd, 0x0c, 0x63, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b,
      0x09, 0x00, 0x20, 0x00, 0x41, 0x01, 0x13, 0x00, 0x00, 0x0b, 0x09, 0x00,
      0x20, 0x00, 0x41, 0x02, 0x13, 0x00, 0x00, 0x0b, 0x08, 0x00, 0x20, 0x00,
      0xd0, 0x00, 0x15, 0x00, 0x0b, 0x00, 0x2b, 0x04, 0x6e, 0x61, 0x6d, 0x65,
      0x01, 0x1e, 0x04, 0x00, 0x04, 0x62, 0x61, 0x73, 0x65, 0x01, 0x06, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x02, 0x08, 0x69, 0x6e, 0x64, 0x69, 0x72,
      0x65, 0x63, 0x74, 0x03, 0x03, 0x72, 0x65, 0x66, 0x04, 0x04, 0x01, 0x00,
      0x01, 0x74};

  // (module
  //   (type $t
  //     (func (param i32)
  //       (result funcref funcref funcref funcref funcref
  //               funcref funcref funcref funcref)))
  //   (table 2 funcref)
  //   (elem (i32.const 0) func $indirect)
  //   (elem declare func $base $direct $ref)
  //   (func $base (type $t)
  //     (ref.func $base)
  //     (ref.func $direct)
  //     (ref.func $ref)
  //     (ref.func $base)
  //     (ref.func $direct)
  //     (ref.func $ref)
  //     (ref.func $base)
  //     (ref.func $direct)
  //     (ref.func $ref))
  //   (func $direct (export "tail_direct") (type $t)
  //     (if
  //       (result funcref funcref funcref funcref funcref
  //               funcref funcref funcref funcref)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call $direct (i32.sub (local.get 0) (i32.const 1))))))
  //   (func $indirect (export "tail_indirect") (type $t)
  //     (if
  //       (result funcref funcref funcref funcref funcref
  //               funcref funcref funcref funcref)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_indirect (type $t)
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (i32.const 0)))))
  //   (func $ref (export "tail_ref") (type $t)
  //     (if
  //       (result funcref funcref funcref funcref funcref
  //               funcref funcref funcref funcref)
  //       (i32.eqz (local.get 0))
  //       (then (call $base (local.get 0)))
  //       (else
  //         (return_call_ref $t
  //           (i32.sub (local.get 0) (i32.const 1))
  //           (ref.func $ref)))))
  //   (func (export "run_direct") (type $t)
  //     (call $direct (local.get 0))
  //     drop
  //     (ref.null func))
  //   (func (export "run_indirect") (type $t)
  //     (call_indirect (type $t) (local.get 0) (i32.const 0))
  //     drop
  //     (ref.null func))
  //   (func (export "run_ref") (type $t)
  //     (call_ref $t (local.get 0) (ref.func $ref))
  //     drop
  //     (ref.null func))
  //   (func (export "null_indirect") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 1)))
  //   (func (export "oob") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 2)))
  //   (func (export "null_ref") (type $t)
  //     (return_call_ref $t (local.get 0) (ref.null $t))))
  const std::array<Byte, 387> MultiValueFuncRefWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1a, 0x02, 0x60,
      0x01, 0x7f, 0x09, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70,
      0x60, 0x00, 0x09, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70, 0x70,
      0x03, 0x0b, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x02, 0x07, 0x71, 0x09, 0x0b, 0x74,
      0x61, 0x69, 0x6c, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x01,
      0x0d, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x02, 0x08, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x72, 0x65,
      0x66, 0x00, 0x03, 0x0a, 0x72, 0x75, 0x6e, 0x5f, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x04, 0x0c, 0x72, 0x75, 0x6e, 0x5f, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x05, 0x07, 0x72, 0x75, 0x6e, 0x5f,
      0x72, 0x65, 0x66, 0x00, 0x06, 0x0d, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x69,
      0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x07, 0x03, 0x6f, 0x6f,
      0x62, 0x00, 0x08, 0x08, 0x6e, 0x75, 0x6c, 0x6c, 0x5f, 0x72, 0x65, 0x66,
      0x00, 0x09, 0x09, 0x0d, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x02, 0x03,
      0x00, 0x03, 0x00, 0x01, 0x03, 0x0a, 0x9a, 0x01, 0x0a, 0x14, 0x00, 0xd2,
      0x00, 0xd2, 0x01, 0xd2, 0x03, 0xd2, 0x00, 0xd2, 0x01, 0xd2, 0x03, 0xd2,
      0x00, 0xd2, 0x01, 0xd2, 0x03, 0x0b, 0x14, 0x00, 0x20, 0x00, 0x45, 0x04,
      0x01, 0x20, 0x00, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x12,
      0x01, 0x0b, 0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00,
      0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x41, 0x00, 0x13, 0x00,
      0x00, 0x0b, 0x0b, 0x16, 0x00, 0x20, 0x00, 0x45, 0x04, 0x01, 0x20, 0x00,
      0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2, 0x03, 0x15, 0x00,
      0x0b, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x10, 0x01, 0x1a, 0xd0, 0x70, 0x0b,
      0x0c, 0x00, 0x20, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x1a, 0xd0, 0x70,
      0x0b, 0x0b, 0x00, 0x20, 0x00, 0xd2, 0x03, 0x14, 0x00, 0x1a, 0xd0, 0x70,
      0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x01, 0x13, 0x00, 0x00, 0x0b, 0x09,
      0x00, 0x20, 0x00, 0x41, 0x02, 0x13, 0x00, 0x00, 0x0b, 0x08, 0x00, 0x20,
      0x00, 0xd0, 0x00, 0x15, 0x00, 0x0b, 0x00, 0x2b, 0x04, 0x6e, 0x61, 0x6d,
      0x65, 0x01, 0x1e, 0x04, 0x00, 0x04, 0x62, 0x61, 0x73, 0x65, 0x01, 0x06,
      0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x02, 0x08, 0x69, 0x6e, 0x64, 0x69,
      0x72, 0x65, 0x63, 0x74, 0x03, 0x03, 0x72, 0x65, 0x66, 0x04, 0x04, 0x01,
      0x00, 0x01, 0x74};

  // (module
  //   (type $t
  //     (func (param i32)
  //       (result i64 i64 i64 i64 i64 i64 i64 i64 i64)))
  //   (import "callee" "tail_direct" (func $tail (type $t)))
  //   (table 1 funcref)
  //   (elem (i32.const 0) func $tail)
  //   (elem declare func $tail)
  //   (func (export "call") (type $t)
  //     (call $tail (local.get 0)))
  //   (func (export "return_call") (type $t)
  //     (return_call $tail (local.get 0)))
  //   (func (export "call_indirect") (type $t)
  //     (call_indirect (type $t) (local.get 0) (i32.const 0)))
  //   (func (export "return_call_indirect") (type $t)
  //     (return_call_indirect (type $t)
  //       (local.get 0)
  //       (i32.const 0)))
  //   (func (export "call_ref") (type $t)
  //     (call_ref $t (local.get 0) (ref.func $tail)))
  //   (func (export "return_call_ref") (type $t)
  //     (return_call_ref $t (local.get 0) (ref.func $tail))))
  const std::array<Byte, 245> MultiValueImportedWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0e, 0x01, 0x60,
      0x01, 0x7f, 0x09, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e, 0x7e,
      0x02, 0x16, 0x01, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x0b, 0x74,
      0x61, 0x69, 0x6c, 0x5f, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x00,
      0x03, 0x07, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x01,
      0x70, 0x00, 0x01, 0x07, 0x5a, 0x06, 0x04, 0x63, 0x61, 0x6c, 0x6c, 0x00,
      0x01, 0x0b, 0x72, 0x65, 0x74, 0x75, 0x72, 0x6e, 0x5f, 0x63, 0x61, 0x6c,
      0x6c, 0x00, 0x02, 0x0d, 0x63, 0x61, 0x6c, 0x6c, 0x5f, 0x69, 0x6e, 0x64,
      0x69, 0x72, 0x65, 0x63, 0x74, 0x00, 0x03, 0x14, 0x72, 0x65, 0x74, 0x75,
      0x72, 0x6e, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69,
      0x72, 0x65, 0x63, 0x74, 0x00, 0x04, 0x08, 0x63, 0x61, 0x6c, 0x6c, 0x5f,
      0x72, 0x65, 0x66, 0x00, 0x05, 0x0f, 0x72, 0x65, 0x74, 0x75, 0x72, 0x6e,
      0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x5f, 0x72, 0x65, 0x66, 0x00, 0x06, 0x09,
      0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x03, 0x00, 0x01, 0x00,
      0x0a, 0x35, 0x06, 0x06, 0x00, 0x20, 0x00, 0x10, 0x00, 0x0b, 0x06, 0x00,
      0x20, 0x00, 0x12, 0x00, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x00, 0x11,
      0x00, 0x00, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x00, 0x13, 0x00, 0x00,
      0x0b, 0x08, 0x00, 0x20, 0x00, 0xd2, 0x00, 0x14, 0x00, 0x0b, 0x08, 0x00,
      0x20, 0x00, 0xd2, 0x00, 0x15, 0x00, 0x0b, 0x00, 0x14, 0x04, 0x6e, 0x61,
      0x6d, 0x65, 0x01, 0x07, 0x01, 0x00, 0x04, 0x74, 0x61, 0x69, 0x6c, 0x04,
      0x04, 0x01, 0x00, 0x01, 0x74};

  Configure Conf;
  Conf.addProposal(Proposal::TailCall);
  Conf.addProposal(Proposal::ReferenceTypes);
  Conf.addProposal(Proposal::FunctionReferences);
  Conf.addProposal(Proposal::SIMD);

  constexpr uint32_t kNumResults = 9U;
  const std::array<std::pair<TypeCode, Span<const Byte>>, 4> Modules{{
      {TypeCode::I64, MultiValueI64Wasm},
      {TypeCode::F64, MultiValueF64Wasm},
      {TypeCode::V128, MultiValueV128Wasm},
      {TypeCode::FuncRef, MultiValueFuncRefWasm},
  }};
  const std::array<ValType, 1> ArgTypes{ValType(TypeCode::I32)};

  for (const auto &[Kind, Bytes] : Modules) {
    SCOPED_TRACE(static_cast<unsigned>(Kind));
    auto Mod = compileToJIT(Conf, Bytes);
    ASSERT_NE(Mod, nullptr);
    Executor::Executor ExecEngine(Conf);
    Runtime::StoreManager Store;
    auto InstOrErr = ExecEngine.instantiateModule(Store, *Mod);
    ASSERT_TRUE(InstOrErr);
    auto Inst = std::move(*InstOrErr);

    // Check i64, f64, v128, and funcref results for all six call forms.
    for (const auto Name : {"tail_direct"sv, "tail_indirect"sv, "tail_ref"sv,
                            "run_direct"sv, "run_indirect"sv, "run_ref"sv}) {
      SCOPED_TRACE(Name);
      const auto *Function = Inst->findFuncExports(Name);
      ASSERT_NE(Function, nullptr);
      ASSERT_TRUE(Function->isCompiledFunction());
      const bool IsTail = Name.substr(0, 5) == "tail_"sv;
      const std::array<ValVariant, 1> Args{
          ValVariant(uint32_t(IsTail ? 100000U : 7U))};
      auto Result = ExecEngine.invoke(Function, Args, ArgTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ(Result->size(), kNumResults);
      for (uint32_t I = 0; I < kNumResults; ++I) {
        const uint32_t Expected =
            !IsTail && I == kNumResults - 1 ? 99U : I + 1U;
        switch (Kind) {
        case TypeCode::I64:
          EXPECT_EQ((*Result)[I].first.get<uint64_t>(), Expected);
          break;
        case TypeCode::F64:
          EXPECT_DOUBLE_EQ((*Result)[I].first.get<double>(),
                           static_cast<double>(Expected));
          break;
        case TypeCode::V128:
          EXPECT_EQ(static_cast<uint64_t>((*Result)[I].first.get<uint128_t>()),
                    Expected);
          EXPECT_EQ(
              static_cast<uint64_t>((*Result)[I].first.get<uint128_t>() >> 64),
              0U);
          break;
        case TypeCode::FuncRef:
          EXPECT_EQ((*Result)[I].first.get<RefVariant>().isNull(),
                    Expected == 99U);
          break;
        default:
          FAIL();
        }
      }
    }

    // Check null table entries, out-of-bounds indices, and null references.
    {
      const std::array<ValVariant, 1> Args{ValVariant(uint32_t(1))};
      const std::array<std::pair<std::string_view, ErrCode::Value>, 3> Traps{{
          {"null_indirect"sv, ErrCode::Value::UninitializedElement},
          {"oob"sv, ErrCode::Value::UndefinedElement},
          {"null_ref"sv, ErrCode::Value::AccessNullFunc},
      }};
      for (const auto &[Name, Error] : Traps) {
        SCOPED_TRACE(Name);
        const auto *Function = Inst->findFuncExports(Name);
        ASSERT_NE(Function, nullptr);
        auto Result = ExecEngine.invoke(Function, Args, ArgTypes);
        ASSERT_FALSE(Result);
        EXPECT_EQ(Result.error(), Error);
      }
    }
  }

  // Call the same import with an interpreted callee and a compiled callee.
  {
    auto CallerMod = compileToJIT(Conf, MultiValueImportedWasm);
    ASSERT_NE(CallerMod, nullptr);
    for (const bool CompileCallee : {false, true}) {
      SCOPED_TRACE(CompileCallee ? "compiled callee" : "interpreted callee");
      std::shared_ptr<AST::Module> CalleeMod;
      if (CompileCallee) {
        CalleeMod = compileToJIT(Conf, MultiValueI64Wasm);
      } else {
        Loader::Loader LoaderEngine(Conf);
        Validator::Validator ValidatorEngine(Conf);
        auto Mod = LoaderEngine.parseModule(MultiValueI64Wasm);
        ASSERT_TRUE(Mod);
        CalleeMod = std::move(*Mod);
        ASSERT_TRUE(ValidatorEngine.validate(*CalleeMod));
      }
      ASSERT_NE(CalleeMod, nullptr);
      Executor::Executor ExecEngine(Conf);
      Runtime::StoreManager Store;
      auto CalleeInstOrErr =
          ExecEngine.registerModule(Store, *CalleeMod, "callee");
      ASSERT_TRUE(CalleeInstOrErr);
      auto CalleeInst = std::move(*CalleeInstOrErr);
      auto CallerInstOrErr = ExecEngine.instantiateModule(Store, *CallerMod);
      ASSERT_TRUE(CallerInstOrErr);
      auto CallerInst = std::move(*CallerInstOrErr);

      const std::array<ValVariant, 1> Args{ValVariant(uint32_t(7))};
      for (const auto Name :
           {"call", "return_call", "call_indirect", "return_call_indirect",
            "call_ref", "return_call_ref"}) {
        SCOPED_TRACE(Name);
        const auto *Function = CallerInst->findFuncExports(Name);
        ASSERT_NE(Function, nullptr);
        ASSERT_TRUE(Function->isCompiledFunction());
        auto Result = ExecEngine.invoke(Function, Args, ArgTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ(Result->size(), kNumResults);
        for (uint32_t I = 0; I < kNumResults; ++I) {
          EXPECT_EQ((*Result)[I].first.get<uint64_t>(), I + 1U);
        }
      }
    }
  }
}

TEST(LLVMRegressionTest, ReferenceInstruction) {
  // The compiled code keeps the type of a reference in its value: a host
  // reference, an externalized struct, and a function reference.
  // (module
  //   (type $s (struct (field i32)))
  //   (table (export "tab") 2 externref)
  //   (global (export "func") (mut funcref) (ref.null func))
  //   (func $wrap (export "wrap") (result externref)
  //     (extern.convert_any (struct.new $s (i32.const 42))))
  //   (func (export "unwrap") (param externref) (result i32)
  //     (struct.get $s 0
  //       (ref.cast (ref $s) (any.convert_extern (local.get 0)))))
  //   (func (export "test") (param i32) (result i32)
  //     (ref.test (ref extern) (table.get 0 (local.get 0))))
  //   (func (export "test_struct") (param i32) (result i32)
  //     (ref.test (ref $s) (any.convert_extern (table.get 0 (local.get 0)))))
  //   (func (export "set_func")
  //     (global.set 0 (ref.func $wrap)))
  //   (elem declare func $wrap))
  std::array<WasmEdge::Byte, 203> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x16, 0x05, 0x5f,
      0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x6f, 0x60, 0x01, 0x6f, 0x01, 0x7f,
      0x60, 0x01, 0x7f, 0x01, 0x7f, 0x60, 0x00, 0x00, 0x03, 0x06, 0x05, 0x01,
      0x02, 0x03, 0x03, 0x04, 0x04, 0x04, 0x01, 0x6f, 0x00, 0x02, 0x06, 0x06,
      0x01, 0x70, 0x01, 0xd0, 0x70, 0x0b, 0x07, 0x3e, 0x07, 0x03, 0x74, 0x61,
      0x62, 0x01, 0x00, 0x04, 0x66, 0x75, 0x6e, 0x63, 0x03, 0x00, 0x04, 0x77,
      0x72, 0x61, 0x70, 0x00, 0x00, 0x06, 0x75, 0x6e, 0x77, 0x72, 0x61, 0x70,
      0x00, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x02, 0x0b, 0x74, 0x65,
      0x73, 0x74, 0x5f, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x03, 0x08,
      0x73, 0x65, 0x74, 0x5f, 0x66, 0x75, 0x6e, 0x63, 0x00, 0x04, 0x09, 0x05,
      0x01, 0x03, 0x00, 0x01, 0x00, 0x0a, 0x36, 0x05, 0x09, 0x00, 0x41, 0x2a,
      0xfb, 0x00, 0x00, 0xfb, 0x1b, 0x0b, 0x0d, 0x00, 0x20, 0x00, 0xfb, 0x1a,
      0xfb, 0x16, 0x00, 0xfb, 0x02, 0x00, 0x00, 0x0b, 0x09, 0x00, 0x20, 0x00,
      0x25, 0x00, 0xfb, 0x14, 0x6f, 0x0b, 0x0b, 0x00, 0x20, 0x00, 0x25, 0x00,
      0xfb, 0x1a, 0xfb, 0x14, 0x00, 0x0b, 0x06, 0x00, 0xd2, 0x00, 0x24, 0x00,
      0x0b, 0x00, 0x14, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x07, 0x01, 0x00,
      0x04, 0x77, 0x72, 0x61, 0x70, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

  const ScopedTempFile Artifact("AOTRefValueTest", WASMEDGE_LIB_EXTENSION);
  const auto &Path = Artifact.get();

  WasmEdge::Configure Conf;
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Native);
  Conf.getRuntimeConfigure().setRunMode(WasmEdge::RunMode::AOT);

  WasmEdge::VM::VM VM(Conf);
  WasmEdge::Loader::Loader Loader(Conf);
  WasmEdge::Validator::Validator ValidatorEngine(Conf);
  WasmEdge::LLVM::Compiler Compiler(Conf);
  WasmEdge::LLVM::CodeGen CodeGen(Conf);

  auto Module = Loader.parseModule(Wasm);
  ASSERT_TRUE(Module);
  ASSERT_TRUE(ValidatorEngine.validate(**Module));
  auto Data = Compiler.compile(**Module);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Path));

  ASSERT_TRUE(VM.loadWasm(Path));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const auto *ModInst = VM.getActiveModule();
  ASSERT_NE(ModInst, nullptr);
  const auto *WrapFn = ModInst->findFuncExports("wrap");
  ASSERT_NE(WrapFn, nullptr);
  ASSERT_TRUE(WrapFn->isCompiledFunction());
  auto *TabInst = ModInst->findTableExports("tab");
  ASSERT_NE(TabInst, nullptr);
  const std::vector<WasmEdge::ValType> I32{
      WasmEdge::ValType(WasmEdge::TypeCode::I32)};

  // A host reference is non-null by its value, unlike the null reference of
  // the other table entry, and internalizes to an any that is not the struct.
  int Object = 0;
  ASSERT_TRUE(TabInst->setRefAddr(0, WasmEdge::RefVariant(&Object)));
  auto Test = VM.execute("test", {WasmEdge::ValVariant(UINT32_C(0))}, I32);
  ASSERT_TRUE(Test);
  EXPECT_EQ((*Test)[0].first.get<uint32_t>(), 1U);
  Test = VM.execute("test", {WasmEdge::ValVariant(UINT32_C(1))}, I32);
  ASSERT_TRUE(Test);
  EXPECT_EQ((*Test)[0].first.get<uint32_t>(), 0U);
  Test = VM.execute("test_struct", {WasmEdge::ValVariant(UINT32_C(0))}, I32);
  ASSERT_TRUE(Test);
  EXPECT_EQ((*Test)[0].first.get<uint32_t>(), 0U);

  // An externalized struct is `(ref extern)` for the host, and unwraps to
  // itself when the host hands it back as an argument or a table entry.
  auto Wrapped = VM.execute("wrap");
  ASSERT_TRUE(Wrapped);
  ASSERT_EQ((*Wrapped).size(), 1U);
  EXPECT_EQ((*Wrapped)[0].second,
            WasmEdge::ValType(WasmEdge::TypeCode::Ref,
                              WasmEdge::TypeCode::ExternRef));
  auto Unwrapped =
      VM.execute("unwrap", {(*Wrapped)[0].first}, {(*Wrapped)[0].second});
  ASSERT_TRUE(Unwrapped);
  EXPECT_EQ((*Unwrapped)[0].first.get<uint32_t>(), 42U);
  ASSERT_TRUE(
      TabInst->setRefAddr(1, (*Wrapped)[0].first.get<WasmEdge::RefVariant>()));
  Test = VM.execute("test", {WasmEdge::ValVariant(UINT32_C(1))}, I32);
  ASSERT_TRUE(Test);
  EXPECT_EQ((*Test)[0].first.get<uint32_t>(), 1U);
  Test = VM.execute("test_struct", {WasmEdge::ValVariant(UINT32_C(1))}, I32);
  ASSERT_TRUE(Test);
  EXPECT_EQ((*Test)[0].first.get<uint32_t>(), 1U);

  // A function reference refers to its function.
  ASSERT_TRUE(VM.execute("set_func"));
  auto *GlobInst = ModInst->findGlobalExports("func");
  ASSERT_NE(GlobInst, nullptr);
  EXPECT_EQ(WasmEdge::retrieveFuncRef(
                GlobInst->getValue().get<WasmEdge::RefVariant>()),
            WrapFn);

  VM.cleanup();
}

TEST(LLVMRegressionTest, MemoryInstruction) {
  // A far out-of-bounds memory64 index escapes the guard page and must trap.
  // (module
  //   (memory $m1 (export "mem1") i64 1)
  //   (func (export "peek") (param i64) (result i64)
  //     (i64.load $m1 (local.get 0)))
  //   (func (export "poke") (param i64 i64)
  //     (i64.store $m1 (local.get 0) (local.get 1))))
  std::array<WasmEdge::Byte, 90> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x02, 0x60,
      0x01, 0x7e, 0x01, 0x7e, 0x60, 0x02, 0x7e, 0x7e, 0x00, 0x03, 0x03, 0x02,
      0x00, 0x01, 0x05, 0x03, 0x01, 0x04, 0x01, 0x07, 0x16, 0x03, 0x04, 0x6d,
      0x65, 0x6d, 0x31, 0x02, 0x00, 0x04, 0x70, 0x65, 0x65, 0x6b, 0x00, 0x00,
      0x04, 0x70, 0x6f, 0x6b, 0x65, 0x00, 0x01, 0x0a, 0x13, 0x02, 0x07, 0x00,
      0x20, 0x00, 0x29, 0x03, 0x00, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x20, 0x01,
      0x37, 0x03, 0x00, 0x0b, 0x00, 0x0c, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x06,
      0x05, 0x01, 0x00, 0x02, 0x6d, 0x31};

  WasmEdge::Configure Conf;
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Native);
  Conf.getRuntimeConfigure().setRunMode(WasmEdge::RunMode::AOT);

  WasmEdge::VM::VM VM(Conf);
  WasmEdge::Loader::Loader Loader(Conf);
  WasmEdge::Validator::Validator ValidatorEngine(Conf);
  WasmEdge::LLVM::Compiler Compiler(Conf);
  WasmEdge::LLVM::CodeGen CodeGen(Conf);

  auto Path = std::filesystem::temp_directory_path() /
              u8path("AOTMemory64Test" WASMEDGE_LIB_EXTENSION);

  auto Module = *Loader.parseModule(Wasm);
  ASSERT_TRUE(ValidatorEngine.validate(*Module));
  auto Data = Compiler.compile(*Module);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Path));

  ASSERT_TRUE(VM.loadWasm(Path));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const std::vector<WasmEdge::ValType> I64{
      WasmEdge::ValType(WasmEdge::TypeCode::I64)};
  const std::vector<WasmEdge::ValType> I64x2{
      WasmEdge::ValType(WasmEdge::TypeCode::I64),
      WasmEdge::ValType(WasmEdge::TypeCode::I64)};

  // In-bounds store then load round-trips.
  ASSERT_TRUE(VM.execute("poke",
                         {WasmEdge::ValVariant(UINT64_C(8)),
                          WasmEdge::ValVariant(UINT64_C(0x1234))},
                         I64x2));
  auto InBounds = VM.execute("peek", {WasmEdge::ValVariant(UINT64_C(8))}, I64);
  ASSERT_TRUE(InBounds);
  EXPECT_EQ((*InBounds)[0].first.get<uint64_t>(), UINT64_C(0x1234));

  // Aim the index at an in-process heap buffer: a fixed huge constant would
  // only fault into unmapped space, which proves nothing.
  const auto *ModInst = VM.getActiveModule();
  ASSERT_NE(ModInst, nullptr);
  auto *MemInst = ModInst->findMemoryExports("mem1");
  ASSERT_NE(MemInst, nullptr);
  const uint8_t *Base = MemInst->getDataPtr();
  auto Secret = std::make_unique<uint64_t>(UINT64_C(0xDEADBEEFCAFEBABE));
  const uint64_t Off =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(Secret.get()) -
                            reinterpret_cast<uintptr_t>(Base));
  auto OobLoad = VM.execute("peek", {WasmEdge::ValVariant(Off)}, I64);
  ASSERT_FALSE(OobLoad);
  EXPECT_EQ(OobLoad.error(), WasmEdge::ErrCode::Value::MemoryOutOfBounds);
  EXPECT_EQ(*Secret, UINT64_C(0xDEADBEEFCAFEBABE));

  auto OobStore = VM.execute(
      "poke", {WasmEdge::ValVariant(Off), WasmEdge::ValVariant(UINT64_C(0))},
      I64x2);
  ASSERT_FALSE(OobStore);
  EXPECT_EQ(OobStore.error(), WasmEdge::ErrCode::Value::MemoryOutOfBounds);
  EXPECT_EQ(*Secret, UINT64_C(0xDEADBEEFCAFEBABE));

  VM.cleanup();
  EXPECT_NO_THROW(std::filesystem::remove(Path));
}

// f32x4.max must return the RHS NaN when both operands are NaN (issue #4257).
TEST(LLVMRegressionTest, SIMDInstruction) {
  // (module
  //   (func (export "test_f32x4_max_nan") (result v128)
  //     ;; LHS: v128.const with NaN values (0x7fc00001 in each lane)
  //     v128.const i32x4 0x7fc00001 0x7fc00001 0x7fc00001 0x7fc00001
  //     ;; RHS: v128.const with NaN values (0x7fc00000 in each lane)
  //     v128.const i32x4 0x7fc00000 0x7fc00000 0x7fc00000 0x7fc00000
  //     ;; f32x4.max should return RHS NaN (0x7fc00000) per spec
  //     f32x4.max
  //   )
  // )
  std::array<WasmEdge::Byte, 88> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01,
      0x60, 0x00, 0x01, 0x7b, 0x03, 0x02, 0x01, 0x00, 0x07, 0x16, 0x01,
      0x12, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x66, 0x33, 0x32, 0x78, 0x34,
      0x5f, 0x6d, 0x61, 0x78, 0x5f, 0x6e, 0x61, 0x6e, 0x00, 0x00, 0x0a,
      0x2b, 0x01, 0x29, 0x00, 0xfd, 0x0c, 0x01, 0x00, 0xc0, 0x7f, 0x01,
      0x00, 0xc0, 0x7f, 0x01, 0x00, 0xc0, 0x7f, 0x01, 0x00, 0xc0, 0x7f,
      0xfd, 0x0c, 0x00, 0x00, 0xc0, 0x7f, 0x00, 0x00, 0xc0, 0x7f, 0x00,
      0x00, 0xc0, 0x7f, 0x00, 0x00, 0xc0, 0x7f, 0xfd, 0xe9, 0x01, 0x0b};

  WasmEdge::Configure Conf;
  Conf.getCompilerConfigure().setOutputFormat(
      CompilerConfigure::OutputFormat::Native);
  Conf.getRuntimeConfigure().setRunMode(WasmEdge::RunMode::AOT);

  WasmEdge::VM::VM VM(Conf);
  WasmEdge::Loader::Loader Loader(Conf);
  WasmEdge::Validator::Validator ValidatorEngine(Conf);
  WasmEdge::LLVM::Compiler Compiler(Conf);
  WasmEdge::LLVM::CodeGen CodeGen(Conf);

  auto Path = std::filesystem::temp_directory_path() /
              u8path("SIMDNaNTest" WASMEDGE_LIB_EXTENSION);

  auto Module = *Loader.parseModule(Wasm);
  ASSERT_TRUE(ValidatorEngine.validate(*Module));
  auto Data = Compiler.compile(*Module);
  ASSERT_TRUE(Data);
  ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Path));

  ASSERT_TRUE(VM.loadWasm(Path));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  auto Result = VM.execute("test_f32x4_max_nan");
  ASSERT_TRUE(Result);
  ASSERT_EQ((*Result).size(), 1U);

  auto ResultVal = (*Result)[0].first.get<WasmEdge::uint128_t>();

  uint32_t Lanes[4];
  std::copy_n(reinterpret_cast<const uint32_t *>(&ResultVal), 4, Lanes);

  // Per SIMD spec, f32x4.max with two NaN inputs should return RHS NaN
  const uint32_t ExpectedNaN = 0x7fc00000;
  EXPECT_EQ(Lanes[0], ExpectedNaN)
      << "Lane 0: Expected RHS NaN (0x7fc00000), got 0x" << std::hex
      << Lanes[0];
  EXPECT_EQ(Lanes[1], ExpectedNaN)
      << "Lane 1: Expected RHS NaN (0x7fc00000), got 0x" << std::hex
      << Lanes[1];
  EXPECT_EQ(Lanes[2], ExpectedNaN)
      << "Lane 2: Expected RHS NaN (0x7fc00000), got 0x" << std::hex
      << Lanes[2];
  EXPECT_EQ(Lanes[3], ExpectedNaN)
      << "Lane 3: Expected RHS NaN (0x7fc00000), got 0x" << std::hex
      << Lanes[3];

  VM.cleanup();
  EXPECT_NO_THROW(std::filesystem::remove(Path));
}

TEST(LLVMRegressionTest, AtomicInstruction) {
  // Test atomic instructions.
  //
  //   1.  An atomic store pops its address and its value and pushes nothing.
  //   2.  An atomic RMW whose result is unused keeps its out-of-bounds trap.

  {
    // An atomic store consumes an address and a value and pushes nothing, so
    // the compiled code must pop the address too, or it stays behind (issue
    // #5559).
    // (module
    //   (memory 1 1 shared)
    //   (func (export "i32_store") (result i32)
    //     i32.const 10 i32.const 0 i32.const 1 i32.atomic.store i32.const 5
    //     i32.add)
    //   (func (export "i32_store8") (result i32)
    //     i32.const 20 i32.const 0 i32.const 2 i32.atomic.store8 i32.const 5
    //     i32.add)
    //   (func (export "i32_store16") (result i32)
    //     i32.const 30 i32.const 0 i32.const 3 i32.atomic.store16 i32.const 5
    //     i32.add)
    //   (func (export "i64_store") (result i64)
    //     i64.const 40 i32.const 0 i64.const 4 i64.atomic.store i64.const 5
    //     i64.add)
    //   (func (export "i64_store8") (result i64)
    //     i64.const 50 i32.const 0 i64.const 5 i64.atomic.store8 i64.const 5
    //     i64.add)
    //   (func (export "i64_store16") (result i64)
    //     i64.const 60 i32.const 0 i64.const 6 i64.atomic.store16 i64.const 5
    //     i64.add)
    //   (func (export "i64_store32") (result i64)
    //     i64.const 70 i32.const 0 i64.const 7 i64.atomic.store32 i64.const 5
    //     i64.add)
    //   (func (export "f32_store") (result f32)
    //     f32.const 2.5 i32.const 0 i32.const 8 i32.atomic.store f32.const 1
    //     f32.add))
    std::array<WasmEdge::Byte, 286> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
        0x00, 0x01, 0x7f, 0x60, 0x00, 0x01, 0x7e, 0x60, 0x00, 0x01, 0x7d, 0x03,
        0x09, 0x08, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x02, 0x05, 0x04,
        0x01, 0x03, 0x01, 0x01, 0x07, 0x69, 0x08, 0x09, 0x69, 0x33, 0x32, 0x5f,
        0x73, 0x74, 0x6f, 0x72, 0x65, 0x00, 0x00, 0x0a, 0x69, 0x33, 0x32, 0x5f,
        0x73, 0x74, 0x6f, 0x72, 0x65, 0x38, 0x00, 0x01, 0x0b, 0x69, 0x33, 0x32,
        0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x31, 0x36, 0x00, 0x02, 0x09, 0x69,
        0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x00, 0x03, 0x0a, 0x69,
        0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x38, 0x00, 0x04, 0x0b,
        0x69, 0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x31, 0x36, 0x00,
        0x05, 0x0b, 0x69, 0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x33,
        0x32, 0x00, 0x06, 0x09, 0x66, 0x33, 0x32, 0x5f, 0x73, 0x74, 0x6f, 0x72,
        0x65, 0x00, 0x07, 0x0a, 0x88, 0x01, 0x08, 0x0f, 0x00, 0x41, 0x0a, 0x41,
        0x00, 0x41, 0x01, 0xfe, 0x17, 0x02, 0x00, 0x41, 0x05, 0x6a, 0x0b, 0x0f,
        0x00, 0x41, 0x14, 0x41, 0x00, 0x41, 0x02, 0xfe, 0x19, 0x00, 0x00, 0x41,
        0x05, 0x6a, 0x0b, 0x0f, 0x00, 0x41, 0x1e, 0x41, 0x00, 0x41, 0x03, 0xfe,
        0x1a, 0x01, 0x00, 0x41, 0x05, 0x6a, 0x0b, 0x0f, 0x00, 0x42, 0x28, 0x41,
        0x00, 0x42, 0x04, 0xfe, 0x18, 0x03, 0x00, 0x42, 0x05, 0x7c, 0x0b, 0x0f,
        0x00, 0x42, 0x32, 0x41, 0x00, 0x42, 0x05, 0xfe, 0x1b, 0x00, 0x00, 0x42,
        0x05, 0x7c, 0x0b, 0x0f, 0x00, 0x42, 0x3c, 0x41, 0x00, 0x42, 0x06, 0xfe,
        0x1c, 0x01, 0x00, 0x42, 0x05, 0x7c, 0x0b, 0x10, 0x00, 0x42, 0xc6, 0x00,
        0x41, 0x00, 0x42, 0x07, 0xfe, 0x1d, 0x02, 0x00, 0x42, 0x05, 0x7c, 0x0b,
        0x15, 0x00, 0x43, 0x00, 0x00, 0x20, 0x40, 0x41, 0x00, 0x41, 0x08, 0xfe,
        0x17, 0x02, 0x00, 0x43, 0x00, 0x00, 0x80, 0x3f, 0x92, 0x0b};

    Configure Conf;
    Conf.addProposal(Proposal::Threads);

    {
      auto Mod = compileToJIT(Conf, Wasm);
      ASSERT_NE(Mod, nullptr);

      Executor::Executor ExecEngine(Conf);
      Runtime::StoreManager Store;
      auto InstOrErr = ExecEngine.instantiateModule(Store, *Mod);
      ASSERT_TRUE(InstOrErr);
      auto Inst = std::move(*InstOrErr);

      auto CheckFuncI32 = [&](std::string_view Name, uint32_t Expected) {
        const auto *Func = Inst->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        ASSERT_TRUE(Func->isCompiledFunction());
        auto Res = ExecEngine.invoke(Func, {}, {});
        ASSERT_TRUE(Res);
        ASSERT_EQ(Res->size(), 1u);
        EXPECT_EQ((*Res)[0].first.get<uint32_t>(), Expected) << Name;
      };

      auto CheckFuncI64 = [&](std::string_view Name, uint64_t Expected) {
        const auto *Func = Inst->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        ASSERT_TRUE(Func->isCompiledFunction());
        auto Res = ExecEngine.invoke(Func, {}, {});
        ASSERT_TRUE(Res);
        ASSERT_EQ(Res->size(), 1u);
        EXPECT_EQ((*Res)[0].first.get<uint64_t>(), Expected) << Name;
      };

      auto CheckFuncF32 = [&](std::string_view Name, float Expected) {
        const auto *Func = Inst->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        ASSERT_TRUE(Func->isCompiledFunction());
        auto Res = ExecEngine.invoke(Func, {}, {});
        ASSERT_TRUE(Res);
        ASSERT_EQ(Res->size(), 1u);
        EXPECT_FLOAT_EQ((*Res)[0].first.get<float>(), Expected) << Name;
      };

      CheckFuncI32("i32_store", 15u);
      CheckFuncI32("i32_store8", 25u);
      CheckFuncI32("i32_store16", 35u);
      CheckFuncI64("i64_store", 45u);
      CheckFuncI64("i64_store8", 55u);
      CheckFuncI64("i64_store16", 65u);
      CheckFuncI64("i64_store32", 75u);
      CheckFuncF32("f32_store", 3.5f);
    }

    const ScopedTempFile Artifact("AOTAtomicStoreTest", WASMEDGE_LIB_EXTENSION);
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Native);
    Conf.getRuntimeConfigure().setRunMode(RunMode::AOT);
    {
      Loader::Loader LoaderEngine(Conf);
      Validator::Validator ValidatorEngine(Conf);
      LLVM::Compiler Compiler(Conf);
      LLVM::CodeGen CodeGen(Conf);

      auto Module = LoaderEngine.parseModule(Wasm);
      ASSERT_TRUE(Module);
      ASSERT_TRUE(ValidatorEngine.validate(**Module));
      auto Data = Compiler.compile(**Module);
      ASSERT_TRUE(Data);
      ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Artifact.get()));
    }

    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());

    auto CheckAOTI32 = [&](std::string_view Name, uint32_t Expected) {
      auto Res = VM.execute(Name);
      ASSERT_TRUE(Res) << Name;
      ASSERT_EQ(Res->size(), 1u);
      EXPECT_EQ((*Res)[0].first.get<uint32_t>(), Expected) << Name;
    };
    auto CheckAOTI64 = [&](std::string_view Name, uint64_t Expected) {
      auto Res = VM.execute(Name);
      ASSERT_TRUE(Res) << Name;
      ASSERT_EQ(Res->size(), 1u);
      EXPECT_EQ((*Res)[0].first.get<uint64_t>(), Expected) << Name;
    };
    auto CheckAOTF32 = [&](std::string_view Name, float Expected) {
      auto Res = VM.execute(Name);
      ASSERT_TRUE(Res) << Name;
      ASSERT_EQ(Res->size(), 1u);
      EXPECT_FLOAT_EQ((*Res)[0].first.get<float>(), Expected) << Name;
    };

    CheckAOTI32("i32_store", 15u);
    CheckAOTI32("i32_store8", 25u);
    CheckAOTI32("i32_store16", 35u);
    CheckAOTI64("i64_store", 45u);
    CheckAOTI64("i64_store8", 55u);
    CheckAOTI64("i64_store16", 65u);
    CheckAOTI64("i64_store32", 75u);
    CheckAOTF32("f32_store", 3.5f);

    VM.cleanup();
  }

  {
    // An atomic RMW that leaves memory unchanged and whose result is unused
    // must still trap on an out-of-bounds address in JIT and AOT (issue #5520).
    // (module
    //   (memory 1)
    //   (func (export "or16") (result i32)
    //     (drop
    //       (i32.atomic.rmw16.or_u offset=1 (i32.const 65535) (i32.const 0)))
    //     (i32.const 5))
    //   (func (export "add32") (result i32)
    //     (drop (i32.atomic.rmw.add offset=1 (i32.const 65535) (i32.const 0)))
    //     (i32.const 5))
    //   (func (export "sub8") (result i32)
    //     (drop
    //       (i32.atomic.rmw8.sub_u offset=1 (i32.const 65535) (i32.const 0)))
    //     (i32.const 5))
    //   (func (export "xor64") (result i32)
    //     (drop (i64.atomic.rmw.xor offset=1 (i32.const 65535) (i64.const 0)))
    //     (i32.const 5))
    //   (func (export "and32u") (result i32)
    //     (drop (i64.atomic.rmw32.and_u offset=1 (i32.const 65535)
    //       (i64.const -1)))
    //     (i32.const 5)))
    std::array<WasmEdge::Byte, 153> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x03, 0x06, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05,
        0x03, 0x01, 0x00, 0x01, 0x07, 0x28, 0x05, 0x04, 0x6f, 0x72, 0x31, 0x36,
        0x00, 0x00, 0x05, 0x61, 0x64, 0x64, 0x33, 0x32, 0x00, 0x01, 0x04, 0x73,
        0x75, 0x62, 0x38, 0x00, 0x02, 0x05, 0x78, 0x6f, 0x72, 0x36, 0x34, 0x00,
        0x03, 0x06, 0x61, 0x6e, 0x64, 0x33, 0x32, 0x75, 0x00, 0x04, 0x0a, 0x51,
        0x05, 0x0f, 0x00, 0x41, 0xff, 0xff, 0x03, 0x41, 0x00, 0xfe, 0x36, 0x01,
        0x01, 0x1a, 0x41, 0x05, 0x0b, 0x0f, 0x00, 0x41, 0xff, 0xff, 0x03, 0x41,
        0x00, 0xfe, 0x1e, 0x02, 0x01, 0x1a, 0x41, 0x05, 0x0b, 0x0f, 0x00, 0x41,
        0xff, 0xff, 0x03, 0x41, 0x00, 0xfe, 0x27, 0x00, 0x01, 0x1a, 0x41, 0x05,
        0x0b, 0x0f, 0x00, 0x41, 0xff, 0xff, 0x03, 0x42, 0x00, 0xfe, 0x3b, 0x03,
        0x01, 0x1a, 0x41, 0x05, 0x0b, 0x0f, 0x00, 0x41, 0xff, 0xff, 0x03, 0x42,
        0x7f, 0xfe, 0x32, 0x02, 0x01, 0x1a, 0x41, 0x05, 0x0b};
    const std::array<std::string_view, 5> Names{"or16"sv, "add32"sv, "sub8"sv,
                                                "xor64"sv, "and32u"sv};

    Configure Conf;
    Conf.addProposal(Proposal::Threads);

    {
      auto Mod = compileToJIT(Conf, Wasm);
      ASSERT_NE(Mod, nullptr);

      Executor::Executor ExecEngine(Conf);
      Runtime::StoreManager Store;
      auto InstOrErr = ExecEngine.instantiateModule(Store, *Mod);
      ASSERT_TRUE(InstOrErr);
      auto Inst = std::move(*InstOrErr);

      for (const auto Name : Names) {
        const auto *Func = Inst->findFuncExports(Name);
        ASSERT_NE(Func, nullptr);
        ASSERT_TRUE(Func->isCompiledFunction());
        auto Res = ExecEngine.invoke(Func, {}, {});
        ASSERT_FALSE(Res) << Name << " returned instead of trapping in JIT";
        EXPECT_EQ(Res.error(), ErrCode::Value::MemoryOutOfBounds) << Name;
      }
    }

    const ScopedTempFile Artifact("AOTAtomicRMWTest", WASMEDGE_LIB_EXTENSION);
    Conf.getCompilerConfigure().setOutputFormat(
        CompilerConfigure::OutputFormat::Native);
    Conf.getRuntimeConfigure().setRunMode(RunMode::AOT);
    {
      Loader::Loader LoaderEngine(Conf);
      Validator::Validator ValidatorEngine(Conf);
      LLVM::Compiler Compiler(Conf);
      LLVM::CodeGen CodeGen(Conf);

      auto Module = LoaderEngine.parseModule(Wasm);
      ASSERT_TRUE(Module);
      ASSERT_TRUE(ValidatorEngine.validate(**Module));
      auto Data = Compiler.compile(**Module);
      ASSERT_TRUE(Data);
      ASSERT_TRUE(CodeGen.codegen(Wasm, std::move(*Data), Artifact.get()));
    }

    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Artifact.get()));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    for (const auto Name : Names) {
      auto Res = VM.execute(Name);
      ASSERT_FALSE(Res) << Name << " returned instead of trapping in AOT";
      EXPECT_EQ(Res.error(), ErrCode::Value::MemoryOutOfBounds) << Name;
    }
    VM.cleanup();
  }
}

} // namespace
