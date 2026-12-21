// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/test/executor/ExecutorRegressionTest.cpp - Regression ----===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Regression and miscellaneous tests for the executor.
///
//===----------------------------------------------------------------------===//

#include "common/nan.h"
#include "common/spdlog.h"
#include "common/types.h"
#include "experimental/bit.hpp"
#include "system/fault.h"
#include "vm/vm.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <initializer_list>
#include <memory>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::literals;
using namespace WasmEdge;

// Host function that records i32 values for later inspection.
class Check : public Runtime::HostFunction<Check> {
public:
  Expect<void> body(const Runtime::CallingFrame &, uint32_t Value) {
    Values.push_back(Value);
    return {};
  }
  Span<const uint32_t> getValues() const noexcept { return Values; }

private:
  std::vector<uint32_t> Values;
};

// Module that provides a "check" host function under the "gc" namespace.
class GCCheckModule : public Runtime::Instance::ModuleInstance {
public:
  GCCheckModule() : ModuleInstance("gc") {
    auto CP = std::make_unique<Check>();
    C = CP.get();
    addHostFunc("check", std::move(CP));
  }
  Span<const uint32_t> getValues() const noexcept { return C->getValues(); }

private:
  Check *C = nullptr;
};

// Host function that records its i32 argument and returns it incremented.
class AddOne : public Runtime::HostFunction<AddOne> {
public:
  Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t Value) {
    Args.push_back(Value);
    return Value + 1;
  }
  Span<const uint32_t> getArgs() const noexcept { return Args; }

private:
  std::vector<uint32_t> Args;
};

// Module that provides the "add_one" host function under the "host" namespace.
class TailCallHostModule : public Runtime::Instance::ModuleInstance {
public:
  TailCallHostModule() : ModuleInstance("host") {
    auto FP = std::make_unique<AddOne>();
    F = FP.get();
    addHostFunc("add_one", std::move(FP));
  }
  Span<const uint32_t> getArgs() const noexcept { return F->getArgs(); }

private:
  AddOne *F = nullptr;
};

// Host function that does nothing.
class Nop : public Runtime::HostFunction<Nop> {
public:
  Expect<void> body(const Runtime::CallingFrame &) { return {}; }
};

// Packs the bit patterns of float lanes into a v128, Wasm lane 0 first.
template <typename T>
uint128_t v128Of(std::initializer_list<FloatBits<T>> Lanes) {
  uint128_t V = 0U;
  unsigned int Shift = 0;
  for (const auto Lane : Lanes) {
    V |= uint128_t(Lane) << Shift;
    Shift += sizeof(T) * 8;
  }
  return V;
}

// Expects each lane of Got to match Want. A NaN in Want accepts only an
// arithmetic NaN, which is a NaN with the quiet bit set.
template <typename T>
void expectLanes(std::string_view Mode, std::string_view Op, uint128_t Got,
                 std::initializer_list<FloatBits<T>> Want) {
  unsigned int Shift = 0;
  for (const auto WantBits : Want) {
    const auto GotBits =
        static_cast<FloatBits<T>>(static_cast<uint64_t>(Got >> Shift));
    if (std::isnan(cxx20::bit_cast<T>(WantBits))) {
      EXPECT_TRUE(std::isnan(cxx20::bit_cast<T>(GotBits)) &&
                  (GotBits & QuietBit<T>) != 0)
          << Mode << ' ' << Op << " lane bits " << std::hex << GotBits;
    } else {
      EXPECT_EQ(GotBits, WantBits) << Mode << ' ' << Op;
    }
    Shift += sizeof(T) * 8;
  }
}

// A tag import must match the type of the exported tag both ways.
TEST(ExecutorRegressionTest, Import) {
  // (module
  //   (type $super (sub (func)))
  //   (type $sub (sub $super (func)))
  //   (tag (export "t") (type $sub)))
  std::array<WasmEdge::Byte, 34> ExportWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x50,
      0x00, 0x60, 0x00, 0x00, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00, 0x0d, 0x03,
      0x01, 0x00, 0x01, 0x07, 0x05, 0x01, 0x01, 0x74, 0x04, 0x00};

  // The import declares the super type, which must not link.
  // (module
  //   (type $super (sub (func)))
  //   (import "M" "t" (tag (type $super))))
  std::array<WasmEdge::Byte, 26> SuperTypeWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x06, 0x01, 0x50, 0x00, 0x60, 0x00, 0x00, 0x02, 0x08,
      0x01, 0x01, 0x4d, 0x01, 0x74, 0x04, 0x00, 0x00};
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", ExportWasm));
    ASSERT_TRUE(VM.loadWasm(SuperTypeWasm));
    ASSERT_TRUE(VM.validate());
    auto Res = VM.instantiate();
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::IncompatibleImportType);
  }

  // The import declares an equivalent type, which links.
  // (module
  //   (type $super (sub (func)))
  //   (type $sub (sub $super (func)))
  //   (import "M" "t" (tag (type $sub))))
  std::array<WasmEdge::Byte, 32> SubTypeWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02,
      0x50, 0x00, 0x60, 0x00, 0x00, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00,
      0x02, 0x08, 0x01, 0x01, 0x4d, 0x01, 0x74, 0x04, 0x00, 0x01};
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", ExportWasm));
    ASSERT_TRUE(VM.loadWasm(SubTypeWasm));
    ASSERT_TRUE(VM.validate());
    EXPECT_TRUE(VM.instantiate());
  }

  // The AST module that the VM copied is gone, which must not link either.
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", ExportWasm));
    auto Mod = VM.getLoader().parseModule(SuperTypeWasm);
    ASSERT_TRUE(Mod);
    ASSERT_TRUE(VM.loadWasm(**Mod));
    Mod->reset();
    ASSERT_TRUE(VM.validate());
    auto Res = VM.instantiate();
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::IncompatibleImportType);
  }
}

TEST(ExecutorRegressionTest, Function) {
  // Test function types at the host boundary.
  //
  //   1.  A host function outside any module has the final type `(func)`.
  //   2.  An argument of an invocation matches the parameter type by its value.

  // A host function outside any module has the final type `(func)`, which
  // matches `$f` but not the non-final `$g`.
  {
    // (module
    //   (type $f (func))
    //   (type $g (sub (func)))
    //   (table (export "tab") 1 funcref)
    //   (func (export "call_f") (call_indirect (type $f) (i32.const 0)))
    //   (func (export "call_g") (call_indirect (type $g) (i32.const 0)))
    //   (func (export "test_f") (result i32)
    //     (ref.test (ref $f) (table.get 0 (i32.const 0))))
    //   (func (export "test_g") (result i32)
    //     (ref.test (ref $g) (table.get 0 (i32.const 0)))))
    std::array<WasmEdge::Byte, 120> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x03, 0x60,
        0x00, 0x00, 0x50, 0x00, 0x60, 0x00, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x03,
        0x05, 0x04, 0x00, 0x00, 0x02, 0x02, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01,
        0x07, 0x2b, 0x05, 0x03, 0x74, 0x61, 0x62, 0x01, 0x00, 0x06, 0x63, 0x61,
        0x6c, 0x6c, 0x5f, 0x66, 0x00, 0x00, 0x06, 0x63, 0x61, 0x6c, 0x6c, 0x5f,
        0x67, 0x00, 0x01, 0x06, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x66, 0x00, 0x02,
        0x06, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x67, 0x00, 0x03, 0x0a, 0x25, 0x04,
        0x07, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x0b, 0x07, 0x00, 0x41, 0x00,
        0x11, 0x01, 0x00, 0x0b, 0x09, 0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x14,
        0x00, 0x0b, 0x09, 0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x14, 0x01, 0x0b};

    Runtime::Instance::FunctionInstance HostFunc(std::make_unique<Nop>());
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto *TabInst = VM.getActiveModule()->findTableExports("tab");
    ASSERT_NE(TabInst, nullptr);
    ASSERT_TRUE(TabInst->setRefAddr(0, RefVariant(&HostFunc)));

    EXPECT_TRUE(VM.execute("call_f"));
    auto CallRes = VM.execute("call_g");
    ASSERT_FALSE(CallRes);
    EXPECT_EQ(CallRes.error(), ErrCode::Value::IndirectCallTypeMismatch);

    auto TestRes = VM.execute("test_f");
    ASSERT_TRUE(TestRes);
    ASSERT_EQ(TestRes->size(), 1U);
    EXPECT_EQ(TestRes->at(0).first.get<uint32_t>(), 1U);
    TestRes = VM.execute("test_g");
    ASSERT_TRUE(TestRes);
    ASSERT_EQ(TestRes->size(), 1U);
    EXPECT_EQ(TestRes->at(0).first.get<uint32_t>(), 0U);
  }

  // An argument of an invocation matches the parameter type by its value.
  {
    // (module
    //   (type (struct (field i32)))
    //   (type (array i32))
    //   (type (func (result i32)))
    //   (table (export "tab") 1 externref)
    //   (func (export "one") (type 2)
    //     (i32.const 1))
    //   (func (export "new_struct") (result (ref 0))
    //     (struct.new 0 (i32.const 42)))
    //   (func (export "get_tab") (result externref)
    //     (table.get 0 (i32.const 0)))
    //   (func (export "get_one") (result funcref)
    //     (ref.func 0))
    //   (func (export "get_new") (result funcref)
    //     (ref.func 1))
    //   (func (export "test_struct") (param anyref) (result i32)
    //     (ref.test (ref 0) (local.get 0)))
    //   (func (export "take_extern") (param externref) (result i32)
    //     (ref.is_null (local.get 0)))
    //   (func (export "take_func") (param (ref null 2)) (result i32)
    //     (ref.is_null (local.get 0)))
    //   (func (export "take_non_null") (param (ref extern)))
    //   (func (export "take_array") (param (ref 1))))
    std::array<WasmEdge::Byte, 266> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x33, 0x0b, 0x5f,
        0x01, 0x7f, 0x00, 0x5e, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x60, 0x00,
        0x01, 0x64, 0x00, 0x60, 0x00, 0x01, 0x6f, 0x60, 0x00, 0x01, 0x70, 0x60,
        0x01, 0x6e, 0x01, 0x7f, 0x60, 0x01, 0x6f, 0x01, 0x7f, 0x60, 0x01, 0x63,
        0x02, 0x01, 0x7f, 0x60, 0x01, 0x64, 0x6f, 0x00, 0x60, 0x01, 0x64, 0x01,
        0x00, 0x03, 0x0b, 0x0a, 0x02, 0x03, 0x04, 0x05, 0x05, 0x06, 0x07, 0x08,
        0x09, 0x0a, 0x04, 0x04, 0x01, 0x6f, 0x00, 0x01, 0x07, 0x7d, 0x0b, 0x03,
        0x74, 0x61, 0x62, 0x01, 0x00, 0x03, 0x6f, 0x6e, 0x65, 0x00, 0x00, 0x0a,
        0x6e, 0x65, 0x77, 0x5f, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x01,
        0x07, 0x67, 0x65, 0x74, 0x5f, 0x74, 0x61, 0x62, 0x00, 0x02, 0x07, 0x67,
        0x65, 0x74, 0x5f, 0x6f, 0x6e, 0x65, 0x00, 0x03, 0x07, 0x67, 0x65, 0x74,
        0x5f, 0x6e, 0x65, 0x77, 0x00, 0x04, 0x0b, 0x74, 0x65, 0x73, 0x74, 0x5f,
        0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x05, 0x0b, 0x74, 0x61, 0x6b,
        0x65, 0x5f, 0x65, 0x78, 0x74, 0x65, 0x72, 0x6e, 0x00, 0x06, 0x09, 0x74,
        0x61, 0x6b, 0x65, 0x5f, 0x66, 0x75, 0x6e, 0x63, 0x00, 0x07, 0x0d, 0x74,
        0x61, 0x6b, 0x65, 0x5f, 0x6e, 0x6f, 0x6e, 0x5f, 0x6e, 0x75, 0x6c, 0x6c,
        0x00, 0x08, 0x0a, 0x74, 0x61, 0x6b, 0x65, 0x5f, 0x61, 0x72, 0x72, 0x61,
        0x79, 0x00, 0x09, 0x0a, 0x39, 0x0a, 0x04, 0x00, 0x41, 0x01, 0x0b, 0x07,
        0x00, 0x41, 0x2a, 0xfb, 0x00, 0x00, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x25,
        0x00, 0x0b, 0x04, 0x00, 0xd2, 0x00, 0x0b, 0x04, 0x00, 0xd2, 0x01, 0x0b,
        0x07, 0x00, 0x20, 0x00, 0xfb, 0x14, 0x00, 0x0b, 0x05, 0x00, 0x20, 0x00,
        0xd1, 0x0b, 0x05, 0x00, 0x20, 0x00, 0xd1, 0x0b, 0x02, 0x00, 0x0b, 0x02,
        0x00, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      EXPECT_EQ(VM.getActiveModule()
                    ->findFuncExports("test_struct")
                    ->isCompiledFunction(),
                Mode == RunMode::JIT);

      int Object = 0;
      auto *TabInst = VM.getActiveModule()->findTableExports("tab");
      ASSERT_NE(TabInst, nullptr);
      ASSERT_TRUE(TabInst->setRefAddr(0, RefVariant(&Object)));

      // A result goes back as it was returned, and keeps its own type.
      auto Made = VM.execute("new_struct");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      auto Res =
          VM.execute("test_struct", {Made->at(0).first}, {Made->at(0).second});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 1U);

      Made = VM.execute("get_tab");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res =
          VM.execute("take_extern", {Made->at(0).first}, {Made->at(0).second});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);

      Made = VM.execute("get_one");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res = VM.execute("take_func", {Made->at(0).first}, {Made->at(0).second});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);

      // A null reference fails for a non-null parameter type.
      Res = VM.execute("take_non_null",
                       {ValVariant(RefVariant(ValType(TypeCode::ExternRef)))},
                       {ValType(TypeCode::ExternRef)});
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::NonNullRequired);

      // A value out of the parameter type fails under a type that contains it.
      Made = VM.execute("new_struct");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res = VM.execute("take_array", {Made->at(0).first},
                       {ValType(TypeCode::AnyRef)});
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);

      Made = VM.execute("get_new");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res = VM.execute("take_func", {Made->at(0).first},
                       {ValType(TypeCode::FuncRef)});
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);

      // A reference is seen as the type passed with it: an extern reference
      // does not fit an internal parameter, and the same value passed as an any
      // does.
      Made = VM.execute("get_tab");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res =
          VM.execute("test_struct", {Made->at(0).first}, {Made->at(0).second});
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);
      Res = VM.execute("test_struct", {Made->at(0).first},
                       {ValType(TypeCode::AnyRef)});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);

      // An internal reference does not fit an extern parameter, and the same
      // value passed as an extern reference does.
      Made = VM.execute("new_struct");
      ASSERT_TRUE(Made);
      ASSERT_EQ(Made->size(), 1U);
      Res =
          VM.execute("take_extern", {Made->at(0).first}, {Made->at(0).second});
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);
      Res = VM.execute("take_extern", {Made->at(0).first},
                       {ValType(TypeCode::ExternRef)});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);
    }
  }
}

TEST(ExecutorRegressionTest, Table) {
  // Test table allocation and the table size limit.
  //
  //   1.  Fail the instantiation when the initial size cannot be allocated.
  //   2.  Return -1 from table.grow when the new size cannot be allocated.
  //   3.  The table size limit of the configuration bounds the initial size and
  //       the growth of a table.

  // A table whose initial size cannot be allocated fails instantiation, and a
  // table.grow whose new size cannot be allocated returns -1.
  {
    // (module (table i64 0x4000000000000000 funcref))
    std::array<WasmEdge::Byte, 22> InitWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x04, 0x0c, 0x01,
        0x70, 0x04, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x40};
    Configure Conf;
    Conf.getRuntimeConfigure().setMaxTableSize(UINT64_MAX);
    VM::VM InitVM(Conf);
    ASSERT_TRUE(InitVM.loadWasm(InitWasm));
    ASSERT_TRUE(InitVM.validate());
    auto InitRes = InitVM.instantiate();
    ASSERT_FALSE(InitRes);
    EXPECT_EQ(InitRes.error(), ErrCode::Value::AllocationFailed);

    // (module
    //   (table i64 1 funcref)
    //   (func (export "grow") (result i64)
    //     ref.null func
    //     i64.const 0x4000000000000000
    //     table.grow 0))
    std::array<WasmEdge::Byte, 57> GrowWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x04, 0x04, 0x01, 0x70, 0x04,
        0x01, 0x07, 0x08, 0x01, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x00, 0x0a,
        0x14, 0x01, 0x12, 0x00, 0xd0, 0x70, 0x42, 0x80, 0x80, 0x80, 0x80, 0x80,
        0x80, 0x80, 0x80, 0xc0, 0x00, 0xfc, 0x0f, 0x00, 0x0b};
    VM::VM GrowVM(Conf);
    ASSERT_TRUE(GrowVM.loadWasm(GrowWasm));
    ASSERT_TRUE(GrowVM.validate());
    ASSERT_TRUE(GrowVM.instantiate());
    auto GrowRes = GrowVM.execute("grow");
    ASSERT_TRUE(GrowRes);
    ASSERT_EQ(GrowRes->size(), 1U);
    EXPECT_EQ((*GrowRes)[0].first.get<uint64_t>(), UINT64_MAX);
  }

  // The table size limit of the configuration bounds the initial size and the
  // growth of a table.
  {
    // (module
    //   (table 5 funcref)
    //   (func (export "grow") (param i32) (result i32)
    //     ref.null func
    //     local.get 0
    //     table.grow 0)
    //   (func (export "get") (param i32) (result funcref)
    //     local.get 0
    //     table.get 0))
    std::array<WasmEdge::Byte, 68> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x02, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x01, 0x70, 0x03, 0x03, 0x02,
        0x00, 0x01, 0x04, 0x04, 0x01, 0x70, 0x00, 0x05, 0x07, 0x0e, 0x02, 0x04,
        0x67, 0x72, 0x6f, 0x77, 0x00, 0x00, 0x03, 0x67, 0x65, 0x74, 0x00, 0x01,
        0x0a, 0x12, 0x02, 0x09, 0x00, 0xd0, 0x70, 0x20, 0x00, 0xfc, 0x0f, 0x00,
        0x0b, 0x06, 0x00, 0x20, 0x00, 0x25, 0x00, 0x0b};

    const std::vector<ValType> ParamTypes = {ValType(TypeCode::I32)};
    const auto Grow = [&ParamTypes](VM::VM &VM, uint32_t Count) -> uint32_t {
      auto Result = VM.execute("grow", {ValVariant(Count)}, ParamTypes);
      EXPECT_TRUE(Result);
      return Result ? (*Result)[0].first.get<uint32_t>() : 0U;
    };
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);

      // A minimum above the limit creates the table with the limit as its size.
      Configure ClampConf(Conf);
      ClampConf.getRuntimeConfigure().setMaxTableSize(2);
      VM::VM ClampVM(ClampConf);
      ASSERT_TRUE(ClampVM.loadWasm(Wasm));
      ASSERT_TRUE(ClampVM.validate());
      ASSERT_TRUE(ClampVM.instantiate());
      EXPECT_EQ(ClampVM.getActiveModule()
                    ->findFuncExports("get")
                    ->isCompiledFunction(),
                Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);
      EXPECT_EQ(Grow(ClampVM, 0U), 2U);
      EXPECT_EQ(Grow(ClampVM, 1U), UINT32_MAX);
      EXPECT_TRUE(
          ClampVM.execute("get", {ValVariant(UINT32_C(1))}, ParamTypes));
      auto Result =
          ClampVM.execute("get", {ValVariant(UINT32_C(2))}, ParamTypes);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::TableOutOfBounds);

      // The growth stops at the limit.
      Configure GrowConf(Conf);
      GrowConf.getRuntimeConfigure().setMaxTableSize(8);
      VM::VM GrowVM(GrowConf);
      ASSERT_TRUE(GrowVM.loadWasm(Wasm));
      ASSERT_TRUE(GrowVM.validate());
      ASSERT_TRUE(GrowVM.instantiate());
      EXPECT_EQ(Grow(GrowVM, 3U), 5U);
      EXPECT_EQ(Grow(GrowVM, 1U), UINT32_MAX);
      EXPECT_EQ(Grow(GrowVM, 0U), 8U);
    }
  }
}

// A memory whose initial size cannot be allocated must fail instantiation.
TEST(ExecutorRegressionTest, Memory) {
  // (module (memory i64 0x10000000000))
  std::array<WasmEdge::Byte, 18> Wasm{0x00, 0x61, 0x73, 0x6d, 0x01, 0x00,
                                      0x00, 0x00, 0x05, 0x08, 0x01, 0x04,
                                      0x80, 0x80, 0x80, 0x80, 0x80, 0x20};
  Configure Conf;
  Conf.getRuntimeConfigure().setMaxMemoryPage(UINT64_C(1) << 40);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  auto Result = VM.instantiate();
  ASSERT_FALSE(Result);
  EXPECT_EQ(Result.error(), ErrCode::Value::AllocationFailed);
}

// A name registered by another party while a named module is being
// instantiated must fail the instantiation instead of being ignored.
TEST(ExecutorRegressionTest, Module) {
  class RegisterOther : public Runtime::HostFunction<RegisterOther> {
  public:
    RegisterOther(Runtime::StoreManager &S,
                  const Runtime::Instance::ModuleInstance &M)
        : Store(S), Other(M) {}
    Expect<void> body(const Runtime::CallingFrame &) {
      return Store.registerModule(&Other, "dup");
    }

  private:
    Runtime::StoreManager &Store;
    const Runtime::Instance::ModuleInstance &Other;
  };

  // (module
  //   (import "host" "f" (func))
  //   (start 0))
  std::array<WasmEdge::Byte, 29> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04,
      0x01, 0x60, 0x00, 0x00, 0x02, 0x0a, 0x01, 0x04, 0x68, 0x6f,
      0x73, 0x74, 0x01, 0x66, 0x00, 0x00, 0x08, 0x01, 0x00};
  Configure Conf;
  Loader::Loader Loader(Conf);
  Validator::Validator Validator(Conf);
  Executor::Executor Executor(Conf);
  Runtime::Instance::ModuleInstance Other("other");
  Runtime::Instance::ModuleInstance HostMod("host");
  Runtime::StoreManager Store;
  HostMod.addHostFunc("f", std::make_unique<RegisterOther>(Store, Other));
  ASSERT_TRUE(Executor.registerModule(Store, HostMod));

  auto Mod = Loader.parseModule(Wasm);
  ASSERT_TRUE(Mod);
  ASSERT_TRUE(Validator.validate(**Mod));
  auto Res = Executor.registerModule(Store, **Mod, "dup");
  ASSERT_FALSE(Res);
  EXPECT_EQ(Res.error(), ErrCode::Value::ModuleNameConflict);
  EXPECT_EQ(Store.findModule("dup"), &Other);
}

TEST(ExecutorRegressionTest, CostLimit) {
  // Test the cost limit.
  //
  //   1.  A loop stops when its instructions exceed the limit.
  //   2.  An if that jumps to its else branch is charged for the else.
  //   3.  A host function is charged its cost.
  //   4.  Each measurement is independent at branches and host calls.
  //   5.  A host callback re-enters Wasm on the same budget.
  //   6.  A host function invoked without a Wasm frame is charged its cost.
  //   7.  A host function changes the limit during the call.
  //   8.  A host function sets the cost table during the call.
  //   9.  A thread-local destructor runs Wasm when its thread ends.
  //  10.  A fault in a host function ends its compiled caller.

  // Host function with a cost of 10.
  class Costly : public Runtime::HostFunction<Costly> {
  public:
    Costly() : HostFunction(10) {}
    Expect<void> body(const Runtime::CallingFrame &) { return {}; }
  };

  // (module
  //   (import "host" "f" (func))
  //   (func (export "loop") (loop (br 0)))
  //   (func (export "else") (param i32)
  //     (if (local.get 0) (then nop) (else nop)))
  //   (func (export "host") (call 0)))
  std::array<WasmEdge::Byte, 87> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
      0x60, 0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x02, 0x0a, 0x01, 0x04,
      0x68, 0x6f, 0x73, 0x74, 0x01, 0x66, 0x00, 0x00, 0x03, 0x04, 0x03,
      0x00, 0x01, 0x00, 0x07, 0x16, 0x03, 0x04, 0x6c, 0x6f, 0x6f, 0x70,
      0x00, 0x01, 0x04, 0x65, 0x6c, 0x73, 0x65, 0x00, 0x02, 0x04, 0x68,
      0x6f, 0x73, 0x74, 0x00, 0x03, 0x0a, 0x19, 0x03, 0x07, 0x00, 0x03,
      0x40, 0x0c, 0x00, 0x0b, 0x0b, 0x0a, 0x00, 0x20, 0x00, 0x04, 0x40,
      0x01, 0x05, 0x01, 0x0b, 0x0b, 0x04, 0x00, 0x10, 0x00, 0x0b};

  // Runs an export under a cost limit, and returns the result and the cost.
  const auto Run = [&Wasm](std::string_view Name, uint64_t Limit,
                           std::vector<ValVariant> Args = {},
                           std::vector<ValType> Types = {}) {
    Configure Conf;
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getStatisticsConfigure().setCostLimit(Limit);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Costly>());
    VM::VM VM(Conf);
    VM.registerModule(HostMod);
    EXPECT_TRUE(VM.loadWasm(Wasm));
    EXPECT_TRUE(VM.validate());
    EXPECT_TRUE(VM.instantiate());
    auto Res = VM.execute(Name, Args, Types);
    return std::pair(std::move(Res), VM.getStatistics().getTotalCost());
  };

  // A loop must stop once its instructions exceed the limit.
  {
    const auto [Res, Cost] = Run("loop", 100);
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_LE(Cost, UINT64_C(100));
  }

  // local.get and if fit in a limit of 2; the else that the if jumps to does
  // not.
  {
    const auto [Res, Cost] =
        Run("else", 2, {ValVariant(UINT32_C(0))}, {ValType(TypeCode::I32)});
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Cost, UINT64_C(2));
    const auto [Enough, Total] =
        Run("else", 100, {ValVariant(UINT32_C(0))}, {ValType(TypeCode::I32)});
    EXPECT_TRUE(Enough);
  }

  // The call fits in a limit of 10; the cost of the host function does not.
  {
    const auto [Res, Cost] = Run("host", 10);
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
    const auto [Enough, Total] = Run("host", 100);
    ASSERT_TRUE(Enough);
    EXPECT_GE(Total, UINT64_C(11));
  }

  // Exercise both branches and a host call with each combination of options.
  for (unsigned Mask = 0; Mask < 8; ++Mask) {
    SCOPED_TRACE(Mask);
    const bool Count = Mask & 1;
    const bool Cost = Mask & 2;
    const bool Time = Mask & 4;
    Configure Conf;
    auto &Options = Conf.getStatisticsConfigure();
    Options.setInstructionCounting(Count);
    Options.setCostMeasuring(Cost);
    Options.setTimeMeasuring(Time);
    Options.setCostLimit(Cost ? 24 : 0);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Costly>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const auto &Stats = VM.getStatistics();
    for (uint32_t Cond : {0U, 1U}) {
      ASSERT_TRUE(
          VM.execute("else", {ValVariant(Cond)}, {ValType(TypeCode::I32)}));
      EXPECT_EQ(Stats.getInstrCount(), Count ? 6U * (Cond + 1) : 0U);
      EXPECT_EQ(Stats.getTotalCost(), Cost ? 6U * (Cond + 1) : 0U);
    }
    ASSERT_TRUE(VM.execute("host"));
    EXPECT_EQ(Stats.getInstrCount(), Count ? 14U : 0U);
    EXPECT_EQ(Stats.getTotalCost(), Cost ? 24U : 0U);
    if (!Time) {
      EXPECT_EQ(Stats.getTotalExecTime().count(), 0);
    }
  }

  // Host function with a cost of 10 that calls the export "else".
  class Reenter : public Runtime::HostFunction<Reenter> {
  public:
    Reenter() : HostFunction(10) {}
    Expect<void> body(const Runtime::CallingFrame &Frame) {
      const auto *Func = Frame.getModule()->findFuncExports("else");
      EXPECTED_TRY(Frame.getExecutor()->invoke(Func, {ValVariant(UINT32_C(0))},
                                               {ValType(TypeCode::I32)}));
      return {};
    }
  };

  // The call and callback fit, but the caller's final end exceeds the limit.
  std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
  Modes.push_back(RunMode::JIT);
  Modes.push_back(RunMode::LazyJIT);
#endif
  for (const auto Mode : Modes) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getStatisticsConfigure().setCostLimit(17);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Reenter>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const auto Result = VM.execute("host");
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(VM.getStatistics().getTotalCost(), 17U);
    VM.getStatistics().clear();
    VM.getStatistics().setCostLimit(18);
    EXPECT_TRUE(VM.execute("host"));
    EXPECT_EQ(VM.getStatistics().getTotalCost(), 18U);
  }

  // The cost fits in a limit of 10. A limit of 9 refuses it and charges
  // nothing.
  {
    Configure Conf;
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Statistics::Statistics Stats;
    Executor::Executor Exec(Conf, &Stats);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Costly>());
    Runtime::StoreManager Store;
    ASSERT_TRUE(Exec.registerModule(Store, HostMod));
    const auto *Func = HostMod.findFuncExports("f");
    ASSERT_NE(Func, nullptr);
    Stats.setCostLimit(10);
    EXPECT_TRUE(Exec.invoke(Func, {}, {}));
    EXPECT_EQ(Stats.getTotalCost(), 10U);
    Stats.clear();
    Stats.setCostLimit(9);
    auto Res = Exec.invoke(Func, {}, {});
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 0U);
  }

  // The new limit applies to the next charge of the caller.
  for (const auto Mode : Modes) {
    SCOPED_TRACE(static_cast<int>(Mode));
    struct Change {
      Statistics::Statistics *Stats;
      bool Raise;
    };
    class Relimit : public Runtime::HostFunction<Relimit> {
    public:
      explicit Relimit(const Change *Target)
          : HostFunction(10), State(Target) {}
      Expect<void> body(const Runtime::CallingFrame &) {
        State->Stats->setCostLimit(State->Raise ? 12
                                                : State->Stats->getTotalCost());
        return {};
      }

    private:
      const Change *State;
    };
    Change State{nullptr, true};
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getStatisticsConfigure().setCostLimit(11);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Relimit>(&State));
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    State.Stats = &Stats;
    // The limit covers the call and the host function. The host function
    // raises it for the final end.
    State.Raise = true;
    EXPECT_TRUE(VM.execute("host"));
    EXPECT_EQ(Stats.getTotalCost(), 12U);
    // The host function lowers the limit to the total. The final end does not
    // fit.
    Stats.clear();
    Stats.setCostLimit(100);
    State.Raise = false;
    const auto Res = VM.execute("host");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Stats.getTotalCost(), 11U);
  }

  // The interpreter charges the new costs at once. Compiled code keeps the
  // costs of its entry until the call returns.
  for (const auto Mode : Modes) {
    SCOPED_TRACE(static_cast<int>(Mode));
    class Retable : public Runtime::HostFunction<Retable> {
    public:
      explicit Retable(Statistics::Statistics *const *Target)
          : HostFunction(10), Stats(Target) {}
      Expect<void> body(const Runtime::CallingFrame &) {
        const std::vector<uint64_t> Costs(UINT16_MAX + 1U, 3);
        (*Stats)->setCostTable(Costs);
        return {};
      }

    private:
      Statistics::Statistics *const *Stats;
    };
    Statistics::Statistics *Target = nullptr;
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Retable>(&Target));
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    Target = &Stats;
    // The call costs 1 and the host function 10. The final end costs 3 or 1.
    EXPECT_TRUE(VM.execute("host"));
    EXPECT_EQ(Stats.getTotalCost(), Mode == RunMode::Interpreter ? 14U : 12U);
    // The next call has the new costs in every engine.
    Stats.clear();
    EXPECT_TRUE(VM.execute("host"));
    EXPECT_EQ(Stats.getTotalCost(), 16U);
  }

  // The object is made before the first call of the thread, so it ends after
  // the executor's thread-local data. The caller keeps its cell in a callback.
  {
    struct AtExit {
      std::function<void()> Run;
      ~AtExit() {
        if (Run) {
          Run();
        }
      }
    };
    Configure Conf;
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Reenter>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const auto Call = [&VM] { return VM.execute("host").has_value(); };
    bool First = false;
    bool Last = false;
    std::thread Worker([&] {
      thread_local AtExit Final;
      Final.Run = [&] { Last = Call(); };
      First = Call();
    });
    Worker.join();
    EXPECT_TRUE(First);
    EXPECT_TRUE(Last);
    EXPECT_EQ(VM.getStatistics().getTotalCost(), 36U);
  }

#ifdef WASMEDGE_USE_LLVM
  // The fault handler lands in the compiled caller, so the host function does
  // not return. The limit is the exact cost of the two calls that follow.
  {
    class Faulty : public Runtime::HostFunction<Faulty> {
    public:
      Faulty() : HostFunction(10) {}
      Expect<void> body(const Runtime::CallingFrame &) {
        Fault::emitFault(ErrCode::Value::MemoryOutOfBounds);
      }
    };
    Configure Conf;
    Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Runtime::Instance::ModuleInstance HostMod("host");
    HostMod.addHostFunc("f", std::make_unique<Faulty>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto &Stats = VM.getStatistics();
    const auto Res = VM.execute("host");
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::MemoryOutOfBounds);
    EXPECT_EQ(Stats.getTotalCost(), 11U);
    const auto Call = [&VM] {
      return VM
          .execute("else", {ValVariant(UINT32_C(0))}, {ValType(TypeCode::I32)})
          .has_value();
    };
    Stats.setCostLimit(23);
    EXPECT_TRUE(Call());
    bool Other = false;
    std::thread Worker([&] { Other = Call(); });
    Worker.join();
    EXPECT_TRUE(Other);
    EXPECT_EQ(Stats.getTotalCost(), 23U);
  }
#endif
}

TEST(ExecutorRegressionTest, SharedCostLimit) {
  // Test one cost limit shared by two threads.
  //
  //   1.  A thread waits in a host function while another uses the limit.
  //   2.  A host function charges, refunds, reads and clears the total.
  //   3.  A host function calls host functions, then waits.
  //   4.  A thread waits in memory.atomic.wait while another uses the limit.
  //   5.  A reader sees the spent total while a loop runs.
  //   6.  A log callback clears and charges during a trap.
  //   7.  A log callback waits while another thread clears the total.
  //   8.  Two threads trap while the log callback clears the total.
  //   9.  A host function logs, runs Wasm, then waits.

  // Host function with a cost. Its body is a callable of the test.
  class Hosted : public Runtime::HostFunction<Hosted> {
  public:
    using Body = std::function<Expect<void>(const Runtime::CallingFrame &)>;
    Hosted(uint64_t Units, Body Fn) : HostFunction(Units), Run(std::move(Fn)) {}
    Expect<void> body(const Runtime::CallingFrame &Frame) { return Run(Frame); }

  private:
    Body Run;
  };

  // (module
  //   (import "host" "mark" (func $mark))
  //   (import "host" "pause" (func $pause))
  //   (import "host" "probe" (func $probe))
  //   (import "host" "nest" (func $nest))
  //   (memory 1 1 shared)
  //   (func $spin (export "spin") (param i32)
  //     loop local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0 end)
  //   (func (export "pause") call $pause)
  //   (func (export "probe") call $probe)
  //   (func (export "nest") call $nest)
  //   (func (export "trap") unreachable)
  //   (func (export "hold")
  //     call $mark
  //     loop i32.const 0 i32.atomic.load i32.eqz br_if 0 end)
  //   (func (export "wait") (param i32)
  //     call $mark
  //     i32.const 0 i32.const 0 i64.const -1 memory.atomic.wait32 drop
  //     local.get 0 call $spin)
  //   (func (export "wake")
  //     i32.const 0 i32.const 1 i32.atomic.store
  //     i32.const 0 i32.const 1 memory.atomic.notify drop)
  //   (func (export "reset") i32.const 0 i32.const 0 i32.atomic.store))
  const std::array<WasmEdge::Byte, 263> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
      0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x02, 0x33, 0x04, 0x04, 0x68, 0x6f,
      0x73, 0x74, 0x04, 0x6d, 0x61, 0x72, 0x6b, 0x00, 0x00, 0x04, 0x68, 0x6f,
      0x73, 0x74, 0x05, 0x70, 0x61, 0x75, 0x73, 0x65, 0x00, 0x00, 0x04, 0x68,
      0x6f, 0x73, 0x74, 0x05, 0x70, 0x72, 0x6f, 0x62, 0x65, 0x00, 0x00, 0x04,
      0x68, 0x6f, 0x73, 0x74, 0x04, 0x6e, 0x65, 0x73, 0x74, 0x00, 0x00, 0x03,
      0x0a, 0x09, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x05,
      0x04, 0x01, 0x03, 0x01, 0x01, 0x07, 0x43, 0x09, 0x04, 0x73, 0x70, 0x69,
      0x6e, 0x00, 0x04, 0x05, 0x70, 0x61, 0x75, 0x73, 0x65, 0x00, 0x05, 0x05,
      0x70, 0x72, 0x6f, 0x62, 0x65, 0x00, 0x06, 0x04, 0x6e, 0x65, 0x73, 0x74,
      0x00, 0x07, 0x04, 0x74, 0x72, 0x61, 0x70, 0x00, 0x08, 0x04, 0x68, 0x6f,
      0x6c, 0x64, 0x00, 0x09, 0x04, 0x77, 0x61, 0x69, 0x74, 0x00, 0x0a, 0x04,
      0x77, 0x61, 0x6b, 0x65, 0x00, 0x0b, 0x05, 0x72, 0x65, 0x73, 0x65, 0x74,
      0x00, 0x0c, 0x0a, 0x67, 0x09, 0x0e, 0x00, 0x03, 0x40, 0x20, 0x00, 0x41,
      0x01, 0x6b, 0x22, 0x00, 0x0d, 0x00, 0x0b, 0x0b, 0x04, 0x00, 0x10, 0x01,
      0x0b, 0x04, 0x00, 0x10, 0x02, 0x0b, 0x04, 0x00, 0x10, 0x03, 0x0b, 0x03,
      0x00, 0x00, 0x0b, 0x10, 0x00, 0x10, 0x00, 0x03, 0x40, 0x41, 0x00, 0xfe,
      0x10, 0x02, 0x00, 0x45, 0x0d, 0x00, 0x0b, 0x0b, 0x13, 0x00, 0x10, 0x00,
      0x41, 0x00, 0x41, 0x00, 0x42, 0x7f, 0xfe, 0x01, 0x02, 0x00, 0x1a, 0x20,
      0x00, 0x10, 0x04, 0x0b, 0x13, 0x00, 0x41, 0x00, 0x41, 0x01, 0xfe, 0x17,
      0x02, 0x00, 0x41, 0x00, 0x41, 0x01, 0xfe, 0x00, 0x02, 0x00, 0x1a, 0x0b,
      0x0a, 0x00, 0x41, 0x00, 0x41, 0x00, 0xfe, 0x17, 0x02, 0x00, 0x0b};

  std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
  Modes.push_back(RunMode::JIT);
  Modes.push_back(RunMode::LazyJIT);
#endif
  for (const auto Mode : Modes) {
    SCOPED_TRACE(static_cast<int>(Mode));
    Configure Conf;
    Conf.addProposal(Proposal::Threads);
    Conf.getRuntimeConfigure().setRunMode(Mode);
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Runtime::Instance::ModuleInstance HostMod("host");
    VM::VM VM(Conf);
    auto &Stats = VM.getStatistics();

    std::atomic<bool> Entered{false};
    std::atomic<bool> Release{false};
    bool ClearInside = false;
    bool Reenter = false;
    std::array<uint64_t, 3> Seen{};
    std::array<ErrCode, 3> Inner{};
    bool Added = false;
    const auto Succeed = [](const Runtime::CallingFrame &) -> Expect<void> {
      return {};
    };
    HostMod.addHostFunc(
        "mark",
        std::make_unique<Hosted>(
            UINT64_C(0), [&](const Runtime::CallingFrame &) -> Expect<void> {
              Entered = true;
              return {};
            }));
    HostMod.addHostFunc(
        "pause",
        std::make_unique<Hosted>(
            UINT64_C(3),
            [&](const Runtime::CallingFrame &Frame) -> Expect<void> {
              if (Reenter) {
                const std::array<ValVariant, 1> Args{
                    ValVariant(UINT32_C(1000))};
                const std::array<ValType, 1> Types{ValType(TypeCode::I32)};
                spdlog::error("message of a host function"sv);
                EXPECT_TRUE(Frame.getExecutor()->invoke(
                    VM.getActiveModule()->findFuncExports("spin"), Args,
                    Types));
              }
              Entered = true;
              while (!Release.load()) {
                std::this_thread::yield();
              }
              return {};
            }));
    HostMod.addHostFunc(
        "probe",
        std::make_unique<Hosted>(
            UINT64_C(10), [&](const Runtime::CallingFrame &) -> Expect<void> {
              Seen[0] = Stats.getTotalCost();
              EXPECT_TRUE(Stats.addCost(5));
              Seen[1] = Stats.getTotalCost();
              EXPECT_TRUE(Stats.subCost(2));
              Seen[2] = Stats.getTotalCost();
              if (ClearInside) {
                Stats.clear();
              }
              return {};
            }));
    HostMod.addHostFunc("costly",
                        std::make_unique<Hosted>(UINT64_MAX, Succeed));
    HostMod.addHostFunc(
        "failing",
        std::make_unique<Hosted>(
            UINT64_C(2), [](const Runtime::CallingFrame &) -> Expect<void> {
              return Unexpect(ErrCode::Value::HostFuncError);
            }));
    HostMod.addHostFunc("cheap",
                        std::make_unique<Hosted>(UINT64_C(3), Succeed));
    HostMod.addHostFunc(
        "nest", std::make_unique<Hosted>(
                    UINT64_C(10),
                    [&](const Runtime::CallingFrame &Frame) -> Expect<void> {
                      size_t Index = 0;
                      for (const auto Name : {"costly", "failing", "cheap"}) {
                        const auto Res = Frame.getExecutor()->invoke(
                            HostMod.findFuncExports(Name), {}, {});
                        Inner[Index++] = Res ? ErrCode() : Res.error();
                      }
                      Entered = true;
                      while (!Release.load()) {
                        std::this_thread::yield();
                      }
                      Added = Stats.addCost(1);
                      return {};
                    }));
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());

    // Runs an export. Each count is an i32 argument.
    const auto Exec = [&VM](std::string_view Name,
                            std::vector<uint32_t> Counts = {}) {
      const std::vector<ValVariant> Args(Counts.begin(), Counts.end());
      const std::vector<ValType> Types(Args.size(), ValType(TypeCode::I32));
      return VM.execute(Name, Args, Types);
    };
    // Runs an export and returns one when the limit stops it.
    const auto Fails = [&](std::string_view Name,
                           std::vector<uint32_t> Counts = {}) -> uint64_t {
      const auto Res = Exec(Name, std::move(Counts));
      if (Res) {
        return 0;
      }
      EXPECT_EQ(Res.error(), ErrCode::Value::CostLimitExceeded);
      return 1;
    };
    // Clears the wake word, the flags and the total. The limit is the maximum.
    const auto Reset = [&] {
      Stats.clear();
      Stats.setCostLimit(UINT64_MAX);
      EXPECT_TRUE(Exec("reset"));
      Entered = false;
      Release = false;
      Stats.clear();
    };
    // Measures an export when nothing blocks it.
    const auto CostOf = [&](std::string_view Name,
                            std::vector<uint32_t> Counts = {}) {
      Reset();
      Release = true;
      EXPECT_TRUE(Exec("wake"));
      Stats.clear();
      EXPECT_TRUE(Exec(Name, std::move(Counts)));
      return Stats.getTotalCost();
    };
    // Runs First on a second thread and a loop here while First waits. Returns
    // the number of calls that the limit stopped.
    const auto Overlap = [&](std::string_view First,
                             const std::vector<uint32_t> &Counts, bool ByWake) {
      std::atomic<uint64_t> Failed{0};
      std::atomic<bool> Done{false};
      std::thread Worker([&] {
        Failed += Fails(First, Counts);
        Done = true;
      });
      while (!Entered.load() && !Done.load()) {
        std::this_thread::yield();
      }
      Failed += Fails("spin", {1000});
      if (ByWake) {
        Failed += Fails("wake");
      } else {
        Release = true;
      }
      Worker.join();
      return Failed.load();
    };
    const uint64_t Spin = CostOf("spin", {1000});
    const uint64_t Pause = CostOf("pause");
    const uint64_t Nest = CostOf("nest");
    const uint64_t Wait = CostOf("wait", {64});
    const uint64_t Wake = CostOf("wake");
    // The exact limit lets both threads finish. One unit less stops one call.
    const auto Check = [&](std::string_view First,
                           const std::vector<uint32_t> &Counts, uint64_t Cost,
                           bool ByWake) {
      SCOPED_TRACE(First);
      for (const uint64_t Shortfall : {0U, 1U}) {
        SCOPED_TRACE(Shortfall);
        Reset();
        Stats.setCostLimit(Cost + Spin - Shortfall);
        EXPECT_EQ(Overlap(First, Counts, ByWake), Shortfall);
        EXPECT_EQ(Stats.getTotalCost(), Stats.getCostLimit());
      }
    };

    // The second thread uses the rest of the limit during the host function.
    Check("pause", {}, Pause, false);

    // The call and the host cost come before the body. The end comes after it.
    Reset();
    ASSERT_TRUE(Exec("probe"));
    EXPECT_EQ(Seen, (std::array<uint64_t, 3>{11, 16, 14}));
    EXPECT_EQ(Stats.getTotalCost(), 15U);
    ClearInside = true;
    Stats.clear();
    ASSERT_TRUE(Exec("probe"));
    EXPECT_EQ(Stats.getTotalCost(), 1U);
    ClearInside = false;

    // A refused cost adds nothing. A failed host function keeps its cost.
    EXPECT_EQ(Nest, 18U);
    Check("nest", {}, Nest, false);
    EXPECT_EQ(Inner[0], ErrCode::Value::CostLimitExceeded);
    EXPECT_EQ(Inner[1], ErrCode::Value::HostFuncError);
    EXPECT_EQ(Inner[2], ErrCode::Value::Success);
    EXPECT_TRUE(Added);

    // The second thread wakes the first one, which then runs a loop.
    Check("wait", {64}, Wait + Wake, true);

    // The total does not go down, and it is not above the final total.
    {
      Reset();
      std::atomic<bool> Done{false};
      std::thread Worker([&] {
        EXPECT_TRUE(Exec("hold"));
        Done = true;
      });
      while (!Entered.load() && !Done.load()) {
        std::this_thread::yield();
      }
      const auto Early = Stats.getTotalCost();
      const auto Later = Stats.getTotalCost();
      EXPECT_TRUE(Exec("wake"));
      Worker.join();
      const auto Final = Stats.getTotalCost();
      EXPECT_GT(Early, 0U);
      EXPECT_LE(Early, Later);
      EXPECT_LE(Later, Final);
    }

    // The callback runs for each error message. The next call is exact.
    {
      Reset();
      std::atomic<uint64_t> Calls{0};
      const auto Logger = spdlog::default_logger();
      WasmEdge::Log::setLoggingCallback([&](const spdlog::details::log_msg &) {
        ++Calls;
        Stats.clear();
        EXPECT_EQ(Stats.getTotalCost(), 0U);
        EXPECT_TRUE(Stats.addCost(1));
      });
      const auto Res = Exec("trap");
      spdlog::set_default_logger(Logger);
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::Unreachable);
      EXPECT_GT(Calls.load(), 0U);
      Stats.clear();
      Stats.setCostLimit(Spin);
      EXPECT_TRUE(Exec("spin", {1000}));
      EXPECT_EQ(Stats.getTotalCost(), Spin);
    }

    // The thread that traps holds no part while the callback runs.
    {
      Reset();
      Stats.setCostLimit(UINT64_C(1) << 20);
      std::atomic<bool> Waiting{false};
      std::atomic<bool> Resume{false};
      std::atomic<bool> Done{false};
      const auto Logger = spdlog::default_logger();
      WasmEdge::Log::setLoggingCallback([&](const spdlog::details::log_msg &) {
        Waiting = true;
        while (!Resume.load()) {
          std::this_thread::yield();
        }
      });
      std::thread Worker([&] {
        EXPECT_FALSE(Exec("trap"));
        Done = true;
      });
      while (!Waiting.load() && !Done.load()) {
        std::this_thread::yield();
      }
      EXPECT_TRUE(Waiting.load());
      // The ledger refuses a cost only when no part is out.
      EXPECT_FALSE(Stats.addCost(UINT64_MAX));
      Resume = true;
      Worker.join();
      spdlog::set_default_logger(Logger);
      Stats.clear();
      Stats.setCostLimit(Spin);
      EXPECT_TRUE(Exec("spin", {1000}));
      EXPECT_EQ(Stats.getTotalCost(), Spin);
    }

    // A thread that waits for the callback of the other one holds no part.
    {
      Reset();
      Stats.setCostLimit(UINT64_C(1) << 20);
      const auto Logger = spdlog::default_logger();
      WasmEdge::Log::setLoggingCallback([&](const spdlog::details::log_msg &) {
        EXPECT_FALSE(Stats.addCost(UINT64_MAX));
      });
      const auto Trap = [&] {
        for (uint32_t I = 0; I < 100; ++I) {
          EXPECT_FALSE(Exec("trap"));
        }
      };
      std::thread Worker(Trap);
      Trap();
      Worker.join();
      spdlog::set_default_logger(Logger);
    }

    // A log call in a host function finds no cell of the thread, and the inner
    // call takes a new one. The level keeps its statistics report out.
    {
      const auto Logger = spdlog::default_logger();
      WasmEdge::Log::setLoggingCallback(
          [](const spdlog::details::log_msg &) {});
      spdlog::default_logger()->set_level(spdlog::level::err);
      Reenter = true;
      Check("pause", {}, Pause + Spin, false);
      Reenter = false;
      spdlog::set_default_logger(Logger);
    }

    // Each mode ran the engine that it names.
    const auto *Func = VM.getActiveModule()->findFuncExports("spin");
    ASSERT_NE(Func, nullptr);
    EXPECT_EQ(Func->isCompiledFunction(), Mode != RunMode::Interpreter);
  }
}

TEST(ExecutorRegressionTest, ControlInstruction) {
  // Test control instructions.
  //
  //   1.  return_call to an imported host function returns to the caller of the
  //       caller.
  //   2.  Deep recursion traps with a set and with the default call stack
  //       limit.
  //   3.  throw_ref rethrows the captured payload.
  //   4.  A throw that reaches a pile of stale try_table handlers keeps the
  //       value stack intact.
  //   5.  throw_ref of a null reference traps.

  // return_call to an imported host function must return to the caller's
  // caller; it crashed or looped forever depending on the arity.
  {
    // (module
    //   (import "host" "add_one" (func $h (param i32) (result i32)))
    //   (func $f2 (param i32 i32) (result i32)
    //     local.get 0
    //     return_call $h)
    //   (func $f1 (param i32) (result i32)
    //     local.get 0
    //     return_call $h)
    //   (func (export "run_more") (result i32)
    //     i32.const 41
    //     i32.const 99
    //     call $f2)
    //   (func (export "run_eq") (result i32)
    //     i32.const 7
    //     call $f1))
    std::array<WasmEdge::Byte, 129> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x10, 0x03, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x60, 0x00,
        0x01, 0x7f, 0x02, 0x10, 0x01, 0x04, 0x68, 0x6f, 0x73, 0x74, 0x07, 0x61,
        0x64, 0x64, 0x5f, 0x6f, 0x6e, 0x65, 0x00, 0x00, 0x03, 0x05, 0x04, 0x01,
        0x00, 0x02, 0x02, 0x07, 0x15, 0x02, 0x08, 0x72, 0x75, 0x6e, 0x5f, 0x6d,
        0x6f, 0x72, 0x65, 0x00, 0x03, 0x06, 0x72, 0x75, 0x6e, 0x5f, 0x65, 0x71,
        0x00, 0x04, 0x0a, 0x20, 0x04, 0x06, 0x00, 0x20, 0x00, 0x12, 0x00, 0x0b,
        0x06, 0x00, 0x20, 0x00, 0x12, 0x00, 0x0b, 0x09, 0x00, 0x41, 0x29, 0x41,
        0xe3, 0x00, 0x10, 0x01, 0x0b, 0x06, 0x00, 0x41, 0x07, 0x10, 0x02, 0x0b,
        0x00, 0x13, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x0c, 0x03, 0x00, 0x01,
        0x68, 0x01, 0x02, 0x66, 0x32, 0x02, 0x02, 0x66, 0x31};

    // The caller has more params than the callee (was a crash).
    {
      Configure Conf;
      TailCallHostModule HostMod;
      VM::VM VM(Conf);
      VM.registerModule(HostMod);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Res = VM.execute("run_more");
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 42);
      auto Args = HostMod.getArgs();
      ASSERT_EQ(Args.size(), 1);
      EXPECT_EQ(Args[0], 41);
    }

    // The caller and the callee have equal arity (was an infinite loop).
    {
      Configure Conf;
      TailCallHostModule HostMod;
      VM::VM VM(Conf);
      VM.registerModule(HostMod);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Res = VM.execute("run_eq");
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 8);
      auto Args = HostMod.getArgs();
      ASSERT_EQ(Args.size(), 1);
      EXPECT_EQ(Args[0], 7);
    }
  }

  // Deep recursion must trap with CallStackExhausted instead of overflowing the
  // host stack, both with MaxStackSize set and with the default limit.
  {
    // f(n) = n ? f(n-1) : 0 without tail calls.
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
    //     end
    //   )
    // )
    std::array<WasmEdge::Byte, 70> RecurseWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
        0x01, 0x7e, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x07, 0x05, 0x01, 0x01,
        0x66, 0x00, 0x00, 0x0a, 0x14, 0x01, 0x12, 0x00, 0x20, 0x00, 0x50, 0x04,
        0x7e, 0x42, 0x00, 0x05, 0x20, 0x00, 0x42, 0x01, 0x7d, 0x10, 0x00, 0x0b,
        0x0b, 0x00, 0x13, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x04, 0x01, 0x00,
        0x01, 0x66, 0x02, 0x06, 0x01, 0x00, 0x01, 0x00, 0x01, 0x6e};

    const std::vector<ValType> ParamTypes = {ValType(TypeCode::I64)};
    {
      Configure Conf;
      Conf.getRuntimeConfigure().setMaxStackSize(UINT64_C(64) << 10);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(RecurseWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Result = VM.execute("f", {ValVariant(UINT64_C(5000))}, ParamTypes);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);
      EXPECT_EQ(Result.error().getErrCodePhase(), WasmPhase::Execution);
    }
    // The default MaxStackSize of 0 recurses deeper than the compiled-code
    // default allows, but runaway recursion still traps.
    {
      Configure Conf;
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(RecurseWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      EXPECT_TRUE(VM.execute("f", {ValVariant(UINT64_C(20000))}, ParamTypes));
      auto Result =
          VM.execute("f", {ValVariant(UINT64_C(100000000))}, ParamTypes);
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);
    }
  }

  // throw_ref must rethrow the captured payload, not garbage from the stack.
  {
    // throw_ref of (ref null $point) must trap at struct.get.
    {
      // (module
      //   (type $point (struct (field i32)))
      //   (tag $e (param (ref null $point)))
      //   (func (export "main") (result i32)
      //     (local $exn exnref)
      //     block $h (result (ref null $point) exnref)
      //       try_table (catch_ref $e $h)
      //         ref.null $point
      //         throw $e
      //       end
      //       unreachable
      //     end
      //     local.set $exn
      //     drop
      //     block $h2 (result (ref null $point))
      //       try_table (catch $e $h2)
      //         local.get $exn
      //         throw_ref
      //       end
      //       unreachable
      //     end
      //     struct.get $point 0))
      std::array<WasmEdge::Byte, 139> ThrowRefNullPayloadWasm{
          0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x14, 0x04,
          0x5f, 0x01, 0x7f, 0x00, 0x60, 0x01, 0x63, 0x00, 0x00, 0x60, 0x00,
          0x01, 0x7f, 0x60, 0x00, 0x02, 0x63, 0x00, 0x69, 0x03, 0x02, 0x01,
          0x02, 0x0d, 0x03, 0x01, 0x00, 0x01, 0x07, 0x08, 0x01, 0x04, 0x6d,
          0x61, 0x69, 0x6e, 0x00, 0x00, 0x0a, 0x2b, 0x01, 0x29, 0x01, 0x01,
          0x69, 0x02, 0x03, 0x1f, 0x40, 0x01, 0x01, 0x00, 0x00, 0xd0, 0x00,
          0x08, 0x00, 0x0b, 0x00, 0x0b, 0x21, 0x00, 0x1a, 0x02, 0x63, 0x00,
          0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x20, 0x00, 0x0a, 0x0b, 0x00,
          0x0b, 0xfb, 0x02, 0x00, 0x00, 0x0b, 0x00, 0x2b, 0x04, 0x6e, 0x61,
          0x6d, 0x65, 0x02, 0x08, 0x01, 0x00, 0x01, 0x00, 0x03, 0x65, 0x78,
          0x6e, 0x03, 0x0a, 0x01, 0x00, 0x02, 0x00, 0x01, 0x68, 0x02, 0x02,
          0x68, 0x32, 0x04, 0x08, 0x01, 0x00, 0x05, 0x70, 0x6f, 0x69, 0x6e,
          0x74, 0x0b, 0x04, 0x01, 0x00, 0x01, 0x65};

      Configure Conf;
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(ThrowRefNullPayloadWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Result = VM.execute("main");
      ASSERT_FALSE(Result);
      EXPECT_EQ(Result.error(), ErrCode::Value::AccessNullStruct);
    }

    // A multi-param (i32 i64) round-trip yields 7 + 1000.
    {
      // (module
      //   (tag $err (param i32 i64))
      //   (func (export "main") (result i32)
      //     (local $exn exnref)
      //     block $h1 (result i32 i64 exnref)
      //       try_table (catch_ref $err $h1)
      //         i32.const 7
      //         i64.const 1000
      //         throw $err
      //       end
      //       unreachable
      //     end
      //     local.set $exn
      //     drop
      //     drop
      //     block $h2 (result i32 i64)
      //       try_table (catch $err $h2)
      //         local.get $exn
      //         throw_ref
      //       end
      //       unreachable
      //     end
      //     i32.wrap_i64
      //     i32.add))
      std::array<WasmEdge::Byte, 134> ThrowRefMultiParamWasm{
          0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x15, 0x04,
          0x60, 0x02, 0x7f, 0x7e, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x60, 0x00,
          0x03, 0x7f, 0x7e, 0x69, 0x60, 0x00, 0x02, 0x7f, 0x7e, 0x03, 0x02,
          0x01, 0x01, 0x0d, 0x03, 0x01, 0x00, 0x00, 0x07, 0x08, 0x01, 0x04,
          0x6d, 0x61, 0x69, 0x6e, 0x00, 0x00, 0x0a, 0x2c, 0x01, 0x2a, 0x01,
          0x01, 0x69, 0x02, 0x02, 0x1f, 0x40, 0x01, 0x01, 0x00, 0x00, 0x41,
          0x07, 0x42, 0xe8, 0x07, 0x08, 0x00, 0x0b, 0x00, 0x0b, 0x21, 0x00,
          0x1a, 0x1a, 0x02, 0x03, 0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x20,
          0x00, 0x0a, 0x0b, 0x00, 0x0b, 0xa7, 0x6a, 0x0b, 0x00, 0x24, 0x04,
          0x6e, 0x61, 0x6d, 0x65, 0x02, 0x08, 0x01, 0x00, 0x01, 0x00, 0x03,
          0x65, 0x78, 0x6e, 0x03, 0x0b, 0x01, 0x00, 0x02, 0x00, 0x02, 0x68,
          0x31, 0x02, 0x02, 0x68, 0x32, 0x0b, 0x06, 0x01, 0x00, 0x03, 0x65,
          0x72, 0x72};

      Configure Conf;
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(ThrowRefMultiParamWasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Result = VM.execute("main");
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1007U);
    }
  }

  // Stale try_table handlers stranded by a loop must not pile up and corrupt
  // the value stack.
  {
    // (module
    //   (tag $tx)
    //   (tag $ty (param i32 i32))
    //   (func (export "go") (local $i i32)
    //     (loop $L
    //       (block $out
    //         ;; raise the stack so try_table $A records a high VPos
    //         (i32.const 1) (i32.const 1) (i32.const 1) (i32.const 1)
    //         (try_table $A (catch $tx $out)
    //           (br $out))          ;; leave $A without running its end: stale
    //         unreachable)
    //       ;; every iteration strands another handler, all sharing one Try
    //       (local.set $i (i32.add (local.get $i) (i32.const 1)))
    //       (br_if $L (i32.lt_u (local.get $i) (i32.const 3))))
    //     (try_table $B (catch $tx 0)
    //       (i32.const 7) (i32.const 8)
    //       (throw $ty))))          ;; uncaught: search reaches the stale pile
    std::array<WasmEdge::Byte, 97> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x09, 0x02,
        0x60, 0x00, 0x00, 0x60, 0x02, 0x7f, 0x7f, 0x00, 0x03, 0x02, 0x01,
        0x00, 0x0d, 0x05, 0x02, 0x00, 0x00, 0x00, 0x01, 0x07, 0x06, 0x01,
        0x02, 0x67, 0x6f, 0x00, 0x00, 0x0a, 0x39, 0x01, 0x37, 0x01, 0x01,
        0x7f, 0x03, 0x40, 0x02, 0x40, 0x41, 0x01, 0x41, 0x01, 0x41, 0x01,
        0x41, 0x01, 0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x0c, 0x01, 0x0b,
        0x00, 0x0b, 0x20, 0x00, 0x41, 0x01, 0x6a, 0x21, 0x00, 0x20, 0x00,
        0x41, 0x03, 0x49, 0x0d, 0x00, 0x0b, 0x1f, 0x40, 0x01, 0x00, 0x00,
        0x00, 0x41, 0x07, 0x41, 0x08, 0x08, 0x01, 0x0b, 0x0b};

    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto Result = VM.execute("go");
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::UncaughtException)
        << "handlers stranded by a loop must not survive to corrupt the stack";
  }

  // throw_ref of a null exception reference must trap.
  {
    // (module (func (export "throw_ref_null") ref.null exn throw_ref))
    std::array<WasmEdge::Byte, 47> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
        0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x07, 0x12, 0x01, 0x0e, 0x74, 0x68,
        0x72, 0x6f, 0x77, 0x5f, 0x72, 0x65, 0x66, 0x5f, 0x6e, 0x75, 0x6c, 0x6c,
        0x00, 0x00, 0x0a, 0x07, 0x01, 0x05, 0x00, 0xd0, 0x69, 0x0a, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      auto Res = VM.execute("throw_ref_null");
      ASSERT_FALSE(Res);
      EXPECT_EQ(Res.error(), ErrCode::Value::AccessNullException);
    }
  }
}

TEST(ExecutorRegressionTest, ReferenceInstruction) {
  // Test reference instructions.
  //
  //   1.  ref.test on externalized references, null and non-null, against the
  //       nullable and the non-nullable extern targets.
  //   2.  ref.test, ref.cast, and br_on_cast on a null from a concrete-typed
  //       table.
  //   3.  ref.test and ref.cast on null locals and globals of concrete and
  //       abstract types.
  //   4.  ref.test, ref.as_non_null, and br_on_cast on references from the
  //       host, typed by their values.
  //   5.  extern.convert_any and any.convert_extern of a reference handed to
  //       the host and back.
  //   6.  struct.new and ref.func results: only a reference to a function
  //       instance is retrieved as a function.

  // ref.test on externalized refs, null and non-null, against the nullable and
  // the non-nullable extern targets.
  {
    // (module
    //   (type (;0;) (func (param anyref) (result i32)))
    //   (type (;1;) (func (param externref) (result i32)))
    //
    //   ;; Func 0: externalize anyref, then ref.test (ref null extern)
    //   (func (;0;) (type 0) (param anyref) (result i32)
    //     local.get 0
    //     extern.convert_any
    //     ref.test (ref null extern)
    //   )
    //
    //   ;; Func 1: externalize anyref, then ref.test (ref extern)
    //   (func (;1;) (type 0) (param anyref) (result i32)
    //     local.get 0
    //     extern.convert_any
    //     ref.test (ref extern)
    //   )
    //
    //   ;; Func 2: internalize externref, externalize, ref.test (ref null
    //   ;; extern)
    //   (func (;2;) (type 1) (param externref) (result i32)
    //     local.get 0
    //     any.convert_extern
    //     extern.convert_any
    //     ref.test (ref null extern)
    //   )
    //
    //   ;; Func 3: internalize externref, externalize, ref.test (ref extern)
    //   (func (;3;) (type 1) (param externref) (result i32)
    //     local.get 0
    //     any.convert_extern
    //     extern.convert_any
    //     ref.test (ref extern)
    //   )
    //
    //   (export "test_nullable" (func 0))
    //   (export "test_nonnull" (func 1))
    //   (export "test_ext_nullable" (func 2))
    //   (export "test_ext_nonnull" (func 3))
    // )
    std::array<WasmEdge::Byte, 148> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x02, 0x60,
        0x01, 0x6e, 0x01, 0x7f, 0x60, 0x01, 0x6f, 0x01, 0x7f, 0x03, 0x05, 0x04,
        0x00, 0x00, 0x01, 0x01, 0x07, 0x47, 0x04, 0x0d, 0x74, 0x65, 0x73, 0x74,
        0x5f, 0x6e, 0x75, 0x6c, 0x6c, 0x61, 0x62, 0x6c, 0x65, 0x00, 0x00, 0x0c,
        0x74, 0x65, 0x73, 0x74, 0x5f, 0x6e, 0x6f, 0x6e, 0x6e, 0x75, 0x6c, 0x6c,
        0x00, 0x01, 0x11, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x65, 0x78, 0x74, 0x5f,
        0x6e, 0x75, 0x6c, 0x6c, 0x61, 0x62, 0x6c, 0x65, 0x00, 0x02, 0x10, 0x74,
        0x65, 0x73, 0x74, 0x5f, 0x65, 0x78, 0x74, 0x5f, 0x6e, 0x6f, 0x6e, 0x6e,
        0x75, 0x6c, 0x6c, 0x00, 0x03, 0x0a, 0x2d, 0x04, 0x09, 0x00, 0x20, 0x00,
        0xfb, 0x1b, 0xfb, 0x15, 0x6f, 0x0b, 0x09, 0x00, 0x20, 0x00, 0xfb, 0x1b,
        0xfb, 0x14, 0x6f, 0x0b, 0x0b, 0x00, 0x20, 0x00, 0xfb, 0x1a, 0xfb, 0x1b,
        0xfb, 0x15, 0x6f, 0x0b, 0x0b, 0x00, 0x20, 0x00, 0xfb, 0x1a, 0xfb, 0x1b,
        0xfb, 0x14, 0x6f, 0x0b};

    WasmEdge::Configure Conf;
    WasmEdge::VM::VM VM(Conf);

    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());

    // Non-null anyref: the value stays as it is and is seen as a non-null
    // extern reference, so it matches both targets.
    {
      int DummyObj = 42;
      RefVariant AnyRefVal(ValType(TypeCode::RefNull, TypeCode::AnyRef),
                           reinterpret_cast<void *>(&DummyObj));

      std::vector<ValVariant> Params = {ValVariant(AnyRefVal)};
      std::vector<ValType> ParamTypes = {ValType(TypeCode::AnyRef)};

      // extern.convert_any + ref.test (ref null extern)
      {
        auto Result = VM.execute("test_nullable", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Non-null externalized anyref should match (ref null extern)";
      }

      // extern.convert_any + ref.test (ref extern)
      {
        auto Result = VM.execute("test_nonnull", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Non-null externalized anyref should match (ref extern)";
      }
    }

    // Null anyref: externalized to (ref null noextern), so it matches only the
    // nullable target.
    {
      RefVariant NullAnyRef(ValType(TypeCode::RefNull, TypeCode::NullRef));

      std::vector<ValVariant> Params = {ValVariant(NullAnyRef)};
      std::vector<ValType> ParamTypes = {ValType(TypeCode::AnyRef)};

      // extern.convert_any on null + ref.test (ref null extern)
      {
        auto Result = VM.execute("test_nullable", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Null externalized anyref should match (ref null extern)";
      }

      // extern.convert_any on null + ref.test (ref extern)
      {
        auto Result = VM.execute("test_nonnull", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 0U)
            << "Null externalized anyref should NOT match (ref extern)";
      }
    }

    // Non-null externref round-trip: internalized and externalized back as it
    // is, so it matches both targets.
    {
      int DummyObj = 42;
      RefVariant ExternRefVal(&DummyObj);

      std::vector<ValVariant> Params = {ValVariant(ExternRefVal)};
      std::vector<ValType> ParamTypes = {ValType(TypeCode::ExternRef)};

      // internalize + externalize + ref.test (ref null extern)
      {
        auto Result = VM.execute("test_ext_nullable", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Round-trip externalized externref should match (ref null "
               "extern)";
      }

      // internalize + externalize + ref.test (ref extern)
      {
        auto Result = VM.execute("test_ext_nonnull", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Round-trip externalized externref should match (ref extern)";
      }
    }

    // Null externref round-trip: (ref null none), then (ref null noextern).
    {
      RefVariant NullExternRef(
          ValType(TypeCode::RefNull, TypeCode::NullExternRef));

      std::vector<ValVariant> Params = {ValVariant(NullExternRef)};
      std::vector<ValType> ParamTypes = {ValType(TypeCode::ExternRef)};

      // null externref round-trip + ref.test (ref null extern)
      {
        auto Result = VM.execute("test_ext_nullable", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
            << "Null round-trip externref should match (ref null extern)";
      }

      // null externref round-trip + ref.test (ref extern)
      {
        auto Result = VM.execute("test_ext_nonnull", Params, ParamTypes);
        ASSERT_TRUE(Result);
        ASSERT_EQ((*Result).size(), 1U);
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 0U)
            << "Null round-trip externref should NOT match (ref extern)";
      }
    }
  }

  // ref.test, ref.cast, and br_on_cast on a null from a concrete-typed table
  // must not dereference the null object (issue #4757).
  {
    // (module
    //   (type $s (struct))
    //   (import "gc" "check" (func $check (param i32)))
    //   (table $t (export "t") 1 (ref null $s))
    //   (table $g 0 (ref null $s))
    //   (func $get_null (result (ref null $s))
    //     i32.const 0
    //     table.get $t)
    //   (func (export "ref_test")
    //     i32.const 0
    //     table.get $t
    //     ref.test eqref
    //     call $check
    //     i32.const 0
    //     table.get $t
    //     ref.test (ref $s)
    //     call $check
    //     call $get_null
    //     ref.test eqref
    //     call $check)
    //   (func (export "ref_cast")
    //     i32.const 0
    //     table.get $t
    //     ref.cast eqref
    //     ref.is_null
    //     call $check
    //     ref.null $s
    //     i32.const 1
    //     table.grow $g
    //     drop
    //     i32.const 0
    //     table.get $g
    //     ref.cast eqref
    //     ref.is_null
    //     call $check)
    //   (func (export "ref_cast_non_null")
    //     i32.const 0
    //     table.get $t
    //     ref.cast (ref eq)
    //     drop)
    //   (func (export "br_on_cast")
    //     (block $taken (result eqref)
    //       i32.const 0
    //       table.get $t
    //       br_on_cast $taken eqref eqref
    //       drop
    //       i32.const 0
    //       call $check
    //       return)
    //     ref.is_null
    //     call $check
    //     (block $fail_taken (result eqref)
    //       i32.const 0
    //       table.get $t
    //       br_on_cast_fail $fail_taken eqref (ref eq)
    //       drop
    //       i32.const 0
    //       call $check
    //       return)
    //     ref.is_null
    //     call $check))
    std::array<WasmEdge::Byte, 247> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x04, 0x5f,
        0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x63, 0x00, 0x60, 0x00,
        0x00, 0x02, 0x0c, 0x01, 0x02, 0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63,
        0x6b, 0x00, 0x01, 0x03, 0x06, 0x05, 0x02, 0x03, 0x03, 0x03, 0x03, 0x04,
        0x09, 0x02, 0x63, 0x00, 0x00, 0x01, 0x63, 0x00, 0x00, 0x00, 0x07, 0x3c,
        0x05, 0x01, 0x74, 0x01, 0x00, 0x08, 0x72, 0x65, 0x66, 0x5f, 0x74, 0x65,
        0x73, 0x74, 0x00, 0x02, 0x08, 0x72, 0x65, 0x66, 0x5f, 0x63, 0x61, 0x73,
        0x74, 0x00, 0x03, 0x11, 0x72, 0x65, 0x66, 0x5f, 0x63, 0x61, 0x73, 0x74,
        0x5f, 0x6e, 0x6f, 0x6e, 0x5f, 0x6e, 0x75, 0x6c, 0x6c, 0x00, 0x04, 0x0a,
        0x62, 0x72, 0x5f, 0x6f, 0x6e, 0x5f, 0x63, 0x61, 0x73, 0x74, 0x00, 0x05,
        0x0a, 0x7d, 0x05, 0x06, 0x00, 0x41, 0x00, 0x25, 0x00, 0x0b, 0x1b, 0x00,
        0x41, 0x00, 0x25, 0x00, 0xfb, 0x15, 0x6d, 0x10, 0x00, 0x41, 0x00, 0x25,
        0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x10, 0x01, 0xfb, 0x15, 0x6d, 0x10,
        0x00, 0x0b, 0x1e, 0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x17, 0x6d, 0xd1,
        0x10, 0x00, 0xd0, 0x00, 0x41, 0x01, 0xfc, 0x0f, 0x01, 0x1a, 0x41, 0x00,
        0x25, 0x01, 0xfb, 0x17, 0x6d, 0xd1, 0x10, 0x00, 0x0b, 0x0a, 0x00, 0x41,
        0x00, 0x25, 0x00, 0xfb, 0x16, 0x6d, 0x1a, 0x0b, 0x2e, 0x00, 0x02, 0x6d,
        0x41, 0x00, 0x25, 0x00, 0xfb, 0x18, 0x03, 0x00, 0x6d, 0x6d, 0x1a, 0x41,
        0x00, 0x10, 0x00, 0x0f, 0x0b, 0xd1, 0x10, 0x00, 0x02, 0x6d, 0x41, 0x00,
        0x25, 0x00, 0xfb, 0x19, 0x01, 0x00, 0x6d, 0x6d, 0x1a, 0x41, 0x00, 0x10,
        0x00, 0x0f, 0x0b, 0xd1, 0x10, 0x00, 0x0b};

    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    // The null in exported table "t" must have an abstract heap type, which
    // catches issue #4757 without running wasm that would segfault.
    const auto *ModInst = VM.getActiveModule();
    ASSERT_NE(ModInst, nullptr);
    auto *TabInst = ModInst->findTableExports("t");
    ASSERT_NE(TabInst, nullptr);
    auto RefRes = TabInst->getRefAddr(0);
    ASSERT_TRUE(RefRes);
    ASSERT_TRUE(RefRes->isNull());
    ASSERT_TRUE(RefRes->getType().isAbsHeapType())
        << "Null reference in concrete-typed table must be normalized to an "
           "abstract heap type (issue #4757)";

    // The null matches eqref but not (ref $s), also when returned by a call.
    ASSERT_TRUE(VM.execute("ref_test"));
    // ref.cast eqref passes the null through, also from a table.grow slot.
    ASSERT_TRUE(VM.execute("ref_cast"));
    // br_on_cast is taken for eqref, br_on_cast_fail is taken for (ref eq).
    ASSERT_TRUE(VM.execute("br_on_cast"));
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 7U);
    EXPECT_EQ(Values[0], 1U);
    EXPECT_EQ(Values[1], 0U);
    EXPECT_EQ(Values[2], 1U);
    EXPECT_EQ(Values[3], 1U);
    EXPECT_EQ(Values[4], 1U);
    EXPECT_EQ(Values[5], 1U);
    EXPECT_EQ(Values[6], 1U);

    // ref.cast (ref eq) on the null traps.
    auto Result = VM.execute("ref_cast_non_null");
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::CastFailed);
  }

  // Null locals and globals of concrete (issue #4768) and abstract (issue
  // #5343) ref types must be bottom-typed so that ref.test and ref.cast match.
  {
    // (module
    //   (type $s (struct))
    //   (type $f (func))
    //   (type $a (array i32))
    //   (import "gc" "check" (func $check (param i32)))
    //   (global $g (ref null $s) ref.null $s)
    //   (func (export "struct_local") (local (ref null $s))
    //     local.get 0
    //     ref.test (ref null $s)
    //     call $check
    //     local.get 0
    //     ref.test eqref
    //     call $check
    //     local.get 0
    //     ref.test (ref $s)
    //     call $check)
    //   (func (export "func_local") (local (ref null $f))
    //     local.get 0
    //     ref.test (ref null func)
    //     call $check
    //     local.get 0
    //     ref.test (ref $f)
    //     call $check)
    //   (func (export "array_local") (local (ref null $a))
    //     local.get 0
    //     ref.test eqref
    //     call $check
    //     local.get 0
    //     ref.test (ref $a)
    //     call $check)
    //   (func (export "struct_global")
    //     global.get $g
    //     ref.test eqref
    //     call $check
    //     global.get $g
    //     ref.test (ref $s)
    //     call $check))
    std::array<WasmEdge::Byte, 201> ConcreteWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0d, 0x04, 0x5f,
        0x00, 0x60, 0x00, 0x00, 0x5e, 0x7f, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x02,
        0x0c, 0x01, 0x02, 0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00,
        0x03, 0x03, 0x05, 0x04, 0x01, 0x01, 0x01, 0x01, 0x06, 0x07, 0x01, 0x63,
        0x00, 0x00, 0xd0, 0x00, 0x0b, 0x07, 0x3b, 0x04, 0x0c, 0x73, 0x74, 0x72,
        0x75, 0x63, 0x74, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x01, 0x0a,
        0x66, 0x75, 0x6e, 0x63, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x00, 0x02,
        0x0b, 0x61, 0x72, 0x72, 0x61, 0x79, 0x5f, 0x6c, 0x6f, 0x63, 0x61, 0x6c,
        0x00, 0x03, 0x0d, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x5f, 0x67, 0x6c,
        0x6f, 0x62, 0x61, 0x6c, 0x00, 0x04, 0x0a, 0x55, 0x04, 0x1a, 0x01, 0x01,
        0x63, 0x00, 0x20, 0x00, 0xfb, 0x15, 0x00, 0x10, 0x00, 0x20, 0x00, 0xfb,
        0x15, 0x6d, 0x10, 0x00, 0x20, 0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b,
        0x13, 0x01, 0x01, 0x63, 0x01, 0x20, 0x00, 0xfb, 0x15, 0x70, 0x10, 0x00,
        0x20, 0x00, 0xfb, 0x14, 0x01, 0x10, 0x00, 0x0b, 0x13, 0x01, 0x01, 0x63,
        0x02, 0x20, 0x00, 0xfb, 0x15, 0x6d, 0x10, 0x00, 0x20, 0x00, 0xfb, 0x14,
        0x02, 0x10, 0x00, 0x0b, 0x10, 0x00, 0x23, 0x00, 0xfb, 0x15, 0x6d, 0x10,
        0x00, 0x23, 0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b};

    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(ConcreteWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    ASSERT_TRUE(VM.execute("struct_local"));
    ASSERT_TRUE(VM.execute("func_local"));
    ASSERT_TRUE(VM.execute("array_local"));
    ASSERT_TRUE(VM.execute("struct_global"));
    // Each null matches the nullable target but not the non-nullable one.
    auto Values = GCMod.getValues();
    const std::vector<uint32_t> Expected = {1, 1, 0, 1, 0, 1, 0, 1, 0};
    EXPECT_EQ(std::vector<uint32_t>(Values.begin(), Values.end()), Expected);

    // (module
    //   (type $t (struct (field (mut structref))))
    //   (type $a (array i32))
    //   (type $f (func))
    //   (type $r (func (result i32)))
    //   (func (export "test_struct") (type $r) (local structref)
    //     local.get 0 ref.test (ref null $t))
    //   (func (export "test_struct_nonnull") (type $r) (local structref)
    //     local.get 0 ref.test (ref $t))
    //   (func (export "cast_struct") (type $r) (local structref)
    //     local.get 0 ref.cast (ref null $t) drop i32.const 7)
    //   (func (export "test_any") (type $r) (local anyref)
    //     local.get 0 ref.test (ref null $t))
    //   (func (export "test_i31") (type $r) (local i31ref)
    //     local.get 0 ref.test (ref null $t))
    //   (func (export "test_array") (type $r) (local arrayref)
    //     local.get 0 ref.test (ref null $a))
    //   (func (export "test_func") (type $r) (local funcref)
    //     local.get 0 ref.test (ref null $f))
    //   (func (export "test_func_nonnull") (type $r) (local funcref)
    //     local.get 0 ref.test (ref $f))
    //   (func (export "cast_func") (type $r) (local funcref)
    //     local.get 0 ref.cast (ref null $f) drop i32.const 7)
    //   (func (export "test_extern") (type $r) (local externref)
    //     local.get 0 ref.test (ref null noextern)))
    std::array<WasmEdge::Byte, 294> AbstractWasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x04, 0x5f,
        0x01, 0x6b, 0x01, 0x5e, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x60, 0x00, 0x01,
        0x7f, 0x03, 0x0b, 0x0a, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
        0x03, 0x03, 0x07, 0x90, 0x01, 0x0a, 0x0b, 0x74, 0x65, 0x73, 0x74, 0x5f,
        0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x00, 0x13, 0x74, 0x65, 0x73,
        0x74, 0x5f, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x5f, 0x6e, 0x6f, 0x6e,
        0x6e, 0x75, 0x6c, 0x6c, 0x00, 0x01, 0x0b, 0x63, 0x61, 0x73, 0x74, 0x5f,
        0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x02, 0x08, 0x74, 0x65, 0x73,
        0x74, 0x5f, 0x61, 0x6e, 0x79, 0x00, 0x03, 0x08, 0x74, 0x65, 0x73, 0x74,
        0x5f, 0x69, 0x33, 0x31, 0x00, 0x04, 0x0a, 0x74, 0x65, 0x73, 0x74, 0x5f,
        0x61, 0x72, 0x72, 0x61, 0x79, 0x00, 0x05, 0x09, 0x74, 0x65, 0x73, 0x74,
        0x5f, 0x66, 0x75, 0x6e, 0x63, 0x00, 0x06, 0x11, 0x74, 0x65, 0x73, 0x74,
        0x5f, 0x66, 0x75, 0x6e, 0x63, 0x5f, 0x6e, 0x6f, 0x6e, 0x6e, 0x75, 0x6c,
        0x6c, 0x00, 0x07, 0x09, 0x63, 0x61, 0x73, 0x74, 0x5f, 0x66, 0x75, 0x6e,
        0x63, 0x00, 0x08, 0x0b, 0x74, 0x65, 0x73, 0x74, 0x5f, 0x65, 0x78, 0x74,
        0x65, 0x72, 0x6e, 0x00, 0x09, 0x0a, 0x6b, 0x0a, 0x09, 0x01, 0x01, 0x6b,
        0x20, 0x00, 0xfb, 0x15, 0x00, 0x0b, 0x09, 0x01, 0x01, 0x6b, 0x20, 0x00,
        0xfb, 0x14, 0x00, 0x0b, 0x0c, 0x01, 0x01, 0x6b, 0x20, 0x00, 0xfb, 0x17,
        0x00, 0x1a, 0x41, 0x07, 0x0b, 0x09, 0x01, 0x01, 0x6e, 0x20, 0x00, 0xfb,
        0x15, 0x00, 0x0b, 0x09, 0x01, 0x01, 0x6c, 0x20, 0x00, 0xfb, 0x15, 0x00,
        0x0b, 0x09, 0x01, 0x01, 0x6a, 0x20, 0x00, 0xfb, 0x15, 0x01, 0x0b, 0x09,
        0x01, 0x01, 0x70, 0x20, 0x00, 0xfb, 0x15, 0x02, 0x0b, 0x09, 0x01, 0x01,
        0x70, 0x20, 0x00, 0xfb, 0x14, 0x02, 0x0b, 0x0c, 0x01, 0x01, 0x70, 0x20,
        0x00, 0xfb, 0x17, 0x02, 0x1a, 0x41, 0x07, 0x0b, 0x09, 0x01, 0x01, 0x6f,
        0x20, 0x00, 0xfb, 0x15, 0x72, 0x0b};

    // A null local bottoms out at none, nofunc, or noextern: it matches the
    // nullable target but not the non-null one, and ref.cast lets it through.
    const std::array<std::pair<std::string_view, uint32_t>, 10> Cases{{
        {"test_struct"sv, 1U},
        {"test_struct_nonnull"sv, 0U},
        {"cast_struct"sv, 7U},
        {"test_any"sv, 1U},
        {"test_i31"sv, 1U},
        {"test_array"sv, 1U},
        {"test_func"sv, 1U},
        {"test_func_nonnull"sv, 0U},
        {"cast_func"sv, 7U},
        {"test_extern"sv, 1U},
    }};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure AbstractConf;
      AbstractConf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM AbstractVM(AbstractConf);
      ASSERT_TRUE(AbstractVM.loadWasm(AbstractWasm));
      ASSERT_TRUE(AbstractVM.validate());
      ASSERT_TRUE(AbstractVM.instantiate());
      for (const auto &[Name, Want] : Cases) {
        const auto *Func = AbstractVM.getActiveModule()->findFuncExports(Name);
        ASSERT_NE(Func, nullptr) << Name;
        EXPECT_EQ(Func->isCompiledFunction(), Mode == RunMode::JIT) << Name;
        auto Result = AbstractVM.execute(Name);
        ASSERT_TRUE(Result) << Name;
        ASSERT_EQ(Result->size(), 1U) << Name;
        EXPECT_EQ((*Result)[0].first.get<uint32_t>(), Want) << Name;
      }
    }
  }

  // A reference from the host is typed by its value: non-null when it refers
  // to something, and of the bottom type when it is null.
  {
    // (module
    //   (table (export "tab") 2 externref)
    //   (func (export "test") (param i32) (result i32)
    //     (ref.test (ref extern) (table.get 0 (local.get 0))))
    //   (func (export "test_bottom") (param i32) (result i32)
    //     (ref.test (ref null noextern) (table.get 0 (local.get 0))))
    //   (func (export "non_null") (param i32) (result i32)
    //     (ref.test (ref extern)
    //       (ref.as_non_null (table.get 0 (local.get 0)))))
    //   (func (export "branch") (param i32) (result i32)
    //     (block (result (ref extern))
    //       (br_on_cast 0 externref (ref extern) (table.get 0 (local.get 0)))
    //       (drop)
    //       (return (i32.const 0)))
    //     (drop)
    //     (i32.const 1)))
    std::array<WasmEdge::Byte, 137> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x03, 0x05, 0x04, 0x00, 0x00, 0x00, 0x00, 0x04,
        0x04, 0x01, 0x6f, 0x00, 0x02, 0x07, 0x30, 0x05, 0x03, 0x74, 0x61, 0x62,
        0x01, 0x00, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x00, 0x0b, 0x74, 0x65,
        0x73, 0x74, 0x5f, 0x62, 0x6f, 0x74, 0x74, 0x6f, 0x6d, 0x00, 0x01, 0x08,
        0x6e, 0x6f, 0x6e, 0x5f, 0x6e, 0x75, 0x6c, 0x6c, 0x00, 0x02, 0x06, 0x62,
        0x72, 0x61, 0x6e, 0x63, 0x68, 0x00, 0x03, 0x0a, 0x38, 0x04, 0x09, 0x00,
        0x20, 0x00, 0x25, 0x00, 0xfb, 0x14, 0x6f, 0x0b, 0x09, 0x00, 0x20, 0x00,
        0x25, 0x00, 0xfb, 0x15, 0x72, 0x0b, 0x0a, 0x00, 0x20, 0x00, 0x25, 0x00,
        0xd4, 0xfb, 0x14, 0x6f, 0x0b, 0x17, 0x00, 0x02, 0x64, 0x6f, 0x20, 0x00,
        0x25, 0x00, 0xfb, 0x18, 0x01, 0x00, 0x6f, 0x6f, 0x1a, 0x41, 0x00, 0x0f,
        0x0b, 0x1a, 0x41, 0x01, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      EXPECT_EQ(
          VM.getActiveModule()->findFuncExports("test")->isCompiledFunction(),
          Mode == RunMode::JIT);

      // Both references carry the nullable `externref` type of the host.
      int Object = 0;
      auto *TabInst = VM.getActiveModule()->findTableExports("tab");
      ASSERT_NE(TabInst, nullptr);
      ASSERT_TRUE(TabInst->setRefAddr(0, RefVariant(&Object)));
      ASSERT_TRUE(
          TabInst->setRefAddr(1, RefVariant(ValType(TypeCode::ExternRef))));

      const auto Run = [&VM](std::string_view Name,
                             uint32_t Index) -> uint32_t {
        auto Result =
            VM.execute(Name, {ValVariant(Index)}, {ValType(TypeCode::I32)});
        EXPECT_TRUE(Result) << Name;
        return Result ? (*Result)[0].first.get<uint32_t>() : UINT32_MAX;
      };
      EXPECT_EQ(Run("test", 0U), 1U);
      EXPECT_EQ(Run("test", 1U), 0U);
      EXPECT_EQ(Run("test_bottom", 0U), 0U);
      EXPECT_EQ(Run("test_bottom", 1U), 1U);
      EXPECT_EQ(Run("non_null", 0U), 1U);
      EXPECT_EQ(Run("branch", 0U), 1U);
      EXPECT_EQ(Run("branch", 1U), 0U);
    }
  }

  // An externalized reference handed to the host internalizes to itself.
  {
    // (module
    //   (type (struct (field i32)))
    //   (func (export "wrap_struct") (result externref)
    //     (extern.convert_any (struct.new 0 (i32.const 42))))
    //   (func (export "wrap_i31") (result externref)
    //     (extern.convert_any (ref.i31 (i32.const 7))))
    //   (func (export "unwrap_struct") (param externref) (result i32)
    //     (struct.get 0 0
    //       (ref.cast (ref 0) (any.convert_extern (local.get 0)))))
    //   (func (export "unwrap_i31") (param externref) (result i32)
    //     (i31.get_u (ref.cast (ref i31) (any.convert_extern (local.get 0))))))
    std::array<WasmEdge::Byte, 136> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0e, 0x03, 0x5f,
        0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x6f, 0x60, 0x01, 0x6f, 0x01, 0x7f,
        0x03, 0x05, 0x04, 0x01, 0x01, 0x02, 0x02, 0x07, 0x37, 0x04, 0x0b, 0x77,
        0x72, 0x61, 0x70, 0x5f, 0x73, 0x74, 0x72, 0x75, 0x63, 0x74, 0x00, 0x00,
        0x08, 0x77, 0x72, 0x61, 0x70, 0x5f, 0x69, 0x33, 0x31, 0x00, 0x01, 0x0d,
        0x75, 0x6e, 0x77, 0x72, 0x61, 0x70, 0x5f, 0x73, 0x74, 0x72, 0x75, 0x63,
        0x74, 0x00, 0x02, 0x0a, 0x75, 0x6e, 0x77, 0x72, 0x61, 0x70, 0x5f, 0x69,
        0x33, 0x31, 0x00, 0x03, 0x0a, 0x2e, 0x04, 0x09, 0x00, 0x41, 0x2a, 0xfb,
        0x00, 0x00, 0xfb, 0x1b, 0x0b, 0x08, 0x00, 0x41, 0x07, 0xfb, 0x1c, 0xfb,
        0x1b, 0x0b, 0x0d, 0x00, 0x20, 0x00, 0xfb, 0x1a, 0xfb, 0x16, 0x00, 0xfb,
        0x02, 0x00, 0x00, 0x0b, 0x0b, 0x00, 0x20, 0x00, 0xfb, 0x1a, 0xfb, 0x16,
        0x6c, 0xfb, 0x1e, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());
      EXPECT_EQ(VM.getActiveModule()
                    ->findFuncExports("wrap_struct")
                    ->isCompiledFunction(),
                Mode == RunMode::JIT);

      // The host gets `(ref extern)` and passes the value back as it is.
      auto Wrapped = VM.execute("wrap_struct");
      ASSERT_TRUE(Wrapped);
      ASSERT_EQ(Wrapped->size(), 1U);
      EXPECT_EQ(Wrapped->at(0).second,
                ValType(TypeCode::Ref, TypeCode::ExternRef));
      auto Res = VM.execute("unwrap_struct", {Wrapped->at(0).first},
                            {Wrapped->at(0).second});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 42U);

      Wrapped = VM.execute("wrap_i31");
      ASSERT_TRUE(Wrapped);
      ASSERT_EQ(Wrapped->size(), 1U);
      EXPECT_EQ(Wrapped->at(0).second,
                ValType(TypeCode::Ref, TypeCode::ExternRef));
      Res = VM.execute("unwrap_i31", {Wrapped->at(0).first},
                       {Wrapped->at(0).second});
      ASSERT_TRUE(Res);
      ASSERT_EQ(Res->size(), 1U);
      EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 7U);
    }
  }

  // Only a reference to a function instance is retrieved as a function.
  {
    // (module
    //   (type (struct (field i32)))
    //   (global (export "struct") (mut anyref) (ref.null any))
    //   (global (export "func") (mut funcref) (ref.null func))
    //   (func (export "run")
    //     (global.set 0 (struct.new 0 (i32.const 1)))
    //     (global.set 1 (ref.func 0))))
    std::array<WasmEdge::Byte, 77> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02,
        0x5f, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x03, 0x02, 0x01, 0x01,
        0x06, 0x0b, 0x02, 0x6e, 0x01, 0xd0, 0x6e, 0x0b, 0x70, 0x01, 0xd0,
        0x70, 0x0b, 0x07, 0x17, 0x03, 0x06, 0x73, 0x74, 0x72, 0x75, 0x63,
        0x74, 0x03, 0x00, 0x04, 0x66, 0x75, 0x6e, 0x63, 0x03, 0x01, 0x03,
        0x72, 0x75, 0x6e, 0x00, 0x00, 0x0a, 0x0f, 0x01, 0x0d, 0x00, 0x41,
        0x01, 0xfb, 0x00, 0x00, 0x24, 0x00, 0xd2, 0x00, 0x24, 0x01, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      SCOPED_TRACE(static_cast<unsigned>(Mode));
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());

      const auto *ModInst = VM.getActiveModule();
      const auto *FuncInst = ModInst->findFuncExports("run");
      ASSERT_NE(FuncInst, nullptr);
      EXPECT_EQ(FuncInst->isCompiledFunction(), Mode == RunMode::JIT);
      ASSERT_TRUE(VM.execute("run"));

      const auto &Struct =
          ModInst->findGlobalExports("struct")->getValue().get<RefVariant>();
      EXPECT_FALSE(Struct.isNull());
      EXPECT_EQ(retrieveFuncRef(Struct), nullptr);
      const auto &Func =
          ModInst->findGlobalExports("func")->getValue().get<RefVariant>();
      EXPECT_EQ(retrieveFuncRef(Func), FuncInst);
    }
  }
}

TEST(ExecutorRegressionTest, NumericInstruction) {
  // Test numeric instructions.
  //
  //   1.  Wide arithmetic takes its operand pairs from under the rest of the
  //       stack and returns both halves of the result.
  //   2.  Rounding, min, and max return an arithmetic NaN for a NaN operand, in
  //       the SIMD forms and, in JIT mode, the scalar forms.
  //   3.  The relaxed truncations round the lanes in range toward zero.

  // The wide arithmetic instructions take their i64 operand pairs from under
  // the rest of the stack and return the low and the high half of the result.
  {
    // (module
    //   (func (export "add128") (param i64 i64 i64 i64) (result i64 i64 i64)
    //     i64.const 0x9e3779b97f4a7c15
    //     local.get 0 local.get 1 local.get 2 local.get 3
    //     i64.add128)
    //   (func (export "sub128") (param i64 i64 i64 i64) (result i64 i64 i64)
    //     i64.const 0x9e3779b97f4a7c15
    //     local.get 0 local.get 1 local.get 2 local.get 3
    //     i64.sub128)
    //   (func (export "mul_wide_s") (param i64 i64) (result i64 i64 i64)
    //     i64.const 0x9e3779b97f4a7c15
    //     local.get 0 local.get 1
    //     i64.mul_wide_s)
    //   (func (export "mul_wide_u") (param i64 i64) (result i64 i64 i64)
    //     i64.const 0x9e3779b97f4a7c15
    //     local.get 0 local.get 1
    //     i64.mul_wide_u))
    std::array<WasmEdge::Byte, 174> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x13, 0x02, 0x60,
        0x04, 0x7e, 0x7e, 0x7e, 0x7e, 0x03, 0x7e, 0x7e, 0x7e, 0x60, 0x02, 0x7e,
        0x7e, 0x03, 0x7e, 0x7e, 0x7e, 0x03, 0x05, 0x04, 0x00, 0x00, 0x01, 0x01,
        0x07, 0x2d, 0x04, 0x06, 0x61, 0x64, 0x64, 0x31, 0x32, 0x38, 0x00, 0x00,
        0x06, 0x73, 0x75, 0x62, 0x31, 0x32, 0x38, 0x00, 0x01, 0x0a, 0x6d, 0x75,
        0x6c, 0x5f, 0x77, 0x69, 0x64, 0x65, 0x5f, 0x73, 0x00, 0x02, 0x0a, 0x6d,
        0x75, 0x6c, 0x5f, 0x77, 0x69, 0x64, 0x65, 0x5f, 0x75, 0x00, 0x03, 0x0a,
        0x59, 0x04, 0x17, 0x00, 0x42, 0x95, 0xf8, 0xa9, 0xfa, 0x97, 0xb7, 0xde,
        0x9b, 0x9e, 0x7f, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03, 0xfc,
        0x13, 0x0b, 0x17, 0x00, 0x42, 0x95, 0xf8, 0xa9, 0xfa, 0x97, 0xb7, 0xde,
        0x9b, 0x9e, 0x7f, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03, 0xfc,
        0x14, 0x0b, 0x13, 0x00, 0x42, 0x95, 0xf8, 0xa9, 0xfa, 0x97, 0xb7, 0xde,
        0x9b, 0x9e, 0x7f, 0x20, 0x00, 0x20, 0x01, 0xfc, 0x15, 0x0b, 0x13, 0x00,
        0x42, 0x95, 0xf8, 0xa9, 0xfa, 0x97, 0xb7, 0xde, 0x9b, 0x9e, 0x7f, 0x20,
        0x00, 0x20, 0x01, 0xfc, 0x16, 0x0b};
    Configure Conf;
    Conf.addProposal(Proposal::WideArithmetic);
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());

    // Each export returns the sentinel it pushed under the operands, then the
    // low and the high half of the result.
    constexpr uint64_t Sentinel = UINT64_C(0x9e3779b97f4a7c15);
    auto Check = [&](std::string_view Name, std::vector<ValVariant> Params,
                     uint64_t Low, uint64_t High) {
      const std::vector<ValType> Types(Params.size(), ValType(TypeCode::I64));
      auto Result = VM.execute(Name, Params, Types);
      ASSERT_TRUE(Result) << Name;
      ASSERT_EQ(Result->size(), 3U) << Name;
      EXPECT_EQ((*Result)[0].first.get<uint64_t>(), Sentinel) << Name;
      EXPECT_EQ((*Result)[1].first.get<uint64_t>(), Low) << Name;
      EXPECT_EQ((*Result)[2].first.get<uint64_t>(), High) << Name;
    };
    constexpr uint64_t Max = UINT64_MAX;
    constexpr uint64_t SignBit = UINT64_C(0x8000000000000000);
    constexpr uint64_t SignedMax = UINT64_C(0x7fffffffffffffff);

    // Carry from the low half.
    Check("add128", {Max, UINT64_C(0), UINT64_C(1), UINT64_C(0)}, UINT64_C(0),
          UINT64_C(1));
    // Carry wraps the full 128-bit result.
    Check("add128", {Max, Max, UINT64_C(1), UINT64_C(0)}, UINT64_C(0),
          UINT64_C(0));
    // Add both halves without a carry.
    Check("add128", {UINT64_C(2), UINT64_C(3), UINT64_C(5), UINT64_C(7)},
          UINT64_C(7), UINT64_C(10));
    // Adding the carry to the rhs high half also wraps.
    Check("add128", {Max, Max, Max, Max}, Max - 1U, Max);
    // The high half wraps without a low-half carry.
    Check("add128", {UINT64_C(0), Max, UINT64_C(0), UINT64_C(1)}, UINT64_C(0),
          UINT64_C(0));
    // Crossing bit 63 does not carry into the high half.
    Check("add128", {SignedMax, UINT64_C(3), UINT64_C(1), UINT64_C(7)}, SignBit,
          UINT64_C(10));

    // Borrow from the high half.
    Check("sub128", {UINT64_C(0), UINT64_C(1), UINT64_C(1), UINT64_C(0)}, Max,
          UINT64_C(0));
    // Borrow wraps the full 128-bit result.
    Check("sub128", {UINT64_C(0), UINT64_C(0), UINT64_C(1), UINT64_C(0)}, Max,
          Max);
    // Subtract both halves without a borrow.
    Check("sub128", {UINT64_C(9), UINT64_C(7), UINT64_C(2), UINT64_C(3)},
          UINT64_C(7), UINT64_C(4));
    // Adding the borrow to the rhs high half also wraps.
    Check("sub128", {UINT64_C(0), UINT64_C(0), Max, Max}, UINT64_C(1),
          UINT64_C(0));
    // The high half wraps without a low-half borrow.
    Check("sub128", {Max, UINT64_C(0), Max, UINT64_C(1)}, UINT64_C(0), Max);
    // Crossing bit 63 does not borrow from the high half.
    Check("sub128", {SignBit, UINT64_C(7), UINT64_C(1), UINT64_C(3)}, SignedMax,
          UINT64_C(4));

    // Multiplying minus one by two preserves the negative high half.
    Check("mul_wide_s", {Max, UINT64_C(2)}, Max - 1U, Max);
    // Multiplying two negative operands produces a positive result.
    Check("mul_wide_s", {Max, Max}, UINT64_C(1), UINT64_C(0));
    // Negating the minimum signed value produces a zero high half.
    Check("mul_wide_s", {SignBit, Max}, SignBit, UINT64_C(0));
    // Multiplying two minimum signed values produces a positive high half.
    Check("mul_wide_s", {SignBit, SignBit}, UINT64_C(0),
          UINT64_C(0x4000000000000000));
    // Zero times a negative operand produces zero.
    Check("mul_wide_s", {UINT64_C(0), SignBit}, UINT64_C(0), UINT64_C(0));
    // The left negative operand is sign-extended.
    Check("mul_wide_s", {SignBit, UINT64_C(1)}, SignBit, Max);
    // The right negative operand is sign-extended.
    Check("mul_wide_s", {UINT64_C(1), SignBit}, SignBit, Max);
    // Doubling the minimum signed value clears the low half.
    Check("mul_wide_s", {SignBit, UINT64_C(2)}, UINT64_C(0), Max);
    // Multiplying two maximum signed values fills both result halves.
    Check("mul_wide_s", {SignedMax, SignedMax}, UINT64_C(1),
          UINT64_C(0x3fffffffffffffff));
    // Multiplying opposite signed extremes produces a negative result.
    Check("mul_wide_s", {SignedMax, SignBit}, SignBit,
          UINT64_C(0xc000000000000000));

    // Multiplying the maximum unsigned value by two carries into the high half.
    Check("mul_wide_u", {Max, UINT64_C(2)}, Max - 1U, UINT64_C(1));
    // Multiplying two maximum unsigned values fills both result halves.
    Check("mul_wide_u", {Max, Max}, UINT64_C(1), Max - 1U);
    // Bit 63 is part of each unsigned operand's magnitude.
    Check("mul_wide_u", {SignBit, SignBit}, UINT64_C(0),
          UINT64_C(0x4000000000000000));
    // Zero times the maximum unsigned value produces zero.
    Check("mul_wide_u", {UINT64_C(0), Max}, UINT64_C(0), UINT64_C(0));
  }

  // Rounding, min, and max must return an arithmetic NaN for a NaN operand,
  // including a signaling one, which the spec tests accept any NaN for.
  {
    // (module
    //   (func (export "f32.ceil") (param i32) (result i32)
    //     (i32.reinterpret_f32 (f32.ceil (f32.reinterpret_i32 (local.get 0)))))
    //   (func (export "f32.floor") (param i32) (result i32)
    //     (i32.reinterpret_f32
    //       (f32.floor (f32.reinterpret_i32 (local.get 0)))))
    //   (func (export "f32.trunc") (param i32) (result i32)
    //     (i32.reinterpret_f32
    //       (f32.trunc (f32.reinterpret_i32 (local.get 0)))))
    //   (func (export "f32.nearest") (param i32) (result i32)
    //     (i32.reinterpret_f32
    //       (f32.nearest (f32.reinterpret_i32 (local.get 0)))))
    //   (func (export "f64.ceil") (param i64) (result i64)
    //     (i64.reinterpret_f64 (f64.ceil (f64.reinterpret_i64 (local.get 0)))))
    //   (func (export "f64.floor") (param i64) (result i64)
    //     (i64.reinterpret_f64
    //       (f64.floor (f64.reinterpret_i64 (local.get 0)))))
    //   (func (export "f64.trunc") (param i64) (result i64)
    //     (i64.reinterpret_f64
    //       (f64.trunc (f64.reinterpret_i64 (local.get 0)))))
    //   (func (export "f64.nearest") (param i64) (result i64)
    //     (i64.reinterpret_f64
    //       (f64.nearest (f64.reinterpret_i64 (local.get 0)))))
    //   (func (export "f32x4.min") (param v128 v128) (result v128)
    //     (f32x4.min (local.get 0) (local.get 1)))
    //   (func (export "f32x4.max") (param v128 v128) (result v128)
    //     (f32x4.max (local.get 0) (local.get 1)))
    //   (func (export "f64x2.min") (param v128 v128) (result v128)
    //     (f64x2.min (local.get 0) (local.get 1)))
    //   (func (export "f64x2.max") (param v128 v128) (result v128)
    //     (f64x2.max (local.get 0) (local.get 1)))
    //   (func (export "f32x4.ceil") (param v128) (result v128)
    //     (f32x4.ceil (local.get 0)))
    //   (func (export "f32x4.floor") (param v128) (result v128)
    //     (f32x4.floor (local.get 0)))
    //   (func (export "f32x4.trunc") (param v128) (result v128)
    //     (f32x4.trunc (local.get 0)))
    //   (func (export "f32x4.nearest") (param v128) (result v128)
    //     (f32x4.nearest (local.get 0)))
    //   (func (export "f64x2.ceil") (param v128) (result v128)
    //     (f64x2.ceil (local.get 0)))
    //   (func (export "f64x2.floor") (param v128) (result v128)
    //     (f64x2.floor (local.get 0)))
    //   (func (export "f64x2.trunc") (param v128) (result v128)
    //     (f64x2.trunc (local.get 0)))
    //   (func (export "f64x2.nearest") (param v128) (result v128)
    //     (f64x2.nearest (local.get 0))))
    std::array<WasmEdge::Byte, 484> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x16, 0x04, 0x60,
        0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7e, 0x01, 0x7e, 0x60, 0x02, 0x7b,
        0x7b, 0x01, 0x7b, 0x60, 0x01, 0x7b, 0x01, 0x7b, 0x03, 0x15, 0x14, 0x00,
        0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x03,
        0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x07, 0x85, 0x02, 0x14, 0x08,
        0x66, 0x33, 0x32, 0x2e, 0x63, 0x65, 0x69, 0x6c, 0x00, 0x00, 0x09, 0x66,
        0x33, 0x32, 0x2e, 0x66, 0x6c, 0x6f, 0x6f, 0x72, 0x00, 0x01, 0x09, 0x66,
        0x33, 0x32, 0x2e, 0x74, 0x72, 0x75, 0x6e, 0x63, 0x00, 0x02, 0x0b, 0x66,
        0x33, 0x32, 0x2e, 0x6e, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00, 0x03,
        0x08, 0x66, 0x36, 0x34, 0x2e, 0x63, 0x65, 0x69, 0x6c, 0x00, 0x04, 0x09,
        0x66, 0x36, 0x34, 0x2e, 0x66, 0x6c, 0x6f, 0x6f, 0x72, 0x00, 0x05, 0x09,
        0x66, 0x36, 0x34, 0x2e, 0x74, 0x72, 0x75, 0x6e, 0x63, 0x00, 0x06, 0x0b,
        0x66, 0x36, 0x34, 0x2e, 0x6e, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00,
        0x07, 0x09, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x6d, 0x69, 0x6e, 0x00,
        0x08, 0x09, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x6d, 0x61, 0x78, 0x00,
        0x09, 0x09, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2e, 0x6d, 0x69, 0x6e, 0x00,
        0x0a, 0x09, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2e, 0x6d, 0x61, 0x78, 0x00,
        0x0b, 0x0a, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x63, 0x65, 0x69, 0x6c,
        0x00, 0x0c, 0x0b, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x66, 0x6c, 0x6f,
        0x6f, 0x72, 0x00, 0x0d, 0x0b, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x74,
        0x72, 0x75, 0x6e, 0x63, 0x00, 0x0e, 0x0d, 0x66, 0x33, 0x32, 0x78, 0x34,
        0x2e, 0x6e, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00, 0x0f, 0x0a, 0x66,
        0x36, 0x34, 0x78, 0x32, 0x2e, 0x63, 0x65, 0x69, 0x6c, 0x00, 0x10, 0x0b,
        0x66, 0x36, 0x34, 0x78, 0x32, 0x2e, 0x66, 0x6c, 0x6f, 0x6f, 0x72, 0x00,
        0x11, 0x0b, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2e, 0x74, 0x72, 0x75, 0x6e,
        0x63, 0x00, 0x12, 0x0d, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2e, 0x6e, 0x65,
        0x61, 0x72, 0x65, 0x73, 0x74, 0x00, 0x13, 0x0a, 0xa2, 0x01, 0x14, 0x07,
        0x00, 0x20, 0x00, 0xbe, 0x8d, 0xbc, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xbe,
        0x8e, 0xbc, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xbe, 0x8f, 0xbc, 0x0b, 0x07,
        0x00, 0x20, 0x00, 0xbe, 0x90, 0xbc, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xbf,
        0x9b, 0xbd, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xbf, 0x9c, 0xbd, 0x0b, 0x07,
        0x00, 0x20, 0x00, 0xbf, 0x9d, 0xbd, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xbf,
        0x9e, 0xbd, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x20, 0x01, 0xfd, 0xe8, 0x01,
        0x0b, 0x09, 0x00, 0x20, 0x00, 0x20, 0x01, 0xfd, 0xe9, 0x01, 0x0b, 0x09,
        0x00, 0x20, 0x00, 0x20, 0x01, 0xfd, 0xf4, 0x01, 0x0b, 0x09, 0x00, 0x20,
        0x00, 0x20, 0x01, 0xfd, 0xf5, 0x01, 0x0b, 0x06, 0x00, 0x20, 0x00, 0xfd,
        0x67, 0x0b, 0x06, 0x00, 0x20, 0x00, 0xfd, 0x68, 0x0b, 0x06, 0x00, 0x20,
        0x00, 0xfd, 0x69, 0x0b, 0x06, 0x00, 0x20, 0x00, 0xfd, 0x6a, 0x0b, 0x06,
        0x00, 0x20, 0x00, 0xfd, 0x74, 0x0b, 0x06, 0x00, 0x20, 0x00, 0xfd, 0x75,
        0x0b, 0x06, 0x00, 0x20, 0x00, 0xfd, 0x7a, 0x0b, 0x07, 0x00, 0x20, 0x00,
        0xfd, 0x94, 0x01, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      const std::string_view ModeName =
          Mode == RunMode::JIT ? "JIT"sv : "interpreter"sv;
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());

      // The scalar exports take and return the bit pattern of their float. The
      // spec tests cover them in the interpreter.
      if (Mode == RunMode::JIT) {
        for (const auto Name :
             {"f32.ceil", "f32.floor", "f32.trunc", "f32.nearest"}) {
          for (const uint32_t In :
               {UINT32_C(0x7FA00000), UINT32_C(0xFFA00001)}) {
            auto Result =
                VM.execute(Name, {ValVariant(In)}, {ValType(TypeCode::I32)});
            ASSERT_TRUE(Result) << ModeName << ' ' << Name;
            const auto Got = (*Result)[0].first.get<uint32_t>();
            EXPECT_TRUE(std::isnan(cxx20::bit_cast<float>(Got)) &&
                        (Got & QuietBit<float>) != 0)
                << ModeName << ' ' << Name << " bits " << std::hex << Got;
          }
        }
        for (const auto Name :
             {"f64.ceil", "f64.floor", "f64.trunc", "f64.nearest"}) {
          for (const uint64_t In :
               {UINT64_C(0x7FF4000000000000), UINT64_C(0xFFF0000000000001)}) {
            auto Result =
                VM.execute(Name, {ValVariant(In)}, {ValType(TypeCode::I64)});
            ASSERT_TRUE(Result) << ModeName << ' ' << Name;
            const auto Got = (*Result)[0].first.get<uint64_t>();
            EXPECT_TRUE(std::isnan(cxx20::bit_cast<double>(Got)) &&
                        (Got & QuietBit<double>) != 0)
                << ModeName << ' ' << Name << " bits " << std::hex << Got;
          }
        }
      }

      const auto Run = [&](std::string_view Name,
                           std::vector<ValVariant> Args) -> uint128_t {
        const std::vector<ValType> Types(Args.size(), ValType(TypeCode::V128));
        auto Result = VM.execute(Name, Args, Types);
        EXPECT_TRUE(Result) << ModeName << ' ' << Name;
        return Result ? (*Result)[0].first.get<uint128_t>() : uint128_t(0U);
      };

      constexpr uint32_t NaN32 = UINT32_C(0x7FC00000);
      // Lanes: +sNaN, -1.5, -sNaN, 2.5 and 1.0, +sNaN, -sNaN, 3.0.
      const auto A32 =
          v128Of<float>({UINT32_C(0x7FA00000), UINT32_C(0xBFC00000),
                         UINT32_C(0xFFA00001), UINT32_C(0x40200000)});
      const auto B32 =
          v128Of<float>({UINT32_C(0x3F800000), UINT32_C(0x7F800001),
                         UINT32_C(0xFF800002), UINT32_C(0x40400000)});
      for (const auto &[L, R] : {std::pair{A32, B32}, std::pair{B32, A32}}) {
        expectLanes<float>(ModeName, "f32x4.min", Run("f32x4.min", {L, R}),
                           {NaN32, NaN32, NaN32, UINT32_C(0x40200000)});
        expectLanes<float>(ModeName, "f32x4.max", Run("f32x4.max", {L, R}),
                           {NaN32, NaN32, NaN32, UINT32_C(0x40400000)});
      }
      expectLanes<float>(
          ModeName, "f32x4.ceil", Run("f32x4.ceil", {A32}),
          {NaN32, UINT32_C(0xBF800000), NaN32, UINT32_C(0x40400000)});
      expectLanes<float>(
          ModeName, "f32x4.floor", Run("f32x4.floor", {A32}),
          {NaN32, UINT32_C(0xC0000000), NaN32, UINT32_C(0x40000000)});
      expectLanes<float>(
          ModeName, "f32x4.trunc", Run("f32x4.trunc", {A32}),
          {NaN32, UINT32_C(0xBF800000), NaN32, UINT32_C(0x40000000)});
      expectLanes<float>(
          ModeName, "f32x4.nearest", Run("f32x4.nearest", {A32}),
          {NaN32, UINT32_C(0xC0000000), NaN32, UINT32_C(0x40000000)});

      constexpr uint64_t NaN64 = UINT64_C(0x7FF8000000000000);
      // Lanes: +sNaN, -1.5 and 1.0, -sNaN.
      const auto A64 = v128Of<double>(
          {UINT64_C(0x7FF4000000000000), UINT64_C(0xBFF8000000000000)});
      const auto B64 = v128Of<double>(
          {UINT64_C(0x3FF0000000000000), UINT64_C(0xFFF0000000000001)});
      for (const auto &[L, R] : {std::pair{A64, B64}, std::pair{B64, A64}}) {
        expectLanes<double>(ModeName, "f64x2.min", Run("f64x2.min", {L, R}),
                            {NaN64, NaN64});
        expectLanes<double>(ModeName, "f64x2.max", Run("f64x2.max", {L, R}),
                            {NaN64, NaN64});
      }
      expectLanes<double>(ModeName, "f64x2.ceil", Run("f64x2.ceil", {A64}),
                          {NaN64, UINT64_C(0xBFF0000000000000)});
      expectLanes<double>(ModeName, "f64x2.floor", Run("f64x2.floor", {B64}),
                          {UINT64_C(0x3FF0000000000000), NaN64});
      expectLanes<double>(ModeName, "f64x2.trunc", Run("f64x2.trunc", {A64}),
                          {NaN64, UINT64_C(0xBFF0000000000000)});
      expectLanes<double>(ModeName, "f64x2.nearest",
                          Run("f64x2.nearest", {A64}),
                          {NaN64, UINT64_C(0xC000000000000000)});
    }
  }

  // The relaxed truncations must round the lanes in range toward zero. The
  // spec suite only loads these instructions.
  {
    // (module
    //   (func (export "i32x4.relaxed_trunc_f32x4_s")
    //     (param v128) (result v128)
    //     (i32x4.relaxed_trunc_f32x4_s (local.get 0)))
    //   (func (export "i32x4.relaxed_trunc_f32x4_u")
    //     (param v128) (result v128)
    //     (i32x4.relaxed_trunc_f32x4_u (local.get 0)))
    //   (func (export "i32x4.relaxed_trunc_f64x2_s_zero")
    //     (param v128) (result v128)
    //     (i32x4.relaxed_trunc_f64x2_s_zero (local.get 0)))
    //   (func (export "i32x4.relaxed_trunc_f64x2_u_zero")
    //     (param v128) (result v128)
    //     (i32x4.relaxed_trunc_f64x2_u_zero (local.get 0))))
    std::array<WasmEdge::Byte, 192> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
        0x01, 0x7b, 0x01, 0x7b, 0x03, 0x05, 0x04, 0x00, 0x00, 0x00, 0x00, 0x07,
        0x83, 0x01, 0x04, 0x1b, 0x69, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x72, 0x65,
        0x6c, 0x61, 0x78, 0x65, 0x64, 0x5f, 0x74, 0x72, 0x75, 0x6e, 0x63, 0x5f,
        0x66, 0x33, 0x32, 0x78, 0x34, 0x5f, 0x73, 0x00, 0x00, 0x1b, 0x69, 0x33,
        0x32, 0x78, 0x34, 0x2e, 0x72, 0x65, 0x6c, 0x61, 0x78, 0x65, 0x64, 0x5f,
        0x74, 0x72, 0x75, 0x6e, 0x63, 0x5f, 0x66, 0x33, 0x32, 0x78, 0x34, 0x5f,
        0x75, 0x00, 0x01, 0x20, 0x69, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x72, 0x65,
        0x6c, 0x61, 0x78, 0x65, 0x64, 0x5f, 0x74, 0x72, 0x75, 0x6e, 0x63, 0x5f,
        0x66, 0x36, 0x34, 0x78, 0x32, 0x5f, 0x73, 0x5f, 0x7a, 0x65, 0x72, 0x6f,
        0x00, 0x02, 0x20, 0x69, 0x33, 0x32, 0x78, 0x34, 0x2e, 0x72, 0x65, 0x6c,
        0x61, 0x78, 0x65, 0x64, 0x5f, 0x74, 0x72, 0x75, 0x6e, 0x63, 0x5f, 0x66,
        0x36, 0x34, 0x78, 0x32, 0x5f, 0x75, 0x5f, 0x7a, 0x65, 0x72, 0x6f, 0x00,
        0x03, 0x0a, 0x21, 0x04, 0x07, 0x00, 0x20, 0x00, 0xfd, 0x81, 0x02, 0x0b,
        0x07, 0x00, 0x20, 0x00, 0xfd, 0x82, 0x02, 0x0b, 0x07, 0x00, 0x20, 0x00,
        0xfd, 0x83, 0x02, 0x0b, 0x07, 0x00, 0x20, 0x00, 0xfd, 0x84, 0x02, 0x0b};
    std::vector<RunMode> Modes{RunMode::Interpreter};
#ifdef WASMEDGE_USE_LLVM
    Modes.push_back(RunMode::JIT);
#endif
    for (const auto Mode : Modes) {
      const std::string_view ModeName =
          Mode == RunMode::JIT ? "JIT"sv : "interpreter"sv;
      Configure Conf;
      Conf.getRuntimeConfigure().setRunMode(Mode);
      VM::VM VM(Conf);
      ASSERT_TRUE(VM.loadWasm(Wasm));
      ASSERT_TRUE(VM.validate());
      ASSERT_TRUE(VM.instantiate());

      // Checks the low and the high half of the i32x4 result.
      const auto Check = [&](std::string_view Name, uint128_t In, uint64_t Low,
                             uint64_t High) {
        auto Result =
            VM.execute(Name, {ValVariant(In)}, {ValType(TypeCode::V128)});
        ASSERT_TRUE(Result) << ModeName << ' ' << Name;
        const auto Got = (*Result)[0].first.get<uint128_t>();
        EXPECT_EQ(static_cast<uint64_t>(Got), Low) << ModeName << ' ' << Name;
        EXPECT_EQ(static_cast<uint64_t>(Got >> 64), High)
            << ModeName << ' ' << Name;
      };

      // Lanes 1.5, -1.5, 100.75, -0.5 give 1, -1, 100, 0.
      Check("i32x4.relaxed_trunc_f32x4_s",
            v128Of<float>({UINT32_C(0x3FC00000), UINT32_C(0xBFC00000),
                           UINT32_C(0x42C98000), UINT32_C(0xBF000000)}),
            UINT64_C(0xFFFFFFFF00000001), UINT64_C(0x0000000000000064));
      // Lanes 1.5, 3000000000, 0.75, 65535.5 give 1, 3000000000, 0, 65535.
      Check("i32x4.relaxed_trunc_f32x4_u",
            v128Of<float>({UINT32_C(0x3FC00000), UINT32_C(0x4F32D05E),
                           UINT32_C(0x3F400000), UINT32_C(0x477FFF80)}),
            UINT64_C(0xB2D05E0000000001), UINT64_C(0x0000FFFF00000000));
      // Lanes 1.5, -2.5 give 1, -2, and two zero lanes.
      Check("i32x4.relaxed_trunc_f64x2_s_zero",
            v128Of<double>(
                {UINT64_C(0x3FF8000000000000), UINT64_C(0xC004000000000000)}),
            UINT64_C(0xFFFFFFFE00000001), UINT64_C(0));
      // Lanes 1.5, 4000000000.5 give 1, 4000000000, and two zero lanes.
      Check("i32x4.relaxed_trunc_f64x2_u_zero",
            v128Of<double>(
                {UINT64_C(0x3FF8000000000000), UINT64_C(0x41EDCD6500100000)}),
            UINT64_C(0xEE6B280000000001), UINT64_C(0));
    }
  }
}

// An atomic access must trap when it ends outside the memory.
TEST(ExecutorRegressionTest, AtomicInstruction) {
  // (module
  //   (memory 1 1 shared)
  //   (func (export "i32.atomic.load") (param i32)
  //     (drop (i32.atomic.load (local.get 0))))
  //   (func (export "i32.atomic.store") (param i32)
  //     (i32.atomic.store (local.get 0) (i32.const 0)))
  //   (func (export "i32.atomic.rmw.add") (param i32)
  //     (drop (i32.atomic.rmw.add (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.sub") (param i32)
  //     (drop (i32.atomic.rmw.sub (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.and") (param i32)
  //     (drop (i32.atomic.rmw.and (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.or") (param i32)
  //     (drop (i32.atomic.rmw.or (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.xor") (param i32)
  //     (drop (i32.atomic.rmw.xor (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.xchg") (param i32)
  //     (drop (i32.atomic.rmw.xchg (local.get 0) (i32.const 0))))
  //   (func (export "i32.atomic.rmw.cmpxchg") (param i32)
  //     (drop
  //       (i32.atomic.rmw.cmpxchg (local.get 0) (i32.const 0) (i32.const 0)))))
  std::array<WasmEdge::Byte, 335> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x01, 0x7f, 0x00, 0x03, 0x0a, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x05, 0x04, 0x01, 0x03, 0x01, 0x01, 0x07, 0xbd, 0x01,
      0x09, 0x0f, 0x69, 0x33, 0x32, 0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63,
      0x2e, 0x6c, 0x6f, 0x61, 0x64, 0x00, 0x00, 0x10, 0x69, 0x33, 0x32, 0x2e,
      0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x73, 0x74, 0x6f, 0x72, 0x65,
      0x00, 0x01, 0x12, 0x69, 0x33, 0x32, 0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69,
      0x63, 0x2e, 0x72, 0x6d, 0x77, 0x2e, 0x61, 0x64, 0x64, 0x00, 0x02, 0x12,
      0x69, 0x33, 0x32, 0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x72,
      0x6d, 0x77, 0x2e, 0x73, 0x75, 0x62, 0x00, 0x03, 0x12, 0x69, 0x33, 0x32,
      0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x72, 0x6d, 0x77, 0x2e,
      0x61, 0x6e, 0x64, 0x00, 0x04, 0x11, 0x69, 0x33, 0x32, 0x2e, 0x61, 0x74,
      0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x72, 0x6d, 0x77, 0x2e, 0x6f, 0x72, 0x00,
      0x05, 0x12, 0x69, 0x33, 0x32, 0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63,
      0x2e, 0x72, 0x6d, 0x77, 0x2e, 0x78, 0x6f, 0x72, 0x00, 0x06, 0x13, 0x69,
      0x33, 0x32, 0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x72, 0x6d,
      0x77, 0x2e, 0x78, 0x63, 0x68, 0x67, 0x00, 0x07, 0x16, 0x69, 0x33, 0x32,
      0x2e, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x2e, 0x72, 0x6d, 0x77, 0x2e,
      0x63, 0x6d, 0x70, 0x78, 0x63, 0x68, 0x67, 0x00, 0x08, 0x0a, 0x6c, 0x09,
      0x09, 0x00, 0x20, 0x00, 0xfe, 0x10, 0x02, 0x00, 0x1a, 0x0b, 0x0a, 0x00,
      0x20, 0x00, 0x41, 0x00, 0xfe, 0x17, 0x02, 0x00, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x1e, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x25, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x2c, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x33, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x3a, 0x02, 0x00, 0x1a, 0x0b, 0x0b, 0x00, 0x20,
      0x00, 0x41, 0x00, 0xfe, 0x41, 0x02, 0x00, 0x1a, 0x0b, 0x0d, 0x00, 0x20,
      0x00, 0x41, 0x00, 0x41, 0x00, 0xfe, 0x48, 0x02, 0x00, 0x1a, 0x0b};
  Configure Conf;
  Conf.addProposal(Proposal::Threads);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  for (const auto Name :
       {"i32.atomic.load"sv, "i32.atomic.store"sv, "i32.atomic.rmw.add"sv,
        "i32.atomic.rmw.sub"sv, "i32.atomic.rmw.and"sv, "i32.atomic.rmw.or"sv,
        "i32.atomic.rmw.xor"sv, "i32.atomic.rmw.xchg"sv,
        "i32.atomic.rmw.cmpxchg"sv}) {
    // The last 4 bytes of the only page are in bounds, the next 4 are not.
    EXPECT_TRUE(VM.execute(Name, {ValVariant(UINT32_C(65532))},
                           {ValType(TypeCode::I32)}))
        << Name;
    auto Res = VM.execute(Name, {ValVariant(UINT32_C(65536))},
                          {ValType(TypeCode::I32)});
    ASSERT_FALSE(Res) << Name;
    EXPECT_EQ(Res.error(), ErrCode::Value::MemoryOutOfBounds) << Name;
  }
}

} // namespace

GTEST_API_ int main(int argc, char **argv) {
  WasmEdge::Log::setErrorLoggingLevel();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
