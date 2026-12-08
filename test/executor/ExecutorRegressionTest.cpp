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
#include "executor/engine/reg_ir.h"
#include "experimental/bit.hpp"
#include "vm/vm.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <gtest/gtest.h>
#include <initializer_list>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace WasmEdge;

/// Host function that records i32 values for later inspection.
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

/// Module that provides a "check" host function under the "gc" namespace.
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

/// Host function that records its i32 argument and returns it incremented, so a
/// caller can verify both the argument passed in and the value returned.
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

/// Module that provides the "add_one" host function under the "host" namespace.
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

/// Host function that does nothing.
class Nop : public Runtime::HostFunction<Nop> {
public:
  Expect<void> body(const Runtime::CallingFrame &) { return {}; }
};

/// After instantiation, read the exported table "t" at index 0 and verify the
/// null reference has been normalized to an abstract heap type. This catches
/// the root cause of #4757 without executing wasm that would segfault if the
/// fix is absent.
bool checkNullTableEntry(VM::VM &VMInst) {
  const auto *ModInst = VMInst.getActiveModule();
  if (!ModInst) {
    return false;
  }
  auto *TabInst = ModInst->findTableExports("t");
  if (!TabInst) {
    return false;
  }
  auto RefRes = TabInst->getRefAddr(0);
  if (!RefRes) {
    return false;
  }
  auto Ref = *RefRes;
  EXPECT_TRUE(Ref.isNull());
  EXPECT_TRUE(Ref.getType().isAbsHeapType())
      << "Null reference in concrete-typed table must be normalized to an "
         "abstract heap type (issue #4757)";
  return Ref.isNull() && Ref.getType().isAbsHeapType();
}

// clang-format off
/// Binary Wasm module with functions testing ref.test on externalized refs.
///
/// (module
///   (type (;0;) (func (param anyref) (result i32)))
///   (type (;1;) (func (param externref) (result i32)))
///
///   ;; Func 0: externalize anyref, then ref.test (ref null extern)
///   (func (;0;) (type 0) (param anyref) (result i32)
///     local.get 0
///     extern.convert_any
///     ref.test (ref null extern)
///   )
///
///   ;; Func 1: externalize anyref, then ref.test (ref extern)
///   (func (;1;) (type 0) (param anyref) (result i32)
///     local.get 0
///     extern.convert_any
///     ref.test (ref extern)
///   )
///
///   ;; Func 2: internalize externref, externalize, ref.test (ref null extern)
///   (func (;2;) (type 1) (param externref) (result i32)
///     local.get 0
///     any.convert_extern
///     extern.convert_any
///     ref.test (ref null extern)
///   )
///
///   ;; Func 3: internalize externref, externalize, ref.test (ref extern)
///   (func (;3;) (type 1) (param externref) (result i32)
///     local.get 0
///     any.convert_extern
///     extern.convert_any
///     ref.test (ref extern)
///   )
///
///   (export "test_nullable" (func 0))
///   (export "test_nonnull" (func 1))
///   (export "test_ext_nullable" (func 2))
///   (export "test_ext_nonnull" (func 3))
/// )
std::array<WasmEdge::Byte, 148> RefTestNullabilityWasm{
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0B, 0x02, 0x60,
    0x01, 0x6E, 0x01, 0x7F, 0x60, 0x01, 0x6F, 0x01, 0x7F, 0x03, 0x05, 0x04,
    0x00, 0x00, 0x01, 0x01, 0x07, 0x47, 0x04, 0x0D, 0x74, 0x65, 0x73, 0x74,
    0x5F, 0x6E, 0x75, 0x6C, 0x6C, 0x61, 0x62, 0x6C, 0x65, 0x00, 0x00, 0x0C,
    0x74, 0x65, 0x73, 0x74, 0x5F, 0x6E, 0x6F, 0x6E, 0x6E, 0x75, 0x6C, 0x6C,
    0x00, 0x01, 0x11, 0x74, 0x65, 0x73, 0x74, 0x5F, 0x65, 0x78, 0x74, 0x5F,
    0x6E, 0x75, 0x6C, 0x6C, 0x61, 0x62, 0x6C, 0x65, 0x00, 0x02, 0x10, 0x74,
    0x65, 0x73, 0x74, 0x5F, 0x65, 0x78, 0x74, 0x5F, 0x6E, 0x6F, 0x6E, 0x6E,
    0x75, 0x6C, 0x6C, 0x00, 0x03, 0x0A, 0x2D, 0x04, 0x09, 0x00, 0x20, 0x00,
    0xFB, 0x1B, 0xFB, 0x15, 0x6F, 0x0B, 0x09, 0x00, 0x20, 0x00, 0xFB, 0x1B,
    0xFB, 0x14, 0x6F, 0x0B, 0x0B, 0x00, 0x20, 0x00, 0xFB, 0x1A, 0xFB, 0x1B,
    0xFB, 0x15, 0x6F, 0x0B, 0x0B, 0x00, 0x20, 0x00, 0xFB, 0x1A, 0xFB, 0x1B,
    0xFB, 0x14, 0x6F, 0x0B};

/// Binary Wasm module: ref.test on null ref from concrete-typed table.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table (export "t") 1 (ref null $s))
///   (func (export "test")
///     i32.const 0
///     table.get 0
///     ref.test eqref
///     call $check
///     i32.const 0
///     table.get 0
///     ref.test (ref $s)
///     call $check))
std::array<WasmEdge::Byte, 106> NullRefTestWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x04, 0x05, 0x01, 0x63, 0x00, 0x00, 0x01, 0x07, 0x0c, 0x02,
    0x01, 0x74, 0x01, 0x00, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a,
    0x16, 0x01, 0x14, 0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x15, 0x6d, 0x10,
    0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b, 0x00,
    0x15, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00, 0x05, 0x63,
    0x68, 0x65, 0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: function returning null ref with concrete type,
/// then ref.test.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table (export "t") 1 (ref null $s))
///   (func $get_null (result (ref null $s))
///     i32.const 0
///     table.get 0)
///   (func (export "test")
///     call $get_null
///     ref.test eqref
///     call $check))
std::array<WasmEdge::Byte, 118> NullReturnConcreteWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x04, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x63, 0x00, 0x60, 0x00,
    0x00, 0x02, 0x0c, 0x01, 0x02, 0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63,
    0x6b, 0x00, 0x01, 0x03, 0x03, 0x02, 0x02, 0x03, 0x04, 0x05, 0x01, 0x63,
    0x00, 0x00, 0x01, 0x07, 0x0c, 0x02, 0x01, 0x74, 0x01, 0x00, 0x04, 0x74,
    0x65, 0x73, 0x74, 0x00, 0x02, 0x0a, 0x12, 0x02, 0x06, 0x00, 0x41, 0x00,
    0x25, 0x00, 0x0b, 0x09, 0x00, 0x10, 0x01, 0xfb, 0x15, 0x6d, 0x10, 0x00,
    0x0b, 0x00, 0x1f, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x12, 0x02, 0x00,
    0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x01, 0x08, 0x67, 0x65, 0x74, 0x5f,
    0x6e, 0x75, 0x6c, 0x6c, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: table.grow creates null entries, then ref.cast.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table $t (export "t") 0 (ref null $s))
///   (func (export "test")
///     ref.null $s
///     i32.const 1
///     table.grow $t
///     drop
///     i32.const 0
///     table.get $t
///     ref.cast eqref
///     ref.is_null
///     call $check))
std::array<WasmEdge::Byte, 112> NullTableGrowWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x04, 0x05, 0x01, 0x63, 0x00, 0x00, 0x00, 0x07, 0x0c, 0x02,
    0x01, 0x74, 0x01, 0x00, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a,
    0x16, 0x01, 0x14, 0x00, 0xd0, 0x00, 0x41, 0x01, 0xfc, 0x0f, 0x00, 0x1a,
    0x41, 0x00, 0x25, 0x00, 0xfb, 0x17, 0x6d, 0xd1, 0x10, 0x00, 0x0b, 0x00,
    0x1b, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00, 0x05, 0x63,
    0x68, 0x65, 0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73, 0x05, 0x04,
    0x01, 0x00, 0x01, 0x74};

/// Binary Wasm module: ref.cast eqref on null ref from concrete-typed table.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table (export "t") 1 (ref null $s))
///   (func (export "test")
///     i32.const 0
///     table.get 0
///     ref.cast eqref
///     ref.is_null
///     call $check))
std::array<WasmEdge::Byte, 98> NullRefCastWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03,
    0x5f, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c,
    0x01, 0x02, 0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00,
    0x01, 0x03, 0x02, 0x01, 0x02, 0x04, 0x05, 0x01, 0x63, 0x00, 0x00,
    0x01, 0x07, 0x0c, 0x02, 0x01, 0x74, 0x01, 0x00, 0x04, 0x74, 0x65,
    0x73, 0x74, 0x00, 0x01, 0x0a, 0x0e, 0x01, 0x0c, 0x00, 0x41, 0x00,
    0x25, 0x00, 0xfb, 0x17, 0x6d, 0xd1, 0x10, 0x00, 0x0b, 0x00, 0x15,
    0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00, 0x05, 0x63,
    0x68, 0x65, 0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: ref.cast (ref eq) on null -- non-nullable cast
/// should trap.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table (export "t") 1 (ref null $s))
///   (func (export "test")
///     i32.const 0
///     table.get 0
///     ref.cast (ref eq)
///     drop))
std::array<WasmEdge::Byte, 96> NullRefCastNonNullWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x04, 0x05, 0x01, 0x63, 0x00, 0x00, 0x01, 0x07, 0x0c, 0x02,
    0x01, 0x74, 0x01, 0x00, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a,
    0x0c, 0x01, 0x0a, 0x00, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x16, 0x6d, 0x1a,
    0x0b, 0x00, 0x15, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00,
    0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: br_on_cast / br_on_cast_fail with null ref from
/// concrete-typed table.
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (table (export "t") 1 (ref null $s))
///   (func (export "test")
///     (block $taken (result eqref)
///       i32.const 0
///       table.get 0
///       br_on_cast $taken eqref eqref
///       drop
///       i32.const 0
///       call $check
///       return)
///     ref.is_null
///     call $check
///     (block $fail_taken (result eqref)
///       i32.const 0
///       table.get 0
///       br_on_cast_fail $fail_taken eqref (ref eq)
///       drop
///       i32.const 0
///       call $check
///       return)
///     ref.is_null
///     call $check))
std::array<WasmEdge::Byte, 156> NullBrOnCastWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x04, 0x05, 0x01, 0x63, 0x00, 0x00, 0x01, 0x07, 0x0c, 0x02,
    0x01, 0x74, 0x01, 0x00, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a,
    0x30, 0x01, 0x2e, 0x00, 0x02, 0x6d, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x18,
    0x03, 0x00, 0x6d, 0x6d, 0x1a, 0x41, 0x00, 0x10, 0x00, 0x0f, 0x0b, 0xd1,
    0x10, 0x00, 0x02, 0x6d, 0x41, 0x00, 0x25, 0x00, 0xfb, 0x19, 0x01, 0x00,
    0x6d, 0x6d, 0x1a, 0x41, 0x00, 0x10, 0x00, 0x0f, 0x0b, 0xd1, 0x10, 0x00,
    0x0b, 0x00, 0x2d, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00,
    0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x03, 0x16, 0x01, 0x01, 0x02, 0x00,
    0x05, 0x74, 0x61, 0x6b, 0x65, 0x6e, 0x01, 0x0a, 0x66, 0x61, 0x69, 0x6c,
    0x5f, 0x74, 0x61, 0x6b, 0x65, 0x6e, 0x04, 0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: ref.test on default-initialized local with concrete
/// struct ref type (issue #4768).
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (func (export "test")
///     (local (ref null $s))
///     local.get 0
///     ref.test (ref null $s)
///     call $check
///     local.get 0
///     ref.test eqref
///     call $check
///     local.get 0
///     ref.test (ref $s)
///     call $check))
std::array<WasmEdge::Byte, 101> NullLocalStructWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x07, 0x08, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01,
    0x0a, 0x1c, 0x01, 0x1a, 0x01, 0x01, 0x63, 0x00, 0x20, 0x00, 0xfb, 0x15,
    0x00, 0x10, 0x00, 0x20, 0x00, 0xfb, 0x15, 0x6d, 0x10, 0x00, 0x20, 0x00,
    0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x15, 0x04, 0x6e, 0x61, 0x6d,
    0x65, 0x01, 0x08, 0x01, 0x00, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x04,
    0x04, 0x01, 0x00, 0x01, 0x73};

/// Binary Wasm module: ref.test on default-initialized local with concrete
/// func ref type (issue #4768).
///
/// (module
///   (type $f (func))
///   (import "gc" "check" (func $check (param i32)))
///   (func (export "test")
///     (local (ref null $f))
///     local.get 0
///     ref.test (ref null func)
///     call $check
///     local.get 0
///     ref.test (ref $f)
///     call $check))
std::array<WasmEdge::Byte, 92> NullLocalFuncWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
    0x00, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x02, 0x0c, 0x01, 0x02, 0x67, 0x63,
    0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02, 0x01, 0x00,
    0x07, 0x08, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a, 0x15,
    0x01, 0x13, 0x01, 0x01, 0x63, 0x00, 0x20, 0x00, 0xfb, 0x15, 0x70, 0x10,
    0x00, 0x20, 0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x15, 0x04,
    0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00, 0x05, 0x63, 0x68, 0x65,
    0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x66};

/// Binary Wasm module: ref.test on default-initialized local with concrete
/// array ref type (issue #4768).
///
/// (module
///   (type $a (array i32))
///   (import "gc" "check" (func $check (param i32)))
///   (func (export "test")
///     (local (ref null $a))
///     local.get 0
///     ref.test eqref
///     call $check
///     local.get 0
///     ref.test (ref $a)
///     call $check))
std::array<WasmEdge::Byte, 95> NullLocalArrayWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0b, 0x03, 0x5e,
    0x7f, 0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01,
    0x02, 0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03,
    0x02, 0x01, 0x02, 0x07, 0x08, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00,
    0x01, 0x0a, 0x15, 0x01, 0x13, 0x01, 0x01, 0x63, 0x00, 0x20, 0x00, 0xfb,
    0x15, 0x6d, 0x10, 0x00, 0x20, 0x00, 0xfb, 0x14, 0x00, 0x10, 0x00, 0x0b,
    0x00, 0x15, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x08, 0x01, 0x00, 0x05,
    0x63, 0x68, 0x65, 0x63, 0x6b, 0x04, 0x04, 0x01, 0x00, 0x01, 0x61};

/// Binary Wasm module: ref.test on null global with concrete struct ref type
/// (issue #4768 — verifies globals are safe via ref.null init expression).
///
/// (module
///   (type $s (struct))
///   (import "gc" "check" (func $check (param i32)))
///   (global $g (ref null $s) ref.null $s)
///   (func (export "test")
///     global.get $g
///     ref.test eqref
///     call $check
///     global.get $g
///     ref.test (ref $s)
///     call $check))
std::array<WasmEdge::Byte, 106> NullGlobalStructWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0a, 0x03, 0x5f,
    0x00, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x00, 0x02, 0x0c, 0x01, 0x02,
    0x67, 0x63, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x00, 0x01, 0x03, 0x02,
    0x01, 0x02, 0x06, 0x07, 0x01, 0x63, 0x00, 0x00, 0xd0, 0x00, 0x0b, 0x07,
    0x08, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x01, 0x0a, 0x12, 0x01,
    0x10, 0x00, 0x23, 0x00, 0xfb, 0x15, 0x6d, 0x10, 0x00, 0x23, 0x00, 0xfb,
    0x14, 0x00, 0x10, 0x00, 0x0b, 0x00, 0x1b, 0x04, 0x6e, 0x61, 0x6d, 0x65,
    0x01, 0x08, 0x01, 0x00, 0x05, 0x63, 0x68, 0x65, 0x63, 0x6b, 0x04, 0x04,
    0x01, 0x00, 0x01, 0x73, 0x07, 0x04, 0x01, 0x00, 0x01, 0x67};

/// Binary Wasm module: ref.test and ref.cast on default-initialized locals
/// with abstract ref types (issue #5343).
///
/// (module
///   (type $t (struct (field (mut structref))))
///   (type $a (array i32))
///   (type $f (func))
///   (type $r (func (result i32)))
///   (func (export "test_struct") (type $r) (local structref)
///     local.get 0 ref.test (ref null $t))
///   (func (export "test_struct_nonnull") (type $r) (local structref)
///     local.get 0 ref.test (ref $t))
///   (func (export "cast_struct") (type $r) (local structref)
///     local.get 0 ref.cast (ref null $t) drop i32.const 7)
///   (func (export "test_any") (type $r) (local anyref)
///     local.get 0 ref.test (ref null $t))
///   (func (export "test_i31") (type $r) (local i31ref)
///     local.get 0 ref.test (ref null $t))
///   (func (export "test_array") (type $r) (local arrayref)
///     local.get 0 ref.test (ref null $a))
///   (func (export "test_func") (type $r) (local funcref)
///     local.get 0 ref.test (ref null $f))
///   (func (export "test_func_nonnull") (type $r) (local funcref)
///     local.get 0 ref.test (ref $f))
///   (func (export "cast_func") (type $r) (local funcref)
///     local.get 0 ref.cast (ref null $f) drop i32.const 7)
///   (func (export "test_extern") (type $r) (local externref)
///     local.get 0 ref.test (ref null noextern)))
std::array<WasmEdge::Byte, 294> NullLocalAbstractWasm{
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

/// Binary Wasm module: throw_ref with null (ref null $point) payload;
/// struct.get on the surfaced value must trap on the null reference.
///
/// (module
///   (type $point (struct (field i32)))
///   (tag $e (param (ref null $point)))
///   (func (export "main") (result i32)
///     (local $exn exnref)
///     block $h (result (ref null $point) exnref)
///       try_table (catch_ref $e $h)
///         ref.null $point
///         throw $e
///       end
///       unreachable
///     end
///     local.set $exn
///     drop
///     block $h2 (result (ref null $point))
///       try_table (catch $e $h2)
///         local.get $exn
///         throw_ref
///       end
///       unreachable
///     end
///     struct.get $point 0))
std::array<WasmEdge::Byte, 139> ThrowRefNullPayloadWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x14, 0x04, 0x5f,
    0x01, 0x7f, 0x00, 0x60, 0x01, 0x63, 0x00, 0x00, 0x60, 0x00, 0x01, 0x7f,
    0x60, 0x00, 0x02, 0x63, 0x00, 0x69, 0x03, 0x02, 0x01, 0x02, 0x0d, 0x03,
    0x01, 0x00, 0x01, 0x07, 0x08, 0x01, 0x04, 0x6d, 0x61, 0x69, 0x6e, 0x00,
    0x00, 0x0a, 0x2b, 0x01, 0x29, 0x01, 0x01, 0x69, 0x02, 0x03, 0x1f, 0x40,
    0x01, 0x01, 0x00, 0x00, 0xd0, 0x00, 0x08, 0x00, 0x0b, 0x00, 0x0b, 0x21,
    0x00, 0x1a, 0x02, 0x63, 0x00, 0x1f, 0x40, 0x01, 0x00, 0x00, 0x00, 0x20,
    0x00, 0x0a, 0x0b, 0x00, 0x0b, 0xfb, 0x02, 0x00, 0x00, 0x0b, 0x00, 0x2b,
    0x04, 0x6e, 0x61, 0x6d, 0x65, 0x02, 0x08, 0x01, 0x00, 0x01, 0x00, 0x03,
    0x65, 0x78, 0x6e, 0x03, 0x0a, 0x01, 0x00, 0x02, 0x00, 0x01, 0x68, 0x02,
    0x02, 0x68, 0x32, 0x04, 0x08, 0x01, 0x00, 0x05, 0x70, 0x6f, 0x69, 0x6e,
    0x74, 0x0b, 0x04, 0x01, 0x00, 0x01, 0x65};

/// Binary Wasm module: multi-param tag (i32 i64) round-tripped through
/// catch_ref + throw_ref + catch -- final result is 7 + 1000 == 1007.
///
/// (module
///   (tag $err (param i32 i64))
///   (func (export "main") (result i32)
///     (local $exn exnref)
///     block $h1 (result i32 i64 exnref)
///       try_table (catch_ref $err $h1)
///         i32.const 7
///         i64.const 1000
///         throw $err
///       end
///       unreachable
///     end
///     local.set $exn
///     drop
///     drop
///     block $h2 (result i32 i64)
///       try_table (catch $err $h2)
///         local.get $exn
///         throw_ref
///       end
///       unreachable
///     end
///     i32.wrap_i64
///     i32.add))
std::array<WasmEdge::Byte, 134> ThrowRefMultiParamWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x15, 0x04, 0x60,
    0x02, 0x7f, 0x7e, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x60, 0x00, 0x03, 0x7f,
    0x7e, 0x69, 0x60, 0x00, 0x02, 0x7f, 0x7e, 0x03, 0x02, 0x01, 0x01, 0x0d,
    0x03, 0x01, 0x00, 0x00, 0x07, 0x08, 0x01, 0x04, 0x6d, 0x61, 0x69, 0x6e,
    0x00, 0x00, 0x0a, 0x2c, 0x01, 0x2a, 0x01, 0x01, 0x69, 0x02, 0x02, 0x1f,
    0x40, 0x01, 0x01, 0x00, 0x00, 0x41, 0x07, 0x42, 0xe8, 0x07, 0x08, 0x00,
    0x0b, 0x00, 0x0b, 0x21, 0x00, 0x1a, 0x1a, 0x02, 0x03, 0x1f, 0x40, 0x01,
    0x00, 0x00, 0x00, 0x20, 0x00, 0x0a, 0x0b, 0x00, 0x0b, 0xa7, 0x6a, 0x0b,
    0x00, 0x24, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x02, 0x08, 0x01, 0x00, 0x01,
    0x00, 0x03, 0x65, 0x78, 0x6e, 0x03, 0x0b, 0x01, 0x00, 0x02, 0x00, 0x02,
    0x68, 0x31, 0x02, 0x02, 0x68, 0x32, 0x0b, 0x06, 0x01, 0x00, 0x03, 0x65,
    0x72, 0x72};

/// Binary Wasm module: a loop that leaves a stale handler behind on every
/// iteration, so the stale handlers pile up under one another before a newer
/// try_table buries them.
///
/// (module
///   (tag $tx)
///   (tag $ty (param i32 i32))
///   (func (export "go") (local $i i32)
///     (loop $L
///       (block $out
///         ;; raise the stack so try_table $A records a high VPos
///         (i32.const 1) (i32.const 1) (i32.const 1) (i32.const 1)
///         (try_table $A (catch $tx $out)
///           (br $out))            ;; leave $A without running its end: stale
///         unreachable)
///       ;; every iteration strands another handler, all sharing one Try
///       (local.set $i (i32.add (local.get $i) (i32.const 1)))
///       (br_if $L (i32.lt_u (local.get $i) (i32.const 3))))
///     (try_table $B (catch $tx 0)
///       (i32.const 7) (i32.const 8)
///       (throw $ty))))            ;; uncaught: search reaches the stale pile
std::array<WasmEdge::Byte, 97> StaleHandlerPileWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x09, 0x02, 0x60,
    0x00, 0x00, 0x60, 0x02, 0x7f, 0x7f, 0x00, 0x03, 0x02, 0x01, 0x00, 0x0d,
    0x05, 0x02, 0x00, 0x00, 0x00, 0x01, 0x07, 0x06, 0x01, 0x02, 0x67, 0x6f,
    0x00, 0x00, 0x0a, 0x39, 0x01, 0x37, 0x01, 0x01, 0x7f, 0x03, 0x40, 0x02,
    0x40, 0x41, 0x01, 0x41, 0x01, 0x41, 0x01, 0x41, 0x01, 0x1f, 0x40, 0x01,
    0x00, 0x00, 0x00, 0x0c, 0x01, 0x0b, 0x00, 0x0b, 0x20, 0x00, 0x41, 0x01,
    0x6a, 0x21, 0x00, 0x20, 0x00, 0x41, 0x03, 0x49, 0x0d, 0x00, 0x0b, 0x1f,
    0x40, 0x01, 0x00, 0x00, 0x00, 0x41, 0x07, 0x41, 0x08, 0x08, 0x01, 0x0b,
    0x0b};
/// Binary Wasm module: a wasm function tail-calls an imported host function.
/// $f2 has more params than the callee (the crashing shape) and $f1 has equal
/// arity (the hanging shape); both return_call the host "add_one", whose
/// result must propagate back to the exported caller.
///
/// (module
///   (import "host" "add_one" (func $h (param i32) (result i32)))
///   (func $f2 (param i32 i32) (result i32)
///     local.get 0
///     return_call $h)
///   (func $f1 (param i32) (result i32)
///     local.get 0
///     return_call $h)
///   (func (export "run_more") (result i32)
///     i32.const 41
///     i32.const 99
///     call $f2)
///   (func (export "run_eq") (result i32)
///     i32.const 7
///     call $f1))
std::array<WasmEdge::Byte, 129> TailCallHostImportWasm{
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

/// Binary Wasm module: Memory64 + Threads.
///
/// (module
///   (memory $m i64 1 1 shared)
///   (func (export "test")
///     (memory.atomic.notify (i64.const 4) (i32.const 1))
///     drop
///   )
/// )
std::array<WasmEdge::Byte, 49> NotifyMemory64Wasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60,
    0x00, 0x00, 0x03, 0x02, 0x01, 0x00, 0x05, 0x04, 0x01, 0x07, 0x01, 0x01,
    0x07, 0x08, 0x01, 0x04, 0x74, 0x65, 0x73, 0x74, 0x00, 0x00, 0x0a, 0x0d,
    0x01, 0x0b, 0x00, 0x42, 0x04, 0x41, 0x01, 0xfe, 0x00, 0x02, 0x00, 0x1a,
    0x0b};

/// Self-recursive f(n) = n ? f(n-1) : 0 (no tail-call); recursing deeper than
/// the configured MaxStackSize must trap with CallStackExhausted, not complete.
std::array<WasmEdge::Byte, 70> RecurseWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
    0x01, 0x7e, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x07, 0x05, 0x01, 0x01,
    0x66, 0x00, 0x00, 0x0a, 0x14, 0x01, 0x12, 0x00, 0x20, 0x00, 0x50, 0x04,
    0x7e, 0x42, 0x00, 0x05, 0x20, 0x00, 0x42, 0x01, 0x7d, 0x10, 0x00, 0x0b,
    0x0b, 0x00, 0x13, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x01, 0x04, 0x01, 0x00,
    0x01, 0x66, 0x02, 0x06, 0x01, 0x00, 0x01, 0x00, 0x01, 0x6e};

/// Binary Wasm module: exports a tag whose type has a super type.
///
/// (module
///   (type $super (sub (func)))
///   (type $sub (sub $super (func)))
///   (tag (export "t") (type $sub)))
std::array<WasmEdge::Byte, 34> TagSubTypeExportWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x50,
    0x00, 0x60, 0x00, 0x00, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00, 0x0d, 0x03,
    0x01, 0x00, 0x01, 0x07, 0x05, 0x01, 0x01, 0x74, 0x04, 0x00};

/// Binary Wasm module: imports the tag with its super type.
///
/// (module
///   (type $super (sub (func)))
///   (import "M" "t" (tag (type $super))))
std::array<WasmEdge::Byte, 26> TagSuperTypeImportWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x50,
    0x00, 0x60, 0x00, 0x00, 0x02, 0x08, 0x01, 0x01, 0x4d, 0x01, 0x74, 0x04,
    0x00, 0x00};

/// Binary Wasm module: imports the tag with an equivalent type.
///
/// (module
///   (type $super (sub (func)))
///   (type $sub (sub $super (func)))
///   (import "M" "t" (tag (type $sub))))
std::array<WasmEdge::Byte, 32> TagSubTypeImportWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x50,
    0x00, 0x60, 0x00, 0x00, 0x50, 0x01, 0x00, 0x60, 0x00, 0x00, 0x02, 0x08,
    0x01, 0x01, 0x4d, 0x01, 0x74, 0x04, 0x00, 0x01};

/// Binary Wasm module: calls and tests the function in its table.
///
/// (module
///   (type $f (func))
///   (type $g (sub (func)))
///   (table (export "tab") 1 funcref)
///   (func (export "call_f") (call_indirect (type $f) (i32.const 0)))
///   (func (export "call_g") (call_indirect (type $g) (i32.const 0)))
///   (func (export "test_f") (result i32)
///     (ref.test (ref $f) (table.get 0 (i32.const 0))))
///   (func (export "test_g") (result i32)
///     (ref.test (ref $g) (table.get 0 (i32.const 0)))))
std::array<WasmEdge::Byte, 120> HostFuncTableWasm{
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
// clang-format on

/// Regression test for ref.test on externalized references.
///
/// This test exercises the externalized reference code path in ref.test via
/// the extern.convert_any + ref.test pattern, verifying correct behavior for
/// both nullable and non-nullable ref.test targets, as well as null and
/// non-null input values.
TEST(ExecutorRegression, RefTestNullAbility) {
  WasmEdge::Configure Conf;
  WasmEdge::VM::VM VM(Conf);

  ASSERT_TRUE(VM.loadWasm(RefTestNullabilityWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  // --- Part 1: Non-null anyref input ---
  //
  // When a non-null anyref is externalized via extern.convert_any, the value
  // stays as it is and is seen as an extern reference. The ref.test
  // instruction must match it against both nullable and non-nullable extern
  // targets.
  //
  // Note: The type of a reference value comes from the value, so a non-null
  // reference is non-nullable. Both ref.test targets should succeed.
  {
    int DummyObj = 42;
    RefVariant AnyRefVal(ValType(TypeCode::RefNull, TypeCode::AnyRef),
                         reinterpret_cast<void *>(&DummyObj));

    std::vector<ValVariant> Params = {ValVariant(AnyRefVal)};
    std::vector<ValType> ParamTypes = {ValType(TypeCode::AnyRef)};

    // Test 1: extern.convert_any + ref.test (ref null extern)
    // Non-null externalized ref with non-nullable type should match
    // nullable extern target.
    {
      auto Result = VM.execute("test_nullable", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Non-null externalized anyref should match (ref null extern)";
    }

    // Test 2: extern.convert_any + ref.test (ref extern)
    // Non-null externalized ref with non-nullable type should also match
    // non-nullable extern target.
    {
      auto Result = VM.execute("test_nonnull", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Non-null externalized anyref should match (ref extern)";
    }
  }

  // --- Part 2: Null anyref input ---
  //
  // When a null anyref is externalized, extern.convert_any creates a new
  // RefVariant with type (ref null noextern).
  // A null value should match nullable target but not non-nullable.
  {
    RefVariant NullAnyRef(ValType(TypeCode::RefNull, TypeCode::NullRef));

    std::vector<ValVariant> Params = {ValVariant(NullAnyRef)};
    std::vector<ValType> ParamTypes = {ValType(TypeCode::AnyRef)};

    // Test 3: extern.convert_any on null + ref.test (ref null extern)
    // A null externalized value becomes (ref null noextern), which should
    // match (ref null extern) since noextern <: extern.
    {
      auto Result = VM.execute("test_nullable", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Null externalized anyref should match (ref null extern)";
    }

    // Test 4: extern.convert_any on null + ref.test (ref extern)
    // A null value should not match a non-nullable target since
    // (ref null noextern) is nullable.
    {
      auto Result = VM.execute("test_nonnull", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 0U)
          << "Null externalized anyref should NOT match (ref extern)";
    }
  }

  // --- Part 3: Non-null externref round-trip ---
  //
  // In this path, any.convert_extern (internalize) and then
  // extern.convert_any (externalize) keep a non-null externref as it is.
  // Both nullable and non-nullable ref.test targets should match.
  {
    int DummyObj = 42;
    RefVariant ExternRefVal(&DummyObj);

    std::vector<ValVariant> Params = {ValVariant(ExternRefVal)};
    std::vector<ValType> ParamTypes = {ValType(TypeCode::ExternRef)};

    // Test 5: internalize + externalize + ref.test (ref null extern)
    // The value is seen as (ref extern), matching (ref null extern).
    {
      auto Result = VM.execute("test_ext_nullable", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Round-trip externalized externref should match (ref null extern)";
    }

    // Test 6: internalize + externalize + ref.test (ref extern)
    // Same path, seen as (ref extern) which matches (ref extern).
    {
      auto Result = VM.execute("test_ext_nonnull", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Round-trip externalized externref should match (ref extern)";
    }
  }

  // --- Part 4: Null externref round-trip ---
  //
  // When a null externref is internalized, it becomes (ref null none).
  // When externalized, a null value becomes (ref null noextern).
  {
    RefVariant NullExternRef(
        ValType(TypeCode::RefNull, TypeCode::NullExternRef));

    std::vector<ValVariant> Params = {ValVariant(NullExternRef)};
    std::vector<ValType> ParamTypes = {ValType(TypeCode::ExternRef)};

    // Test 7: null externref round-trip + ref.test (ref null extern)
    // Should match since null noextern <: null extern.
    {
      auto Result = VM.execute("test_ext_nullable", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 1U)
          << "Null round-trip externref should match (ref null extern)";
    }

    // Test 8: null externref round-trip + ref.test (ref extern)
    // Should NOT match since null value cannot be non-nullable.
    {
      auto Result = VM.execute("test_ext_nonnull", Params, ParamTypes);
      ASSERT_TRUE(Result);
      ASSERT_EQ((*Result).size(), 1U);
      EXPECT_EQ((*Result)[0].first.get<uint32_t>(), 0U)
          << "Null round-trip externref should NOT match (ref extern)";
    }
  }

  // --- Part 5: ref.test on null from concrete-typed table (issue #4757) ---
  //
  // table.get on a concrete-typed table (e.g. `(table N (ref null $s))`)
  // returned null references that retained the concrete type. When ref.test
  // received such a reference, the code entered the `!VT.isAbsHeapType()`
  // branch and dereferenced the null object pointer, causing a segfault.
  {
    Configure Conf6;
    GCCheckModule GCMod;
    VM::VM VM6(Conf6);
    VM6.registerModule(GCMod);
    ASSERT_TRUE(VM6.loadWasm(NullRefTestWasm));
    ASSERT_TRUE(VM6.validate());
    ASSERT_TRUE(VM6.instantiate());
    ASSERT_TRUE(checkNullTableEntry(VM6));
    VM6.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 2);
    EXPECT_EQ(Values[0], 1); // null matches nullable eqref
    EXPECT_EQ(Values[1], 0); // null doesn't match non-nullable (ref $s)
  }

  // --- Part 6: function returning null ref with concrete type ---
  {
    Configure Conf7;
    GCCheckModule GCMod;
    VM::VM VM7(Conf7);
    VM7.registerModule(GCMod);
    ASSERT_TRUE(VM7.loadWasm(NullReturnConcreteWasm));
    ASSERT_TRUE(VM7.validate());
    ASSERT_TRUE(VM7.instantiate());
    ASSERT_TRUE(checkNullTableEntry(VM7));
    VM7.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 1);
    EXPECT_EQ(Values[0], 1); // null from concrete return matches eqref
  }

  // --- Part 7: table.grow creates null entries, then ref.cast ---
  {
    Configure Conf8;
    GCCheckModule GCMod;
    VM::VM VM8(Conf8);
    VM8.registerModule(GCMod);
    ASSERT_TRUE(VM8.loadWasm(NullTableGrowWasm));
    ASSERT_TRUE(VM8.validate());
    ASSERT_TRUE(VM8.instantiate());
    VM8.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 1);
    EXPECT_EQ(Values[0], 1); // null from grown slot passed through cast
  }
}

/// Regression test for ref.cast on null refs from concrete-typed tables
/// (issue #4757).
///
/// When ref.cast received a null reference with a concrete type, the code
/// entered the `!VT.isAbsHeapType()` branch and dereferenced the null object
/// pointer before checking for null, causing a segfault.
///
/// This test covers:
///   - ref.cast eqref on null (nullable cast should pass through)
///   - ref.cast (ref eq) on null (non-nullable cast should trap)
TEST(ExecutorRegression, RefCastNullAbility) {
  // --- Part 1: ref.cast eqref on null --- nullable cast passes through
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullRefCastWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    ASSERT_TRUE(checkNullTableEntry(VM));
    VM.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 1);
    EXPECT_EQ(Values[0], 1); // null passed through nullable cast
  }

  // --- Part 2: ref.cast (ref eq) on null --- non-nullable cast must trap
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullRefCastNonNullWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    ASSERT_TRUE(checkNullTableEntry(VM));
    auto Result = VM.execute("test");
    EXPECT_FALSE(Result); // should trap with CastFailed
  }
}

/// Regression test for br_on_cast on null refs from concrete-typed tables
/// (issue #4757).
///
/// When br_on_cast / br_on_cast_fail received a null reference with a
/// concrete type, the same null-dereference bug as ref.cast could occur in
/// runBrOnCastOp.
///
/// This test covers:
///   - br_on_cast to eqref: null matches nullable, branch taken
///   - br_on_cast_fail to (ref eq): null doesn't match non-nullable,
///     fail branch taken
TEST(ExecutorRegression, BrOnCastNullAbility) {
  Configure Conf;
  GCCheckModule GCMod;
  VM::VM VM(Conf);
  VM.registerModule(GCMod);
  ASSERT_TRUE(VM.loadWasm(NullBrOnCastWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  ASSERT_TRUE(checkNullTableEntry(VM));
  VM.execute("test");
  auto Values = GCMod.getValues();
  ASSERT_EQ(Values.size(), 2);
  EXPECT_EQ(Values[0], 1); // br_on_cast taken for nullable match
  EXPECT_EQ(Values[1], 1); // br_on_cast_fail taken for non-nullable mismatch
}

/// Regression test for ref.test on default-initialized locals with concrete
/// ref types (issue #4768).
///
/// The bug: ValueFromType initialized reference-typed locals with
/// RefVariant(Type), passing the raw concrete type (e.g. (ref null $s)).
/// This created a null RefVariant whose ValType had HTCode = TypeIndex,
/// violating the invariant that null references always carry abstract heap
/// types. When ref.test later checked the type, it entered the
/// !VT.isAbsHeapType() branch and dereferenced the null object pointer.
///
/// The fix normalizes concrete type indices to their abstract bottom types
/// (NullFuncRef for func types, NullRef for struct/array types) when
/// initializing locals in enterFunction.
TEST(ExecutorRegression, NullLocalConcreteType) {
  // --- Part 1: local (ref null $s) where $s is a struct type ---
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullLocalStructWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    VM.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 3);
    EXPECT_EQ(Values[0], 1); // null matches nullable (ref null $s)
    EXPECT_EQ(Values[1], 1); // null matches nullable eqref
    EXPECT_EQ(Values[2], 0); // null doesn't match non-nullable (ref $s)
  }

  // --- Part 2: local (ref null $f) where $f is a func type ---
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullLocalFuncWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    VM.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 2);
    EXPECT_EQ(Values[0], 1); // null matches nullable (ref null func)
    EXPECT_EQ(Values[1], 0); // null doesn't match non-nullable (ref $f)
  }

  // --- Part 3: local (ref null $a) where $a is an array type ---
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullLocalArrayWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    VM.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 2);
    EXPECT_EQ(Values[0], 1); // null matches nullable eqref
    EXPECT_EQ(Values[1], 0); // null doesn't match non-nullable (ref $a)
  }

  // --- Part 4: global (ref null $s) initialized with ref.null $s ---
  // Verifies the global init path is safe (ref.null already calls
  // toBottomType).
  {
    Configure Conf;
    GCCheckModule GCMod;
    VM::VM VM(Conf);
    VM.registerModule(GCMod);
    ASSERT_TRUE(VM.loadWasm(NullGlobalStructWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    VM.execute("test");
    auto Values = GCMod.getValues();
    ASSERT_EQ(Values.size(), 2);
    EXPECT_EQ(Values[0], 1); // null matches nullable eqref
    EXPECT_EQ(Values[1], 0); // null doesn't match non-nullable (ref $s)
  }
}

/// Regression test for issue #5343: the null locals of the abstract ref types
/// must be bottom-typed so that ref.test/ref.cast match a concrete type.
TEST(ExecutorRegression, NullLocalAbstractType) {
  Configure Conf;
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(NullLocalAbstractWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  // A null structref local bottoms out at none: it matches (ref null $t) but
  // not (ref $t), and ref.cast to (ref null $t) must not trap.
  auto RTestStruct = VM.execute("test_struct");
  ASSERT_TRUE(RTestStruct);
  ASSERT_EQ(RTestStruct->size(), 1U);
  EXPECT_EQ((*RTestStruct)[0].first.get<uint32_t>(), 1U);

  auto RTestStructNonNull = VM.execute("test_struct_nonnull");
  ASSERT_TRUE(RTestStructNonNull);
  ASSERT_EQ(RTestStructNonNull->size(), 1U);
  EXPECT_EQ((*RTestStructNonNull)[0].first.get<uint32_t>(), 0U);

  auto RCastStruct = VM.execute("cast_struct");
  ASSERT_TRUE(RCastStruct) << "ref.cast trapped on a null structref local";
  ASSERT_EQ(RCastStruct->size(), 1U);
  EXPECT_EQ((*RCastStruct)[0].first.get<uint32_t>(), 7U);

  // The anyref, i31ref, and arrayref null locals bottom out at none as well.
  auto RTestAny = VM.execute("test_any");
  ASSERT_TRUE(RTestAny);
  ASSERT_EQ(RTestAny->size(), 1U);
  EXPECT_EQ((*RTestAny)[0].first.get<uint32_t>(), 1U);

  auto RTestI31 = VM.execute("test_i31");
  ASSERT_TRUE(RTestI31);
  ASSERT_EQ(RTestI31->size(), 1U);
  EXPECT_EQ((*RTestI31)[0].first.get<uint32_t>(), 1U);

  auto RTestArray = VM.execute("test_array");
  ASSERT_TRUE(RTestArray);
  ASSERT_EQ(RTestArray->size(), 1U);
  EXPECT_EQ((*RTestArray)[0].first.get<uint32_t>(), 1U);

  // A null funcref local bottoms out at nofunc: it matches (ref null $f) but
  // not (ref $f), and ref.cast to (ref null $f) must not trap.
  auto RTestFunc = VM.execute("test_func");
  ASSERT_TRUE(RTestFunc);
  ASSERT_EQ(RTestFunc->size(), 1U);
  EXPECT_EQ((*RTestFunc)[0].first.get<uint32_t>(), 1U);

  auto RTestFuncNonNull = VM.execute("test_func_nonnull");
  ASSERT_TRUE(RTestFuncNonNull);
  ASSERT_EQ(RTestFuncNonNull->size(), 1U);
  EXPECT_EQ((*RTestFuncNonNull)[0].first.get<uint32_t>(), 0U);

  auto RCastFunc = VM.execute("cast_func");
  ASSERT_TRUE(RCastFunc) << "ref.cast trapped on a null funcref local";
  ASSERT_EQ(RCastFunc->size(), 1U);
  EXPECT_EQ((*RCastFunc)[0].first.get<uint32_t>(), 7U);

  // A null externref local bottoms out at noextern.
  auto RTestExtern = VM.execute("test_extern");
  ASSERT_TRUE(RTestExtern);
  ASSERT_EQ(RTestExtern->size(), 1U);
  EXPECT_EQ((*RTestExtern)[0].first.get<uint32_t>(), 1U);
}

/// Regression test for throw_ref payload preservation.
///
/// The bug: exnref stored only a TagInstance*, dropping the captured payload.
/// When throw_ref re-walked handlers the operand stack carried garbage in
/// place of the original args, so the surfaced "(ref null $point)" was not
/// actually null and struct.get failed to trap.
TEST(ExecutorRegression, ThrowRefPreservesPayload) {
  // --- Part 1: throw_ref of (ref null $point) must trap at struct.get ---
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(ThrowRefNullPayloadWasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto Result = VM.execute("main");
    ASSERT_FALSE(Result);
    EXPECT_EQ(Result.error(), ErrCode::Value::AccessNullStruct);
  }

  // --- Part 2: multi-param `(i32 i64)` round-trip yields 1007 ---
  {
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

/// Regression test for stale try_table handlers piling up across loop
/// iterations.
///
/// A loop that branches out of a try_table strands one handler per iteration,
/// all sharing the same Try pointer, so a scan looking for inactive handlers
/// cannot tell them apart from an active one. The pile both grew without bound
/// and left the oldest entries reachable with a stale VPos. Reaping at branch
/// time keeps the stack bounded, so execution must report an orderly uncaught
/// exception.
TEST(ExecutorRegression, StaleTryTableHandlerPile) {
  Configure Conf;
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(StaleHandlerPileWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  auto Result = VM.execute("go");
  ASSERT_FALSE(Result);
  EXPECT_EQ(Result.error(), ErrCode::Value::UncaughtException)
      << "handlers stranded by a loop must not survive to corrupt the stack";
}

/// Regression test for return_call to an imported host function.
///
/// The bug: return_call to an imported host function popped the caller's frame
/// but returned its continuation under the interpreter's `-1` convention while
/// the host branch consumed it with the host convention, so execution resumed
/// on the caller's call site instead of after it. Depending on the arity
/// mismatch this crashed (caller has more params) or looped forever (equal
/// arity), with a guest-controlled out-of-bounds access underneath.
///
/// The fix keeps the host branch returning after the caller's call site, so the
/// host result propagates back to the exported caller as an ordinary return.
TEST(ExecutorRegression, TailCallToHostImport) {
  // --- Part 1: caller has more params than callee (was a crash) ---
  {
    Configure Conf;
    TailCallHostModule HostMod;
    VM::VM VM(Conf);
    VM.registerModule(HostMod);
    ASSERT_TRUE(VM.loadWasm(TailCallHostImportWasm));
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

  // --- Part 2: caller and callee have equal arity (was an infinite loop) ---
  {
    Configure Conf;
    TailCallHostModule HostMod;
    VM::VM VM(Conf);
    VM.registerModule(HostMod);
    ASSERT_TRUE(VM.loadWasm(TailCallHostImportWasm));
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

/// Regression test for memory.atomic.notify with Memory64 (issue #5310).
TEST(ExecutorRegression, MemoryAtomicNotifyMemory64) {
  WasmEdge::Configure Conf;
  Conf.addProposal(WasmEdge::Proposal::Threads);
  WasmEdge::VM::VM VM(Conf);

  ASSERT_TRUE(VM.loadWasm(NotifyMemory64Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  // Offset 4 is 4-byte aligned. It should NOT trap even on Memory64 where
  // AddrType is i64.
  auto Result = VM.execute("test");
  EXPECT_TRUE(Result) << "memory.atomic.notify should succeed with 4-byte "
                         "alignment on Memory64";
}

/// Deeply recursive wasm must trap with CallStackExhausted once MaxStackSize
/// is exceeded, instead of completing or overflowing the host stack.
TEST(ExecutorRegression, CallStackExhaustion) {
  Configure Conf;
  Conf.getRuntimeConfigure().setMaxStackSize(UINT64_C(64) << 10);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(RecurseWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const std::vector<ValVariant> Params = {ValVariant(UINT64_C(5000))};
  const std::vector<ValType> ParamTypes = {ValType(TypeCode::I64)};
  auto Result = VM.execute("f", Params, ParamTypes);
  ASSERT_FALSE(Result);
  EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);
  EXPECT_EQ(Result.error().getErrCodePhase(), WasmPhase::Execution);
}

/// The default MaxStackSize of 0 lets the interpreter recurse deeper than the
/// compiled-code default allows, but runaway recursion still traps.
TEST(ExecutorRegression, CallStackDefaultLimit) {
  Configure Conf;
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(RecurseWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const std::vector<ValType> ParamTypes = {ValType(TypeCode::I64)};
  const std::vector<ValVariant> DeepParams = {ValVariant(UINT64_C(20000))};
  EXPECT_TRUE(VM.execute("f", DeepParams, ParamTypes));
  const std::vector<ValVariant> RunawayParams = {
      ValVariant(UINT64_C(100000000))};
  auto Result = VM.execute("f", RunawayParams, ParamTypes);
  ASSERT_FALSE(Result);
  EXPECT_EQ(Result.error(), ErrCode::Value::CallStackExhausted);
}

/// Regression test for tag imports, whose types must match both ways.
TEST(ExecutorRegression, TagImportMatchesBothWays) {
  // --- Part 1: the import declares the super type (must not link) ---
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", TagSubTypeExportWasm));
    ASSERT_TRUE(VM.loadWasm(TagSuperTypeImportWasm));
    ASSERT_TRUE(VM.validate());
    auto Res = VM.instantiate();
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::IncompatibleImportType);
  }

  // --- Part 2: the import declares an equivalent type (links) ---
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", TagSubTypeExportWasm));
    ASSERT_TRUE(VM.loadWasm(TagSubTypeImportWasm));
    ASSERT_TRUE(VM.validate());
    EXPECT_TRUE(VM.instantiate());
  }

  // --- Part 3: the AST module the VM copied is gone (must not link) ---
  {
    Configure Conf;
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule("M", TagSubTypeExportWasm));
    auto Mod = VM.getLoader().parseModule(TagSuperTypeImportWasm);
    ASSERT_TRUE(Mod);
    ASSERT_TRUE(VM.loadWasm(**Mod));
    Mod->reset();
    ASSERT_TRUE(VM.validate());
    auto Res = VM.instantiate();
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::IncompatibleImportType);
  }
}

/// Regression test for a host function out of any module, typed as the final
/// `(func)`: it matches `$f` but not the non-final `$g`.
TEST(ExecutorRegression, HostFuncMatchesItsDefinedType) {
  Runtime::Instance::FunctionInstance HostFunc(std::make_unique<Nop>());
  Configure Conf;
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(HostFuncTableWasm));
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

/// A reference from the host is typed by its value: non-null when it refers
/// to something, and of the bottom type when it is null.
void checkHostRefValueType(const Configure &Conf) {
  // (module
  //   (table (export "tab") 2 externref)
  //   (func (export "test") (param i32) (result i32)
  //     (ref.test (ref extern) (table.get 0 (local.get 0))))
  //   (func (export "test_bottom") (param i32) (result i32)
  //     (ref.test (ref null noextern) (table.get 0 (local.get 0))))
  //   (func (export "non_null") (param i32) (result i32)
  //     (ref.test (ref extern) (ref.as_non_null (table.get 0 (local.get 0)))))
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

  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  EXPECT_EQ(VM.getActiveModule()->findFuncExports("test")->isCompiledFunction(),
            Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);

  // Both references carry the nullable `externref` type of the host.
  int Object = 0;
  auto *TabInst = VM.getActiveModule()->findTableExports("tab");
  ASSERT_NE(TabInst, nullptr);
  ASSERT_TRUE(TabInst->setRefAddr(0, RefVariant(&Object)));
  ASSERT_TRUE(TabInst->setRefAddr(1, RefVariant(ValType(TypeCode::ExternRef))));

  const auto Run = [&VM](std::string_view Name, uint32_t Index) -> uint32_t {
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

TEST(ExecutorRegression, HostRefValueType) {
  checkHostRefValueType(Configure());
}

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, HostRefValueTypeJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkHostRefValueType(Conf);
}
#endif

/// An externalized reference handed to the host internalizes to itself.
void checkExternalizedRefThroughHost(const Configure &Conf) {
  // (module
  //   (type (struct (field i32)))
  //   (func (export "wrap_struct") (result externref)
  //     (extern.convert_any (struct.new 0 (i32.const 42))))
  //   (func (export "wrap_i31") (result externref)
  //     (extern.convert_any (ref.i31 (i32.const 7))))
  //   (func (export "unwrap_struct") (param externref) (result i32)
  //     (struct.get 0 0 (ref.cast (ref 0) (any.convert_extern (local.get 0)))))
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

  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  EXPECT_EQ(VM.getActiveModule()
                ->findFuncExports("wrap_struct")
                ->isCompiledFunction(),
            Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);

  // The host gets `(ref extern)` and passes the value back as it is.
  auto Wrapped = VM.execute("wrap_struct");
  ASSERT_TRUE(Wrapped);
  ASSERT_EQ(Wrapped->size(), 1U);
  EXPECT_EQ(Wrapped->at(0).second, ValType(TypeCode::Ref, TypeCode::ExternRef));
  auto Res = VM.execute("unwrap_struct", {Wrapped->at(0).first},
                        {Wrapped->at(0).second});
  ASSERT_TRUE(Res);
  ASSERT_EQ(Res->size(), 1U);
  EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 42U);

  Wrapped = VM.execute("wrap_i31");
  ASSERT_TRUE(Wrapped);
  ASSERT_EQ(Wrapped->size(), 1U);
  EXPECT_EQ(Wrapped->at(0).second, ValType(TypeCode::Ref, TypeCode::ExternRef));
  Res =
      VM.execute("unwrap_i31", {Wrapped->at(0).first}, {Wrapped->at(0).second});
  ASSERT_TRUE(Res);
  ASSERT_EQ(Res->size(), 1U);
  EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 7U);
}

TEST(ExecutorRegression, ExternalizedRefThroughHost) {
  checkExternalizedRefThroughHost(Configure());
}

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, ExternalizedRefThroughHostJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkExternalizedRefThroughHost(Conf);
}
#endif

/// An argument of an invocation matches the parameter type by its value.
void checkInvokeArgumentValueType(const Configure &Conf) {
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

  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  EXPECT_EQ(VM.getActiveModule()
                ->findFuncExports("test_struct")
                ->isCompiledFunction(),
            Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);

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
  Res = VM.execute("take_extern", {Made->at(0).first}, {Made->at(0).second});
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

  // A reference is seen as the type passed with it: an extern reference does
  // not fit an internal parameter, and the same value passed as an any does.
  Made = VM.execute("get_tab");
  ASSERT_TRUE(Made);
  ASSERT_EQ(Made->size(), 1U);
  Res = VM.execute("test_struct", {Made->at(0).first}, {Made->at(0).second});
  ASSERT_FALSE(Res);
  EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);
  Res = VM.execute("test_struct", {Made->at(0).first},
                   {ValType(TypeCode::AnyRef)});
  ASSERT_TRUE(Res);
  ASSERT_EQ(Res->size(), 1U);
  EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);

  // An internal reference does not fit an extern parameter, and the same value
  // passed as an extern reference does.
  Made = VM.execute("new_struct");
  ASSERT_TRUE(Made);
  ASSERT_EQ(Made->size(), 1U);
  Res = VM.execute("take_extern", {Made->at(0).first}, {Made->at(0).second});
  ASSERT_FALSE(Res);
  EXPECT_EQ(Res.error(), ErrCode::Value::FuncSigMismatch);
  Res = VM.execute("take_extern", {Made->at(0).first},
                   {ValType(TypeCode::ExternRef)});
  ASSERT_TRUE(Res);
  ASSERT_EQ(Res->size(), 1U);
  EXPECT_EQ(Res->at(0).first.get<uint32_t>(), 0U);
}

TEST(ExecutorRegression, InvokeArgumentValueType) {
  checkInvokeArgumentValueType(Configure());
}

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, InvokeArgumentValueTypeJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkInvokeArgumentValueType(Conf);
}
#endif

/// Only a reference to a function instance is retrieved as a function.
void checkStructRefNotFuncRef(const Configure &Conf) {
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

  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const auto *ModInst = VM.getActiveModule();
  const auto *FuncInst = ModInst->findFuncExports("run");
  ASSERT_NE(FuncInst, nullptr);
  EXPECT_EQ(FuncInst->isCompiledFunction(),
            Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);
  ASSERT_TRUE(VM.execute("run"));

  const auto &Struct =
      ModInst->findGlobalExports("struct")->getValue().get<RefVariant>();
  EXPECT_FALSE(Struct.isNull());
  EXPECT_EQ(retrieveFuncRef(Struct), nullptr);
  const auto &Func =
      ModInst->findGlobalExports("func")->getValue().get<RefVariant>();
  EXPECT_EQ(retrieveFuncRef(Func), FuncInst);
}

TEST(ExecutorRegression, StructRefNotFuncRef) {
  checkStructRefNotFuncRef(Configure());
}

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, StructRefNotFuncRefJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkStructRefNotFuncRef(Conf);
}
#endif

// clang-format off
/// Binary Wasm module: vector min, max, and rounding on caller-supplied lanes.
///
/// (module
///   (func (export "f32x4.min") (param v128 v128) (result v128)
///     (f32x4.min (local.get 0) (local.get 1)))
///   (func (export "f32x4.max") (param v128 v128) (result v128)
///     (f32x4.max (local.get 0) (local.get 1)))
///   (func (export "f64x2.min") (param v128 v128) (result v128)
///     (f64x2.min (local.get 0) (local.get 1)))
///   (func (export "f64x2.max") (param v128 v128) (result v128)
///     (f64x2.max (local.get 0) (local.get 1)))
///   (func (export "f32x4.ceil") (param v128) (result v128)
///     (f32x4.ceil (local.get 0)))
///   (func (export "f32x4.floor") (param v128) (result v128)
///     (f32x4.floor (local.get 0)))
///   (func (export "f32x4.trunc") (param v128) (result v128)
///     (f32x4.trunc (local.get 0)))
///   (func (export "f32x4.nearest") (param v128) (result v128)
///     (f32x4.nearest (local.get 0)))
///   (func (export "f64x2.ceil") (param v128) (result v128)
///     (f64x2.ceil (local.get 0)))
///   (func (export "f64x2.floor") (param v128) (result v128)
///     (f64x2.floor (local.get 0)))
///   (func (export "f64x2.trunc") (param v128) (result v128)
///     (f64x2.trunc (local.get 0)))
///   (func (export "f64x2.nearest") (param v128) (result v128)
///     (f64x2.nearest (local.get 0))))
std::array<WasmEdge::Byte, 303> SimdNaNWasm{
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0C, 0x02, 0x60,
    0x02, 0x7B, 0x7B, 0x01, 0x7B, 0x60, 0x01, 0x7B, 0x01, 0x7B, 0x03, 0x0D,
    0x0C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x07, 0xA3, 0x01, 0x0C, 0x09, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2E,
    0x6D, 0x69, 0x6E, 0x00, 0x00, 0x09, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2E,
    0x6D, 0x61, 0x78, 0x00, 0x01, 0x09, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2E,
    0x6D, 0x69, 0x6E, 0x00, 0x02, 0x09, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2E,
    0x6D, 0x61, 0x78, 0x00, 0x03, 0x0A, 0x66, 0x33, 0x32, 0x78, 0x34, 0x2E,
    0x63, 0x65, 0x69, 0x6C, 0x00, 0x04, 0x0B, 0x66, 0x33, 0x32, 0x78, 0x34,
    0x2E, 0x66, 0x6C, 0x6F, 0x6F, 0x72, 0x00, 0x05, 0x0B, 0x66, 0x33, 0x32,
    0x78, 0x34, 0x2E, 0x74, 0x72, 0x75, 0x6E, 0x63, 0x00, 0x06, 0x0D, 0x66,
    0x33, 0x32, 0x78, 0x34, 0x2E, 0x6E, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74,
    0x00, 0x07, 0x0A, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2E, 0x63, 0x65, 0x69,
    0x6C, 0x00, 0x08, 0x0B, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2E, 0x66, 0x6C,
    0x6F, 0x6F, 0x72, 0x00, 0x09, 0x0B, 0x66, 0x36, 0x34, 0x78, 0x32, 0x2E,
    0x74, 0x72, 0x75, 0x6E, 0x63, 0x00, 0x0A, 0x0D, 0x66, 0x36, 0x34, 0x78,
    0x32, 0x2E, 0x6E, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00, 0x0B, 0x0A,
    0x62, 0x0C, 0x09, 0x00, 0x20, 0x00, 0x20, 0x01, 0xFD, 0xE8, 0x01, 0x0B,
    0x09, 0x00, 0x20, 0x00, 0x20, 0x01, 0xFD, 0xE9, 0x01, 0x0B, 0x09, 0x00,
    0x20, 0x00, 0x20, 0x01, 0xFD, 0xF4, 0x01, 0x0B, 0x09, 0x00, 0x20, 0x00,
    0x20, 0x01, 0xFD, 0xF5, 0x01, 0x0B, 0x06, 0x00, 0x20, 0x00, 0xFD, 0x67,
    0x0B, 0x06, 0x00, 0x20, 0x00, 0xFD, 0x68, 0x0B, 0x06, 0x00, 0x20, 0x00,
    0xFD, 0x69, 0x0B, 0x06, 0x00, 0x20, 0x00, 0xFD, 0x6A, 0x0B, 0x06, 0x00,
    0x20, 0x00, 0xFD, 0x74, 0x0B, 0x06, 0x00, 0x20, 0x00, 0xFD, 0x75, 0x0B,
    0x06, 0x00, 0x20, 0x00, 0xFD, 0x7A, 0x0B, 0x07, 0x00, 0x20, 0x00, 0xFD,
    0x94, 0x01, 0x0B};
// clang-format on

/// Packs the bit patterns of float lanes into a v128, Wasm lane 0 first.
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

/// Expects each lane of Got to match Want. A NaN in Want accepts only an
/// arithmetic NaN, which is a NaN with the quiet bit set.
template <typename T>
void expectLanes(std::string_view Op, uint128_t Got,
                 std::initializer_list<FloatBits<T>> Want) {
  unsigned int Shift = 0;
  for (const auto WantBits : Want) {
    const auto GotBits =
        static_cast<FloatBits<T>>(static_cast<uint64_t>(Got >> Shift));
    if (std::isnan(cxx20::bit_cast<T>(WantBits))) {
      EXPECT_TRUE(std::isnan(cxx20::bit_cast<T>(GotBits)) &&
                  (GotBits & QuietBit<T>) != 0)
          << Op << " lane bits " << std::hex << GotBits;
    } else {
      EXPECT_EQ(GotBits, WantBits) << Op;
    }
    Shift += sizeof(T) * 8;
  }
}

/// Vector min, max, and rounding must return an arithmetic NaN for a NaN
/// operand, including a signaling one. The spec test harness accepts any NaN,
/// so it cannot catch a signaling NaN that passes through unchanged.
void checkSimdNaNResults(const Configure &Conf) {
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(SimdNaNWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  const auto Run = [&VM](std::string_view Name,
                         std::vector<ValVariant> Args) -> uint128_t {
    const std::vector<ValType> Types(Args.size(), ValType(TypeCode::V128));
    auto Result = VM.execute(Name, Args, Types);
    EXPECT_TRUE(Result) << Name;
    return Result ? (*Result)[0].first.get<uint128_t>() : uint128_t(0U);
  };

  constexpr uint32_t NaN32 = UINT32_C(0x7FC00000);
  // Lanes: +sNaN, -1.5, -sNaN, 2.5 and 1.0, +sNaN, -sNaN, 3.0.
  const auto A32 = v128Of<float>({UINT32_C(0x7FA00000), UINT32_C(0xBFC00000),
                                  UINT32_C(0xFFA00001), UINT32_C(0x40200000)});
  const auto B32 = v128Of<float>({UINT32_C(0x3F800000), UINT32_C(0x7F800001),
                                  UINT32_C(0xFF800002), UINT32_C(0x40400000)});
  for (const auto &[L, R] : {std::pair{A32, B32}, std::pair{B32, A32}}) {
    expectLanes<float>("f32x4.min", Run("f32x4.min", {L, R}),
                       {NaN32, NaN32, NaN32, UINT32_C(0x40200000)});
    expectLanes<float>("f32x4.max", Run("f32x4.max", {L, R}),
                       {NaN32, NaN32, NaN32, UINT32_C(0x40400000)});
  }
  expectLanes<float>(
      "f32x4.ceil", Run("f32x4.ceil", {A32}),
      {NaN32, UINT32_C(0xBF800000), NaN32, UINT32_C(0x40400000)});
  expectLanes<float>(
      "f32x4.floor", Run("f32x4.floor", {A32}),
      {NaN32, UINT32_C(0xC0000000), NaN32, UINT32_C(0x40000000)});
  expectLanes<float>(
      "f32x4.trunc", Run("f32x4.trunc", {A32}),
      {NaN32, UINT32_C(0xBF800000), NaN32, UINT32_C(0x40000000)});
  expectLanes<float>(
      "f32x4.nearest", Run("f32x4.nearest", {A32}),
      {NaN32, UINT32_C(0xC0000000), NaN32, UINT32_C(0x40000000)});

  constexpr uint64_t NaN64 = UINT64_C(0x7FF8000000000000);
  // Lanes: +sNaN, -1.5 and 1.0, -sNaN.
  const auto A64 = v128Of<double>(
      {UINT64_C(0x7FF4000000000000), UINT64_C(0xBFF8000000000000)});
  const auto B64 = v128Of<double>(
      {UINT64_C(0x3FF0000000000000), UINT64_C(0xFFF0000000000001)});
  for (const auto &[L, R] : {std::pair{A64, B64}, std::pair{B64, A64}}) {
    expectLanes<double>("f64x2.min", Run("f64x2.min", {L, R}), {NaN64, NaN64});
    expectLanes<double>("f64x2.max", Run("f64x2.max", {L, R}), {NaN64, NaN64});
  }
  expectLanes<double>("f64x2.ceil", Run("f64x2.ceil", {A64}),
                      {NaN64, UINT64_C(0xBFF0000000000000)});
  expectLanes<double>("f64x2.floor", Run("f64x2.floor", {B64}),
                      {UINT64_C(0x3FF0000000000000), NaN64});
  expectLanes<double>("f64x2.trunc", Run("f64x2.trunc", {A64}),
                      {NaN64, UINT64_C(0xBFF0000000000000)});
  expectLanes<double>("f64x2.nearest", Run("f64x2.nearest", {A64}),
                      {NaN64, UINT64_C(0xC000000000000000)});
}

TEST(ExecutorRegression, SimdNaNResultsAreArithmetic) {
  checkSimdNaNResults(Configure());
}

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, SimdNaNResultsAreArithmeticJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkSimdNaNResults(Conf);
}
#endif

#ifdef WASMEDGE_USE_LLVM
// clang-format off
/// Binary Wasm module: scalar rounding on caller-supplied bit patterns.
///
/// (module
///   (func (export "f32.ceil") (param i32) (result i32)
///     (i32.reinterpret_f32 (f32.ceil (f32.reinterpret_i32 (local.get 0)))))
///   (func (export "f32.floor") (param i32) (result i32)
///     (i32.reinterpret_f32 (f32.floor (f32.reinterpret_i32 (local.get 0)))))
///   (func (export "f32.trunc") (param i32) (result i32)
///     (i32.reinterpret_f32 (f32.trunc (f32.reinterpret_i32 (local.get 0)))))
///   (func (export "f32.nearest") (param i32) (result i32)
///     (i32.reinterpret_f32 (f32.nearest (f32.reinterpret_i32 (local.get 0)))))
///   (func (export "f64.ceil") (param i64) (result i64)
///     (i64.reinterpret_f64 (f64.ceil (f64.reinterpret_i64 (local.get 0)))))
///   (func (export "f64.floor") (param i64) (result i64)
///     (i64.reinterpret_f64 (f64.floor (f64.reinterpret_i64 (local.get 0)))))
///   (func (export "f64.trunc") (param i64) (result i64)
///     (i64.reinterpret_f64 (f64.trunc (f64.reinterpret_i64 (local.get 0)))))
///   (func (export "f64.nearest") (param i64) (result i64)
///     (i64.reinterpret_f64 (f64.nearest (f64.reinterpret_i64 (local.get 0))))))
std::array<WasmEdge::Byte, 200> ScalarNaNWasm{
    0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0B, 0x02, 0x60,
    0x01, 0x7F, 0x01, 0x7F, 0x60, 0x01, 0x7E, 0x01, 0x7E, 0x03, 0x09, 0x08,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x07, 0x63, 0x08, 0x08,
    0x66, 0x33, 0x32, 0x2E, 0x63, 0x65, 0x69, 0x6C, 0x00, 0x00, 0x09, 0x66,
    0x33, 0x32, 0x2E, 0x66, 0x6C, 0x6F, 0x6F, 0x72, 0x00, 0x01, 0x09, 0x66,
    0x33, 0x32, 0x2E, 0x74, 0x72, 0x75, 0x6E, 0x63, 0x00, 0x02, 0x0B, 0x66,
    0x33, 0x32, 0x2E, 0x6E, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00, 0x03,
    0x08, 0x66, 0x36, 0x34, 0x2E, 0x63, 0x65, 0x69, 0x6C, 0x00, 0x04, 0x09,
    0x66, 0x36, 0x34, 0x2E, 0x66, 0x6C, 0x6F, 0x6F, 0x72, 0x00, 0x05, 0x09,
    0x66, 0x36, 0x34, 0x2E, 0x74, 0x72, 0x75, 0x6E, 0x63, 0x00, 0x06, 0x0B,
    0x66, 0x36, 0x34, 0x2E, 0x6E, 0x65, 0x61, 0x72, 0x65, 0x73, 0x74, 0x00,
    0x07, 0x0A, 0x41, 0x08, 0x07, 0x00, 0x20, 0x00, 0xBE, 0x8D, 0xBC, 0x0B,
    0x07, 0x00, 0x20, 0x00, 0xBE, 0x8E, 0xBC, 0x0B, 0x07, 0x00, 0x20, 0x00,
    0xBE, 0x8F, 0xBC, 0x0B, 0x07, 0x00, 0x20, 0x00, 0xBE, 0x90, 0xBC, 0x0B,
    0x07, 0x00, 0x20, 0x00, 0xBF, 0x9B, 0xBD, 0x0B, 0x07, 0x00, 0x20, 0x00,
    0xBF, 0x9C, 0xBD, 0x0B, 0x07, 0x00, 0x20, 0x00, 0xBF, 0x9D, 0xBD, 0x0B,
    0x07, 0x00, 0x20, 0x00, 0xBF, 0x9E, 0xBD, 0x0B};
// clang-format on

/// Scalar rounding must also return an arithmetic NaN for a signaling NaN.
TEST(ExecutorRegression, ScalarNaNResultsAreArithmeticJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(ScalarNaNWasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  for (const auto Name :
       {"f32.ceil", "f32.floor", "f32.trunc", "f32.nearest"}) {
    for (const uint32_t In : {UINT32_C(0x7FA00000), UINT32_C(0xFFA00001)}) {
      auto Result =
          VM.execute(Name, {ValVariant(In)}, {ValType(TypeCode::I32)});
      ASSERT_TRUE(Result) << Name;
      const auto Got = (*Result)[0].first.get<uint32_t>();
      EXPECT_TRUE(std::isnan(cxx20::bit_cast<float>(Got)) &&
                  (Got & QuietBit<float>) != 0)
          << Name << " bits " << std::hex << Got;
    }
  }
  for (const auto Name :
       {"f64.ceil", "f64.floor", "f64.trunc", "f64.nearest"}) {
    for (const uint64_t In :
         {UINT64_C(0x7FF4000000000000), UINT64_C(0xFFF0000000000001)}) {
      auto Result =
          VM.execute(Name, {ValVariant(In)}, {ValType(TypeCode::I64)});
      ASSERT_TRUE(Result) << Name;
      const auto Got = (*Result)[0].first.get<uint64_t>();
      EXPECT_TRUE(std::isnan(cxx20::bit_cast<double>(Got)) &&
                  (Got & QuietBit<double>) != 0)
          << Name << " bits " << std::hex << Got;
    }
  }
}
#endif

/// The table size limit of the configuration bounds the initial size and the
/// growth of a table.
void checkTableSizeLimit(const Configure &Conf) {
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

  // A minimum above the limit creates the table with the limit as its size.
  Configure ClampConf(Conf);
  ClampConf.getRuntimeConfigure().setMaxTableSize(2);
  VM::VM ClampVM(ClampConf);
  ASSERT_TRUE(ClampVM.loadWasm(Wasm));
  ASSERT_TRUE(ClampVM.validate());
  ASSERT_TRUE(ClampVM.instantiate());
  EXPECT_EQ(
      ClampVM.getActiveModule()->findFuncExports("get")->isCompiledFunction(),
      Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT);
  EXPECT_EQ(Grow(ClampVM, 0U), 2U);
  EXPECT_EQ(Grow(ClampVM, 1U), UINT32_MAX);
  EXPECT_TRUE(ClampVM.execute("get", {ValVariant(UINT32_C(1))}, ParamTypes));
  auto Result = ClampVM.execute("get", {ValVariant(UINT32_C(2))}, ParamTypes);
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

TEST(ExecutorRegression, TableSizeLimit) { checkTableSizeLimit(Configure()); }

#ifdef WASMEDGE_USE_LLVM
TEST(ExecutorRegression, TableSizeLimitJIT) {
  Configure Conf;
  Conf.getRuntimeConfigure().setRunMode(RunMode::JIT);
  checkTableSizeLimit(Conf);
}
#endif

} // namespace

/// A table whose initial size cannot be allocated must fail instantiation.
TEST(ExecutorRegression, TableAllocationFailure) {
  // (module (table i64 0x4000000000000000 funcref))
  std::array<WasmEdge::Byte, 22> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x04, 0x0c, 0x01,
      0x70, 0x04, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x40};
  Configure Conf;
  Conf.getRuntimeConfigure().setMaxTableSize(UINT64_MAX);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  auto Result = VM.instantiate();
  ASSERT_FALSE(Result);
  EXPECT_EQ(Result.error(), ErrCode::Value::AllocationFailed);
}

/// A table.grow whose new size cannot be allocated must return -1.
TEST(ExecutorRegression, TableGrowAllocationFailure) {
  // (module
  //   (table i64 1 funcref)
  //   (func (export "grow") (result i64)
  //     ref.null func
  //     i64.const 0x4000000000000000
  //     table.grow 0))
  std::array<WasmEdge::Byte, 57> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7e, 0x03, 0x02, 0x01, 0x00, 0x04, 0x04, 0x01, 0x70, 0x04,
      0x01, 0x07, 0x08, 0x01, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x00, 0x0a,
      0x14, 0x01, 0x12, 0x00, 0xd0, 0x70, 0x42, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0xc0, 0x00, 0xfc, 0x0f, 0x00, 0x0b};
  Configure Conf;
  Conf.getRuntimeConfigure().setMaxTableSize(UINT64_MAX);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  auto Result = VM.execute("grow");
  ASSERT_TRUE(Result);
  ASSERT_EQ(Result->size(), 1U);
  EXPECT_EQ((*Result)[0].first.get<uint64_t>(), UINT64_MAX);
}

/// A memory whose initial size cannot be allocated must fail instantiation.
TEST(ExecutorRegression, MemoryAllocationFailure) {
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

/// A name registered by another party while a named module is being
/// instantiated must fail the instantiation instead of being ignored.
TEST(ExecutorRegression, RegisterModuleLateNameConflict) {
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

namespace {

// The configuration that runs wasm functions in the register interpreter.
Configure regConfigure() {
  Configure Conf;
  Conf.getRuntimeConfigure().setRegisterInterpreter(true);
  return Conf;
}

// The configuration that runs wasm functions in the AST interpreter.
Configure astConfigure() {
  Configure Conf;
  Conf.getRuntimeConfigure().setRegisterInterpreter(false);
  return Conf;
}

// Loads, validates, and instantiates the module. False if a step fails.
template <size_t N>
bool instantiate(VM::VM &VM, const std::array<WasmEdge::Byte, N> &Wasm) {
  return VM.loadWasm(Wasm) && VM.validate() && VM.instantiate();
}

// The function indexes of the stack trace of the latest failed call on this
// thread, outermost first.
std::vector<uint32_t> recordedTrace() {
  std::vector<uint32_t> Indexes;
  for (const auto &Entry : Executor::Executor::getRecordedStackTrace()) {
    Indexes.push_back(Entry.FuncIndex);
  }
  return Indexes;
}

// True if the register compiler made a program for the function. A function
// that the compiler refuses has a cache entry too, with no function in it.
bool hasRegProgram(const Runtime::Instance::FunctionInstance &Func) {
  const Executor::RegProgram *Prog = Func.getRegProgramPtr();
  return Prog != nullptr && Prog->FuncInst == &Func;
}

// Expects that the exports that ran have a register program, and that there
// is one or more of them: the test ran in the register interpreter.
void expectRegPrograms(const VM::VM &VM) {
  const auto *ModInst = VM.getActiveModule();
  ASSERT_NE(ModInst, nullptr);
  uint32_t Ran = 0;
  ModInst->getFuncExports([&Ran](const auto &Exports) {
    for (const auto &[Name, Func] : Exports) {
      // A function that the engine did not look up has no cache entry.
      if (Func->getRegProgramPtr() != nullptr) {
        EXPECT_TRUE(hasRegProgram(*Func)) << Name;
        ++Ran;
      }
    }
  });
  EXPECT_GT(Ran, 0U);
}

// The unsigned LEB128 form of the value.
std::vector<WasmEdge::Byte> wasmLeb(uint32_t Value) {
  std::vector<WasmEdge::Byte> Out;
  do {
    const uint32_t Low = Value & 0x7FU;
    Value >>= 7U;
    Out.push_back(static_cast<WasmEdge::Byte>(Value != 0U ? Low | 0x80U : Low));
  } while (Value != 0U);
  return Out;
}

// Appends the size of the item and the item: a section body or a function body.
void appendSized(std::vector<WasmEdge::Byte> &Out,
                 const std::vector<WasmEdge::Byte> &Item) {
  const auto Size = wasmLeb(static_cast<uint32_t>(Item.size()));
  Out.insert(Out.end(), Size.begin(), Size.end());
  Out.insert(Out.end(), Item.begin(), Item.end());
}

// True if the register compiler looked at the function and refused it.
bool isRefusedByRegCompiler(const Runtime::Instance::FunctionInstance &Func) {
  return Func.getRegProgramPtr() != nullptr && !hasRegProgram(Func);
}

} // namespace

TEST(ExecutorRegression, RegEngineZeroInitAfterDirtyArena) {
  // (module
  //   (type $ft (func))
  //   (table (export "t") 1 funcref)
  //   (func $nop)
  //   (elem (i32.const 0) func $nop)
  //   ;; Writes three locals. The values stay in the stack memory after the
  //   ;; return.
  //   (func (export "dirty") (result i64)
  //     (local i64 i64 i64)
  //     (local.set 0 (i64.const -1))
  //     (local.set 1 (i64.const 0x1122334455667788))
  //     (local.set 2 (i64.const 0xfeedfacecafebeef))
  //     (i64.xor (local.get 1) (local.get 2)))
  //   ;; Each function below reads locals that it did not write.
  //   (func (export "zero_i64") (result i64) (local i32 i64) (local.get 1))
  //   (func (export "zero_f64") (result f64) (local i32 f64) (local.get 1))
  //   ;; More than four such locals: the engine clears all locals in one step.
  //   (func (export "zero_many") (result i64)
  //     (local i64 i64 i64 i64 i64 i64)
  //     (i64.or (local.get 0)
  //       (i64.or (local.get 1)
  //         (i64.or (local.get 2)
  //           (i64.or (local.get 3)
  //             (i64.or (local.get 4) (local.get 5)))))))
  //   ;; A reference local: the engine copies the initial value of each local.
  //   (func (export "null_ref") (result i32)
  //     (local i64 funcref i64)
  //     (i32.add
  //       (ref.is_null (local.get 1))
  //       (i32.wrap_i64 (i64.or (local.get 0) (local.get 2)))))
  //   ;; Puts the initial value of a local with a concrete reference type into
  //   ;; the table, in place of the reference to $nop.
  //   (func (export "null_typed_ref")
  //     (local i64 (ref null $ft))
  //     (table.set (i32.const 0) (local.get 1))))
  std::array<WasmEdge::Byte, 245> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x10, 0x04, 0x60,
      0x00, 0x00, 0x60, 0x00, 0x01, 0x7e, 0x60, 0x00, 0x01, 0x7c, 0x60, 0x00,
      0x01, 0x7f, 0x03, 0x08, 0x07, 0x00, 0x01, 0x01, 0x02, 0x01, 0x03, 0x00,
      0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x07, 0x4b, 0x07, 0x01, 0x74, 0x01,
      0x00, 0x05, 0x64, 0x69, 0x72, 0x74, 0x79, 0x00, 0x01, 0x08, 0x7a, 0x65,
      0x72, 0x6f, 0x5f, 0x69, 0x36, 0x34, 0x00, 0x02, 0x08, 0x7a, 0x65, 0x72,
      0x6f, 0x5f, 0x66, 0x36, 0x34, 0x00, 0x03, 0x09, 0x7a, 0x65, 0x72, 0x6f,
      0x5f, 0x6d, 0x61, 0x6e, 0x79, 0x00, 0x04, 0x08, 0x6e, 0x75, 0x6c, 0x6c,
      0x5f, 0x72, 0x65, 0x66, 0x00, 0x05, 0x0e, 0x6e, 0x75, 0x6c, 0x6c, 0x5f,
      0x74, 0x79, 0x70, 0x65, 0x64, 0x5f, 0x72, 0x65, 0x66, 0x00, 0x06, 0x09,
      0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x73, 0x07, 0x02,
      0x00, 0x0b, 0x25, 0x01, 0x03, 0x7e, 0x42, 0x7f, 0x21, 0x00, 0x42, 0x88,
      0xef, 0x99, 0xab, 0xc5, 0xe8, 0x8c, 0x91, 0x11, 0x21, 0x01, 0x42, 0xef,
      0xfd, 0xfa, 0xd7, 0xec, 0xd9, 0xfe, 0xf6, 0x7e, 0x21, 0x02, 0x20, 0x01,
      0x20, 0x02, 0x85, 0x0b, 0x08, 0x02, 0x01, 0x7f, 0x01, 0x7e, 0x20, 0x01,
      0x0b, 0x08, 0x02, 0x01, 0x7f, 0x01, 0x7c, 0x20, 0x01, 0x0b, 0x15, 0x01,
      0x06, 0x7e, 0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03, 0x20, 0x04,
      0x20, 0x05, 0x84, 0x84, 0x84, 0x84, 0x84, 0x0b, 0x12, 0x03, 0x01, 0x7e,
      0x01, 0x70, 0x01, 0x7e, 0x20, 0x01, 0xd1, 0x20, 0x00, 0x20, 0x02, 0x84,
      0xa7, 0x6a, 0x0b, 0x0d, 0x02, 0x01, 0x7e, 0x01, 0x63, 0x00, 0x41, 0x00,
      0x20, 0x01, 0x26, 0x00, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  auto Dirty = VM.execute("dirty");
  ASSERT_TRUE(Dirty);
  EXPECT_EQ((*Dirty)[0].first.get<uint64_t>(),
            UINT64_C(0x1122334455667788) ^ UINT64_C(0xfeedfacecafebeef));

  auto ZI64 = VM.execute("zero_i64");
  ASSERT_TRUE(ZI64);
  EXPECT_EQ((*ZI64)[0].first.get<uint64_t>(), UINT64_C(0));

  ASSERT_TRUE(VM.execute("dirty"));
  auto ZF64 = VM.execute("zero_f64");
  ASSERT_TRUE(ZF64);
  EXPECT_EQ(cxx20::bit_cast<uint64_t>((*ZF64)[0].first.get<double>()),
            UINT64_C(0));

  ASSERT_TRUE(VM.execute("dirty"));
  auto ZMany = VM.execute("zero_many");
  ASSERT_TRUE(ZMany);
  EXPECT_EQ((*ZMany)[0].first.get<uint64_t>(), UINT64_C(0));

  ASSERT_TRUE(VM.execute("dirty"));
  auto NullRef = VM.execute("null_ref");
  ASSERT_TRUE(NullRef);
  EXPECT_EQ((*NullRef)[0].first.get<uint32_t>(), 1U);

  // The null reference of a local has the same type in both interpreters.
  Configure AstConf = astConfigure();
  VM::VM AstVM(AstConf);
  ASSERT_TRUE(instantiate(AstVM, Wasm));
  ASSERT_TRUE(VM.execute("dirty"));
  ASSERT_TRUE(VM.execute("null_typed_ref"));
  ASSERT_TRUE(AstVM.execute("null_typed_ref"));
  auto *RegTab = VM.getActiveModule()->findTableExports("t");
  auto *AstTab = AstVM.getActiveModule()->findTableExports("t");
  ASSERT_NE(RegTab, nullptr);
  ASSERT_NE(AstTab, nullptr);
  const auto RegRef = RegTab->getRefAddr(0);
  const auto AstRef = AstTab->getRefAddr(0);
  ASSERT_TRUE(RegRef);
  ASSERT_TRUE(AstRef);
  EXPECT_TRUE(RegRef->isNull());
  EXPECT_EQ(RegRef->getType(), AstRef->getType());
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineTailIfAndBrTableTrampoline) {
  // (module
  //   ;; The last instruction is an if. Each arm gives the result.
  //   (func $fib (export "fib") (param i32) (result i32)
  //     (if (result i32) (i32.lt_s (local.get 0) (i32.const 2))
  //       (then (local.get 0))
  //       (else
  //         (i32.add
  //           (call $fib (i32.sub (local.get 0) (i32.const 1)))
  //           (call $fib (i32.sub (local.get 0) (i32.const 2)))))))
  //   ;; The br_table carries 16 out of block 0, 1, or 2. Each block around
  //   ;; the target adds its constant: the results are 19, 17, 16.
  //   (func (export "br_tab_tail") (param i32) (result i32)
  //     (block (result i32)
  //       (i32.add (i32.const 1)
  //         (block (result i32)
  //           (i32.add (i32.const 2)
  //             (block (result i32)
  //               (i32.const 8)
  //               (br_table 0 1 2 (i32.const 16) (local.get 0))
  //               i32.add))))))
  //   ;; Reads the parameter, writes it, and reads it again. The first value
  //   ;; must stay as it was.
  //   (func (export "local_spill") (param i32) (result i32)
  //     local.get 0
  //     (local.set 0 (i32.add (local.get 0) (i32.const 10)))
  //     local.get 0
  //     i32.add))
  std::array<WasmEdge::Byte, 136> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x03, 0x04, 0x03, 0x00, 0x00, 0x00, 0x07, 0x23,
      0x03, 0x03, 0x66, 0x69, 0x62, 0x00, 0x00, 0x0b, 0x62, 0x72, 0x5f, 0x74,
      0x61, 0x62, 0x5f, 0x74, 0x61, 0x69, 0x6c, 0x00, 0x01, 0x0b, 0x6c, 0x6f,
      0x63, 0x61, 0x6c, 0x5f, 0x73, 0x70, 0x69, 0x6c, 0x6c, 0x00, 0x02, 0x0a,
      0x4b, 0x03, 0x1c, 0x00, 0x20, 0x00, 0x41, 0x02, 0x48, 0x04, 0x7f, 0x20,
      0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x00, 0x20, 0x00, 0x41,
      0x02, 0x6b, 0x10, 0x00, 0x6a, 0x0b, 0x0b, 0x1d, 0x00, 0x02, 0x7f, 0x41,
      0x01, 0x02, 0x7f, 0x41, 0x02, 0x02, 0x7f, 0x41, 0x08, 0x41, 0x10, 0x20,
      0x00, 0x0e, 0x02, 0x00, 0x01, 0x02, 0x6a, 0x0b, 0x6a, 0x0b, 0x6a, 0x0b,
      0x0b, 0x0e, 0x00, 0x20, 0x00, 0x20, 0x00, 0x41, 0x0a, 0x6a, 0x21, 0x00,
      0x20, 0x00, 0x6a, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  const ValType I32T(TypeCode::I32);
  auto FibRes = VM.execute("fib", {ValVariant(uint32_t(12))}, {I32T});
  ASSERT_TRUE(FibRes);
  EXPECT_EQ((*FibRes)[0].first.get<uint32_t>(), 144U);

  auto T0 = VM.execute("br_tab_tail", {ValVariant(uint32_t(0))}, {I32T});
  auto T1 = VM.execute("br_tab_tail", {ValVariant(uint32_t(1))}, {I32T});
  auto T2 = VM.execute("br_tab_tail", {ValVariant(uint32_t(2))}, {I32T});
  auto TD = VM.execute("br_tab_tail", {ValVariant(uint32_t(99))}, {I32T});
  ASSERT_TRUE(T0 && T1 && T2 && TD);
  EXPECT_EQ((*T0)[0].first.get<uint32_t>(), 19U);
  EXPECT_EQ((*T1)[0].first.get<uint32_t>(), 17U);
  EXPECT_EQ((*T2)[0].first.get<uint32_t>(), 16U);
  EXPECT_EQ((*TD)[0].first.get<uint32_t>(), 16U);

  auto Spill = VM.execute("local_spill", {ValVariant(uint32_t(7))}, {I32T});
  ASSERT_TRUE(Spill);
  EXPECT_EQ((*Spill)[0].first.get<uint32_t>(), 24U);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineLoopsAndOOBTraps) {
  // (module
  //   (memory 1)
  //   ;; Writes 3 to each byte at 0, step, 2 * step, ... below n. Then adds
  //   ;; the bytes from 0 to n - 1.
  //   (func (export "fill_and_sum") (param i32 i32) (result i32)
  //     (local i32 i32)
  //     (local.set 2 (i32.const 0))
  //     (block
  //       (loop
  //         (br_if 1 (i32.ge_u (local.get 2) (local.get 0)))
  //         (i32.store8 (local.get 2) (i32.const 3))
  //         (local.set 2 (i32.add (local.get 2) (local.get 1)))
  //         (br 0)))
  //     (local.set 2 (i32.const 0))
  //     (local.set 3 (i32.const 0))
  //     (block
  //       (loop
  //         (br_if 1 (i32.ge_u (local.get 2) (local.get 0)))
  //         (local.set 3 (i32.add (local.get 3) (i32.load8_u (local.get 2))))
  //         (local.set 2 (i32.add (local.get 2) (i32.const 1)))
  //         (br 0)))
  //     (local.get 3))
  //   ;; Swaps the i32 elements a and b. Then goes up from a to the first
  //   ;; element that is not less than the limit, and returns its index.
  //   (func (export "swap_and_scan") (param i32 i32 i32) (result i32)
  //     (local i32)
  //     (local.set 3 (i32.load (i32.shl (local.get 0) (i32.const 2))))
  //     (i32.store
  //       (i32.shl (local.get 0) (i32.const 2))
  //       (i32.load (i32.shl (local.get 1) (i32.const 2))))
  //     (i32.store (i32.shl (local.get 1) (i32.const 2)) (local.get 3))
  //     (block
  //       (loop
  //         (br_if 1
  //           (i32.ge_s
  //             (i32.load (i32.shl (local.get 0) (i32.const 2)))
  //             (local.get 2)))
  //         (local.set 0 (i32.add (local.get 0) (i32.const 1)))
  //         (br 0)))
  //     (local.get 0))
  //   (func (export "set_i32") (param i32 i32)
  //     (i32.store (i32.shl (local.get 0) (i32.const 2)) (local.get 1)))
  //   (func (export "get_i32") (param i32) (result i32)
  //     (i32.load (i32.shl (local.get 0) (i32.const 2))))
  //   ;; n steps of a hash: xor with the counter, multiply, rotate.
  //   (func (export "hash_step") (param i64) (result i64)
  //     (local i64 i64)
  //     (local.set 2 (i64.const 0xcbf29ce484222325))
  //     (block
  //       (loop
  //         (br_if 1 (i64.ge_u (local.get 1) (local.get 0)))
  //         (local.set 2 (i64.xor (local.get 2) (local.get 1)))
  //         (local.set 2 (i64.mul (local.get 2) (i64.const 0x100000001b3)))
  //         (local.set 2 (i64.rotl (local.get 2) (i64.const 13)))
  //         (local.set 1 (i64.add (local.get 1) (i64.const 1)))
  //         (br 0)))
  //     (local.get 2)))
  std::array<WasmEdge::Byte, 364> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x1d, 0x05, 0x60,
      0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x60, 0x03, 0x7f, 0x7f, 0x7f, 0x01, 0x7f,
      0x60, 0x02, 0x7f, 0x7f, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01,
      0x7e, 0x01, 0x7e, 0x03, 0x06, 0x05, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
      0x03, 0x01, 0x00, 0x01, 0x07, 0x40, 0x05, 0x0c, 0x66, 0x69, 0x6c, 0x6c,
      0x5f, 0x61, 0x6e, 0x64, 0x5f, 0x73, 0x75, 0x6d, 0x00, 0x00, 0x0d, 0x73,
      0x77, 0x61, 0x70, 0x5f, 0x61, 0x6e, 0x64, 0x5f, 0x73, 0x63, 0x61, 0x6e,
      0x00, 0x01, 0x07, 0x73, 0x65, 0x74, 0x5f, 0x69, 0x33, 0x32, 0x00, 0x02,
      0x07, 0x67, 0x65, 0x74, 0x5f, 0x69, 0x33, 0x32, 0x00, 0x03, 0x09, 0x68,
      0x61, 0x73, 0x68, 0x5f, 0x73, 0x74, 0x65, 0x70, 0x00, 0x04, 0x0a, 0xf3,
      0x01, 0x05, 0x4f, 0x01, 0x02, 0x7f, 0x41, 0x00, 0x21, 0x02, 0x02, 0x40,
      0x03, 0x40, 0x20, 0x02, 0x20, 0x00, 0x4f, 0x0d, 0x01, 0x20, 0x02, 0x41,
      0x03, 0x3a, 0x00, 0x00, 0x20, 0x02, 0x20, 0x01, 0x6a, 0x21, 0x02, 0x0c,
      0x00, 0x0b, 0x0b, 0x41, 0x00, 0x21, 0x02, 0x41, 0x00, 0x21, 0x03, 0x02,
      0x40, 0x03, 0x40, 0x20, 0x02, 0x20, 0x00, 0x4f, 0x0d, 0x01, 0x20, 0x03,
      0x20, 0x02, 0x2d, 0x00, 0x00, 0x6a, 0x21, 0x03, 0x20, 0x02, 0x41, 0x01,
      0x6a, 0x21, 0x02, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x03, 0x0b, 0x46, 0x01,
      0x01, 0x7f, 0x20, 0x00, 0x41, 0x02, 0x74, 0x28, 0x02, 0x00, 0x21, 0x03,
      0x20, 0x00, 0x41, 0x02, 0x74, 0x20, 0x01, 0x41, 0x02, 0x74, 0x28, 0x02,
      0x00, 0x36, 0x02, 0x00, 0x20, 0x01, 0x41, 0x02, 0x74, 0x20, 0x03, 0x36,
      0x02, 0x00, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x41, 0x02, 0x74, 0x28,
      0x02, 0x00, 0x20, 0x02, 0x4e, 0x0d, 0x01, 0x20, 0x00, 0x41, 0x01, 0x6a,
      0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x00, 0x0b, 0x0c, 0x00, 0x20,
      0x00, 0x41, 0x02, 0x74, 0x20, 0x01, 0x36, 0x02, 0x00, 0x0b, 0x0a, 0x00,
      0x20, 0x00, 0x41, 0x02, 0x74, 0x28, 0x02, 0x00, 0x0b, 0x42, 0x01, 0x02,
      0x7e, 0x42, 0xa5, 0xc6, 0x88, 0xa1, 0xc8, 0x9c, 0xa7, 0xf9, 0x4b, 0x21,
      0x02, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x20, 0x00, 0x5a, 0x0d, 0x01,
      0x20, 0x02, 0x20, 0x01, 0x85, 0x21, 0x02, 0x20, 0x02, 0x42, 0xb3, 0x83,
      0x80, 0x80, 0x80, 0x20, 0x7e, 0x21, 0x02, 0x20, 0x02, 0x42, 0x0d, 0x89,
      0x21, 0x02, 0x20, 0x01, 0x42, 0x01, 0x7c, 0x21, 0x01, 0x0c, 0x00, 0x0b,
      0x0b, 0x20, 0x02, 0x0b};
  Configure FastConf = regConfigure();
  VM::VM FastVM(FastConf);
  ASSERT_TRUE(FastVM.loadWasm(Wasm));
  ASSERT_TRUE(FastVM.validate());
  ASSERT_TRUE(FastVM.instantiate());

  const ValType I32T(TypeCode::I32);
  const ValType I64T(TypeCode::I64);
  auto SumRes = FastVM.execute(
      "fill_and_sum", {ValVariant(uint32_t(20)), ValVariant(uint32_t(4))},
      {I32T, I32T});
  ASSERT_TRUE(SumRes);
  EXPECT_EQ((*SumRes)[0].first.get<uint32_t>(), 15U);

  auto FillOOB = FastVM.execute(
      "fill_and_sum", {ValVariant(uint32_t(70000)), ValVariant(uint32_t(1))},
      {I32T, I32T});
  ASSERT_FALSE(FillOOB);
  EXPECT_EQ(FillOOB.error(), ErrCode::Value::MemoryOutOfBounds);

  ASSERT_TRUE(FastVM.execute("set_i32", {ValVariant(0U), ValVariant(50U)},
                             {I32T, I32T}));
  ASSERT_TRUE(FastVM.execute("set_i32", {ValVariant(1U), ValVariant(20U)},
                             {I32T, I32T}));
  ASSERT_TRUE(FastVM.execute("set_i32", {ValVariant(2U), ValVariant(10U)},
                             {I32T, I32T}));
  auto ScanIdx = FastVM.execute(
      "swap_and_scan", {ValVariant(0U), ValVariant(2U), ValVariant(40U)},
      {I32T, I32T, I32T});
  ASSERT_TRUE(ScanIdx);
  EXPECT_EQ((*ScanIdx)[0].first.get<uint32_t>(), 2U);
  auto V0 = FastVM.execute("get_i32", {ValVariant(0U)}, {I32T});
  auto V2 = FastVM.execute("get_i32", {ValVariant(2U)}, {I32T});
  ASSERT_TRUE(V0 && V2);
  EXPECT_EQ((*V0)[0].first.get<uint32_t>(), 10U);
  EXPECT_EQ((*V2)[0].first.get<uint32_t>(), 50U);

  auto SelfSwap = FastVM.execute(
      "swap_and_scan", {ValVariant(2U), ValVariant(2U), ValVariant(50U)},
      {I32T, I32T, I32T});
  ASSERT_TRUE(SelfSwap);
  EXPECT_EQ((*SelfSwap)[0].first.get<uint32_t>(), 2U);

  auto SwapOOB = FastVM.execute(
      "swap_and_scan", {ValVariant(0U), ValVariant(16384U), ValVariant(10U)},
      {I32T, I32T, I32T});
  ASSERT_FALSE(SwapOOB);
  EXPECT_EQ(SwapOOB.error(), ErrCode::Value::MemoryOutOfBounds);

  auto ScanOOB = FastVM.execute(
      "swap_and_scan",
      {ValVariant(16380U), ValVariant(16380U), ValVariant(0x7FFFFFFFU)},
      {I32T, I32T, I32T});
  ASSERT_FALSE(ScanOOB);
  EXPECT_EQ(ScanOOB.error(), ErrCode::Value::MemoryOutOfBounds);

  Configure AstConf = astConfigure();
  VM::VM AstVM(AstConf);
  ASSERT_TRUE(AstVM.loadWasm(Wasm));
  ASSERT_TRUE(AstVM.validate());
  ASSERT_TRUE(AstVM.instantiate());
  auto FastHash =
      FastVM.execute("hash_step", {ValVariant(uint64_t(1000))}, {I64T});
  auto AstHash =
      AstVM.execute("hash_step", {ValVariant(uint64_t(1000))}, {I64T});
  ASSERT_TRUE(FastHash && AstHash);
  EXPECT_EQ((*FastHash)[0].first.get<uint64_t>(),
            (*AstHash)[0].first.get<uint64_t>());
  expectRegPrograms(FastVM);
}

TEST(ExecutorRegression, RegEngineInterruptAndStackExhaustion) {
  // (module
  //   (memory 1)
  //   ;; The step in local 1 is 0: the loop does not end.
  //   (func (export "inf_fill")
  //     (local i32 i32 i32)
  //     (local.set 2 (i32.const 16))
  //     (block
  //       (loop
  //         (br_if 1 (i32.ge_u (local.get 0) (local.get 2)))
  //         (i32.store8 (local.get 0) (i32.const 1))
  //         (local.set 0 (i32.add (local.get 0) (local.get 1)))
  //         (br 0))))
  //   ;; The recursion does not end.
  //   (func $inf_rec (export "inf_rec") (param i32) (result i32)
  //     (call $inf_rec (i32.sub (local.get 0) (i32.const 1)))))
  std::array<WasmEdge::Byte, 104> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x09, 0x02, 0x60,
      0x00, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x01,
      0x05, 0x03, 0x01, 0x00, 0x01, 0x07, 0x16, 0x02, 0x08, 0x69, 0x6e, 0x66,
      0x5f, 0x66, 0x69, 0x6c, 0x6c, 0x00, 0x00, 0x07, 0x69, 0x6e, 0x66, 0x5f,
      0x72, 0x65, 0x63, 0x00, 0x01, 0x0a, 0x31, 0x02, 0x25, 0x01, 0x03, 0x7f,
      0x41, 0x10, 0x21, 0x02, 0x02, 0x40, 0x03, 0x40, 0x20, 0x00, 0x20, 0x02,
      0x4f, 0x0d, 0x01, 0x20, 0x00, 0x41, 0x01, 0x3a, 0x00, 0x00, 0x20, 0x00,
      0x20, 0x01, 0x6a, 0x21, 0x00, 0x0c, 0x00, 0x0b, 0x0b, 0x0b, 0x09, 0x00,
      0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x01, 0x0b};
  Configure Conf = regConfigure();
  Conf.getRuntimeConfigure().setMaxStackSize(64U * 1024U);
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());

  auto Overflow = VM.execute("inf_rec", {ValVariant(uint32_t(100))},
                             {ValType(TypeCode::I32)});
  ASSERT_FALSE(Overflow);
  EXPECT_EQ(Overflow.error(), ErrCode::Value::CallStackExhausted);

  std::thread Stopper([&VM]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    VM.getExecutor().stop();
  });
  auto Interrupted = VM.execute("inf_fill");
  Stopper.join();
  ASSERT_FALSE(Interrupted);
  EXPECT_EQ(Interrupted.error(), ErrCode::Value::Interrupted);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineReentrantAndThreadedArenaPool) {
  // (module
  //   (import "env" "reenter" (func $reenter (param i32) (result i32)))
  //   ;; nested(n) = reenter(n - 1) + n, and 0 for n <= 0. Local 1 has n in
  //   ;; each half. The two halves must be equal after the host call.
  //   (func (export "nested") (param i32) (result i32)
  //     (local i64 i64)
  //     (local.set 1
  //       (i64.add
  //         (i64.mul (i64.extend_i32_u (local.get 0)) (i64.const 0x100000001))
  //         (local.get 2)))
  //     (if (result i32) (i32.le_s (local.get 0) (i32.const 0))
  //       (then (i32.const 0))
  //       (else
  //         (call $reenter (i32.sub (local.get 0) (i32.const 1)))
  //         (if
  //           (i64.ne
  //             (i64.shr_u (local.get 1) (i64.const 32))
  //             (i64.and (local.get 1) (i64.const 0xffffffff)))
  //           (then (unreachable)))
  //         (i32.wrap_i64 (local.get 1))
  //         i32.add))))
  std::array<WasmEdge::Byte, 113> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e, 0x76, 0x07,
      0x72, 0x65, 0x65, 0x6e, 0x74, 0x65, 0x72, 0x00, 0x00, 0x03, 0x02, 0x01,
      0x00, 0x07, 0x0a, 0x01, 0x06, 0x6e, 0x65, 0x73, 0x74, 0x65, 0x64, 0x00,
      0x01, 0x0a, 0x3e, 0x01, 0x3c, 0x01, 0x02, 0x7e, 0x20, 0x00, 0xad, 0x42,
      0x81, 0x80, 0x80, 0x80, 0x10, 0x7e, 0x20, 0x02, 0x7c, 0x21, 0x01, 0x20,
      0x00, 0x41, 0x00, 0x4c, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0x41,
      0x01, 0x6b, 0x10, 0x00, 0x20, 0x01, 0x42, 0x20, 0x88, 0x20, 0x01, 0x42,
      0xff, 0xff, 0xff, 0xff, 0x0f, 0x83, 0x52, 0x04, 0x40, 0x00, 0x0b, 0x20,
      0x01, 0xa7, 0x6a, 0x0b, 0x0b};

  class ReenterFunc : public Runtime::HostFunction<ReenterFunc> {
  public:
    explicit ReenterFunc(VM::VM &TargetVM) : Target(TargetVM) {}
    Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t N) {
      auto Res =
          Target.execute("nested", {ValVariant(N)}, {ValType(TypeCode::I32)});
      if (!Res) {
        return Unexpect(Res);
      }
      return (*Res)[0].first.get<uint32_t>();
    }

  private:
    VM::VM &Target;
  };

  auto RunNested = [&Wasm](uint32_t Depth, uint32_t Repeats) {
    Configure Conf = regConfigure();
    Runtime::Instance::ModuleInstance HostMod("env");
    VM::VM VM(Conf);
    HostMod.addHostFunc("reenter", std::make_unique<ReenterFunc>(VM));
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    const uint32_t Expected = Depth * (Depth + 1U) / 2U;
    for (uint32_t I = 0; I < Repeats; ++I) {
      auto Res =
          VM.execute("nested", {ValVariant(Depth)}, {ValType(TypeCode::I32)});
      ASSERT_TRUE(Res);
      EXPECT_EQ((*Res)[0].first.get<uint32_t>(), Expected);
    }
    expectRegPrograms(VM);
  };

  RunNested(40U, 4U);

  std::vector<std::thread> Workers;
  for (uint32_t Wave = 0; Wave < 4U; ++Wave) {
    Workers.clear();
    for (uint32_t T = 0; T < 8U; ++T) {
      Workers.emplace_back([&RunNested, T]() { RunNested(6U + T, 3U); });
    }
    for (auto &W : Workers) {
      W.join();
    }
  }
}

TEST(ExecutorRegression, RegEngineRunsOnlyWhenEnabled) {
  // (module
  //   ;; A counted loop. The result is n for every n.
  //   (func (export "count") (param $n i32) (result i32)
  //     (local $i i32) (local $j i32)
  //     block
  //       loop
  //         local.get $i
  //         local.get $n
  //         i32.ge_u
  //         br_if 1
  //         local.get $j
  //         i32.const 1
  //         i32.add
  //         local.set $j
  //         local.get $i
  //         i32.const 1
  //         i32.add
  //         local.set $i
  //         br 0
  //       end
  //     end
  //     local.get $j))
  std::array<WasmEdge::Byte, 70> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05,
      0x63, 0x6f, 0x75, 0x6e, 0x74, 0x00, 0x00, 0x0a, 0x25, 0x01, 0x23, 0x01,
      0x02, 0x7f, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x20, 0x00, 0x4f, 0x0d,
      0x01, 0x20, 0x02, 0x41, 0x01, 0x6a, 0x21, 0x02, 0x20, 0x01, 0x41, 0x01,
      0x6a, 0x21, 0x01, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02, 0x0b};
  struct {
    bool Enable;
    bool CountInstrs;
    bool ExpectProgram;
  } const Cases[] = {
      {false, false, false},
      {true, false, true},
      // Instruction counting needs the AST interpreter.
      {true, true, false},
  };
  for (const auto &Case : Cases) {
    SCOPED_TRACE(testing::Message() << "Enable " << Case.Enable
                                    << ", CountInstrs " << Case.CountInstrs);
    Configure Conf;
    Conf.getRuntimeConfigure().setRegisterInterpreter(Case.Enable);
    Conf.getStatisticsConfigure().setInstructionCounting(Case.CountInstrs);
    VM::VM VM(Conf);
    ASSERT_TRUE(instantiate(VM, Wasm));
    auto Res = VM.execute("count", {ValVariant(10U)}, {ValType(TypeCode::I32)});
    ASSERT_TRUE(Res);
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 10U);
    const auto *Func = VM.getActiveModule()->findFuncExports("count");
    ASSERT_NE(Func, nullptr);
    // The register interpreter keeps its program in the function instance.
    if (Case.ExpectProgram) {
      EXPECT_TRUE(hasRegProgram(*Func));
    } else {
      EXPECT_EQ(Func->getRegProgramPtr(), nullptr);
    }
    if (Case.CountInstrs) {
      EXPECT_GT(VM.getStatistics().getInstrCount(), 0U);
    }
  }
  EXPECT_FALSE(Configure().getRuntimeConfigure().isRegisterInterpreter());
}

TEST(ExecutorRegression, RegEngineFloatMulAddNotContracted) {
  // (module
  //   ;; Bit patterns in, bit pattern out.
  //   ;; z + (x * y)
  //   (func (export "f64_acc_first") (param i64 i64 i64) (result i64)
  //     (local $x f64) (local $y f64) (local $z f64)
  //     (local.set $x (f64.reinterpret_i64 (local.get 0)))
  //     (local.set $y (f64.reinterpret_i64 (local.get 1)))
  //     (local.set $z (f64.reinterpret_i64 (local.get 2)))
  //     (i64.reinterpret_f64
  //       (f64.add (local.get $z) (f64.mul (local.get $x) (local.get $y)))))
  //   ;; (x * y) + z
  //   (func (export "f64_mul_first") (param i64 i64 i64) (result i64)
  //     (local $x f64) (local $y f64) (local $z f64)
  //     (local.set $x (f64.reinterpret_i64 (local.get 0)))
  //     (local.set $y (f64.reinterpret_i64 (local.get 1)))
  //     (local.set $z (f64.reinterpret_i64 (local.get 2)))
  //     (i64.reinterpret_f64
  //       (f64.add (f64.mul (local.get $x) (local.get $y)) (local.get $z))))
  //   (func (export "f32_acc_first") (param i32 i32 i32) (result i32)
  //     (local $x f32) (local $y f32) (local $z f32)
  //     (local.set $x (f32.reinterpret_i32 (local.get 0)))
  //     (local.set $y (f32.reinterpret_i32 (local.get 1)))
  //     (local.set $z (f32.reinterpret_i32 (local.get 2)))
  //     (i32.reinterpret_f32
  //       (f32.add (local.get $z) (f32.mul (local.get $x) (local.get $y)))))
  //   (func (export "f32_mul_first") (param i32 i32 i32) (result i32)
  //     (local $x f32) (local $y f32) (local $z f32)
  //     (local.set $x (f32.reinterpret_i32 (local.get 0)))
  //     (local.set $y (f32.reinterpret_i32 (local.get 1)))
  //     (local.set $z (f32.reinterpret_i32 (local.get 2)))
  //     (i32.reinterpret_f32
  //       (f32.add (f32.mul (local.get $x) (local.get $y)) (local.get $z)))))
  std::array<WasmEdge::Byte, 218> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x02, 0x60,
      0x03, 0x7e, 0x7e, 0x7e, 0x01, 0x7e, 0x60, 0x03, 0x7f, 0x7f, 0x7f, 0x01,
      0x7f, 0x03, 0x05, 0x04, 0x00, 0x00, 0x01, 0x01, 0x07, 0x41, 0x04, 0x0d,
      0x66, 0x36, 0x34, 0x5f, 0x61, 0x63, 0x63, 0x5f, 0x66, 0x69, 0x72, 0x73,
      0x74, 0x00, 0x00, 0x0d, 0x66, 0x36, 0x34, 0x5f, 0x6d, 0x75, 0x6c, 0x5f,
      0x66, 0x69, 0x72, 0x73, 0x74, 0x00, 0x01, 0x0d, 0x66, 0x33, 0x32, 0x5f,
      0x61, 0x63, 0x63, 0x5f, 0x66, 0x69, 0x72, 0x73, 0x74, 0x00, 0x02, 0x0d,
      0x66, 0x33, 0x32, 0x5f, 0x6d, 0x75, 0x6c, 0x5f, 0x66, 0x69, 0x72, 0x73,
      0x74, 0x00, 0x03, 0x0a, 0x75, 0x04, 0x1c, 0x01, 0x03, 0x7c, 0x20, 0x00,
      0xbf, 0x21, 0x03, 0x20, 0x01, 0xbf, 0x21, 0x04, 0x20, 0x02, 0xbf, 0x21,
      0x05, 0x20, 0x05, 0x20, 0x03, 0x20, 0x04, 0xa2, 0xa0, 0xbd, 0x0b, 0x1c,
      0x01, 0x03, 0x7c, 0x20, 0x00, 0xbf, 0x21, 0x03, 0x20, 0x01, 0xbf, 0x21,
      0x04, 0x20, 0x02, 0xbf, 0x21, 0x05, 0x20, 0x03, 0x20, 0x04, 0xa2, 0x20,
      0x05, 0xa0, 0xbd, 0x0b, 0x1c, 0x01, 0x03, 0x7d, 0x20, 0x00, 0xbe, 0x21,
      0x03, 0x20, 0x01, 0xbe, 0x21, 0x04, 0x20, 0x02, 0xbe, 0x21, 0x05, 0x20,
      0x05, 0x20, 0x03, 0x20, 0x04, 0x94, 0x92, 0xbc, 0x0b, 0x1c, 0x01, 0x03,
      0x7d, 0x20, 0x00, 0xbe, 0x21, 0x03, 0x20, 0x01, 0xbe, 0x21, 0x04, 0x20,
      0x02, 0xbe, 0x21, 0x05, 0x20, 0x03, 0x20, 0x04, 0x94, 0x20, 0x05, 0x92,
      0xbc, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(instantiate(VM, Wasm));

  // x = 1 + 2^-52, y = 1 - 2^-53, z = -(1 + 2^-52). The product rounds to 1,
  // so the sum is -2^-52. A fused multiply-add returns -(2^-53 + 2^-105).
  const ValType I64T(TypeCode::I64);
  for (const char *Name : {"f64_acc_first", "f64_mul_first"}) {
    auto Res = VM.execute(Name,
                          {ValVariant(UINT64_C(0x3FF0000000000001)),
                           ValVariant(UINT64_C(0x3FEFFFFFFFFFFFFF)),
                           ValVariant(UINT64_C(0xBFF0000000000001))},
                          {I64T, I64T, I64T});
    ASSERT_TRUE(Res) << Name;
    EXPECT_EQ((*Res)[0].first.get<uint64_t>(), UINT64_C(0xBCB0000000000000))
        << Name;
  }
  // The same case in f32: x = 1 + 2^-23, y = 1 - 2^-24, z = -(1 + 2^-23).
  const ValType I32T(TypeCode::I32);
  for (const char *Name : {"f32_acc_first", "f32_mul_first"}) {
    auto Res = VM.execute(Name,
                          {ValVariant(UINT32_C(0x3F800001)),
                           ValVariant(UINT32_C(0x3F7FFFFF)),
                           ValVariant(UINT32_C(0xBF800001))},
                          {I32T, I32T, I32T});
    ASSERT_TRUE(Res) << Name;
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), UINT32_C(0xB4000000)) << Name;
  }
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineInterruptKeepsLoopState) {
  // (module
  //   ;; A counted loop. The result is n for every n.
  //   (func (export "count") (param $n i32) (result i32)
  //     (local $i i32) (local $j i32)
  //     block
  //       loop
  //         local.get $i
  //         local.get $n
  //         i32.ge_u
  //         br_if 1
  //         local.get $j
  //         i32.const 1
  //         i32.add
  //         local.set $j
  //         local.get $i
  //         i32.const 1
  //         i32.add
  //         local.set $i
  //         br 0
  //       end
  //     end
  //     local.get $j))
  std::array<WasmEdge::Byte, 70> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x09, 0x01, 0x05,
      0x63, 0x6f, 0x75, 0x6e, 0x74, 0x00, 0x00, 0x0a, 0x25, 0x01, 0x23, 0x01,
      0x02, 0x7f, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01, 0x20, 0x00, 0x4f, 0x0d,
      0x01, 0x20, 0x02, 0x41, 0x01, 0x6a, 0x21, 0x02, 0x20, 0x01, 0x41, 0x01,
      0x6a, 0x21, 0x01, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(instantiate(VM, Wasm));

  // Several threads run the loop on one executor. A stop request ends one
  // run. Each other run must continue with a correct loop state.
  static constexpr uint32_t Count = 2000000U;
  std::atomic<bool> Done{false};
  std::atomic<uint32_t> Wrong{0};
  std::vector<std::thread> Workers;
  for (uint32_t T = 0; T < 4U; ++T) {
    Workers.emplace_back([&VM, &Done, &Wrong]() {
      while (!Done.load(std::memory_order_relaxed)) {
        auto Res =
            VM.execute("count", {ValVariant(Count)}, {ValType(TypeCode::I32)});
        if (Res ? (*Res)[0].first.get<uint32_t>() != Count
                : Res.error() != ErrCode::Value::Interrupted) {
          Wrong.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  // Each interrupted run writes an error to the log.
  WasmEdge::Log::setLogOff();
  for (uint32_t I = 0; I < 200U; ++I) {
    VM.getExecutor().stop();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  Done.store(true, std::memory_order_relaxed);
  for (auto &Worker : Workers) {
    Worker.join();
  }
  WasmEdge::Log::setErrorLoggingLevel();
  EXPECT_EQ(Wrong.load(), 0U);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineSharedMemoryGrowIsVisible) {
  // (module
  //   (import "env" "entered" (func $entered))
  //   (memory 1 4 shared)
  //   (func (export "grow") (result i32)
  //     (memory.grow (i32.const 1)))
  //   ;; Reports that it runs, waits until another thread has grown the memory,
  //   ;; then reads the first word of the new page.
  //   (func (export "wait_load") (result i32)
  //     (call $entered)
  //     (loop $wait
  //       (br_if $wait (i32.lt_u (memory.size) (i32.const 2))))
  //     (i32.load (i32.const 65536)))
  //   ;; The same, with a write to the new page before the read.
  //   (func (export "wait_store") (result i32)
  //     (call $entered)
  //     (loop $wait
  //       (br_if $wait (i32.lt_u (memory.size) (i32.const 2))))
  //     (i32.store (i32.const 65536) (i32.const 7))
  //     (i32.load (i32.const 65536))))
  std::array<WasmEdge::Byte, 145> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x60,
      0x00, 0x00, 0x60, 0x00, 0x01, 0x7f, 0x02, 0x0f, 0x01, 0x03, 0x65, 0x6e,
      0x76, 0x07, 0x65, 0x6e, 0x74, 0x65, 0x72, 0x65, 0x64, 0x00, 0x00, 0x03,
      0x04, 0x03, 0x01, 0x01, 0x01, 0x05, 0x04, 0x01, 0x03, 0x01, 0x04, 0x07,
      0x21, 0x03, 0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x01, 0x09, 0x77, 0x61,
      0x69, 0x74, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x00, 0x02, 0x0a, 0x77, 0x61,
      0x69, 0x74, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x00, 0x03, 0x0a, 0x3d,
      0x03, 0x06, 0x00, 0x41, 0x01, 0x40, 0x00, 0x0b, 0x15, 0x00, 0x10, 0x00,
      0x03, 0x40, 0x3f, 0x00, 0x41, 0x02, 0x49, 0x0d, 0x00, 0x0b, 0x41, 0x80,
      0x80, 0x04, 0x28, 0x02, 0x00, 0x0b, 0x1e, 0x00, 0x10, 0x00, 0x03, 0x40,
      0x3f, 0x00, 0x41, 0x02, 0x49, 0x0d, 0x00, 0x0b, 0x41, 0x80, 0x80, 0x04,
      0x41, 0x07, 0x36, 0x02, 0x00, 0x41, 0x80, 0x80, 0x04, 0x28, 0x02, 0x00,
      0x0b};
  // Tells the test that the wasm function runs.
  class Entered : public Runtime::HostFunction<Entered> {
  public:
    explicit Entered(std::atomic<bool> &F) : Flag(F) {}
    Expect<void> body(const Runtime::CallingFrame &) {
      Flag.store(true);
      return {};
    }

  private:
    std::atomic<bool> &Flag;
  };

  struct {
    const char *Name;
    uint32_t Expected;
  } const Cases[] = {{"wait_load", 0U}, {"wait_store", 7U}};
  for (const auto &Case : Cases) {
    SCOPED_TRACE(Case.Name);
    Configure Conf = regConfigure();
    Conf.addProposal(Proposal::Threads);
    std::atomic<bool> IsRunning{false};
    Runtime::Instance::ModuleInstance HostMod("env");
    HostMod.addHostFunc("entered", std::make_unique<Entered>(IsRunning));
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(instantiate(VM, Wasm));

    auto Reader = std::async(std::launch::async, [&VM, Name = Case.Name]() {
      return VM.execute(Name);
    });
    // Wait until the wasm function runs, or until it ended before that.
    while (!IsRunning.load() && Reader.wait_for(std::chrono::milliseconds(1)) !=
                                    std::future_status::ready) {
    }
    auto Grown = VM.execute("grow");
    if (!Grown || (*Grown)[0].first.get<uint32_t>() != 1U) {
      // The function waits for a page that does not come. End it.
      VM.getExecutor().stop();
    }
    auto Loaded = Reader.get();
    ASSERT_TRUE(Grown);
    EXPECT_EQ((*Grown)[0].first.get<uint32_t>(), 1U);
    ASSERT_TRUE(Loaded);
    EXPECT_EQ((*Loaded)[0].first.get<uint32_t>(), Case.Expected);
    expectRegPrograms(VM);
  }
}

TEST(ExecutorRegression, RegEngineFloatMemoryIsLittleEndian) {
  // (module
  //   (memory 1)
  //   ;; 1.5 as f64 and as f32, little-endian.
  //   (data (i32.const 64) "\00\00\00\00\00\00\f8\3f")
  //   (data (i32.const 72) "\00\00\c0\3f")
  //   ;; 0x12345678, little-endian.
  //   (data (i32.const 76) "\78\56\34\12")
  //   (func (export "f64_store_i64_load") (param f64) (result i64)
  //     (f64.store (i32.const 8) (local.get 0))
  //     (i64.load (i32.const 8)))
  //   (func (export "i64_store_f64_load") (param i64) (result f64)
  //     (i64.store (i32.const 16) (local.get 0))
  //     (f64.load (i32.const 16)))
  //   (func (export "f32_store_i32_load") (param f32) (result i32)
  //     (f32.store (i32.const 24) (local.get 0))
  //     (i32.load (i32.const 24)))
  //   (func (export "i32_store_f32_load") (param i32) (result f32)
  //     (i32.store (i32.const 28) (local.get 0))
  //     (f32.load (i32.const 28)))
  //   ;; Address: index << 3.
  //   (func (export "f64_store_shl") (param i32 f64) (result i64)
  //     (f64.store (i32.shl (local.get 0) (i32.const 3)) (local.get 1))
  //     (i64.load (i32.shl (local.get 0) (i32.const 3))))
  //   (func (export "f64_load_shl") (param i32 i64) (result f64)
  //     (i64.store (i32.shl (local.get 0) (i32.const 3)) (local.get 1))
  //     (f64.load (i32.shl (local.get 0) (i32.const 3))))
  //   ;; Address: base + (index << 3).
  //   (func (export "f64_store_base_shl") (param i32 i32 f64) (result i64)
  //     (f64.store
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 3)))
  //       (local.get 2))
  //     (i64.load
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 3)))))
  //   (func (export "f64_load_base_shl") (param i32 i32 i64) (result f64)
  //     (i64.store
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 3)))
  //       (local.get 2))
  //     (f64.load
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 3)))))
  //   (func (export "f64_load_data") (result f64) (f64.load (i32.const 64)))
  //   (func (export "f32_load_data") (result f32) (f32.load (i32.const 72)))
  //   ;; Address: base + (index << 2).
  //   (func (export "i32_load_base_shl") (param i32 i32) (result i32)
  //     (i32.load
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 2)))))
  //   (func (export "i32_store_base_shl") (param i32 i32 i32) (result i32)
  //     (i32.store
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 2)))
  //       (local.get 2))
  //     (i32.load8_u
  //       (i32.add (local.get 0) (i32.shl (local.get 1) (i32.const 2))))))
  std::array<WasmEdge::Byte, 587> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x44, 0x0c, 0x60,
      0x01, 0x7c, 0x01, 0x7e, 0x60, 0x01, 0x7e, 0x01, 0x7c, 0x60, 0x01, 0x7d,
      0x01, 0x7f, 0x60, 0x01, 0x7f, 0x01, 0x7d, 0x60, 0x02, 0x7f, 0x7c, 0x01,
      0x7e, 0x60, 0x02, 0x7f, 0x7e, 0x01, 0x7c, 0x60, 0x03, 0x7f, 0x7f, 0x7c,
      0x01, 0x7e, 0x60, 0x03, 0x7f, 0x7f, 0x7e, 0x01, 0x7c, 0x60, 0x00, 0x01,
      0x7c, 0x60, 0x00, 0x01, 0x7d, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x60,
      0x03, 0x7f, 0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x0d, 0x0c, 0x00, 0x01, 0x02,
      0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x05, 0x03, 0x01,
      0x00, 0x01, 0x07, 0xe6, 0x01, 0x0c, 0x12, 0x66, 0x36, 0x34, 0x5f, 0x73,
      0x74, 0x6f, 0x72, 0x65, 0x5f, 0x69, 0x36, 0x34, 0x5f, 0x6c, 0x6f, 0x61,
      0x64, 0x00, 0x00, 0x12, 0x69, 0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72,
      0x65, 0x5f, 0x66, 0x36, 0x34, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x00, 0x01,
      0x12, 0x66, 0x33, 0x32, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x5f, 0x69,
      0x33, 0x32, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x00, 0x02, 0x12, 0x69, 0x33,
      0x32, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x5f, 0x66, 0x33, 0x32, 0x5f,
      0x6c, 0x6f, 0x61, 0x64, 0x00, 0x03, 0x0d, 0x66, 0x36, 0x34, 0x5f, 0x73,
      0x74, 0x6f, 0x72, 0x65, 0x5f, 0x73, 0x68, 0x6c, 0x00, 0x04, 0x0c, 0x66,
      0x36, 0x34, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x5f, 0x73, 0x68, 0x6c, 0x00,
      0x05, 0x12, 0x66, 0x36, 0x34, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x5f,
      0x62, 0x61, 0x73, 0x65, 0x5f, 0x73, 0x68, 0x6c, 0x00, 0x06, 0x11, 0x66,
      0x36, 0x34, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x5f, 0x62, 0x61, 0x73, 0x65,
      0x5f, 0x73, 0x68, 0x6c, 0x00, 0x07, 0x0d, 0x66, 0x36, 0x34, 0x5f, 0x6c,
      0x6f, 0x61, 0x64, 0x5f, 0x64, 0x61, 0x74, 0x61, 0x00, 0x08, 0x0d, 0x66,
      0x33, 0x32, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x5f, 0x64, 0x61, 0x74, 0x61,
      0x00, 0x09, 0x11, 0x69, 0x33, 0x32, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x5f,
      0x62, 0x61, 0x73, 0x65, 0x5f, 0x73, 0x68, 0x6c, 0x00, 0x0a, 0x12, 0x69,
      0x33, 0x32, 0x5f, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x5f, 0x62, 0x61, 0x73,
      0x65, 0x5f, 0x73, 0x68, 0x6c, 0x00, 0x0b, 0x0a, 0xd8, 0x01, 0x0c, 0x0e,
      0x00, 0x41, 0x08, 0x20, 0x00, 0x39, 0x03, 0x00, 0x41, 0x08, 0x29, 0x03,
      0x00, 0x0b, 0x0e, 0x00, 0x41, 0x10, 0x20, 0x00, 0x37, 0x03, 0x00, 0x41,
      0x10, 0x2b, 0x03, 0x00, 0x0b, 0x0e, 0x00, 0x41, 0x18, 0x20, 0x00, 0x38,
      0x02, 0x00, 0x41, 0x18, 0x28, 0x02, 0x00, 0x0b, 0x0e, 0x00, 0x41, 0x1c,
      0x20, 0x00, 0x36, 0x02, 0x00, 0x41, 0x1c, 0x2a, 0x02, 0x00, 0x0b, 0x14,
      0x00, 0x20, 0x00, 0x41, 0x03, 0x74, 0x20, 0x01, 0x39, 0x03, 0x00, 0x20,
      0x00, 0x41, 0x03, 0x74, 0x29, 0x03, 0x00, 0x0b, 0x14, 0x00, 0x20, 0x00,
      0x41, 0x03, 0x74, 0x20, 0x01, 0x37, 0x03, 0x00, 0x20, 0x00, 0x41, 0x03,
      0x74, 0x2b, 0x03, 0x00, 0x0b, 0x1a, 0x00, 0x20, 0x00, 0x20, 0x01, 0x41,
      0x03, 0x74, 0x6a, 0x20, 0x02, 0x39, 0x03, 0x00, 0x20, 0x00, 0x20, 0x01,
      0x41, 0x03, 0x74, 0x6a, 0x29, 0x03, 0x00, 0x0b, 0x1a, 0x00, 0x20, 0x00,
      0x20, 0x01, 0x41, 0x03, 0x74, 0x6a, 0x20, 0x02, 0x37, 0x03, 0x00, 0x20,
      0x00, 0x20, 0x01, 0x41, 0x03, 0x74, 0x6a, 0x2b, 0x03, 0x00, 0x0b, 0x08,
      0x00, 0x41, 0xc0, 0x00, 0x2b, 0x03, 0x00, 0x0b, 0x08, 0x00, 0x41, 0xc8,
      0x00, 0x2a, 0x02, 0x00, 0x0b, 0x0d, 0x00, 0x20, 0x00, 0x20, 0x01, 0x41,
      0x02, 0x74, 0x6a, 0x28, 0x02, 0x00, 0x0b, 0x1a, 0x00, 0x20, 0x00, 0x20,
      0x01, 0x41, 0x02, 0x74, 0x6a, 0x20, 0x02, 0x36, 0x02, 0x00, 0x20, 0x00,
      0x20, 0x01, 0x41, 0x02, 0x74, 0x6a, 0x2d, 0x00, 0x00, 0x0b, 0x0b, 0x23,
      0x03, 0x00, 0x41, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0xf8, 0x3f, 0x00, 0x41, 0xc8, 0x00, 0x0b, 0x04, 0x00, 0x00, 0xc0,
      0x3f, 0x00, 0x41, 0xcc, 0x00, 0x0b, 0x04, 0x78, 0x56, 0x34, 0x12};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(instantiate(VM, Wasm));

  constexpr uint64_t F64Bits = UINT64_C(0x3FF8000000000000);
  constexpr uint32_t F32Bits = UINT32_C(0x3FC00000);
  const ValType I32T(TypeCode::I32);
  const ValType I64T(TypeCode::I64);
  const ValType F32T(TypeCode::F32);
  const ValType F64T(TypeCode::F64);

  auto R1 = VM.execute("f64_store_i64_load", {ValVariant(1.5)}, {F64T});
  ASSERT_TRUE(R1);
  EXPECT_EQ((*R1)[0].first.get<uint64_t>(), F64Bits);
  auto R2 = VM.execute("i64_store_f64_load", {ValVariant(F64Bits)}, {I64T});
  ASSERT_TRUE(R2);
  EXPECT_EQ((*R2)[0].first.get<double>(), 1.5);
  auto R3 = VM.execute("f32_store_i32_load", {ValVariant(1.5F)}, {F32T});
  ASSERT_TRUE(R3);
  EXPECT_EQ((*R3)[0].first.get<uint32_t>(), F32Bits);
  auto R4 = VM.execute("i32_store_f32_load", {ValVariant(F32Bits)}, {I32T});
  ASSERT_TRUE(R4);
  EXPECT_EQ((*R4)[0].first.get<float>(), 1.5F);

  auto R5 = VM.execute("f64_store_shl", {ValVariant(20U), ValVariant(1.5)},
                       {I32T, F64T});
  ASSERT_TRUE(R5);
  EXPECT_EQ((*R5)[0].first.get<uint64_t>(), F64Bits);
  auto R6 = VM.execute("f64_load_shl", {ValVariant(21U), ValVariant(F64Bits)},
                       {I32T, I64T});
  ASSERT_TRUE(R6);
  EXPECT_EQ((*R6)[0].first.get<double>(), 1.5);
  auto R7 = VM.execute("f64_store_base_shl",
                       {ValVariant(256U), ValVariant(3U), ValVariant(1.5)},
                       {I32T, I32T, F64T});
  ASSERT_TRUE(R7);
  EXPECT_EQ((*R7)[0].first.get<uint64_t>(), F64Bits);
  auto R8 = VM.execute("f64_load_base_shl",
                       {ValVariant(256U), ValVariant(4U), ValVariant(F64Bits)},
                       {I32T, I32T, I64T});
  ASSERT_TRUE(R8);
  EXPECT_EQ((*R8)[0].first.get<double>(), 1.5);

  auto R9 = VM.execute("f64_load_data");
  ASSERT_TRUE(R9);
  EXPECT_EQ((*R9)[0].first.get<double>(), 1.5);
  auto R10 = VM.execute("f32_load_data");
  ASSERT_TRUE(R10);
  EXPECT_EQ((*R10)[0].first.get<float>(), 1.5F);

  constexpr uint32_t I32Word = UINT32_C(0x12345678);
  auto R11 = VM.execute("i32_load_base_shl", {ValVariant(76U), ValVariant(0U)},
                        {I32T, I32T});
  ASSERT_TRUE(R11);
  EXPECT_EQ((*R11)[0].first.get<uint32_t>(), I32Word);
  auto R12 = VM.execute("i32_load_base_shl", {ValVariant(72U), ValVariant(1U)},
                        {I32T, I32T});
  ASSERT_TRUE(R12);
  EXPECT_EQ((*R12)[0].first.get<uint32_t>(), I32Word);
  // The byte at the lowest address is the least significant byte.
  auto R13 = VM.execute("i32_store_base_shl",
                        {ValVariant(512U), ValVariant(3U), ValVariant(I32Word)},
                        {I32T, I32T, I32T});
  ASSERT_TRUE(R13);
  EXPECT_EQ((*R13)[0].first.get<uint32_t>(), 0x78U);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineCallsIntoASTInterpreter) {
  // (module
  //   ;; The register compiler does not support SIMD. The AST interpreter runs
  //   ;; the three $simd_* functions.
  //   (func $simd_inc (param i32) (result i32)
  //     (i32.add (local.get 0)
  //              (i32x4.extract_lane 0 (v128.const i32x4 1 0 0 0))))
  //   (func $simd_pair (param i32) (result i32 i32)
  //     (drop (i8x16.splat (local.get 0)))
  //     (local.get 0)
  //     (i32.add (local.get 0) (i32.const 1)))
  //   (func $simd_div (param i32 i32) (result i32)
  //     (drop (i8x16.splat (local.get 0)))
  //     (i32.div_u (local.get 0) (local.get 1)))
  //   (func (export "loop_call") (param $n i32) (result i32)
  //     (local $i i32) (local $acc i32)
  //     (block
  //       (loop
  //         (br_if 1 (i32.ge_u (local.get $i) (local.get $n)))
  //         (local.set $acc (call $simd_inc (local.get $acc)))
  //         (local.set $i (i32.add (local.get $i) (i32.const 1)))
  //         (br 0)))
  //     (local.get $acc))
  //   (func (export "pair_diff") (param i32) (result i32)
  //     (call $simd_pair (local.get 0))
  //     (i32.sub))
  //   (func (export "call_trap") (param i32) (result i32)
  //     (call $simd_div (i32.const 1) (local.get 0))))
  std::array<WasmEdge::Byte, 186> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x12, 0x03, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x02, 0x7f, 0x7f, 0x60, 0x02,
      0x7f, 0x7f, 0x01, 0x7f, 0x03, 0x07, 0x06, 0x00, 0x01, 0x02, 0x00, 0x00,
      0x00, 0x07, 0x25, 0x03, 0x09, 0x6c, 0x6f, 0x6f, 0x70, 0x5f, 0x63, 0x61,
      0x6c, 0x6c, 0x00, 0x03, 0x09, 0x70, 0x61, 0x69, 0x72, 0x5f, 0x64, 0x69,
      0x66, 0x66, 0x00, 0x04, 0x09, 0x63, 0x61, 0x6c, 0x6c, 0x5f, 0x74, 0x72,
      0x61, 0x70, 0x00, 0x05, 0x0a, 0x6c, 0x06, 0x1a, 0x00, 0x20, 0x00, 0xfd,
      0x0c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0xfd, 0x1b, 0x00, 0x6a, 0x0b, 0x0e, 0x00,
      0x20, 0x00, 0xfd, 0x0f, 0x1a, 0x20, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6a,
      0x0b, 0x0c, 0x00, 0x20, 0x00, 0xfd, 0x0f, 0x1a, 0x20, 0x00, 0x20, 0x01,
      0x6e, 0x0b, 0x22, 0x01, 0x02, 0x7f, 0x02, 0x40, 0x03, 0x40, 0x20, 0x01,
      0x20, 0x00, 0x4f, 0x0d, 0x01, 0x20, 0x02, 0x10, 0x00, 0x21, 0x02, 0x20,
      0x01, 0x41, 0x01, 0x6a, 0x21, 0x01, 0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02,
      0x0b, 0x07, 0x00, 0x20, 0x00, 0x10, 0x01, 0x6b, 0x0b, 0x08, 0x00, 0x41,
      0x01, 0x20, 0x00, 0x10, 0x02, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(instantiate(VM, Wasm));

  const ValType I32T(TypeCode::I32);
  auto Sum = VM.execute("loop_call", {ValVariant(1000U)}, {I32T});
  ASSERT_TRUE(Sum);
  EXPECT_EQ((*Sum)[0].first.get<uint32_t>(), 1000U);

  // The callee returns (7, 8). The difference shows the order of the results.
  auto Diff = VM.execute("pair_diff", {ValVariant(7U)}, {I32T});
  ASSERT_TRUE(Diff);
  EXPECT_EQ((*Diff)[0].first.get<uint32_t>(), UINT32_C(0xFFFFFFFF));

  auto Trap = VM.execute("call_trap", {ValVariant(0U)}, {I32T});
  ASSERT_FALSE(Trap);
  EXPECT_EQ(Trap.error(), ErrCode::Value::DivideByZero);

  auto After = VM.execute("call_trap", {ValVariant(1U)}, {I32T});
  ASSERT_TRUE(After);
  EXPECT_EQ((*After)[0].first.get<uint32_t>(), 1U);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineStackTraceMatchesInterpreter) {
  // (module
  //   (type $t (func (param i32) (result i32)))
  //   (import "env" "fail" (func $fail (param i32) (result i32)))
  //   (import "env" "nested" (func $nested (param i32) (result i32)))
  //   (import "env" "exit" (func $exit (param i32) (result i32)))
  //   (table 1 funcref)
  //   (tag $e (param i32))
  //   (elem (i32.const 0) $simd_outer)
  //   (func $leaf (param i32) (result i32)
  //     (if (i32.eqz (local.get 0)) (then (unreachable)))
  //     (local.get 0))
  //   ;; The AST interpreter runs the four $simd_* functions and $thrower.
  //   (func $simd_leaf (param i32) (result i32)
  //     (drop (i8x16.splat (local.get 0)))
  //     (i32.add (call $leaf (local.get 0)) (i32.const 1)))
  //   (func $simd_outer (param i32) (result i32)
  //     (drop (i8x16.splat (local.get 0)))
  //     (i32.add (call $simd_leaf (local.get 0)) (i32.const 1)))
  //   (func $simd_fail (param i32) (result i32)
  //     (drop (i8x16.splat (local.get 0)))
  //     (i32.add (call $fail (local.get 0)) (i32.const 1)))
  //   (func $simd_big (param i32) (result i32) (local i64 ...) ;; 3000 locals
  //     (drop (i8x16.splat (local.get 0)))
  //     (local.get 0))
  //   (func $thrower (param i32) (result i32)
  //     (throw $e (local.get 0)))
  //   (func $mid_leaf (param i32) (result i32)
  //     (i32.add (call $leaf (local.get 0)) (i32.const 1)))
  //   (func $mid_simd (param i32) (result i32)
  //     (i32.add (call $simd_outer (local.get 0)) (i32.const 1)))
  //   (func $mid_fail (param i32) (result i32)
  //     (i32.add (call $fail (local.get 0)) (i32.const 1)))
  //   (func $mid_simd_fail (param i32) (result i32)
  //     (i32.add (call $simd_fail (local.get 0)) (i32.const 1)))
  //   (func $mid_simd_big (param i32) (result i32)
  //     (i32.add (call $simd_big (local.get 0)) (i32.const 1)))
  //   (func $mid_throw (param i32) (result i32)
  //     (i32.add (call $thrower (local.get 0)) (i32.const 1)))
  //   (func $mid_exit (param i32) (result i32)
  //     (i32.add (call $exit (local.get 0)) (i32.const 1)))
  //   ;; One tail call into a function outside the engine for each call form.
  //   (func $tail_simd (param i32) (result i32)
  //     (return_call $simd_outer (local.get 0)))
  //   (func $tail_simd_indirect (param i32) (result i32)
  //     (return_call_indirect (type $t) (local.get 0) (i32.const 0)))
  //   (func $tail_simd_ref (param i32) (result i32)
  //     (return_call_ref $t (local.get 0) (ref.func $simd_outer)))
  //   (func $tail_fail (param i32) (result i32)
  //     (return_call $fail (local.get 0)))
  //   ;; The host function $nested runs a call that fails, and then returns.
  //   (func $nested_trap (param i32) (result i32)
  //     (drop (call $nested (local.get 0)))
  //     (unreachable))
  //   (func $nested_fail (param i32) (result i32)
  //     (drop (call $nested (local.get 0)))
  //     (i32.add (call $fail (local.get 0)) (i32.const 1)))
  //   (func (export "trap_in_engine") (result i32)
  //     (call $mid_leaf (i32.const 0)))
  //   (func (export "trap_in_ast_callee") (result i32)
  //     (call $mid_simd (i32.const 0)))
  //   (func (export "host_fail") (result i32)
  //     (call $mid_fail (i32.const 3)))
  //   (func (export "host_fail_in_ast_callee") (result i32)
  //     (call $mid_simd_fail (i32.const 3)))
  //   (func (export "exhaust_at_ast_callee") (result i32)
  //     (call $mid_simd_big (i32.const 3)))
  //   (func (export "tail_to_ast_callee") (result i32)
  //     (call $tail_simd (i32.const 0)))
  //   (func (export "tail_indirect_to_ast_callee") (result i32)
  //     (call $tail_simd_indirect (i32.const 0)))
  //   (func (export "tail_ref_to_ast_callee") (result i32)
  //     (call $tail_simd_ref (i32.const 0)))
  //   (func (export "tail_to_host_fail") (result i32)
  //     (call $tail_fail (i32.const 3)))
  //   (func (export "entry_tail_to_ast_callee") (result i32)
  //     (return_call $simd_outer (i32.const 0)))
  //   (func (export "trap_after_nested_failure") (result i32)
  //     (call $nested_trap (i32.const 0)))
  //   (func (export "host_fail_after_nested_failure") (result i32)
  //     (call $nested_fail (i32.const 3)))
  //   (func (export "uncaught_exception") (result i32)
  //     (call $mid_throw (i32.const 3)))
  //   (func (export "host_exit") (result i32)
  //     (call $mid_exit (i32.const 3)))
  //   ;; Calls that are not tail calls, into a function outside the engine.
  //   (func $mid_simd_indirect (param i32) (result i32)
  //     (i32.add (call_indirect (type $t) (local.get 0) (i32.const 0))
  //              (i32.const 1)))
  //   (func $mid_simd_ref (param i32) (result i32)
  //     (i32.add (call_ref $t (local.get 0) (ref.func $simd_outer))
  //              (i32.const 1)))
  //   ;; Calls itself until the argument is 0, and then calls $simd_outer.
  //   (func $deep (param i32) (result i32)
  //     (if (result i32) (local.get 0)
  //       (then
  //         (i32.add (call $deep (i32.sub (local.get 0) (i32.const 1)))
  //                  (i32.const 1)))
  //       (else (call $simd_outer (i32.const 0)))))
  //   (func (export "indirect_to_ast_callee") (result i32)
  //     (call $mid_simd_indirect (i32.const 0)))
  //   (func (export "ref_to_ast_callee") (result i32)
  //     (call $mid_simd_ref (i32.const 0)))
  //   ;; For the argument 4, $fail returns the code of an uncaught exception.
  //   (func (export "host_uncaught_code") (result i32)
  //     (call $mid_fail (i32.const 4)))
  //   (func (export "deep_trap_in_ast_callee") (result i32)
  //     (call $deep (i32.const 300)))
  //   (func (export "trace_limit_in_ast_callee") (result i32)
  //     (call $deep (i32.const 253))))
  std::array<WasmEdge::Byte, 958> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0e, 0x03, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x01, 0x7f, 0x00, 0x60, 0x00, 0x01, 0x7f,
      0x02, 0x24, 0x03, 0x03, 0x65, 0x6e, 0x76, 0x04, 0x66, 0x61, 0x69, 0x6c,
      0x00, 0x00, 0x03, 0x65, 0x6e, 0x76, 0x06, 0x6e, 0x65, 0x73, 0x74, 0x65,
      0x64, 0x00, 0x00, 0x03, 0x65, 0x6e, 0x76, 0x04, 0x65, 0x78, 0x69, 0x74,
      0x00, 0x00, 0x03, 0x2a, 0x29, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
      0x02, 0x02, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x04,
      0x01, 0x70, 0x00, 0x01, 0x0d, 0x03, 0x01, 0x00, 0x01, 0x07, 0xb6, 0x03,
      0x13, 0x0e, 0x74, 0x72, 0x61, 0x70, 0x5f, 0x69, 0x6e, 0x5f, 0x65, 0x6e,
      0x67, 0x69, 0x6e, 0x65, 0x00, 0x16, 0x12, 0x74, 0x72, 0x61, 0x70, 0x5f,
      0x69, 0x6e, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65,
      0x65, 0x00, 0x17, 0x09, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x66, 0x61, 0x69,
      0x6c, 0x00, 0x18, 0x17, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x66, 0x61, 0x69,
      0x6c, 0x5f, 0x69, 0x6e, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c,
      0x6c, 0x65, 0x65, 0x00, 0x19, 0x15, 0x65, 0x78, 0x68, 0x61, 0x75, 0x73,
      0x74, 0x5f, 0x61, 0x74, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c,
      0x6c, 0x65, 0x65, 0x00, 0x1a, 0x12, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x74,
      0x6f, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65,
      0x00, 0x1b, 0x1b, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x64, 0x69,
      0x72, 0x65, 0x63, 0x74, 0x5f, 0x74, 0x6f, 0x5f, 0x61, 0x73, 0x74, 0x5f,
      0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x00, 0x1c, 0x16, 0x74, 0x61, 0x69,
      0x6c, 0x5f, 0x72, 0x65, 0x66, 0x5f, 0x74, 0x6f, 0x5f, 0x61, 0x73, 0x74,
      0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x00, 0x1d, 0x11, 0x74, 0x61,
      0x69, 0x6c, 0x5f, 0x74, 0x6f, 0x5f, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x66,
      0x61, 0x69, 0x6c, 0x00, 0x1e, 0x18, 0x65, 0x6e, 0x74, 0x72, 0x79, 0x5f,
      0x74, 0x61, 0x69, 0x6c, 0x5f, 0x74, 0x6f, 0x5f, 0x61, 0x73, 0x74, 0x5f,
      0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65, 0x00, 0x1f, 0x19, 0x74, 0x72, 0x61,
      0x70, 0x5f, 0x61, 0x66, 0x74, 0x65, 0x72, 0x5f, 0x6e, 0x65, 0x73, 0x74,
      0x65, 0x64, 0x5f, 0x66, 0x61, 0x69, 0x6c, 0x75, 0x72, 0x65, 0x00, 0x20,
      0x1e, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x66, 0x61, 0x69, 0x6c, 0x5f, 0x61,
      0x66, 0x74, 0x65, 0x72, 0x5f, 0x6e, 0x65, 0x73, 0x74, 0x65, 0x64, 0x5f,
      0x66, 0x61, 0x69, 0x6c, 0x75, 0x72, 0x65, 0x00, 0x21, 0x12, 0x75, 0x6e,
      0x63, 0x61, 0x75, 0x67, 0x68, 0x74, 0x5f, 0x65, 0x78, 0x63, 0x65, 0x70,
      0x74, 0x69, 0x6f, 0x6e, 0x00, 0x22, 0x09, 0x68, 0x6f, 0x73, 0x74, 0x5f,
      0x65, 0x78, 0x69, 0x74, 0x00, 0x23, 0x16, 0x69, 0x6e, 0x64, 0x69, 0x72,
      0x65, 0x63, 0x74, 0x5f, 0x74, 0x6f, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63,
      0x61, 0x6c, 0x6c, 0x65, 0x65, 0x00, 0x27, 0x11, 0x72, 0x65, 0x66, 0x5f,
      0x74, 0x6f, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65,
      0x65, 0x00, 0x28, 0x12, 0x68, 0x6f, 0x73, 0x74, 0x5f, 0x75, 0x6e, 0x63,
      0x61, 0x75, 0x67, 0x68, 0x74, 0x5f, 0x63, 0x6f, 0x64, 0x65, 0x00, 0x29,
      0x17, 0x64, 0x65, 0x65, 0x70, 0x5f, 0x74, 0x72, 0x61, 0x70, 0x5f, 0x69,
      0x6e, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x65, 0x65,
      0x00, 0x2a, 0x19, 0x74, 0x72, 0x61, 0x63, 0x65, 0x5f, 0x6c, 0x69, 0x6d,
      0x69, 0x74, 0x5f, 0x69, 0x6e, 0x5f, 0x61, 0x73, 0x74, 0x5f, 0x63, 0x61,
      0x6c, 0x6c, 0x65, 0x65, 0x00, 0x2b, 0x09, 0x07, 0x01, 0x00, 0x41, 0x00,
      0x0b, 0x01, 0x05, 0x0a, 0x84, 0x03, 0x29, 0x0b, 0x00, 0x20, 0x00, 0x45,
      0x04, 0x40, 0x00, 0x0b, 0x20, 0x00, 0x0b, 0x0e, 0x00, 0x20, 0x00, 0xfd,
      0x0f, 0x1a, 0x20, 0x00, 0x10, 0x03, 0x41, 0x01, 0x6a, 0x0b, 0x0e, 0x00,
      0x20, 0x00, 0xfd, 0x0f, 0x1a, 0x20, 0x00, 0x10, 0x04, 0x41, 0x01, 0x6a,
      0x0b, 0x0e, 0x00, 0x20, 0x00, 0xfd, 0x0f, 0x1a, 0x20, 0x00, 0x10, 0x00,
      0x41, 0x01, 0x6a, 0x0b, 0x0c, 0x01, 0xb8, 0x17, 0x7e, 0x20, 0x00, 0xfd,
      0x0f, 0x1a, 0x20, 0x00, 0x0b, 0x06, 0x00, 0x20, 0x00, 0x08, 0x00, 0x0b,
      0x09, 0x00, 0x20, 0x00, 0x10, 0x03, 0x41, 0x01, 0x6a, 0x0b, 0x09, 0x00,
      0x20, 0x00, 0x10, 0x05, 0x41, 0x01, 0x6a, 0x0b, 0x09, 0x00, 0x20, 0x00,
      0x10, 0x00, 0x41, 0x01, 0x6a, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x10, 0x06,
      0x41, 0x01, 0x6a, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x10, 0x07, 0x41, 0x01,
      0x6a, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x10, 0x08, 0x41, 0x01, 0x6a, 0x0b,
      0x09, 0x00, 0x20, 0x00, 0x10, 0x02, 0x41, 0x01, 0x6a, 0x0b, 0x06, 0x00,
      0x20, 0x00, 0x12, 0x05, 0x0b, 0x09, 0x00, 0x20, 0x00, 0x41, 0x00, 0x13,
      0x00, 0x00, 0x0b, 0x08, 0x00, 0x20, 0x00, 0xd2, 0x05, 0x15, 0x00, 0x0b,
      0x06, 0x00, 0x20, 0x00, 0x12, 0x00, 0x0b, 0x08, 0x00, 0x20, 0x00, 0x10,
      0x01, 0x1a, 0x00, 0x0b, 0x0e, 0x00, 0x20, 0x00, 0x10, 0x01, 0x1a, 0x20,
      0x00, 0x10, 0x00, 0x41, 0x01, 0x6a, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x10,
      0x09, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x10, 0x0a, 0x0b, 0x06, 0x00, 0x41,
      0x03, 0x10, 0x0b, 0x0b, 0x06, 0x00, 0x41, 0x03, 0x10, 0x0c, 0x0b, 0x06,
      0x00, 0x41, 0x03, 0x10, 0x0d, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x10, 0x10,
      0x0b, 0x06, 0x00, 0x41, 0x00, 0x10, 0x11, 0x0b, 0x06, 0x00, 0x41, 0x00,
      0x10, 0x12, 0x0b, 0x06, 0x00, 0x41, 0x03, 0x10, 0x13, 0x0b, 0x06, 0x00,
      0x41, 0x00, 0x12, 0x05, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x10, 0x14, 0x0b,
      0x06, 0x00, 0x41, 0x03, 0x10, 0x15, 0x0b, 0x06, 0x00, 0x41, 0x03, 0x10,
      0x0e, 0x0b, 0x06, 0x00, 0x41, 0x03, 0x10, 0x0f, 0x0b, 0x0c, 0x00, 0x20,
      0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x41, 0x01, 0x6a, 0x0b, 0x0b, 0x00,
      0x20, 0x00, 0xd2, 0x05, 0x14, 0x00, 0x41, 0x01, 0x6a, 0x0b, 0x16, 0x00,
      0x20, 0x00, 0x04, 0x7f, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x26, 0x41,
      0x01, 0x6a, 0x05, 0x41, 0x00, 0x10, 0x05, 0x0b, 0x0b, 0x06, 0x00, 0x41,
      0x00, 0x10, 0x24, 0x0b, 0x06, 0x00, 0x41, 0x00, 0x10, 0x25, 0x0b, 0x06,
      0x00, 0x41, 0x04, 0x10, 0x0b, 0x0b, 0x07, 0x00, 0x41, 0xac, 0x02, 0x10,
      0x26, 0x0b, 0x07, 0x00, 0x41, 0xfd, 0x01, 0x10, 0x26, 0x0b};
  // Fails with a host error. For the argument 4, it returns the code of an
  // uncaught exception.
  class Fail : public Runtime::HostFunction<Fail> {
  public:
    Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t Val) {
      if (Val == 4U) {
        return Unexpect(ErrCode::Value::UncaughtException);
      }
      return Unexpect(ErrCode::Value::HostFuncError);
    }
  };
  // Ends the program, as the WASI function proc_exit does.
  class Exit : public Runtime::HostFunction<Exit> {
  public:
    Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t) {
      return Unexpect(ErrCode::Value::Terminated);
    }
  };
  // Runs a nested call that fails, and then returns without an error.
  class Nested : public Runtime::HostFunction<Nested> {
  public:
    Expect<uint32_t> body(const Runtime::CallingFrame &Frame, uint32_t Val) {
      const auto *Func = Frame.getModule()->findFuncExports("trap_in_engine");
      EXPECT_FALSE(Frame.getExecutor()->invoke(Func, {}, {}));
      return Val;
    }
  };
  struct Failure {
    ErrCode Code = ErrCode::Value::Success;
    std::vector<uint32_t> Trace;
    bool EntryCompiled = false;
  };
  // Runs the export on a new VM. The export must fail.
  const auto Run = [&Wasm](const Configure &Conf, const char *Name,
                           Failure &Out) {
    Runtime::Instance::ModuleInstance HostMod("env");
    HostMod.addHostFunc("fail", std::make_unique<Fail>());
    HostMod.addHostFunc("nested", std::make_unique<Nested>());
    HostMod.addHostFunc("exit", std::make_unique<Exit>());
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.registerModule(HostMod));
    ASSERT_TRUE(instantiate(VM, Wasm));
    auto Res = VM.execute(Name);
    ASSERT_FALSE(Res);
    Out.Code = Res.error();
    Out.Trace = recordedTrace();
    const auto *Entry = VM.getActiveModule()->findFuncExports(Name);
    ASSERT_NE(Entry, nullptr);
    Out.EntryCompiled = hasRegProgram(*Entry);
  };

  // Function indexes: 3 leaf, 4 simd_leaf, 5 simd_outer, 6 simd_fail,
  // 7 simd_big, 8 thrower, 9-15 and 36-37 mid_*, 16-19 tail_*,
  // 20-21 nested_*, 38 deep, 22-35 and 39-43 the exports.
  // A trace keeps the 256 outermost entries. Below $deep(300) they are all
  // in the engine; below $deep(253) the last one is from $simd_outer.
  std::vector<uint32_t> DeepTrace(256U, 38U);
  DeepTrace[0] = 42U;
  std::vector<uint32_t> LimitTrace(256U, 38U);
  LimitTrace[0] = 43U;
  LimitTrace[255] = 5U;
  struct {
    const char *Name;
    uint64_t StackLimit;
    ErrCode::Value Code;
    std::vector<uint32_t> Trace;
  } const Cases[] = {
      {"trap_in_engine", 0U, ErrCode::Value::Unreachable, {22U, 9U}},
      {"trap_in_ast_callee",
       0U,
       ErrCode::Value::Unreachable,
       {23U, 10U, 5U, 4U}},
      {"host_fail", 0U, ErrCode::Value::HostFuncError, {24U, 11U}},
      {"host_fail_in_ast_callee",
       0U,
       ErrCode::Value::HostFuncError,
       {25U, 12U, 6U}},
      // The frame of simd_big does not fit in 16 KiB.
      {"exhaust_at_ast_callee",
       16384U,
       ErrCode::Value::CallStackExhausted,
       {26U}},
      // A tail call replaces the frame of its function: no entry for tail_*.
      {"tail_to_ast_callee", 0U, ErrCode::Value::Unreachable, {27U, 5U, 4U}},
      {"tail_indirect_to_ast_callee",
       0U,
       ErrCode::Value::Unreachable,
       {28U, 5U, 4U}},
      {"tail_ref_to_ast_callee",
       0U,
       ErrCode::Value::Unreachable,
       {29U, 5U, 4U}},
      {"tail_to_host_fail", 0U, ErrCode::Value::HostFuncError, {30U}},
      {"entry_tail_to_ast_callee", 0U, ErrCode::Value::Unreachable, {5U, 4U}},
      // The entries of the nested call that failed earlier must not stay.
      {"trap_after_nested_failure", 0U, ErrCode::Value::Unreachable, {32U}},
      {"host_fail_after_nested_failure",
       0U,
       ErrCode::Value::HostFuncError,
       {33U, 21U}},
      // An exception that no handler catches removes all the frames.
      {"uncaught_exception", 0U, ErrCode::Value::UncaughtException, {}},
      // The end of the program records its trace as a failure does.
      {"host_exit", 0U, ErrCode::Value::Terminated, {35U, 15U}},
      // A call that is not a tail call keeps the entry of its function.
      {"indirect_to_ast_callee",
       0U,
       ErrCode::Value::Unreachable,
       {39U, 36U, 5U, 4U}},
      {"ref_to_ast_callee",
       0U,
       ErrCode::Value::Unreachable,
       {40U, 37U, 5U, 4U}},
      // A host function that returns this code keeps its frame.
      {"host_uncaught_code", 0U, ErrCode::Value::UncaughtException, {41U, 11U}},
      {"deep_trap_in_ast_callee", 0U, ErrCode::Value::Unreachable, DeepTrace},
      {"trace_limit_in_ast_callee", 0U, ErrCode::Value::Unreachable,
       LimitTrace},
  };
  for (const auto &Case : Cases) {
    Configure AstConf = astConfigure();
    AstConf.getRuntimeConfigure().setMaxStackSize(Case.StackLimit);
    Configure RegConf = regConfigure();
    RegConf.getRuntimeConfigure().setMaxStackSize(Case.StackLimit);
    Failure Ast;
    Failure Reg;
    Run(AstConf, Case.Name, Ast);
    Run(RegConf, Case.Name, Reg);
    EXPECT_EQ(Ast.Code, Case.Code) << Case.Name;
    EXPECT_EQ(Reg.Code, Case.Code) << Case.Name;
    EXPECT_EQ(Ast.Trace, Case.Trace) << Case.Name;
    EXPECT_EQ(Reg.Trace, Case.Trace) << Case.Name;
    // The entry function of the register run has a register program.
    EXPECT_FALSE(Ast.EntryCompiled) << Case.Name;
    EXPECT_TRUE(Reg.EntryCompiled) << Case.Name;
  }
}

TEST(ExecutorRegression, RegEngineStackGrowsToConfiguredLimit) {
  // (module
  //   (type $t (func (param i32) (result i32)))
  //   (import "env" "reenter" (func $reenter (param i32) (result i32)))
  //   (table 1 funcref)
  //   (elem (i32.const 0) $rec_indirect)
  //   (elem declare func $rec_ref)
  //   (func $rec_self (export "rec_self") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call $rec_self (i32.sub (local.get 0) (i32.const 1)))
  //                      (i32.const 1)))))
  //   (func $rec_a (export "rec_mutual") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call $rec_b (i32.sub (local.get 0) (i32.const 1)))
  //                      (i32.const 1)))))
  //   (func $rec_b (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call $rec_a (i32.sub (local.get 0) (i32.const 1)))
  //                      (i32.const 1)))))
  //   (func $rec_indirect (export "rec_indirect") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call_indirect (type $t)
  //                        (i32.sub (local.get 0) (i32.const 1)) (i32.const 0))
  //                      (i32.const 1)))))
  //   (func $rec_ref (export "rec_ref") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call_ref $t (i32.sub (local.get 0) (i32.const 1))
  //                                   (ref.func $rec_ref))
  //                      (i32.const 1)))))
  //   ;; 3000 locals in each frame.
  //   (func $rec_big (export "rec_big") (param i32) (result i32)
  //       (local i64 ...) ;; 3000 locals
  //     (local.set 3000 (i64.const 1))
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else (i32.add (call $rec_big (i32.sub (local.get 0) (i32.const 1)))
  //                      (i32.wrap_i64 (local.get 3000))))))
  //   (func $big_leaf (param i32) (result i32) (local i64 ...) ;; 3000 locals
  //     (local.set 3000 (i64.const 5))
  //     (i32.add (local.get 0) (i32.wrap_i64 (local.get 3000))))
  //   ;; Small frames, then a tail call into a frame with 3000 locals.
  //   (func $tail_into_big (export "tail_into_big") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (return_call $big_leaf (i32.const 0)))
  //       (else (i32.add
  //               (call $tail_into_big (i32.sub (local.get 0) (i32.const 1)))
  //               (i32.const 1)))))
  //   ;; Recursion to depth n, then a host function that starts a nested run.
  //   (func $rec_host (export "rec_host") (param i32 i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (call $reenter (local.get 1)))
  //       (else (i32.add (call $rec_host (i32.sub (local.get 0) (i32.const 1))
  //                                      (local.get 1))
  //                      (i32.const 1)))))
  //   ;; Recursion to depth n, then a trap.
  //   (func $rec_trap (export "rec_trap") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (unreachable))
  //       (else (i32.add (call $rec_trap (i32.sub (local.get 0) (i32.const 1)))
  //                      (i32.const 1))))))
  std::array<WasmEdge::Byte, 411> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x0c, 0x02, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x02, 0x0f,
      0x01, 0x03, 0x65, 0x6e, 0x76, 0x07, 0x72, 0x65, 0x65, 0x6e, 0x74, 0x65,
      0x72, 0x00, 0x00, 0x03, 0x0b, 0x0a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x01, 0x00, 0x04, 0x04, 0x01, 0x70, 0x00, 0x01, 0x07, 0x62,
      0x08, 0x08, 0x72, 0x65, 0x63, 0x5f, 0x73, 0x65, 0x6c, 0x66, 0x00, 0x01,
      0x0a, 0x72, 0x65, 0x63, 0x5f, 0x6d, 0x75, 0x74, 0x75, 0x61, 0x6c, 0x00,
      0x02, 0x0c, 0x72, 0x65, 0x63, 0x5f, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65,
      0x63, 0x74, 0x00, 0x04, 0x07, 0x72, 0x65, 0x63, 0x5f, 0x72, 0x65, 0x66,
      0x00, 0x05, 0x07, 0x72, 0x65, 0x63, 0x5f, 0x62, 0x69, 0x67, 0x00, 0x06,
      0x0d, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x69, 0x6e, 0x74, 0x6f, 0x5f, 0x62,
      0x69, 0x67, 0x00, 0x08, 0x08, 0x72, 0x65, 0x63, 0x5f, 0x68, 0x6f, 0x73,
      0x74, 0x00, 0x09, 0x08, 0x72, 0x65, 0x63, 0x5f, 0x74, 0x72, 0x61, 0x70,
      0x00, 0x0a, 0x09, 0x0b, 0x02, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x04, 0x03,
      0x00, 0x01, 0x05, 0x0a, 0xed, 0x01, 0x0a, 0x15, 0x00, 0x20, 0x00, 0x45,
      0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x01,
      0x41, 0x01, 0x6a, 0x0b, 0x0b, 0x15, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f,
      0x41, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x03, 0x41, 0x01,
      0x6a, 0x0b, 0x0b, 0x15, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00,
      0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x02, 0x41, 0x01, 0x6a, 0x0b,
      0x0b, 0x18, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20,
      0x00, 0x41, 0x01, 0x6b, 0x41, 0x00, 0x11, 0x00, 0x00, 0x41, 0x01, 0x6a,
      0x0b, 0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05,
      0x20, 0x00, 0x41, 0x01, 0x6b, 0xd2, 0x05, 0x14, 0x00, 0x41, 0x01, 0x6a,
      0x0b, 0x0b, 0x1f, 0x01, 0xb8, 0x17, 0x7e, 0x42, 0x01, 0x21, 0xb8, 0x17,
      0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01,
      0x6b, 0x10, 0x06, 0x20, 0xb8, 0x17, 0xa7, 0x6a, 0x0b, 0x0b, 0x11, 0x01,
      0xb8, 0x17, 0x7e, 0x42, 0x05, 0x21, 0xb8, 0x17, 0x20, 0x00, 0x20, 0xb8,
      0x17, 0xa7, 0x6a, 0x0b, 0x17, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41,
      0x00, 0x12, 0x07, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x08, 0x41,
      0x01, 0x6a, 0x0b, 0x0b, 0x19, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x20,
      0x01, 0x10, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x20, 0x01, 0x10,
      0x09, 0x41, 0x01, 0x6a, 0x0b, 0x0b, 0x14, 0x00, 0x20, 0x00, 0x45, 0x04,
      0x7f, 0x00, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x0a, 0x41, 0x01,
      0x6a, 0x0b, 0x0b};
  // Starts a nested run of rec_self on the thread of the caller.
  class Reenter : public Runtime::HostFunction<Reenter> {
  public:
    Expect<uint32_t> body(const Runtime::CallingFrame &Frame, uint32_t Depth) {
      const auto *Func = Frame.getModule()->findFuncExports("rec_self");
      const std::array<ValVariant, 1> Params{ValVariant(Depth)};
      const std::array<ValType, 1> Types{ValType(TypeCode::I32)};
      auto Res = Frame.getExecutor()->invoke(Func, Params, Types);
      if (!Res) {
        return Unexpect(Res);
      }
      return (*Res)[0].first.get<uint32_t>();
    }
  };
  const ValType I32T(TypeCode::I32);
  const auto MakeVM = [&Wasm](VM::VM &VM,
                              Runtime::Instance::ModuleInstance &HostMod) {
    HostMod.addHostFunc("reenter", std::make_unique<Reenter>());
    return VM.registerModule(HostMod) && instantiate(VM, Wasm);
  };

  {
    Configure Conf = regConfigure();
    Conf.getRuntimeConfigure().setMaxStackSize(UINT64_C(32) << 20);
    Runtime::Instance::ModuleInstance HostMod("env");
    VM::VM VM(Conf);
    ASSERT_TRUE(MakeVM(VM, HostMod));

    // The initial stack holds about 131000 frames or 524000 slots. These
    // depths need more and are within the 32 MiB limit.
    struct {
      const char *Name;
      uint32_t Depth;
      uint32_t Expected;
    } const Fits[] = {
        {"rec_self", 300000U, 300000U},
        {"rec_mutual", 300000U, 300000U},
        {"rec_indirect", 300000U, 300000U},
        {"rec_ref", 300000U, 300000U},
        {"rec_big", 600U, 600U},
        {"tail_into_big", 300000U, 300005U},
    };
    for (const auto &Case : Fits) {
      auto Res = VM.execute(Case.Name, {ValVariant(Case.Depth)}, {I32T});
      ASSERT_TRUE(Res) << Case.Name;
      EXPECT_EQ((*Res)[0].first.get<uint32_t>(), Case.Expected) << Case.Name;
    }
    // The nested run grows a stack of its own. The outer run continues on a
    // stack that it grew before the call.
    auto Nested = VM.execute(
        "rec_host", {ValVariant(300000U), ValVariant(300000U)}, {I32T, I32T});
    ASSERT_TRUE(Nested);
    EXPECT_EQ((*Nested)[0].first.get<uint32_t>(), 600000U);

    // These depths are more than the limit permits.
    struct {
      const char *Name;
      uint32_t Depth;
    } const TooDeep[] = {
        {"rec_self", 1000000U},     {"rec_mutual", 1000000U},
        {"rec_indirect", 1000000U}, {"rec_ref", 1000000U},
        {"rec_big", 1000U},         {"tail_into_big", 1000000U},
    };
    for (const auto &Case : TooDeep) {
      auto Res = VM.execute(Case.Name, {ValVariant(Case.Depth)}, {I32T});
      ASSERT_FALSE(Res) << Case.Name;
      EXPECT_EQ(Res.error(), ErrCode::Value::CallStackExhausted) << Case.Name;
    }
    auto NestedTooDeep = VM.execute(
        "rec_host", {ValVariant(300000U), ValVariant(1000000U)}, {I32T, I32T});
    ASSERT_FALSE(NestedTooDeep);
    EXPECT_EQ(NestedTooDeep.error(), ErrCode::Value::CallStackExhausted);

    // A trap below a grown stack keeps the outermost 256 trace entries.
    auto Trap = VM.execute("rec_trap", {ValVariant(300000U)}, {I32T});
    ASSERT_FALSE(Trap);
    EXPECT_EQ(Trap.error(), ErrCode::Value::Unreachable);
    EXPECT_EQ(recordedTrace(), std::vector<uint32_t>(256U, 10U));

    auto Again = VM.execute("rec_self", {ValVariant(300000U)}, {I32T});
    ASSERT_TRUE(Again);
    EXPECT_EQ((*Again)[0].first.get<uint32_t>(), 300000U);
    expectRegPrograms(VM);
  }
  {
    // No call fits in a limit of 1 byte.
    Configure Conf = regConfigure();
    Conf.getRuntimeConfigure().setMaxStackSize(1U);
    Runtime::Instance::ModuleInstance HostMod("env");
    VM::VM VM(Conf);
    ASSERT_TRUE(MakeVM(VM, HostMod));
    auto Res = VM.execute("rec_self", {ValVariant(0U)}, {I32T});
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::CallStackExhausted);
  }
  {
    // The largest limit must not wrap to a small budget.
    Configure Conf = regConfigure();
    Conf.getRuntimeConfigure().setMaxStackSize(UINT64_MAX);
    Runtime::Instance::ModuleInstance HostMod("env");
    VM::VM VM(Conf);
    ASSERT_TRUE(MakeVM(VM, HostMod));
    auto Res = VM.execute("rec_self", {ValVariant(400000U)}, {I32T});
    ASSERT_TRUE(Res);
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 400000U);
  }
}

// With RegEngineStackGrowsToConfiguredLimit, this test makes the stack grow
// at each stack check of the register interpreter.
TEST(ExecutorRegression, RegEngineStackGrowsAtEveryCallKind) {
  // (module
  //   (func (export "id") (param i32) (result i32) (local.get 0))
  //   (func (export "big_leaf") (param i32) (result i32)
  //       (local i64 ...) ;; 3000 locals
  //     (local.set 3000 (i64.extend_i32_u (local.get 0)))
  //     (i32.wrap_i64 (local.get 3000))))
  std::array<WasmEdge::Byte, 64> LibWasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
      0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x00, 0x07,
      0x11, 0x02, 0x02, 0x69, 0x64, 0x00, 0x00, 0x08, 0x62, 0x69, 0x67,
      0x5f, 0x6c, 0x65, 0x61, 0x66, 0x00, 0x01, 0x0a, 0x16, 0x02, 0x04,
      0x00, 0x20, 0x00, 0x0b, 0x0f, 0x01, 0xb8, 0x17, 0x7e, 0x20, 0x00,
      0xad, 0x21, 0xb8, 0x17, 0x20, 0xb8, 0x17, 0xa7, 0x0b};
  // (module
  //   (type $t (func (param i32) (result i32)))
  //   (import "env" "tick" (func $tick (type $t)))
  //   (import "lib" "id" (func $lib_id (type $t)))
  //   (import "lib" "big_leaf" (func $lib_big_leaf (type $t)))
  //   (table 6 funcref)
  //   (elem (i32.const 0)
  //     $tick $big_leaf $tail_same $tail_general $tail_indirect $tail_ref)
  //   ;; Small frames: the call frames are the limit. Each level makes one call
  //   ;; of the kind under test, then it recurses.
  //   (func $self3 (export "self3") (param i32 i32 i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.add (local.get 1) (local.get 2)))
  //       (else
  //         (i32.add
  //           (call $self3 (i32.sub (local.get 0) (i32.const 1))
  //                        (i32.add (local.get 1) (i32.const 1))
  //                        (i32.add (local.get 2) (i32.const 2)))
  //           (i32.const 1)))))
  //   (func $general (export "general") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else
  //         (i32.add
  //           (i32.eq (call $lib_id (local.get 0)) (local.get 0))
  //           (call $general (i32.sub (local.get 0) (i32.const 1)))))))
  //   (func $ext_general (export "ext_general") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else
  //         (i32.add
  //           (i32.eq (call $tick (local.get 0)) (local.get 0))
  //           (call $ext_general (i32.sub (local.get 0) (i32.const 1)))))))
  //   (func $ext_indirect (export "ext_indirect") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else
  //         (i32.add
  //           (i32.eq (call_indirect (type $t) (local.get 0) (i32.const 0))
  //                   (local.get 0))
  //           (call $ext_indirect (i32.sub (local.get 0) (i32.const 1)))))))
  //   (func $ext_ref (export "ext_ref") (param i32) (result i32)
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else
  //         (i32.add
  //           (i32.eq (call_ref $t (local.get 0) (ref.func $tick))
  //                   (local.get 0))
  //           (call $ext_ref (i32.sub (local.get 0) (i32.const 1)))))))
  //   (func $big_leaf (type $t)
  //       (local i64 ...) ;; 3000 locals
  //     (local.set 3000 (i64.extend_i32_u (local.get 0)))
  //     (i32.wrap_i64 (local.get 3000)))
  //   ;; Each helper makes a tail call into a frame with 3000 locals.
  //   (func $tail_same (type $t)
  //     (return_call $big_leaf (local.get 0)))
  //   (func $tail_general (type $t)
  //     (return_call $lib_big_leaf (local.get 0)))
  //   (func $tail_indirect (type $t)
  //     (return_call_indirect (type $t) (local.get 0) (i32.const 1)))
  //   (func $tail_ref (type $t)
  //     (return_call_ref $t (local.get 0) (ref.func $big_leaf)))
  //   ;; 2000 locals in each frame: the slots are the limit. Each level calls
  //   ;; the helper at table index k and keeps the result in its last local.
  //   (func $tail_probe (export "tail_probe") (param i32 i32) (result i32)
  //       (local i64 ...) ;; 2000 locals
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (i32.const 0))
  //       (else
  //         (local.set 2001
  //           (i64.extend_i32_u
  //             (call_indirect (type $t) (local.get 0) (local.get 1))))
  //         (i32.add
  //           (call $tail_probe (i32.sub (local.get 0) (i32.const 1))
  //                             (local.get 1))
  //           (i32.eq (i32.wrap_i64 (local.get 2001)) (local.get 0))))))
  //   ;; 2000 locals in each frame. The call of big_leaf runs one time, at the
  //   ;; deepest level.
  //   (func $first_site (export "first_site") (param i32) (result i32)
  //       (local i64 ...) ;; 2000 locals
  //     (if (result i32) (i32.eqz (local.get 0))
  //       (then (call $big_leaf (i32.const 1)))
  //       (else
  //         (i32.add (call $first_site (i32.sub (local.get 0) (i32.const 1)))
  //                  (i32.const 1))))))
  std::array<WasmEdge::Byte, 459> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x13, 0x03, 0x60,
      0x01, 0x7f, 0x01, 0x7f, 0x60, 0x03, 0x7f, 0x7f, 0x7f, 0x01, 0x7f, 0x60,
      0x02, 0x7f, 0x7f, 0x01, 0x7f, 0x02, 0x24, 0x03, 0x03, 0x65, 0x6e, 0x76,
      0x04, 0x74, 0x69, 0x63, 0x6b, 0x00, 0x00, 0x03, 0x6c, 0x69, 0x62, 0x02,
      0x69, 0x64, 0x00, 0x00, 0x03, 0x6c, 0x69, 0x62, 0x08, 0x62, 0x69, 0x67,
      0x5f, 0x6c, 0x65, 0x61, 0x66, 0x00, 0x00, 0x03, 0x0d, 0x0c, 0x01, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x04, 0x04,
      0x01, 0x70, 0x00, 0x06, 0x07, 0x54, 0x07, 0x05, 0x73, 0x65, 0x6c, 0x66,
      0x33, 0x00, 0x03, 0x07, 0x67, 0x65, 0x6e, 0x65, 0x72, 0x61, 0x6c, 0x00,
      0x04, 0x0b, 0x65, 0x78, 0x74, 0x5f, 0x67, 0x65, 0x6e, 0x65, 0x72, 0x61,
      0x6c, 0x00, 0x05, 0x0c, 0x65, 0x78, 0x74, 0x5f, 0x69, 0x6e, 0x64, 0x69,
      0x72, 0x65, 0x63, 0x74, 0x00, 0x06, 0x07, 0x65, 0x78, 0x74, 0x5f, 0x72,
      0x65, 0x66, 0x00, 0x07, 0x0a, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x70, 0x72,
      0x6f, 0x62, 0x65, 0x00, 0x0d, 0x0a, 0x66, 0x69, 0x72, 0x73, 0x74, 0x5f,
      0x73, 0x69, 0x74, 0x65, 0x00, 0x0e, 0x09, 0x0c, 0x01, 0x00, 0x41, 0x00,
      0x0b, 0x06, 0x00, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0a, 0x8c, 0x02, 0x0c,
      0x22, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x20, 0x01, 0x20, 0x02, 0x6a,
      0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x20, 0x01, 0x41, 0x01, 0x6a, 0x20,
      0x02, 0x41, 0x02, 0x6a, 0x10, 0x03, 0x41, 0x01, 0x6a, 0x0b, 0x0b, 0x1a,
      0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0x10,
      0x01, 0x20, 0x00, 0x46, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x04, 0x6a,
      0x0b, 0x0b, 0x1a, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05,
      0x20, 0x00, 0x10, 0x00, 0x20, 0x00, 0x46, 0x20, 0x00, 0x41, 0x01, 0x6b,
      0x10, 0x05, 0x6a, 0x0b, 0x0b, 0x1d, 0x00, 0x20, 0x00, 0x45, 0x04, 0x7f,
      0x41, 0x00, 0x05, 0x20, 0x00, 0x41, 0x00, 0x11, 0x00, 0x00, 0x20, 0x00,
      0x46, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x06, 0x6a, 0x0b, 0x0b, 0x1c,
      0x00, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0xd2,
      0x00, 0x14, 0x00, 0x20, 0x00, 0x46, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10,
      0x07, 0x6a, 0x0b, 0x0b, 0x0f, 0x01, 0xb8, 0x17, 0x7e, 0x20, 0x00, 0xad,
      0x21, 0xb8, 0x17, 0x20, 0xb8, 0x17, 0xa7, 0x0b, 0x06, 0x00, 0x20, 0x00,
      0x12, 0x08, 0x0b, 0x06, 0x00, 0x20, 0x00, 0x12, 0x02, 0x0b, 0x09, 0x00,
      0x20, 0x00, 0x41, 0x01, 0x13, 0x00, 0x00, 0x0b, 0x08, 0x00, 0x20, 0x00,
      0xd2, 0x08, 0x15, 0x00, 0x0b, 0x2a, 0x01, 0xd0, 0x0f, 0x7e, 0x20, 0x00,
      0x45, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x00, 0x20, 0x01, 0x11, 0x00,
      0x00, 0xad, 0x21, 0xd1, 0x0f, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x20, 0x01,
      0x10, 0x0d, 0x20, 0xd1, 0x0f, 0xa7, 0x20, 0x00, 0x46, 0x6a, 0x0b, 0x0b,
      0x1a, 0x01, 0xd0, 0x0f, 0x7e, 0x20, 0x00, 0x45, 0x04, 0x7f, 0x41, 0x01,
      0x10, 0x08, 0x05, 0x20, 0x00, 0x41, 0x01, 0x6b, 0x10, 0x0e, 0x41, 0x01,
      0x6a, 0x0b, 0x0b};
  // Counts its calls and returns its argument.
  class Tick : public Runtime::HostFunction<Tick> {
  public:
    explicit Tick(uint32_t &Counter) : Calls(Counter) {}
    Expect<uint32_t> body(const Runtime::CallingFrame &, uint32_t Value) {
      ++Calls;
      return Value;
    }

  private:
    uint32_t &Calls;
  };
  uint32_t Ticks = 0;
  const ValType I32T(TypeCode::I32);
  const auto MakeVM = [&](VM::VM &VM,
                          Runtime::Instance::ModuleInstance &HostMod) {
    HostMod.addHostFunc("tick", std::make_unique<Tick>(Ticks));
    return VM.registerModule(HostMod) && VM.registerModule("lib", LibWasm) &&
           instantiate(VM, Wasm);
  };

  uint32_t Deepest = 0;
  {
    // The default limit does not let the stack grow: the deepest first_site
    // that passes shows where the initial stack is full.
    Configure Conf = regConfigure();
    Runtime::Instance::ModuleInstance HostMod("env");
    VM::VM VM(Conf);
    ASSERT_TRUE(MakeVM(VM, HostMod));
    // Each run that fails writes an error to the log.
    WasmEdge::Log::setLogOff();
    // The bound 4096 stops the search if no run fails; the assertion below
    // then fails.
    for (const uint32_t Step : {64U, 8U, 1U}) {
      while (Deepest < 4096U &&
             VM.execute("first_site", {ValVariant(Deepest + Step)}, {I32T})) {
        Deepest += Step;
      }
    }
    auto Full = VM.execute("first_site", {ValVariant(Deepest + 1U)}, {I32T});
    WasmEdge::Log::setErrorLoggingLevel();
    ASSERT_LT(Deepest, 4096U);
    // The search ended because the stack was full, not for another failure.
    ASSERT_FALSE(Full);
    EXPECT_EQ(Full.error(), ErrCode::Value::CallStackExhausted);
  }

  Configure Conf = regConfigure();
  Conf.getRuntimeConfigure().setMaxStackSize(UINT64_C(32) << 20);
  Runtime::Instance::ModuleInstance HostMod("env");
  VM::VM VM(Conf);
  ASSERT_TRUE(MakeVM(VM, HostMod));

  // One level deeper, the recursion fits and the frame of big_leaf does not:
  // the first run of the call site of big_leaf must grow the stack.
  auto First = VM.execute("first_site", {ValVariant(Deepest + 1U)}, {I32T});
  ASSERT_TRUE(First);
  EXPECT_EQ((*First)[0].first.get<uint32_t>(), Deepest + 2U);

  // The initial stack holds about 131000 frames. These runs need more.
  const uint32_t Depth = 300000U;
  auto Self3 =
      VM.execute("self3", {ValVariant(Depth), ValVariant(0U), ValVariant(0U)},
                 {I32T, I32T, I32T});
  ASSERT_TRUE(Self3);
  EXPECT_EQ((*Self3)[0].first.get<uint32_t>(), 4U * Depth);
  for (const char *Name :
       {"general", "ext_general", "ext_indirect", "ext_ref"}) {
    auto Res = VM.execute(Name, {ValVariant(Depth)}, {I32T});
    ASSERT_TRUE(Res) << Name;
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), Depth) << Name;
  }
  // The host function ran one time for each level of the three ext_ runs.
  EXPECT_EQ(Ticks, 3U * Depth);

  // The initial stack holds about 524000 slots. These runs need more.
  // Table indices 2 to 5: tail_same, tail_general, tail_indirect, tail_ref.
  for (uint32_t Helper = 2U; Helper <= 5U; ++Helper) {
    auto Res = VM.execute("tail_probe", {ValVariant(600U), ValVariant(Helper)},
                          {I32T, I32T});
    ASSERT_TRUE(Res) << Helper;
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 600U) << Helper;
  }
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineRefusesWideArity) {
  // The test makes the module bytes: type $wide has 65536 results, which is
  // too long for an array in this file. The module in WAT:
  //   (module
  //     (type $v (func))
  //     (type $wide (func (result i32 ...))) ;; 65536 results
  //     (type $i (func (result i32)))
  //     (table 1 funcref)
  //     (elem (i32.const 0) $callee)
  //     (func $callee (type $wide) unreachable)
  //     (func (export "direct") (call $callee) unreachable)
  //     (func (export "indirect")
  //       (call_indirect (type $wide) (i32.const 0)) unreachable)
  //     (func (export "ref") (call_ref $wide (ref.func $callee)) unreachable)
  //     (func (export "block") (block (type $wide) unreachable) unreachable)
  //     (func (export "small") (result i32) (i32.const 7)))
  const uint32_t WideCount = 65536U;
  std::vector<WasmEdge::Byte> Types{0x03, 0x60, 0x00, 0x00, 0x60, 0x00};
  const auto Count = wasmLeb(WideCount);
  Types.insert(Types.end(), Count.begin(), Count.end());
  Types.insert(Types.end(), WideCount, 0x7f);
  Types.insert(Types.end(), {0x60, 0x00, 0x01, 0x7f});
  std::vector<WasmEdge::Byte> Wasm{0x00, 0x61, 0x73, 0x6d, 0x01,
                                   0x00, 0x00, 0x00, 0x01};
  appendSized(Wasm, Types);
  // The sections after the type section: function, table, export, element,
  // and code.
  const std::array<WasmEdge::Byte, 112> Tail{
      0x03, 0x07, 0x06, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x04, 0x04, 0x01,
      0x70, 0x00, 0x01, 0x07, 0x2b, 0x05, 0x06, 0x64, 0x69, 0x72, 0x65, 0x63,
      0x74, 0x00, 0x01, 0x08, 0x69, 0x6e, 0x64, 0x69, 0x72, 0x65, 0x63, 0x74,
      0x00, 0x02, 0x03, 0x72, 0x65, 0x66, 0x00, 0x03, 0x05, 0x62, 0x6c, 0x6f,
      0x63, 0x6b, 0x00, 0x04, 0x05, 0x73, 0x6d, 0x61, 0x6c, 0x6c, 0x00, 0x05,
      0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x00, 0x0a, 0x29, 0x06,
      0x03, 0x00, 0x00, 0x0b, 0x05, 0x00, 0x10, 0x00, 0x00, 0x0b, 0x08, 0x00,
      0x41, 0x00, 0x11, 0x01, 0x00, 0x00, 0x0b, 0x07, 0x00, 0xd2, 0x00, 0x14,
      0x01, 0x00, 0x0b, 0x07, 0x00, 0x02, 0x01, 0x00, 0x0b, 0x00, 0x0b, 0x04,
      0x00, 0x41, 0x07, 0x0b};
  Wasm.insert(Wasm.end(), Tail.begin(), Tail.end());

  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.loadWasm(Wasm));
  ASSERT_TRUE(VM.validate());
  ASSERT_TRUE(VM.instantiate());
  // A frame has no room for 65536 results, so the compiler must refuse each
  // function that names type $wide. The AST interpreter then runs it.
  for (const char *Name : {"direct", "indirect", "ref", "block"}) {
    SCOPED_TRACE(Name);
    auto Res = VM.execute(Name);
    ASSERT_FALSE(Res);
    EXPECT_EQ(Res.error(), ErrCode::Value::Unreachable);
    const auto *Func = VM.getActiveModule()->findFuncExports(Name);
    ASSERT_NE(Func, nullptr);
    EXPECT_TRUE(isRefusedByRegCompiler(*Func));
  }
  auto Small = VM.execute("small");
  ASSERT_TRUE(Small);
  EXPECT_EQ((*Small)[0].first.get<uint32_t>(), 7U);
  const auto *SmallFunc = VM.getActiveModule()->findFuncExports("small");
  ASSERT_NE(SmallFunc, nullptr);
  EXPECT_TRUE(hasRegProgram(*SmallFunc));
}

TEST(ExecutorRegression, RegEngineRefusesTooManyBulkInstructions) {
  // The test makes the module bytes: the function has 65536 or 65537 bulk
  // memory instructions. The module in WAT:
  //   (module
  //     (memory 1)
  //     (memory 1)
  //     (data (i32.const 0) "U")
  //     (func (export "f") (result i32)
  //       ;; Copies times:
  //       (memory.copy (i32.const 0) (i32.const 0) (i32.const 0))
  //       ;; One byte from memory 0 to memory 1:
  //       (memory.copy 1 0 (i32.const 0) (i32.const 0) (i32.const 1))
  //       (i32.load8_u 1 (i32.const 0))))
  const auto MakeModule = [](uint32_t Copies) {
    std::vector<WasmEdge::Byte> Body{0x00};
    for (uint32_t I = 0; I < Copies; ++I) {
      Body.insert(Body.end(),
                  {0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0xfc, 0x0a, 0x00, 0x00});
    }
    Body.insert(Body.end(),
                {0x41, 0x00, 0x41, 0x00, 0x41, 0x01, 0xfc, 0x0a, 0x01, 0x00,
                 0x41, 0x00, 0x2d, 0x40, 0x01, 0x00, 0x0b});
    // The type, function, memory, and export sections, and the id of the
    // code section.
    std::vector<WasmEdge::Byte> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
        0x00, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x05, 0x05, 0x02, 0x00, 0x01,
        0x00, 0x01, 0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00, 0x0a};
    std::vector<WasmEdge::Byte> Code{0x01};
    appendSized(Code, Body);
    appendSized(Wasm, Code);
    // The data section.
    Wasm.insert(Wasm.end(),
                {0x0b, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x55});
    return Wasm;
  };
  struct {
    uint32_t Copies;
    bool ExpectProgram;
  } const Cases[] = {
      // An instruction holds the index of its two memories in 16 bits.
      {65535U, true},
      {65536U, false},
  };
  for (const auto &Case : Cases) {
    SCOPED_TRACE(Case.Copies);
    const auto Wasm = MakeModule(Case.Copies);
    Configure Conf = regConfigure();
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto Res = VM.execute("f");
    ASSERT_TRUE(Res);
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 0x55U);
    const auto *Func = VM.getActiveModule()->findFuncExports("f");
    ASSERT_NE(Func, nullptr);
    EXPECT_EQ(hasRegProgram(*Func), Case.ExpectProgram);
    EXPECT_EQ(isRefusedByRegCompiler(*Func), !Case.ExpectProgram);
  }
}

TEST(ExecutorRegression, RegEngineRefusesDeepOperandStack) {
  // The test makes the module bytes: the function has 4090 or 4091 values on
  // its stack. The module in WAT:
  //   (module
  //     (func (export "deep") (param i32) (result i32)
  //       local.get 0 ;; Depth times
  //       drop))      ;; Depth - 1 times
  const auto MakeModule = [](uint32_t Depth) {
    std::vector<WasmEdge::Byte> Body{0x00};
    for (uint32_t I = 0; I < Depth; ++I) {
      Body.insert(Body.end(), {0x20, 0x00});
    }
    Body.insert(Body.end(), Depth - 1U, 0x1a);
    Body.push_back(0x0b);
    // The type, function, and export sections, and the id of the code
    // section.
    std::vector<WasmEdge::Byte> Wasm{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x06, 0x01,
        0x60, 0x01, 0x7f, 0x01, 0x7f, 0x03, 0x02, 0x01, 0x00, 0x07, 0x08,
        0x01, 0x04, 0x64, 0x65, 0x65, 0x70, 0x00, 0x00, 0x0a};
    std::vector<WasmEdge::Byte> Code{0x01};
    appendSized(Code, Body);
    appendSized(Wasm, Code);
    return Wasm;
  };
  struct {
    uint32_t Depth;
    bool ExpectProgram;
  } const Cases[] = {
      // The compiler accepts a stack of 4090 values, the size of a frame.
      {4090U, true},
      {4091U, false},
  };
  for (const auto &Case : Cases) {
    SCOPED_TRACE(Case.Depth);
    const auto Wasm = MakeModule(Case.Depth);
    Configure Conf = regConfigure();
    VM::VM VM(Conf);
    ASSERT_TRUE(VM.loadWasm(Wasm));
    ASSERT_TRUE(VM.validate());
    ASSERT_TRUE(VM.instantiate());
    auto Res = VM.execute("deep", {ValVariant(9U)}, {ValType(TypeCode::I32)});
    ASSERT_TRUE(Res);
    EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 9U);
    const auto *Func = VM.getActiveModule()->findFuncExports("deep");
    ASSERT_NE(Func, nullptr);
    EXPECT_EQ(hasRegProgram(*Func), Case.ExpectProgram);
    EXPECT_EQ(isRefusedByRegCompiler(*Func), !Case.ExpectProgram);
  }
}

TEST(ExecutorRegression, RegEngineMemoryGrowThroughAlias) {
  // (module
  //   (memory (export "m") 1 4))
  std::array<WasmEdge::Byte, 21> Exporter{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x05, 0x04, 0x01,
      0x01, 0x01, 0x04, 0x07, 0x05, 0x01, 0x01, 0x6d, 0x02, 0x00};
  // (module
  //   ;; Memory 0 and memory 1 are one instance.
  //   (import "a" "m" (memory 1 4))
  //   (import "a" "m" (memory 1 4))
  //   (func (export "grow_alias") (result i32)
  //     (drop (memory.grow 1 (i32.const 1)))
  //     (i32.store (i32.const 65536) (i32.const 85))
  //     (i32.load (i32.const 65536))))
  std::array<WasmEdge::Byte, 82> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60,
      0x00, 0x01, 0x7f, 0x02, 0x11, 0x02, 0x01, 0x61, 0x01, 0x6d, 0x02, 0x01,
      0x01, 0x04, 0x01, 0x61, 0x01, 0x6d, 0x02, 0x01, 0x01, 0x04, 0x03, 0x02,
      0x01, 0x00, 0x07, 0x0e, 0x01, 0x0a, 0x67, 0x72, 0x6f, 0x77, 0x5f, 0x61,
      0x6c, 0x69, 0x61, 0x73, 0x00, 0x00, 0x0a, 0x1a, 0x01, 0x18, 0x00, 0x41,
      0x01, 0x40, 0x01, 0x1a, 0x41, 0x80, 0x80, 0x04, 0x41, 0xd5, 0x00, 0x36,
      0x02, 0x00, 0x41, 0x80, 0x80, 0x04, 0x28, 0x02, 0x00, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(VM.registerModule("a", Exporter));
  ASSERT_TRUE(instantiate(VM, Wasm));
  // The store and the load are in the page that memory.grow 1 added.
  auto Res = VM.execute("grow_alias");
  ASSERT_TRUE(Res);
  EXPECT_EQ((*Res)[0].first.get<uint32_t>(), 85U);
  expectRegPrograms(VM);
}

TEST(ExecutorRegression, RegEngineProgramBlocksUpgradeToCompiled) {
  // (module
  //   (func (export "ran") (result i32) (i32.const 1))
  //   (func (export "idle") (result i32) (i32.const 2)))
  std::array<WasmEdge::Byte, 49> Wasm{
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05,
      0x01, 0x60, 0x00, 0x01, 0x7f, 0x03, 0x03, 0x02, 0x00, 0x00,
      0x07, 0x0e, 0x02, 0x03, 0x72, 0x61, 0x6e, 0x00, 0x00, 0x04,
      0x69, 0x64, 0x6c, 0x65, 0x00, 0x01, 0x0a, 0x0b, 0x02, 0x04,
      0x00, 0x41, 0x01, 0x0b, 0x04, 0x00, 0x41, 0x02, 0x0b};
  Configure Conf = regConfigure();
  VM::VM VM(Conf);
  ASSERT_TRUE(instantiate(VM, Wasm));
  ASSERT_TRUE(VM.execute("ran"));
  auto *Ran = VM.getActiveModule()->findFuncExports("ran");
  auto *Idle = VM.getActiveModule()->findFuncExports("idle");
  ASSERT_NE(Ran, nullptr);
  ASSERT_NE(Idle, nullptr);
  ASSERT_TRUE(hasRegProgram(*Ran));
  // A call site of another function can hold the program of "ran", so the
  // function keeps it.
  ASSERT_FALSE(Ran->unsafeUpgradeToCompiled({}));
  EXPECT_TRUE(Ran->isWasmFunction());
  EXPECT_TRUE(hasRegProgram(*Ran));
  auto Again = VM.execute("ran");
  ASSERT_TRUE(Again);
  EXPECT_EQ((*Again)[0].first.get<uint32_t>(), 1U);
  // A function that the register interpreter did not look at takes the
  // upgrade. The symbol is empty: the test must not call "idle" after this.
  EXPECT_TRUE(Idle->unsafeUpgradeToCompiled({}));
  EXPECT_TRUE(Idle->isCompiledFunction());
}

GTEST_API_ int main(int argc, char **argv) {
  WasmEdge::Log::setErrorLoggingLevel();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
