// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/test/executor/ExecutorFiberTest.cpp - Fiber tests --------===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Tests for calls that stop in a host function and go on later.
///
//===----------------------------------------------------------------------===//

// macOS declares the context functions only with these macros.
#if defined(__APPLE__)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#endif

#include "vm/vm.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <initializer_list>
#include <memory>
#include <thread>
#include <utility>

#if defined(__APPLE__) || defined(__GLIBC__)
#include <ucontext.h>

namespace {

using namespace WasmEdge;

// (module
//   (import "host" "stop" (func $stop))
//   (func (export "run") (param i32) (result i32)
//     call $stop
//     local.get 0
//     if (result i32) i32.const 1 else i32.const 2 end
//     call $stop))
const std::array<WasmEdge::Byte, 67> StopWasm{
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x09, 0x02, 0x60,
    0x00, 0x00, 0x60, 0x01, 0x7f, 0x01, 0x7f, 0x02, 0x0d, 0x01, 0x04, 0x68,
    0x6f, 0x73, 0x74, 0x04, 0x73, 0x74, 0x6f, 0x70, 0x00, 0x00, 0x03, 0x02,
    0x01, 0x01, 0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01, 0x0a,
    0x12, 0x01, 0x10, 0x00, 0x10, 0x00, 0x20, 0x00, 0x04, 0x7f, 0x41, 0x01,
    0x05, 0x41, 0x02, 0x0b, 0x10, 0x00, 0x0b};

// Cost of one call of "run": eight instructions and two host calls of 3.
constexpr uint64_t RunCost = 14;

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

// Code on a stack of its own. It stops with stop() and goes on at the next
// resume(), which another thread can call.
class Fiber {
public:
  explicit Fiber(std::function<void()> Fn)
      : Body(std::move(Fn)), Stack(new char[StackSize]) {}
  Fiber(const Fiber &) = delete;
  Fiber &operator=(const Fiber &) = delete;

  // Runs the body until it stops or ends. Returns false when it ended before.
  bool resume() {
    if (Ended) {
      return false;
    }
    if (!Started) {
      Started = true;
      getcontext(&Context);
      Context.uc_stack.ss_sp = Stack.get();
      Context.uc_stack.ss_size = StackSize;
      Context.uc_link = nullptr;
      Entering = this;
      makecontext(&Context, &Fiber::enter, 0);
    }
    swapcontext(&Caller, &Context);
    return true;
  }
  void stop() { swapcontext(&Context, &Caller); }

private:
  static void enter() {
    Fiber *const Self = Entering;
    Self->Body();
    Self->Ended = true;
    // A return from the entry function would end the process.
    swapcontext(&Self->Context, &Self->Caller);
  }

  static constexpr size_t StackSize = size_t{1} << 20;
  static inline Fiber *Entering = nullptr;
  std::function<void()> Body;
  std::unique_ptr<char[]> Stack;
  ucontext_t Context;
  ucontext_t Caller;
  bool Started = false;
  bool Ended = false;
};

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Host function with a cost. Its body is a callable of the test.
class Hosted : public Runtime::HostFunction<Hosted> {
public:
  using Body = std::function<Expect<void>(const Runtime::CallingFrame &)>;
  Hosted(uint64_t Units, Body Fn) : HostFunction(Units), Run(std::move(Fn)) {}
  Expect<void> body(const Runtime::CallingFrame &Frame) { return Run(Frame); }

private:
  Body Run;
};

// A VM with the module. Its statistics count the cost of every call on it.
struct Guest {
  Guest(const Configure &Conf, Hosted::Body Stop) : HostMod("host"), VM(Conf) {
    HostMod.addHostFunc("stop",
                        std::make_unique<Hosted>(UINT64_C(3), std::move(Stop)));
  }
  bool load() {
    return VM.registerModule(HostMod) && VM.loadWasm(StopWasm) &&
           VM.validate() && VM.instantiate();
  }
  Runtime::Instance::ModuleInstance HostMod;
  VM::VM VM;
};

// One call of "run" on a stack of its own. The value is zero until it ends.
struct Call {
  Call(Guest &Target, uint32_t Arg)
      : Run([this, &Target, Arg] {
          const auto *Func =
              Target.VM.getActiveModule()->findFuncExports("run");
          const auto Res = Target.VM.getExecutor().invoke(
              Func, {ValVariant(Arg)}, {ValType(TypeCode::I32)});
          if (Res) {
            Value = (*Res)[0].first.get<uint32_t>();
          }
        }) {}
  Fiber Run;
  uint32_t Value = 0;
};

TEST(ExecutorFiberTest, CostLimitOnOneThread) {
  // Test the cost limit of calls that stop in a host function and go on later
  // in the same thread.
  //
  //   1.  A call does not stop.
  //   2.  The call that started last ends first.
  //   3.  The calls go on in turns.
  //   4.  The call that started first ends first.
  //   5.  Two calls of one executor share a limit.

  Fiber *Running = nullptr;
  bool Stopping = false;
  const Hosted::Body Stop = [&](const Runtime::CallingFrame &) -> Expect<void> {
    if (Stopping) {
      Running->stop();
    }
    return {};
  };
  // Runs a call to its next stop or to its end. A call that failed has ended
  // before its last step.
  const auto Step = [&Running](Call &Target) {
    Running = &Target.Run;
    EXPECT_TRUE(Target.Run.resume());
  };
  Configure Conf;
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Guest GuestA(Conf, Stop);
  Guest GuestB(Conf, Stop);
  ASSERT_TRUE(GuestA.load());
  ASSERT_TRUE(GuestB.load());

  // Each branch of the if has the same cost.
  for (const uint32_t Arg : {0U, 1U}) {
    SCOPED_TRACE(Arg);
    auto &Stats = GuestA.VM.getStatistics();
    Stats.clear();
    Call Alone(GuestA, Arg);
    Step(Alone);
    EXPECT_EQ(Alone.Value, 2U - Arg);
    EXPECT_EQ(Stats.getTotalCost(), RunCost);
  }

  // Runs two calls in an order of steps. Each limit is the exact cost of the
  // calls on the guest, so a charge on the wrong guest stops a call.
  Stopping = true;
  const auto Interleave = [&](Guest &First, Guest &Second,
                              std::initializer_list<int> Order) {
    const uint64_t Cost = &First == &Second ? 2 * RunCost : RunCost;
    for (auto *Target : {&First, &Second}) {
      Target->VM.getStatistics().clear();
      Target->VM.getStatistics().setCostLimit(Cost);
    }
    Call CallX(First, 0);
    Call CallY(Second, 1);
    for (const int Index : Order) {
      Step(Index == 0 ? CallX : CallY);
    }
    EXPECT_EQ(CallX.Value, 2U);
    EXPECT_EQ(CallY.Value, 1U);
    EXPECT_EQ(First.VM.getStatistics().getTotalCost(), Cost);
    EXPECT_EQ(Second.VM.getStatistics().getTotalCost(), Cost);
  };

  // The second call runs to its end while the first one waits.
  {
    SCOPED_TRACE("nested");
    Interleave(GuestA, GuestB, {0, 1, 1, 1, 0, 0});
  }

  // Each call goes on while the other one waits.
  {
    SCOPED_TRACE("turns");
    Interleave(GuestA, GuestB, {0, 1, 0, 1, 0, 1});
  }

  // The first call runs to its end while the second one waits.
  {
    SCOPED_TRACE("first ends first");
    Interleave(GuestA, GuestB, {0, 1, 0, 0, 1, 1});
  }

  // Both calls charge on the budget of one executor.
  {
    SCOPED_TRACE("one executor");
    Interleave(GuestA, GuestA, {0, 1, 0, 1, 0, 1});
  }
}

TEST(ExecutorFiberTest, CostLimitAcrossThreads) {
  // Test the cost limit of a call that stops in a host function and goes on in
  // another thread.
  //
  //   1.  The call goes on in a second thread and ends in the first one.
  //   2.  The call goes on and ends in the second thread.
  //   3.  A third thread makes a call after each of them.

  Fiber *Running = nullptr;
  bool Stopping = false;
  const Hosted::Body Stop = [&](const Runtime::CallingFrame &) -> Expect<void> {
    if (Stopping) {
      Running->stop();
    }
    return {};
  };
  // Runs a call to its next stop or to its end. A call that failed has ended
  // before its last step.
  const auto Step = [&Running](Call &Target) {
    Running = &Target.Run;
    EXPECT_TRUE(Target.Run.resume());
  };
  Configure Conf;
  Conf.getStatisticsConfigure().setCostMeasuring(true);
  Guest Only(Conf, Stop);
  ASSERT_TRUE(Only.load());
  auto &Stats = Only.VM.getStatistics();

  for (const uint32_t Arg : {0U, 1U}) {
    for (const bool Returns : {true, false}) {
      SCOPED_TRACE(Arg);
      SCOPED_TRACE(Returns);

      // The limit is the exact cost of the call.
      Stats.clear();
      Stats.setCostLimit(RunCost);
      Stopping = true;
      Call Moved(Only, Arg);
      Step(Moved);
      std::thread Second([&] {
        Step(Moved);
        if (!Returns) {
          Step(Moved);
        }
      });
      Second.join();
      if (Returns) {
        Step(Moved);
      }
      EXPECT_EQ(Moved.Value, 2U - Arg);
      EXPECT_EQ(Stats.getTotalCost(), RunCost);

      // No thread kept a part of the budget, so the next call gets all of it.
      Stats.setCostLimit(2 * RunCost);
      Stopping = false;
      Call Plain(Only, Arg);
      std::thread Third([&] { Step(Plain); });
      Third.join();
      EXPECT_EQ(Plain.Value, 2U - Arg);
      EXPECT_EQ(Stats.getTotalCost(), 2 * RunCost);
    }
  }
}

} // namespace

#endif
