// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "common/statistics.h"
#include "common/configure.h"
#include "common/enum_ast.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {
using WasmEdge::OpCode;
using WasmEdge::Statistics::Statistics;
using Budget = WasmEdge::Statistics::ExecutionBudget;

// Runs functions on one thread that lives as long as the object.
class Stepper {
public:
  Stepper() : Worker([this] { loop(); }) {}
  ~Stepper() {
    wait();
    start(nullptr);
    Worker.join();
  }

  // Runs the function on the thread and returns when it has returned.
  void run(std::function<void()> Fn) {
    start(std::move(Fn));
    wait();
  }

  // Starts the function on the thread and returns at once.
  void start(std::function<void()> Fn) {
    {
      std::lock_guard Hold(Mutex);
      Task = std::move(Fn);
      Busy = true;
    }
    Changed.notify_all();
  }

  // Returns when the started function has returned.
  void wait() {
    std::unique_lock Hold(Mutex);
    Changed.wait(Hold, [this] { return !Busy; });
  }

private:
  // An empty function ends the thread.
  void loop() {
    std::unique_lock Hold(Mutex);
    for (;;) {
      Changed.wait(Hold, [this] { return Busy; });
      if (!Task) {
        return;
      }
      const auto Fn = std::move(Task);
      Hold.unlock();
      Fn();
      Hold.lock();
      Busy = false;
      Changed.notify_all();
    }
  }

  std::mutex Mutex;
  std::condition_variable Changed;
  std::function<void()> Task;
  bool Busy = false;
  std::thread Worker;
};

TEST(StatisticsTest, Cost) {
  // Test the cost and its limit.
  //
  //   1.  Add cost respects limit.
  //   2.  Sub cost rejects cost at or above total.
  //   3.  Set cost limit.
  //   4.  Reject a charge that would wrap or exceed a lowered limit.
  //   5.  Copy a configured limit, including zero.
  //   6.  Share one cost limit between threads.
  //   7.  Retry competing charges near the maximum representable total.

  // Add cost respects limit.
  {
    Statistics S(100);
    EXPECT_EQ(S.getCostLimit(), UINT64_C(100));
    EXPECT_TRUE(S.addCost(10));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(10));
    EXPECT_TRUE(S.addCost(90));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(100));
    EXPECT_FALSE(S.addCost(1));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(100));
  }

  // Sub cost rejects cost at or above total.
  {
    Statistics S;
    EXPECT_TRUE(S.addCost(10));
    EXPECT_TRUE(S.subCost(5));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(5));
    EXPECT_FALSE(S.subCost(5));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(5));
    EXPECT_FALSE(S.subCost(10));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(5));
  }

  // Set cost limit.
  {
    Statistics S;
    S.setCostLimit(5);
    EXPECT_EQ(S.getCostLimit(), UINT64_C(5));
    EXPECT_TRUE(S.addCost(5));
    EXPECT_FALSE(S.addCost(1));
  }

  // A rejected charge leaves the previous total intact.
  {
    Statistics S;
    EXPECT_TRUE(S.addCost(UINT64_MAX - 1));
    EXPECT_FALSE(S.addCost(2));
    EXPECT_EQ(S.getTotalCost(), UINT64_MAX - 1);
    EXPECT_TRUE(S.addCost(1));
    EXPECT_TRUE(S.addCost(0));
    S.setCostLimit(0);
    EXPECT_FALSE(S.addCost(1));
    EXPECT_EQ(S.getTotalCost(), UINT64_MAX);
  }

  // A copy of the configuration retains the budget.
  for (uint64_t Limit : {0U, 100U}) {
    WasmEdge::Configure Conf;
    Conf.getStatisticsConfigure().setCostMeasuring(true);
    Conf.getStatisticsConfigure().setCostLimit(Limit);
    const WasmEdge::Configure Copy(Conf);
    EXPECT_TRUE(Copy.getStatisticsConfigure().isCostMeasuring());
    EXPECT_EQ(Copy.getStatisticsConfigure().getCostLimit(), Limit);
  }

  // All accepted charges contribute to the same total.
  {
    Statistics S(1000);
    std::array<std::thread, 4> Workers;
    std::array<uint64_t, 4> Accepted{};
    for (size_t I = 0; I < Workers.size(); ++I) {
      Workers[I] = std::thread([&S, &Accepted, I] {
        for (unsigned J = 0; J < 500; ++J) {
          if (S.addCost(1)) {
            ++Accepted[I];
          }
        }
      });
    }
    uint64_t Total = 0;
    for (size_t I = 0; I < Workers.size(); ++I) {
      Workers[I].join();
      Total += Accepted[I];
    }
    EXPECT_EQ(Total, 1000U);
    EXPECT_EQ(S.getTotalCost(), Total);
  }

  // A retry must check the remaining budget again before adding three units.
  {
    Statistics S;
    ASSERT_TRUE(S.addCost(UINT64_MAX - 3001));
    std::array<std::thread, 4> Workers;
    std::atomic<size_t> Ready{0};
    std::atomic<uint32_t> Accepted{0};
    for (auto &Worker : Workers) {
      Worker = std::thread([&] {
        ++Ready;
        while (Ready.load() < Workers.size()) {
          std::this_thread::yield();
        }
        for (uint32_t I = 0; I < 500; ++I) {
          if (S.addCost(3)) {
            ++Accepted;
          }
        }
      });
    }
    for (auto &Worker : Workers) {
      Worker.join();
    }
    EXPECT_EQ(Accepted.load(), 1000U);
    EXPECT_EQ(S.getTotalCost(), UINT64_MAX - 1);
    EXPECT_TRUE(S.addCost(1));
    EXPECT_FALSE(S.addCost(1));
  }
}

TEST(StatisticsTest, Lease) {
  // Test the leased cells of the budget.
  //
  //   1.  Read the spent total while a cell holds a part.
  //   2.  Give a part back and withdraw.
  //   3.  Size a part by the peak number of threads.
  //   4.  Recall a part when a charge does not fit.
  //   5.  Reject only when no part is out.
  //   6.  Refund against the spent total.
  //   7.  Clear and expose the total.
  //   8.  Change the limit while a part is out.
  //   9.  Enroll two cells on one thread.
  //  10.  Take back a part of the calling thread.
  //  11.  Take no part while a thread waits for a recall.

  Stepper A, B;
  // Charges nothing on the cell until the flag is set.
  const auto Spin = [](Budget::Lease &Cell, const std::atomic<bool> &Flag) {
    while (!Flag) {
      EXPECT_TRUE(Cell.charge(0));
      std::this_thread::yield();
    }
  };

  // Another thread reads the spent total. A part that is given back is not
  // spent.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA;
    A.run([&] { Bud.enroll(LA); });
    EXPECT_EQ(LA.unused(), 100U);
    A.run([&] { EXPECT_TRUE(LA.charge(7)); });
    EXPECT_EQ(LA.unused(), 93U);
    EXPECT_EQ(S.getTotalCost(), 7U);
    A.run([&] { Bud.giveBack(LA); });
    EXPECT_FALSE(LA.holdsPart());
    EXPECT_EQ(S.getTotalCost(), 7U);
    A.run([&] { EXPECT_TRUE(LA.charge(1)); });
    EXPECT_EQ(LA.unused(), 92U);
    A.run([&] { Bud.withdraw(LA); });
    EXPECT_EQ(LA.budget(), nullptr);
    EXPECT_TRUE(S.addCost(92));
    EXPECT_FALSE(S.addCost(1));
  }

  // A second thread makes the parts smaller until the total is cleared.
  {
    Statistics S(1000);
    auto &Bud = S.getBudget();
    Budget::Lease LA, LB;
    A.run([&] { Bud.enroll(LA); });
    B.run([&] { Bud.enroll(LB); });
    EXPECT_FALSE(LB.holdsPart());
    A.run([&] { EXPECT_TRUE(LA.charge(0)); });
    EXPECT_GT(LA.unused(), 0U);
    EXPECT_LE(LA.unused(), 500U);
    B.run([&] { EXPECT_TRUE(LB.charge(0)); });
    EXPECT_GT(LB.unused(), 0U);
    EXPECT_LE(LA.unused() + LB.unused(), 1000U);
    B.run([&] { Bud.withdraw(LB); });
    A.run([&] {
      Bud.giveBack(LA);
      EXPECT_TRUE(LA.charge(0));
    });
    // The peak stays at two.
    EXPECT_LE(LA.unused(), 500U);
    A.run([&] { Bud.giveBack(LA); });
    S.clear();
    A.run([&] { EXPECT_TRUE(LA.charge(0)); });
    EXPECT_EQ(LA.unused(), 1000U);
    A.run([&] { Bud.withdraw(LA); });
  }

  // A charge of another thread needs the units that the cell holds.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA;
    std::atomic<bool> Done{false};
    bool Accepted = false;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(LA.charge(10));
    });
    B.start([&] {
      Accepted = S.addCost(90);
      Done = true;
    });
    A.run([&] { Spin(LA, Done); });
    B.wait();
    EXPECT_TRUE(Accepted);
    EXPECT_EQ(S.getTotalCost(), 100U);
    EXPECT_FALSE(S.addCost(1));
    A.run([&] { Bud.withdraw(LA); });
  }

  // A charge above the limit fails: at the limit, near the maximum total, and
  // after the limit goes below the spent total.
  {
    Statistics S(100);
    Budget::Lease LA;
    A.run([&] {
      S.getBudget().enroll(LA);
      EXPECT_TRUE(LA.charge(100));
      EXPECT_FALSE(LA.charge(1));
    });
    EXPECT_EQ(S.getTotalCost(), 100U);
    A.run([&] { S.getBudget().withdraw(LA); });

    Statistics Max;
    Budget::Lease LM;
    EXPECT_TRUE(Max.addCost(UINT64_MAX - 10));
    A.run([&] { Max.getBudget().enroll(LM); });
    EXPECT_EQ(LM.unused(), 10U);
    A.run([&] {
      EXPECT_TRUE(LM.charge(10));
      EXPECT_FALSE(LM.charge(1));
    });
    EXPECT_EQ(Max.getTotalCost(), UINT64_MAX);
    A.run([&] { Max.getBudget().withdraw(LM); });

    Statistics Low(100);
    Budget::Lease LL;
    A.run([&] {
      Low.getBudget().enroll(LL);
      EXPECT_TRUE(LL.charge(60));
    });
    Low.setCostLimit(50);
    A.run([&] { EXPECT_FALSE(LL.charge(0)); });
    EXPECT_EQ(Low.getTotalCost(), 60U);
    A.run([&] { Low.getBudget().withdraw(LL); });
  }

  // A refund is refused when it is not below the spent total.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(LA.charge(30));
    });
    EXPECT_FALSE(S.subCost(30));
    EXPECT_TRUE(S.subCost(29));
    EXPECT_EQ(S.getTotalCost(), 1U);
    A.run([&] { Bud.withdraw(LA); });
  }

  // After the total is exposed, no cell takes a part and no update is lost.
  {
    Statistics S;
    auto &Bud = S.getBudget();
    Budget::Lease LA, LB;
    std::atomic<bool> Done{false};
    std::atomic<bool> Exposed{false};
    std::atomic<bool> Charged{false};
    std::atomic_uint64_t Added{0};
    uint64_t Charges = 0;
    std::atomic_uint64_t *Total = nullptr;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(LA.charge(30));
    });
    B.start([&] {
      S.clear();
      Done = true;
    });
    A.run([&] { Spin(LA, Done); });
    B.wait();
    EXPECT_EQ(S.getTotalCost(), 0U);
    B.start([&] {
      Total = &S.getTotalCostRef();
      Exposed = true;
    });
    A.run([&] { Spin(LA, Exposed); });
    B.wait();
    EXPECT_FALSE(LA.holdsPart());
    A.run([&] { EXPECT_TRUE(LA.charge(5)); });
    EXPECT_EQ(Total->load(), 5U);
    EXPECT_FALSE(LA.holdsPart());
    // Each loop ends on the progress of the other, so the two overlap.
    B.start([&] {
      while (!Charged) {
        Total->fetch_add(1);
        ++Added;
      }
    });
    A.run([&] {
      const uint64_t Start = Added.load();
      while (Added.load() - Start < 100000U) {
        EXPECT_TRUE(LA.charge(1));
        ++Charges;
      }
      Charged = true;
    });
    B.wait();
    EXPECT_EQ(Total->load(), 5U + Charges + Added.load());
    S.clear();
    A.run([&] { EXPECT_TRUE(LA.charge(1)); });
    EXPECT_EQ(Total->load(), 1U);
    EXPECT_FALSE(LA.holdsPart());
    // A new cell and the return of a host function take no part.
    A.run([&] {
      Bud.enroll(LB);
      EXPECT_TRUE(Bud.enterHost(&LA, 0));
      Bud.leaveHost(&LA, true);
    });
    EXPECT_FALSE(LB.holdsPart());
    EXPECT_FALSE(LA.holdsPart());
    A.run([&] {
      Bud.withdraw(LB);
      Bud.withdraw(LA);
    });
  }

  // A lower limit applies at the next charge. A higher limit recalls nothing.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(LA.charge(10));
    });
    S.setCostLimit(200);
    A.run([&] { EXPECT_TRUE(LA.charge(1)); });
    EXPECT_EQ(LA.unused(), 89U);
    S.setCostLimit(50);
    A.run([&] {
      EXPECT_TRUE(LA.charge(39));
      EXPECT_FALSE(LA.charge(1));
    });
    EXPECT_EQ(S.getTotalCost(), 50U);
    S.setCostLimit(60);
    A.run([&] {
      EXPECT_TRUE(LA.charge(10));
      EXPECT_FALSE(LA.charge(1));
    });
    EXPECT_EQ(S.getTotalCost(), 60U);
    A.run([&] { Bud.withdraw(LA); });
  }

  // Two cells of one thread count as one thread, so the part is the whole
  // remainder.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA, LB;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(Bud.enterHost(&LA, 0));
      Bud.enroll(LB);
    });
    EXPECT_EQ(LB.unused(), 100U);
    A.run([&] {
      EXPECT_TRUE(LB.charge(10));
      Bud.withdraw(LB);
      Bud.leaveHost(&LA, true);
    });
    EXPECT_EQ(LA.unused(), 90U);
    A.run([&] { Bud.withdraw(LA); });
  }

  // The thread that holds a part charges, reads and clears the total.
  {
    Statistics S(100);
    auto &Bud = S.getBudget();
    Budget::Lease LA;
    A.run([&] {
      Bud.enroll(LA);
      EXPECT_TRUE(LA.charge(10));
    });
    A.run([&] { EXPECT_TRUE(S.addCost(5)); });
    EXPECT_FALSE(LA.holdsPart());
    EXPECT_EQ(S.getTotalCost(), 15U);
    A.run([&] {
      EXPECT_TRUE(LA.charge(1));
      EXPECT_EQ(S.getTotalCost(), 16U);
      S.clear();
    });
    EXPECT_FALSE(LA.holdsPart());
    EXPECT_EQ(S.getTotalCost(), 0U);
    A.run([&] { Bud.withdraw(LA); });
  }

  // The waiter needs the whole limit. No cell takes a part before it has it.
  {
    Statistics S(1000);
    auto &Bud = S.getBudget();
    Budget::Lease LA, LB, LC;
    Stepper C;
    std::atomic<bool> Done{false};
    bool Accepted = false;
    A.run([&] { Bud.enroll(LA); });
    B.run([&] { Bud.enroll(LB); });
    A.run([&] { EXPECT_TRUE(LA.charge(0)); });
    B.run([&] { EXPECT_TRUE(LB.charge(0)); });
    ASSERT_TRUE(LA.holdsPart());
    ASSERT_TRUE(LB.holdsPart());
    C.start([&] {
      Accepted = S.addCost(1000);
      Done = true;
    });
    // The first cell loses its part when the waiter asks for it.
    A.run([&] {
      while (LA.holdsPart()) {
        EXPECT_TRUE(LA.charge(0));
        std::this_thread::yield();
      }
      EXPECT_TRUE(Bud.enterHost(&LA, 0));
      Bud.leaveHost(&LA, true);
      Bud.enroll(LC);
    });
    EXPECT_FALSE(LA.holdsPart());
    EXPECT_FALSE(LC.holdsPart());
    EXPECT_FALSE(Done.load());
    A.run([&] {
      Bud.withdraw(LC);
      Bud.withdraw(LA);
    });
    B.run([&] { Spin(LB, Done); });
    C.wait();
    EXPECT_TRUE(Accepted);
    EXPECT_EQ(S.getTotalCost(), 1000U);
    B.run([&] { Bud.withdraw(LB); });
  }
}

TEST(StatisticsTest, LeaseHostCalls) {
  // Test the host call rules of a leased cell.
  //
  //   1.  Give the part back for a host call and take one after it.
  //   2.  Take no part while an outer host call is in progress.
  //   3.  Keep the count when the cost is refused.
  //   4.  Take no part after a failed host function.
  //   5.  Charge without a cell.
  //   6.  Drop a stale count at the next charge.
  //   7.  Give the part back although the cost fits beside it.

  Statistics S(100);
  auto &Bud = S.getBudget();
  Budget::Lease LA;
  Bud.enroll(LA);

  // The cost is charged without a part. The return takes the remainder.
  EXPECT_TRUE(Bud.enterHost(&LA, 10));
  EXPECT_FALSE(LA.holdsPart());
  EXPECT_TRUE(LA.inHost());
  EXPECT_EQ(S.getTotalCost(), 10U);
  Bud.leaveHost(&LA, true);
  EXPECT_FALSE(LA.inHost());
  EXPECT_EQ(LA.unused(), 90U);

  // The return of the inner call takes no part.
  EXPECT_TRUE(Bud.enterHost(&LA, 10));
  EXPECT_TRUE(Bud.enterHost(&LA, 5));
  Bud.leaveHost(&LA, true);
  EXPECT_FALSE(LA.holdsPart());
  EXPECT_TRUE(LA.inHost());
  Bud.leaveHost(&LA, true);
  EXPECT_EQ(LA.unused(), 75U);

  // A refused inner call has no return.
  EXPECT_TRUE(Bud.enterHost(&LA, 1));
  EXPECT_FALSE(Bud.enterHost(&LA, 1000));
  EXPECT_TRUE(Bud.enterHost(&LA, 1));
  Bud.leaveHost(&LA, true);
  EXPECT_FALSE(LA.holdsPart());
  Bud.leaveHost(&LA, true);
  EXPECT_EQ(LA.unused(), 73U);

  // The next charge takes the part after a failed host function.
  EXPECT_TRUE(Bud.enterHost(&LA, 1));
  Bud.leaveHost(&LA, false);
  EXPECT_FALSE(LA.holdsPart());
  EXPECT_FALSE(LA.inHost());
  EXPECT_TRUE(LA.charge(1));
  EXPECT_EQ(LA.unused(), 71U);

  // A host function without a Wasm caller has no cell.
  {
    Statistics Plain(10);
    EXPECT_TRUE(Plain.getBudget().enterHost(nullptr, 10));
    EXPECT_FALSE(Plain.getBudget().enterHost(nullptr, 1));
    Plain.getBudget().leaveHost(nullptr, true);
    EXPECT_EQ(Plain.getTotalCost(), 10U);
  }

  // A charge shows that no host call is in progress.
  EXPECT_TRUE(Bud.enterHost(&LA, 1));
  EXPECT_TRUE(LA.charge(1));
  EXPECT_FALSE(LA.inHost());
  EXPECT_EQ(LA.unused(), 69U);
  Bud.withdraw(LA);

  // The peak is two, so the cell holds a part of the remainder.
  {
    Statistics Two(1000);
    Budget::Lease LT, Other;
    Two.getBudget().enroll(LT);
    Stepper Second;
    Second.run([&] {
      Two.getBudget().enroll(Other);
      Two.getBudget().withdraw(Other);
    });
    Two.getBudget().giveBack(LT);
    EXPECT_TRUE(LT.charge(0));
    ASSERT_TRUE(LT.holdsPart());
    EXPECT_LE(LT.unused(), 500U);
    EXPECT_TRUE(Two.getBudget().enterHost(&LT, 10));
    EXPECT_FALSE(LT.holdsPart());
    EXPECT_EQ(Two.getTotalCost(), 10U);
    Two.getBudget().leaveHost(&LT, false);
    Two.getBudget().withdraw(LT);
  }
}

TEST(StatisticsTest, ChargeBackoff) {
  // Test the delay after a contested charge.
  //
  //   1.  Use immediate retries before the shorter delay.
  //   2.  Adapt the delay as writers join and leave.
  //   3.  Ignore ownership and exposure flags when counting writers.

  constexpr Budget::Backoff Policy{2, 1, 32};
  auto Remaining = Policy.retries();
  std::atomic_uint64_t Writers{2};

  // The first two collisions retry immediately and the third waits.
  EXPECT_EQ(Policy.delay(Remaining, Writers), 0U);
  EXPECT_EQ(Policy.delay(Remaining, Writers), 0U);
  EXPECT_EQ(Policy.delay(Remaining, Writers), Policy.Yields);

  // The countdown stays at zero as the number of writers changes.
  EXPECT_EQ(Policy.delay(Remaining, Writers), Budget::PairYields);
  Writers = 3;
  EXPECT_EQ(Policy.delay(Remaining, Writers), Budget::MaxYields);
  Writers = 1;
  EXPECT_EQ(Policy.delay(Remaining, Writers), Budget::PairYields);
  EXPECT_EQ(Remaining, 0U);

  // Only the low bits represent the writer count.
  Writers = ~Budget::WriterMask | 2U;
  EXPECT_EQ(Policy.delay(Remaining, Writers), Budget::PairYields);
  Writers = ~Budget::WriterMask | 3U;
  EXPECT_EQ(Policy.delay(Remaining, Writers), Budget::MaxYields);
}

TEST(StatisticsTest, InstructionCounter) {
  Statistics S;
  EXPECT_EQ(S.getInstrCount(), UINT64_C(0));
  S.incInstrCount();
  S.incInstrCount();
  S.incInstrCount();
  EXPECT_EQ(S.getInstrCount(), UINT64_C(3));
}

TEST(StatisticsTest, CostTable) {
  // Test the cost table.
  //
  //   1.  Default cost table charges one per instr.
  //   2.  Custom cost table and sub instr cost.
  //   3.  Share only the read-only default table.
  //   4.  Pad a short custom table with zeros and retain it on clear.
  //   5.  Report unit costs until a table is set or handed out for writing.

  // Default cost table charges one per instr.
  {
    Statistics S;
    EXPECT_TRUE(S.addInstrCost(OpCode::Block));
    EXPECT_TRUE(S.addInstrCost(OpCode::Br));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(2));
    EXPECT_EQ(S.getInstrCount(), UINT64_C(0));
  }

  // Custom cost table and sub instr cost.
  {
    Statistics S;
    S.getCostTable()[static_cast<uint16_t>(OpCode::Block)] = 7;
    EXPECT_TRUE(S.addInstrCost(OpCode::Block));
    EXPECT_TRUE(S.addInstrCost(OpCode::Block));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(14));
    EXPECT_TRUE(S.subInstrCost(OpCode::Block));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(7));
    EXPECT_FALSE(S.subInstrCost(OpCode::Block));
    EXPECT_EQ(S.getTotalCost(), UINT64_C(7));
  }

  // A writable table belongs to a single statistics context.
  {
    Statistics A;
    const Statistics B;
    EXPECT_EQ(std::as_const(A).getCostTable().data(), B.getCostTable().data());
    A.getCostTable()[UINT16_MAX] = 9;
    EXPECT_EQ(std::as_const(A).getCostTable()[UINT16_MAX], 9U);
    EXPECT_EQ(B.getCostTable()[UINT16_MAX], 1U);
  }

  // A short table supplies zero for unlisted instructions.
  {
    const std::array<uint64_t, 1> Costs{7};
    Statistics S(Costs, 7);
    EXPECT_TRUE(S.addInstrCost(OpCode::Unreachable));
    EXPECT_TRUE(S.addInstrCost(OpCode::Nop));
    EXPECT_EQ(S.getTotalCost(), 7U);
    S.clear();
    EXPECT_TRUE(S.addInstrCost(OpCode::Unreachable));
    EXPECT_EQ(S.getTotalCost(), 7U);
    S.setCostTable({});
    EXPECT_EQ(S.getCostTable().size(), UINT16_MAX + 1U);
    EXPECT_EQ(S.getCostTable()[0], 0U);
  }

  // A read keeps unit costs. A write access or a new table ends them.
  {
    Statistics Read;
    EXPECT_TRUE(Read.getBudget().hasUnitCosts());
    EXPECT_EQ(std::as_const(Read).getCostTable()[0], 1U);
    Read.clear();
    EXPECT_TRUE(Read.getBudget().hasUnitCosts());
    Statistics Written;
    Written.getCostTable()[0] = 1;
    EXPECT_FALSE(Written.getBudget().hasUnitCosts());
    const std::vector<uint64_t> Ones(UINT16_MAX + 1U, 1);
    Statistics Set;
    Set.setCostTable(Ones);
    EXPECT_FALSE(Set.getBudget().hasUnitCosts());
  }
}

TEST(StatisticsTest, ClearResetsCountersNotLimit) {
  Statistics S(1000);
  S.incInstrCount();
  EXPECT_TRUE(S.addCost(50));
  const auto Snapshot = S.getSnapshot();
  S.clear();
  EXPECT_EQ(Snapshot.InstrCount, 1U);
  EXPECT_EQ(Snapshot.TotalCost, 50U);
  EXPECT_EQ(S.getInstrCount(), UINT64_C(0));
  EXPECT_EQ(S.getTotalCost(), UINT64_C(0));
  EXPECT_EQ(S.getCostLimit(), UINT64_C(1000));
}

} // namespace
