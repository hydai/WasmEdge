// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "common/statistics.h"
#include "common/configure.h"
#include "common/enum_ast.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <gtest/gtest.h>
#include <thread>
#include <utility>
#include <vector>

namespace {
using WasmEdge::OpCode;
using WasmEdge::Statistics::Statistics;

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

TEST(StatisticsTest, ChargeBackoff) {
  // Test the delay after a contested charge.
  //
  //   1.  Use immediate retries before the shorter delay.
  //   2.  Adapt the delay as writers join and leave.
  //   3.  Ignore ownership and exposure flags when counting writers.

  using Budget = WasmEdge::Statistics::ExecutionBudget;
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
