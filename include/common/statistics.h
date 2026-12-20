// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/common/statistics.h - Executor statistics definition -----===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the statistics class of runtime.
///
//===----------------------------------------------------------------------===//
#pragma once

#include "common/configure.h"
#include "common/defines.h"
#include "common/enum_ast.hpp"
#include "common/errcode.h"
#include "common/span.h"
#include "common/spdlog.h"
#include "common/timer.h"

#if WASMEDGE_OS_MACOS && defined(__aarch64__)
#include <arm_acle.h>
#endif

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>

namespace WasmEdge {
namespace Executor {
class Executor;
} // namespace Executor

namespace LLVM {
class Compiler;
} // namespace LLVM

namespace Statistics {

class ExecutionBudget {
  friend class Executor::Executor;
  friend class LLVM::Compiler;
  static constexpr uint64_t Exposed = UINT64_C(1) << 62;

public:
  static constexpr uint64_t Exclusive = UINT64_C(1) << 63;
  static constexpr uint64_t SoleWriter = Exclusive | 1;
  static constexpr uint64_t WriterMask = ~(Exclusive | Exposed);
  static constexpr uint32_t PairYields = 6144;
  static constexpr uint32_t MaxYields = 8192;

  struct Backoff {
    uint32_t Immediate;
    uint32_t Delayed;
    uint32_t Yields;

    constexpr uint32_t retries() const noexcept { return Immediate + Delayed; }

    uint32_t delay(uint32_t &Remaining,
                   const std::atomic_uint64_t &Writers) const noexcept {
      if (Remaining) {
        return --Remaining < Delayed ? Yields : 0;
      }
      const auto Count = Writers.load(std::memory_order_relaxed) & WriterMask;
      return Count <= 2 ? PairYields : MaxYields;
    }
  };

#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  static constexpr Backoff InterpreterBackoff{4, 4, 4096};
  static constexpr Backoff CompiledBackoff{2, 2, 2048};
#else
  static constexpr Backoff InterpreterBackoff{};
  static constexpr Backoff CompiledBackoff{};
#endif

  explicit ExecutionBudget(uint64_t Limit) noexcept : CostLimit(Limit) {}

  void setCostTable(Span<const uint64_t> Table) {
    CostTab.assign(Table.begin(), Table.end());
    if (CostTab.size() < TableSize) {
      CostTab.resize(TableSize, 0);
    }
  }

  Span<const uint64_t> getCostTable() const noexcept {
    if (CostTab.empty()) {
      static const std::vector<uint64_t> DefaultTable(TableSize, 1);
      return DefaultTable;
    }
    return CostTab;
  }

  Span<uint64_t> getCostTable() noexcept {
    if (CostTab.empty()) {
      CostTab.resize(TableSize, 1);
    }
    return CostTab;
  }

  /// Every weight is one until a table is set or handed out for writing.
  bool hasUnitCosts() const noexcept { return CostTab.empty(); }

  bool addInstrCost(OpCode Code) { return addCost(getCost(Code)); }
  bool subInstrCost(OpCode Code) { return subCost(getCost(Code)); }

  /// Getter for total gas cost.
  uint64_t getTotalCost() const {
    return Gas.Total.load(std::memory_order_relaxed);
  }
  std::atomic_uint64_t &getTotalCostRef() {
    if (Gas.Writers.fetch_or(Exposed, std::memory_order_acquire) & Exclusive) {
      waitForHandoff();
    }
    return Gas.Total;
  }

  /// Getter and setter for cost limit.
  void setCostLimit(uint64_t Lim) { CostLimit = Lim; }
  uint64_t getCostLimit() const { return CostLimit; }

  /// Add cost and return false if the limit is exceeded.
  bool addCost(uint64_t Cost) {
    Writer Access(this);
    return charge(Cost);
  }

  /// Return cost back.
  bool subCost(uint64_t Cost) {
    Writer Access(this);
    uint64_t OldCostSum = Gas.Total.load(std::memory_order_relaxed);
    uint64_t NewCostSum;
    do {
      if (unlikely(OldCostSum <= Cost)) {
        return false;
      }
      NewCostSum = OldCostSum - Cost;
    } while (!Gas.Total.compare_exchange_weak(OldCostSum, NewCostSum,
                                              std::memory_order_relaxed));
    return true;
  }

  void clear() noexcept {
    Writer Access(this);
    Gas.Total.store(0, std::memory_order_relaxed);
  }

private:
  struct alignas(8) Counter {
    std::atomic_uint64_t Total{0};
    std::atomic_uint64_t Writers{0};
  };
  static_assert(std::is_standard_layout_v<Counter>);
  static_assert(offsetof(Counter, Total) == 0);
  static_assert(offsetof(Counter, Writers) == sizeof(uint64_t));

  void waitForHandoff() const noexcept {
    while (Gas.Writers.load(std::memory_order_acquire) & Exclusive) {
      std::this_thread::yield();
    }
  }

  bool releaseExclusive() noexcept {
    if (Gas.Writers.load(std::memory_order_relaxed) & Exclusive) {
      Gas.Writers.fetch_and(~Exclusive, std::memory_order_release);
      return true;
    }
    return false;
  }

  void tryResumeExclusive() noexcept {
    uint64_t Single = 1;
    Gas.Writers.compare_exchange_strong(Single, SoleWriter,
                                        std::memory_order_acquire);
  }

  class Writer {
  public:
    explicit Writer(ExecutionBudget *B, bool CanOwn = false) noexcept
        : Budget(B) {
      if (!Budget) {
        return;
      }
      auto &Writers = Budget->Gas.Writers;
      uint64_t Idle = 0;
      if (CanOwn && Writers.compare_exchange_strong(
                        Idle, SoleWriter, std::memory_order_acquire)) {
        return;
      }
      if (Writers.fetch_add(1, std::memory_order_acquire) & Exclusive) {
        Budget->waitForHandoff();
      }
    }

    Writer(const Writer &) = delete;
    Writer &operator=(const Writer &) = delete;

    ~Writer() noexcept {
      if (Budget) {
        auto &Writers = Budget->Gas.Writers;
        const auto Owner = Writers.load(std::memory_order_relaxed) & Exclusive;
        Writers.fetch_sub(Owner + 1, std::memory_order_release);
      }
    }

  private:
    ExecutionBudget *const Budget;
  };

  static bool fits(uint64_t Total, uint64_t Cost, uint64_t Limit) noexcept {
    return Total <= Limit && Cost <= Limit - Total;
  }

#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  [[gnu::always_inline]] bool charge(uint64_t Cost,
                                     uint32_t *Retries = nullptr) noexcept {
    return chargeCounter<InterpreterBackoff>(&Gas, CostLimit, Cost, Retries) !=
           0;
  }

  template <const Backoff &Policy>
  [[gnu::always_inline]] static uint32_t
  chargeCounter(Counter *Shared, uint64_t Limit, uint64_t Cost,
                uint32_t *Retries) noexcept {
    auto &Sum = Shared->Total;
    uint64_t Total = Sum.load(std::memory_order_relaxed);
    if (unlikely(!fits(Total, Cost, Limit))) {
      return 0;
    }
    if (likely(Sum.compare_exchange_strong(Total, Total + Cost,
                                           std::memory_order_relaxed))) {
      return 1;
    }
    return retryCharge<Policy>(*Shared, Limit, Cost, Retries);
  }

  template <const Backoff &Policy>
  [[gnu::cold, gnu::noinline]] static bool
  retryCharge(Counter &Shared, uint64_t Limit, uint64_t Cost,
              uint32_t *Retries) noexcept {
    const uint32_t Delay =
        Retries ? Policy.delay(*Retries, Shared.Writers) : 4096;
    if (Delay) {
      waitForRetry(Delay);
    }
    return chargeShared(Shared.Total, Limit, Cost);
  }

  [[gnu::noinline, gnu::aligned(16)]] static void
  waitForRetry(uint32_t Delay) noexcept {
    for (uint32_t I = 0; I < Delay; ++I) {
      __yield();
    }
  }
#else
  bool charge(uint64_t Cost, uint32_t * = nullptr) noexcept {
    return chargeShared(Gas.Total, CostLimit, Cost);
  }
#endif

  static bool chargeShared(std::atomic_uint64_t &Sum, uint64_t Limit,
                           uint64_t Cost) noexcept {
    uint64_t Total = Sum.load(std::memory_order_relaxed);
    do {
      if (unlikely(!fits(Total, Cost, Limit))) {
        return false;
      }
    } while (!Sum.compare_exchange_weak(Total, Total + Cost,
                                        std::memory_order_relaxed));
    return true;
  }

  uint64_t getCost(OpCode Code) const noexcept {
    return CostTab.empty() ? 1 : CostTab[static_cast<uint16_t>(Code)];
  }

  static constexpr size_t TableSize = UINT16_MAX + 1U;
  std::vector<uint64_t> CostTab;
  uint64_t CostLimit;
  Counter Gas;
};

class Statistics {
public:
  Statistics(uint64_t Lim = UINT64_MAX) : Budget(Lim) {}
  Statistics(Span<const uint64_t> Tab, uint64_t Lim = UINT64_MAX)
      : Budget(Lim) {
    Budget.setCostTable(Tab);
  }

  /// Increment the instruction counter.
  void incInstrCount() { InstrCnt.fetch_add(1, std::memory_order_relaxed); }

  /// Getter for instruction counter.
  uint64_t getInstrCount() const {
    return InstrCnt.load(std::memory_order_relaxed);
  }
  std::atomic_uint64_t &getInstrCountRef() { return InstrCnt; }

  /// Getter for instructions per second.
  double getInstrPerSecond() const {
    return static_cast<double>(getInstrCount()) /
           std::chrono::duration<double>(getWasmExecTime()).count();
  }

  ExecutionBudget &getBudget() noexcept { return Budget; }
  void setCostTable(Span<const uint64_t> Table) { Budget.setCostTable(Table); }
  Span<const uint64_t> getCostTable() const noexcept {
    return Budget.getCostTable();
  }
  Span<uint64_t> getCostTable() noexcept { return Budget.getCostTable(); }
  bool addInstrCost(OpCode Code) { return Budget.addInstrCost(Code); }
  bool subInstrCost(OpCode Code) { return Budget.subInstrCost(Code); }
  bool addCost(uint64_t Cost) { return Budget.addCost(Cost); }
  bool subCost(uint64_t Cost) { return Budget.subCost(Cost); }
  uint64_t getTotalCost() const { return Budget.getTotalCost(); }
  std::atomic_uint64_t &getTotalCostRef() { return Budget.getTotalCostRef(); }
  void setCostLimit(uint64_t Lim) { Budget.setCostLimit(Lim); }
  uint64_t getCostLimit() const { return Budget.getCostLimit(); }

  void clear() noexcept {
    TimeRecorder.reset();
    InstrCnt.store(0, std::memory_order_relaxed);
    Budget.clear();
  }

  /// Start recording wasm time.
  void startRecordWasm() noexcept {
    TimeRecorder.startRecord(Timer::TimerTag::Wasm);
  }

  /// Stop recording wasm time.
  void stopRecordWasm() noexcept {
    TimeRecorder.stopRecord(Timer::TimerTag::Wasm);
  }

  /// Start recording host function time.
  void startRecordHost() noexcept {
    TimeRecorder.startRecord(Timer::TimerTag::HostFunc);
  }

  /// Stop recording host function time.
  void stopRecordHost() noexcept {
    TimeRecorder.stopRecord(Timer::TimerTag::HostFunc);
  }

  /// Getter for execution time.
  Timer::Timer::Clock::duration getWasmExecTime() const noexcept {
    return TimeRecorder.getRecord(Timer::TimerTag::Wasm);
  }
  Timer::Timer::Clock::duration getHostFuncExecTime() const noexcept {
    return TimeRecorder.getRecord(Timer::TimerTag::HostFunc);
  }
  Timer::Timer::Clock::duration getTotalExecTime() const noexcept {
    return TimeRecorder.getRecord(Timer::TimerTag::Wasm) +
           TimeRecorder.getRecord(Timer::TimerTag::HostFunc);
  }

  struct Snapshot {
    uint64_t InstrCount;
    uint64_t TotalCost;
    uint64_t WasmTimeNs;
    uint64_t HostTimeNs;

    uint64_t getTotalTimeNs() const noexcept { return WasmTimeNs + HostTimeNs; }
  };

  Snapshot getSnapshot() const noexcept {
    const auto Nano = [](auto Duration) {
      return static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(Duration)
              .count());
    };
    return {getInstrCount(), getTotalCost(), Nano(getWasmExecTime()),
            Nano(getHostFuncExecTime())};
  }

  void dumpToLog(const Configure &Conf) const noexcept {
    using namespace std::literals;
    const auto &Options = Conf.getStatisticsConfigure();
    const bool Time = Options.isTimeMeasuring();
    const bool Count = Options.isInstructionCounting();
    const bool Cost = Options.isCostMeasuring();
    if (!Time && !Count && !Cost) {
      return;
    }
    const auto Data = getSnapshot();
    spdlog::info("====================  Statistics  ===================="sv);
    if (Time) {
      spdlog::info(" Total execution time: {} ns"sv, Data.getTotalTimeNs());
      spdlog::info(" Wasm instructions execution time: {} ns"sv,
                   Data.WasmTimeNs);
      spdlog::info(" Host functions execution time: {} ns"sv, Data.HostTimeNs);
    }
    if (Count) {
      spdlog::info(" Executed wasm instructions count: {}"sv, Data.InstrCount);
    }
    if (Cost) {
      spdlog::info(" Gas costs: {}"sv, Data.TotalCost);
    }
    if (Count && Time) {
      const double Seconds = static_cast<double>(Data.WasmTimeNs) / 1.0e9;
      const double IPS =
          Seconds > 0 ? static_cast<double>(Data.InstrCount) / Seconds : 0;
      if (Seconds > 0 && IPS < static_cast<double>(UINT64_MAX)) {
        spdlog::info(" Instructions per second: {}"sv,
                     static_cast<uint64_t>(IPS));
      } else {
        spdlog::info(" Instructions per second: N/A"sv);
      }
    }
    spdlog::info("=======================   End   ======================"sv);
  }

private:
  ExecutionBudget Budget;
  std::atomic_uint64_t InstrCnt{0};
  Timer::Timer TimeRecorder;
};

} // namespace Statistics
} // namespace WasmEdge
