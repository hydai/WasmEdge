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
#include "common/enum_ast.hpp"
#include "common/errcode.h"
#include "common/span.h"
#include "common/spdlog.h"
#include "common/timer.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

namespace WasmEdge {
namespace Statistics {

class ExecutionBudget {
public:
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

  bool addInstrCost(OpCode Code) { return addCost(getCost(Code)); }
  bool subInstrCost(OpCode Code) { return subCost(getCost(Code)); }

  /// Getter for total gas cost.
  uint64_t getTotalCost() const {
    return CostSum.load(std::memory_order_relaxed);
  }
  std::atomic_uint64_t &getTotalCostRef() { return CostSum; }

  /// Getter and setter for cost limit.
  void setCostLimit(uint64_t Lim) { CostLimit = Lim; }
  uint64_t getCostLimit() const { return CostLimit; }

  /// Add cost and return false if the limit is exceeded.
  bool addCost(uint64_t Cost) {
    const auto Limit = CostLimit;
    uint64_t OldCostSum = CostSum.load(std::memory_order_relaxed);
    uint64_t NewCostSum;
    do {
      if (unlikely(OldCostSum > Limit || Cost > Limit - OldCostSum)) {
        return false;
      }
      NewCostSum = OldCostSum + Cost;
    } while (!CostSum.compare_exchange_weak(OldCostSum, NewCostSum,
                                            std::memory_order_relaxed));
    return true;
  }

  /// Return cost back.
  bool subCost(uint64_t Cost) {
    uint64_t OldCostSum = CostSum.load(std::memory_order_relaxed);
    uint64_t NewCostSum;
    do {
      if (unlikely(OldCostSum <= Cost)) {
        return false;
      }
      NewCostSum = OldCostSum - Cost;
    } while (!CostSum.compare_exchange_weak(OldCostSum, NewCostSum,
                                            std::memory_order_relaxed));
    return true;
  }

  void clear() noexcept { CostSum.store(0, std::memory_order_relaxed); }

private:
  uint64_t getCost(OpCode Code) const noexcept {
    return CostTab.empty() ? 1 : CostTab[static_cast<uint16_t>(Code)];
  }

  static constexpr size_t TableSize = UINT16_MAX + 1U;
  std::vector<uint64_t> CostTab;
  uint64_t CostLimit;
  std::atomic_uint64_t CostSum{0};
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
