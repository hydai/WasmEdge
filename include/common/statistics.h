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

#include <algorithm>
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

namespace Statistics {

class ExecutionBudget {
  friend class Executor::Executor;

  struct alignas(8) Counter {
    std::atomic_uint64_t Total{0};
    std::atomic_uint64_t State{0};
  };
  static_assert(std::is_standard_layout_v<Counter>);
  static_assert(offsetof(Counter, Total) == 0);
  static_assert(offsetof(Counter, State) == sizeof(uint64_t));

  /// State word of a cell without a part.
  static constexpr uint64_t Empty = 0;
  /// State word of a cell whose part another thread needs.
  static constexpr uint64_t Recalled = 1;
  /// Bytes between a word that one thread writes often and other data.
  static constexpr size_t Padding = 128;

public:
  /// State word of a cell that holds a part. Compiled code compares the state
  /// word with this value, so the value does not change.
  static constexpr uint64_t SoleWriter = (UINT64_C(1) << 63) | 1;

  explicit ExecutionBudget(uint64_t Limit) noexcept : CostLimit(Limit) {}

  /// The interpreter reads the table at each charge. Compiled code reads it
  /// when a call enters it, and code that already runs can keep the old costs.
  void setCostTable(Span<const uint64_t> Table) {
    // A thread that charges never finds a table below the full size.
    auto &Costs = CostTab.Costs;
    Costs.resize(std::max<size_t>(Table.size(), TableSize));
    std::fill(std::copy(Table.begin(), Table.end(), Costs.begin()), Costs.end(),
              0);
    CostTab.Live.store(Costs.data(), std::memory_order_release);
  }

  Span<const uint64_t> getCostTable() const noexcept {
    if (hasUnitCosts()) {
      // Never destroyed: compiled code can read it while the process exits.
      static const auto *const DefaultTable =
          new std::vector<uint64_t>(TableSize, 1);
      return *DefaultTable;
    }
    return CostTab.Costs;
  }

  /// Hand the table out for writing. The call makes the table, so the weights
  /// are no longer known to be one.
  Span<uint64_t> getCostTable() noexcept {
    if (hasUnitCosts()) {
      CostTab.Costs.resize(TableSize, 1);
      CostTab.Live.store(CostTab.Costs.data(), std::memory_order_release);
    }
    return CostTab.Costs;
  }

  /// Every weight is one until a table is set or handed out for writing.
  bool hasUnitCosts() const noexcept {
    return CostTab.Live.load(std::memory_order_acquire) == nullptr;
  }

  bool addInstrCost(OpCode Code) { return addCost(getCost(Code)); }
  bool subInstrCost(OpCode Code) { return subCost(getCost(Code)); }

  /// Getter for total gas cost. Units that a cell holds and has not used are
  /// not in it.
  uint64_t getTotalCost() const {
    Guard Hold(*this);
    return Gas.load(std::memory_order_relaxed) - unusedParts();
  }

  /// The holder of the reference writes the total without the lock. From this
  /// call on, also after clear(), no cell takes a part and each charge takes
  /// the lock. The call waits for the parts of other threads.
  std::atomic_uint64_t &getTotalCostRef() {
    Guard Hold(*this);
    TotalExposed = true;
    recallAll();
    return Gas;
  }

  /// Getter and setter for cost limit. A new limit applies at the next charge
  /// that reaches the ledger. Parts stay within a higher limit.
  void setCostLimit(uint64_t Lim) {
    Guard Hold(*this);
    if (Lim < CostLimit.load(std::memory_order_relaxed)) {
      markRecalled();
    }
    CostLimit.store(Lim, std::memory_order_relaxed);
  }
  uint64_t getCostLimit() const {
    return CostLimit.load(std::memory_order_relaxed);
  }

  /// Add cost and return false if the limit is exceeded.
  bool addCost(uint64_t Cost) { return settle(nullptr, Cost, false); }

  /// Return cost back.
  bool subCost(uint64_t Cost) {
    Guard Hold(*this);
    const uint64_t Unused = unusedParts();
    uint64_t Claimed = Gas.load(std::memory_order_relaxed);
    do {
      if (unlikely(Claimed - Unused <= Cost)) {
        return false;
      }
    } while (!Gas.compare_exchange_weak(Claimed, Claimed - Cost,
                                        std::memory_order_relaxed));
    return true;
  }

  /// Cells keep their parts, so the call does not wait for another thread.
  void clear() noexcept {
    Guard Hold(*this);
    Gas.store(unusedParts(), std::memory_order_relaxed);
    Peak = Threads;
  }

  /// Private gas counter of one thread. It holds a part of the budget while
  /// the thread runs Wasm.
  class Lease {
  public:
    Lease() noexcept = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;

    /// Charge on the owner thread while it runs Wasm on this enrolled cell.
    /// Always inline: the interpreter calls it at each instruction.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((always_inline))
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool charge(uint64_t Cost) noexcept {
      const uint64_t Total = Slot.Count.Total.load(std::memory_order_relaxed);
      if (likely(Slot.Count.State.load(std::memory_order_relaxed) ==
                     SoleWriter &&
                 Cost <= UINT64_MAX - Total)) {
        Slot.Count.Total.store(Total + Cost, std::memory_order_relaxed);
        return true;
      }
      return Owner->settle(this, Cost, true);
    }

    /// The budget of an enrolled cell, else null.
    ExecutionBudget *budget() const noexcept { return Owner; }
    bool holdsPart() const noexcept {
      return Slot.Count.State.load(std::memory_order_relaxed) != Empty;
    }
    uint64_t unused() const noexcept {
      return holdsPart()
                 ? UINT64_MAX - Slot.Count.Total.load(std::memory_order_relaxed)
                 : 0;
    }
    /// Compiled code charges on this word. The state word follows it.
    std::atomic_uint64_t *counter() noexcept { return &Slot.Count.Total; }

  private:
    friend class ExecutionBudget;
    /// The owner writes the counter at each charge. The padding keeps the
    /// words that other threads read off its cache line.
    struct Isolated {
      char Front[Padding];
      Counter Count;
      char Back[Padding];
    };
    ExecutionBudget *Owner = nullptr;
    Lease *Next = nullptr;
    Lease *Prev = nullptr;
    std::thread::id Thread;
    // The total is UINT64_MAX minus the unused units. Only ledger code that
    // holds the lock writes the state word.
    Isolated Slot;
  };

  /// Register a cell of the calling thread and give it a part.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  void enroll(Lease &Cell) noexcept {
    const auto Self = std::this_thread::get_id();
    Guard Hold(*this);
    // A thread counts once. With a second thread, the first one takes a
    // smaller part at its next charge.
    if (!hasCellOf(Self) && ++Threads > Peak) {
      if (Peak == 1) {
        markRecalled();
      }
      Peak = Threads;
    }
    Cell.Owner = this;
    Cell.Thread = Self;
    Cell.Slot.Count.Total.store(UINT64_MAX, std::memory_order_relaxed);
    Cell.Slot.Count.State.store(Empty, std::memory_order_relaxed);
    Cell.Prev = nullptr;
    Cell.Next = Cells;
    if (Cells) {
      Cells->Prev = &Cell;
    }
    Cells = &Cell;
    if (mayGrant()) {
      grant(Cell, 0);
    }
  }

  /// Take the part of a cell back and remove the cell. The owner thread calls
  /// it.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  void withdraw(Lease &Cell) noexcept {
    Guard Hold(*this);
    takeBack(Cell);
    unlink(Cell);
  }

  /// Take the part of a cell back. The owner thread calls it while it runs
  /// Wasm on the cell, before it blocks or reports a failure.
  void giveBack(Lease &Cell) noexcept {
    if (Cell.holdsPart()) {
      Guard Hold(*this);
      takeBack(Cell);
    }
  }

  /// Charge the cost of a host function and remove the cell of its caller, if
  /// any. A host function can go on in another thread, so a thread has no cell
  /// while one runs. A refused cost keeps the cell.
  bool enterHost(Lease *Cell, uint64_t Cost) noexcept {
    return settle(Cell, Cost, false);
  }

private:
  /// Holds the ledger lock. A holder does not log, allocate, wait or call
  /// back.
  class Guard {
  public:
    explicit Guard(const ExecutionBudget &B) noexcept : Budget(B) {
      Budget.lock();
    }
    Guard(const Guard &) = delete;
    Guard &operator=(const Guard &) = delete;
    ~Guard() noexcept { Budget.unlock(); }

  private:
    const ExecutionBudget &Budget;
  };

  void lock() const noexcept {
    while (Lock.exchange(1, std::memory_order_acquire) != 0) {
      std::this_thread::yield();
    }
  }
  void unlock() const noexcept { Lock.store(0, std::memory_order_release); }

  /// No part goes out while a thread waits for a recall or after the total is
  /// exposed. The lock is held.
  bool mayGrant() const noexcept { return !TotalExposed && Waiters == 0; }

  bool hasCellOf(std::thread::id Thread) const noexcept {
    for (const auto *Cell = Cells; Cell; Cell = Cell->Next) {
      if (Cell->Thread == Thread) {
        return true;
      }
    }
    return false;
  }

  /// Remove a cell that holds no part. The lock is held, and the thread of the
  /// cell calls it.
  void unlink(Lease &Cell) noexcept {
    if (Cell.Prev) {
      Cell.Prev->Next = Cell.Next;
    } else {
      Cells = Cell.Next;
    }
    if (Cell.Next) {
      Cell.Next->Prev = Cell.Prev;
    }
    Cell.Owner = nullptr;
    if (!hasCellOf(Cell.Thread)) {
      --Threads;
    }
  }

  /// Unused units of every cell that holds a part. The lock is held.
  uint64_t unusedParts() const noexcept {
    uint64_t Sum = 0;
    for (const auto *Cell = Cells; Cell; Cell = Cell->Next) {
      Sum += Cell->unused();
    }
    return Sum;
  }

  /// Give an empty cell a part of the remainder. The lock is held. A part is
  /// at most half of the remainder, so the next thread gets one without a
  /// recall. Threads that share the budget take none below 64 such charges.
  void grant(Lease &Cell, uint64_t Cost) noexcept {
    const uint64_t Limit = CostLimit.load(std::memory_order_relaxed);
    const uint64_t Claimed = Gas.load(std::memory_order_relaxed);
    const uint64_t Remainder = Limit > Claimed ? Limit - Claimed : 0;
    const uint64_t Part = Remainder / (2 * std::max<uint64_t>(Peak, 1));
    if (Part == 0 || (Peak > 1 && Part / 64 < (Cost ? Cost : 1))) {
      return;
    }
    Gas.fetch_add(Part, std::memory_order_relaxed);
    Cell.Slot.Count.Total.store(UINT64_MAX - Part, std::memory_order_relaxed);
    Cell.Slot.Count.State.store(SoleWriter, std::memory_order_relaxed);
    Holders.fetch_add(1, std::memory_order_relaxed);
  }

  /// Take the part of a cell back. The lock is held. Only the thread of the
  /// cell calls it: another thread cannot know that no charge is in progress.
  void takeBack(Lease &Cell) noexcept {
    if (!Cell.holdsPart()) {
      return;
    }
    Gas.fetch_sub(Cell.unused(), std::memory_order_relaxed);
    Cell.Slot.Count.Total.store(UINT64_MAX, std::memory_order_relaxed);
    Cell.Slot.Count.State.store(Empty, std::memory_order_relaxed);
    Holders.fetch_sub(1, std::memory_order_release);
  }

  /// Take back the parts of the calling thread, so that no thread waits for
  /// itself. The lock is held. Not inline: a caller that changes its thread
  /// must not keep the identifier of the old one.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  bool takeBackOwn() noexcept {
    const auto Self = std::this_thread::get_id();
    bool Found = false;
    for (auto *Cell = Cells; Cell; Cell = Cell->Next) {
      if (Cell->Thread == Self && Cell->holdsPart()) {
        takeBack(*Cell);
        Found = true;
      }
    }
    return Found;
  }

  /// Ask each holder for its part at its next charge. The lock is held.
  void markRecalled() noexcept {
    for (auto *Cell = Cells; Cell; Cell = Cell->Next) {
      if (Cell->Slot.Count.State.load(std::memory_order_relaxed) ==
          SoleWriter) {
        Cell->Slot.Count.State.store(Recalled, std::memory_order_relaxed);
      }
    }
  }

  /// Ask for every part and wait without the lock until no cell holds one.
  /// The lock is held on entry and on return. A holder that is blocked, for
  /// example in a log write, delays the caller until it runs again.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  void recall() noexcept {
    ++Waiters;
    markRecalled();
    unlock();
    while (Holders.load(std::memory_order_acquire) != 0) {
      std::this_thread::yield();
    }
    lock();
    --Waiters;
  }

  /// Take every part back. The lock is held on entry and on return. Only the
  /// mutable reference to the total needs it.
  void recallAll() noexcept {
    takeBackOwn();
    while (Holders.load(std::memory_order_relaxed) != 0) {
      recall();
    }
  }

  /// The slow path of a charge. The cell gives its part back. With Renew it
  /// takes a new one, else an accepted cost removes it. Only a ledger with no
  /// part out refuses a cost.
#if defined(__GNUC__) || defined(__clang__)
  __attribute__((noinline))
#elif defined(_MSC_VER)
  __declspec(noinline)
#endif
  bool settle(Lease *Cell, uint64_t Cost, bool Renew) noexcept {
    lock();
    if (Cell) {
      takeBack(*Cell);
    }
    // The holder of the mutable reference writes without the lock, so the
    // charge is a compare-and-exchange loop.
    while (
        !chargeShared(Gas, CostLimit.load(std::memory_order_relaxed), Cost)) {
      if (takeBackOwn()) {
        continue;
      }
      if (Holders.load(std::memory_order_relaxed) == 0) {
        unlock();
        return false;
      }
      recall();
    }
    if (Cell) {
      if (!Renew) {
        unlink(*Cell);
      } else if (mayGrant()) {
        grant(*Cell, Cost);
      }
    }
    unlock();
    return true;
  }

  static bool fits(uint64_t Total, uint64_t Cost, uint64_t Limit) noexcept {
    return Total <= Limit && Cost <= Limit - Total;
  }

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
    const auto *Table = CostTab.Live.load(std::memory_order_acquire);
    return Table ? Table[static_cast<uint16_t>(Code)] : 1;
  }

  static constexpr size_t TableSize = UINT16_MAX + 1U;
  /// The interpreter reads the table at each charge. The padding keeps the
  /// words that a slow path writes off its cache line.
  struct PaddedTable {
    std::vector<uint64_t> Costs;
    /// The table that a charge reads. Null while every weight is one.
    std::atomic<const uint64_t *> Live{nullptr};
    char Apart[Padding];
  };
  PaddedTable CostTab;
  std::atomic_uint64_t CostLimit;
  mutable std::atomic_uint32_t Lock{0};
  /// Number of cells that hold a part.
  std::atomic_uint32_t Holders{0};
  /// The lock guards the fields from here to TotalExposed.
  Lease *Cells = nullptr;
  /// Threads with a cell, and the highest number since the last clear.
  uint32_t Threads = 0;
  uint32_t Peak = 0;
  /// Threads that wait for a recall.
  uint32_t Waiters = 0;
  /// A mutable reference to the total is out.
  bool TotalExposed = false;
  /// Claimed units: the spent units and the unused units of every cell.
  std::atomic_uint64_t Gas{0};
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
