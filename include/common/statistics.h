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

  struct alignas(8) Counter {
    std::atomic_uint64_t Total{0};
    std::atomic_uint64_t Writers{0};
  };
  static_assert(std::is_standard_layout_v<Counter>);
  static_assert(offsetof(Counter, Total) == 0);
  static_assert(offsetof(Counter, Writers) == sizeof(uint64_t));

  /// State word of a cell without a part.
  static constexpr uint64_t Empty = 0;
  /// State word of a cell whose part another thread needs.
  static constexpr uint64_t Recalled = 1;
  /// Bytes between a word that one thread writes often and other data.
  static constexpr size_t Padding = 128;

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
    CostTab.Costs.assign(Table.begin(), Table.end());
    if (CostTab.Costs.size() < TableSize) {
      CostTab.Costs.resize(TableSize, 0);
    }
  }

  Span<const uint64_t> getCostTable() const noexcept {
    if (CostTab.Costs.empty()) {
      static const std::vector<uint64_t> DefaultTable(TableSize, 1);
      return DefaultTable;
    }
    return CostTab.Costs;
  }

  Span<uint64_t> getCostTable() noexcept {
    if (CostTab.Costs.empty()) {
      CostTab.Costs.resize(TableSize, 1);
    }
    return CostTab.Costs;
  }

  /// Every weight is one until a table is set or handed out for writing.
  bool hasUnitCosts() const noexcept { return CostTab.Costs.empty(); }

  bool addInstrCost(OpCode Code) { return addCost(getCost(Code)); }
  bool subInstrCost(OpCode Code) { return subCost(getCost(Code)); }

  /// Getter for total gas cost. Units that a cell holds and has not used are
  /// not in it.
  uint64_t getTotalCost() const {
    Guard Hold(*this);
    return Gas.Total.load(std::memory_order_relaxed) - unusedParts();
  }

  /// The holder of the reference writes the total without the lock, so no
  /// cell takes a part after this call.
  std::atomic_uint64_t &getTotalCostRef() {
    if (Gas.Writers.fetch_or(Exposed, std::memory_order_acquire) & Exclusive) {
      waitForHandoff();
    }
    Guard Hold(*this);
    TotalExposed = true;
    recallAll();
    return Gas.Total;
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
  bool addCost(uint64_t Cost) {
    Writer Access(this);
    return settle(nullptr, Cost, false);
  }

  /// Return cost back.
  bool subCost(uint64_t Cost) {
    Writer Access(this);
    Guard Hold(*this);
    const uint64_t Unused = unusedParts();
    uint64_t Claimed = Gas.Total.load(std::memory_order_relaxed);
    do {
      if (unlikely(Claimed - Unused <= Cost)) {
        return false;
      }
    } while (!Gas.Total.compare_exchange_weak(Claimed, Claimed - Cost,
                                              std::memory_order_relaxed));
    return true;
  }

  void clear() noexcept {
    Writer Access(this);
    Guard Hold(*this);
    recallAll();
    Gas.Total.store(0, std::memory_order_relaxed);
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
      if (likely(Slot.Count.Writers.load(std::memory_order_relaxed) ==
                     SoleWriter &&
                 Cost <= UINT64_MAX - Total)) {
        Slot.Count.Total.store(Total + Cost, std::memory_order_relaxed);
        return true;
      }
      // A charge shows that no host call is in progress below the cell.
      HostCalls = 0;
      return Owner->settle(this, Cost, true);
    }

    /// The budget of an enrolled cell, else null.
    ExecutionBudget *budget() const noexcept { return Owner; }
    bool holdsPart() const noexcept {
      return Slot.Count.Writers.load(std::memory_order_relaxed) != Empty;
    }
    uint64_t unused() const noexcept {
      return holdsPart()
                 ? UINT64_MAX - Slot.Count.Total.load(std::memory_order_relaxed)
                 : 0;
    }
    /// A host call is in progress below this cell.
    bool inHost() const noexcept { return HostCalls != 0; }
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
    uint32_t HostCalls = 0;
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
    // A thread counts once. A second thread ends the whole-remainder parts.
    if (!hasCellOf(Self) && ++Threads > Peak) {
      if (Peak == 1) {
        markRecalled();
      }
      Peak = Threads;
    }
    Cell.Owner = this;
    Cell.Thread = Self;
    Cell.HostCalls = 0;
    Cell.Slot.Count.Total.store(UINT64_MAX, std::memory_order_relaxed);
    Cell.Slot.Count.Writers.store(Empty, std::memory_order_relaxed);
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
    if (Cell.Prev) {
      Cell.Prev->Next = Cell.Next;
    } else {
      Cells = Cell.Next;
    }
    if (Cell.Next) {
      Cell.Next->Prev = Cell.Prev;
    }
    Cell.Owner = nullptr;
    Cell.HostCalls = 0;
    if (!hasCellOf(Cell.Thread)) {
      --Threads;
    }
  }

  /// Take the part of a cell back. The owner thread calls it while it runs
  /// Wasm on the cell, before it blocks or reports a failure.
  void giveBack(Lease &Cell) noexcept {
    Cell.HostCalls = 0;
    if (Cell.holdsPart()) {
      Guard Hold(*this);
      takeBack(Cell);
    }
  }

  /// Charge the cost of a host function. The cell, if any, holds no part
  /// until the matching leaveHost. A refused cost has no matching leaveHost.
  bool enterHost(Lease *Cell, uint64_t Cost) noexcept {
    if (!settle(Cell, Cost, false)) {
      return false;
    }
    if (Cell) {
      ++Cell->HostCalls;
    }
    return true;
  }

  /// Leave a host function. With Renew, the cell takes a part when no outer
  /// host call is in progress.
  void leaveHost(Lease *Cell, bool Renew) noexcept {
    if (!Cell || Cell->HostCalls == 0) {
      return;
    }
    if (--Cell->HostCalls == 0 && Renew) {
      Guard Hold(*this);
      if (mayGrant()) {
        grant(*Cell, 0);
      }
    }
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

  /// Unused units of every cell that holds a part. The lock is held.
  uint64_t unusedParts() const noexcept {
    uint64_t Sum = 0;
    for (const auto *Cell = Cells; Cell; Cell = Cell->Next) {
      Sum += Cell->unused();
    }
    return Sum;
  }

  /// Give an empty cell a part of the remainder. The lock is held. Threads
  /// that share the budget take small parts, and none below 64 such charges.
  void grant(Lease &Cell, uint64_t Cost) noexcept {
    const uint64_t Limit = CostLimit.load(std::memory_order_relaxed);
    const uint64_t Claimed = Gas.Total.load(std::memory_order_relaxed);
    const uint64_t Remainder = Limit > Claimed ? Limit - Claimed : 0;
    const uint64_t Part =
        Peak <= 1 ? Remainder : Remainder / (2 * uint64_t{Peak});
    if (Part == 0 || (Peak > 1 && Part / 64 < (Cost ? Cost : 1))) {
      return;
    }
    Gas.Total.fetch_add(Part, std::memory_order_relaxed);
    Cell.Slot.Count.Total.store(UINT64_MAX - Part, std::memory_order_relaxed);
    Cell.Slot.Count.Writers.store(SoleWriter, std::memory_order_relaxed);
    Holders.fetch_add(1, std::memory_order_relaxed);
  }

  /// Take the part of a cell back. The lock is held. Only the thread of the
  /// cell calls it: another thread cannot know that no charge is in progress.
  void takeBack(Lease &Cell) noexcept {
    if (!Cell.holdsPart()) {
      return;
    }
    Gas.Total.fetch_sub(Cell.unused(), std::memory_order_relaxed);
    Cell.Slot.Count.Total.store(UINT64_MAX, std::memory_order_relaxed);
    Cell.Slot.Count.Writers.store(Empty, std::memory_order_relaxed);
    Holders.fetch_sub(1, std::memory_order_release);
  }

  /// Take back the parts of the calling thread, so that no thread waits for
  /// itself. The lock is held.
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
      if (Cell->Slot.Count.Writers.load(std::memory_order_relaxed) ==
          SoleWriter) {
        Cell->Slot.Count.Writers.store(Recalled, std::memory_order_relaxed);
      }
    }
  }

  /// Ask for every part and wait without the lock until no cell holds one.
  /// The lock is held on entry and on return.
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

  /// Take every part back. The lock is held on entry and on return.
  void recallAll() noexcept {
    takeBackOwn();
    while (Holders.load(std::memory_order_relaxed) != 0) {
      recall();
    }
  }

  /// The slow path of a charge. The cell gives its part back and, with Renew,
  /// takes a new one. Only a ledger with no part out refuses a cost.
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
    while (!chargeShared(Gas.Total, CostLimit.load(std::memory_order_relaxed),
                         Cost)) {
      if (takeBackOwn()) {
        continue;
      }
      if (Holders.load(std::memory_order_relaxed) == 0) {
        unlock();
        return false;
      }
      recall();
    }
    if (Renew && mayGrant()) {
      grant(*Cell, Cost);
    }
    unlock();
    return true;
  }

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
    return chargeCounter<InterpreterBackoff>(
               &Gas, CostLimit.load(std::memory_order_relaxed), Cost,
               Retries) != 0;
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
    return chargeShared(Gas.Total, CostLimit.load(std::memory_order_relaxed),
                        Cost);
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
    return CostTab.Costs.empty() ? 1
                                 : CostTab.Costs[static_cast<uint16_t>(Code)];
  }

  static constexpr size_t TableSize = UINT16_MAX + 1U;
  /// The interpreter reads the table at each charge. The padding keeps the
  /// words that a slow path writes off its cache line.
  struct PaddedTable {
    std::vector<uint64_t> Costs;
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
