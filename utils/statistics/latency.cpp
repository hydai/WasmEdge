// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "runner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned Calls = 1024;

int64_t nanos(Clock::duration Duration) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Duration).count();
}

struct Worker {
  WasmEdge_VMContext *VM;
  WasmEdge_ExecutorContext *Executor;
  WasmEdge_FunctionInstanceContext *Function;
  Clock::time_point End;
  std::thread Thread;

  void invoke(int Iterations) const {
    auto Arg = WasmEdge_ValueGenI32(Iterations);
    check(WasmEdge_ExecutorInvoke(Executor, Function, &Arg, 1, nullptr, 0));
  }
};
} // namespace

int main(int Argc, char **Argv) {
  if (Argc != 6 || std::strcmp(WasmEdge_VersionGet(), WASMEDGE_VERSION) != 0) {
    std::fprintf(stderr,
                 "Check latency runner arguments and library version\n");
    return EXIT_FAILURE;
  }
  const int ShortIterations = std::atoi(Argv[4]);
  const int LongIterations = std::atoi(Argv[5]);
  if (ShortIterations < 1 || ShortIterations > LongIterations) {
    return EXIT_FAILURE;
  }
  WasmEdge_LogSetCallback(rejectWarning);
  WasmEdge_LogSetLevel(WasmEdge_LogLevel_Warn);
  auto *Config = WasmEdge_ConfigureCreate();
  WasmEdge_ConfigureSetRunMode(Config, runMode(Argv[1]));
  WasmEdge_ConfigureCompilerSetOptimizationLevel(Config,
                                                 optimizationLevel(Argv[2]));
  WasmEdge_ConfigureStatisticsSetCostMeasuring(Config, true);
  auto *Stats = WasmEdge_StatisticsCreate();
  const auto Name = WasmEdge_StringWrap("repeat", 6);
  std::array<Worker, 4> Workers{};
  for (auto &W : Workers) {
    W.VM = WasmEdge_VMCreate(Config, nullptr);
    check(WasmEdge_VMLoadWasmFromFile(W.VM, Argv[3]));
    check(WasmEdge_VMValidate(W.VM));
    check(WasmEdge_VMInstantiate(W.VM));
    auto Arg = WasmEdge_ValueGenI32(32);
    check(WasmEdge_VMExecute(W.VM, Name, &Arg, 1, nullptr, 0));
    W.Executor = WasmEdge_ExecutorCreate(Config, Stats);
    W.Function = WasmEdge_ModuleInstanceFindFunction(
        WasmEdge_VMGetActiveModule(W.VM), Name);
    W.invoke(32);
  }

  // The gas of a call depends on the build and the engine, so measure it.
  const auto Measure = [&](int Iterations) {
    WasmEdge_StatisticsClear(Stats);
    Workers[0].invoke(Iterations);
    return WasmEdge_StatisticsGetTotalCost(Stats);
  };
  const uint64_t ShortCost = Measure(ShortIterations);
  const uint64_t LongCost = Measure(LongIterations);

  for (unsigned Size : {2U, 4U}) {
    const uint64_t Limit = Calls * (ShortCost + (Size - 1) * LongCost);
    WasmEdge_StatisticsClear(Stats);
    WasmEdge_StatisticsSetCostLimit(Stats, Limit);
    std::atomic<unsigned> Ready{0};
    std::atomic<bool> Go{false};
    std::array<std::array<int64_t, Calls>, 4> Latency{};
    for (unsigned I = 0; I < Size; ++I) {
      Workers[I].Thread = std::thread([&, I] {
        const int Iterations = I == 0 ? ShortIterations : LongIterations;
        ++Ready;
        while (!Go.load()) {
          std::this_thread::yield();
        }
        for (auto &Sample : Latency[I]) {
          auto Start = Clock::now();
          Workers[I].invoke(Iterations);
          Sample = nanos(Clock::now() - Start);
        }
        Workers[I].End = Clock::now();
      });
    }
    while (Ready.load() < Size) {
      std::this_thread::yield();
    }
    auto Start = Clock::now();
    Go = true;
    for (unsigned I = 0; I < Size; ++I) {
      Workers[I].Thread.join();
    }
    if (WasmEdge_StatisticsGetTotalCost(Stats) != Limit) {
      std::fprintf(stderr, "Unexpected shared gas total\n");
      return EXIT_FAILURE;
    }
    std::printf("%u %" PRIu64 " %" PRIu64 " %" PRIu64, Size, Limit, ShortCost,
                LongCost);
    for (unsigned I = 0; I < Size; ++I) {
      auto &Times = Latency[I];
      std::sort(Times.begin(), Times.end());
      std::printf(" %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 " %" PRId64,
                  Times[Calls / 2], Times[Calls * 95 / 100],
                  Times[Calls * 99 / 100], Times.back(),
                  nanos(Workers[I].End - Start));
    }
    std::putchar('\n');
  }

  for (auto &W : Workers) {
    WasmEdge_ExecutorDelete(W.Executor);
    WasmEdge_VMDelete(W.VM);
  }
  WasmEdge_StatisticsDelete(Stats);
  WasmEdge_ConfigureDelete(Config);
}
