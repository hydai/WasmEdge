// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#define BENCH_CLOCK CLOCK_MONOTONIC_RAW
#else
#define _POSIX_C_SOURCE 200809L
#define BENCH_CLOCK CLOCK_MONOTONIC
#endif
#include <wasmedge/wasmedge.h>

#include <inttypes.h>
#ifdef BENCH_WORKERS
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now(void) {
  struct timespec T;
  if (clock_gettime(BENCH_CLOCK, &T) != 0) {
    perror("clock_gettime");
    exit(EXIT_FAILURE);
  }
  return (uint64_t)T.tv_sec * 1000000000 + T.tv_nsec;
}

static void check(WasmEdge_Result Result) {
  if (Result.Code != WasmEdge_Result_Success.Code) {
    fprintf(stderr, "WasmEdge error %s\n", WasmEdge_ResultGetMessage(Result));
    exit(EXIT_FAILURE);
  }
}

static void rejectWarning(const WasmEdge_LogMessage *Log) {
  const char Alpha[] = "Lazy JIT is an alpha and experimental feature";
  if (Log->Message.Length >= sizeof(Alpha) - 1 &&
      memcmp(Log->Message.Buf, Alpha, sizeof(Alpha) - 1) == 0) {
    return;
  }
  if (Log->Level >= WasmEdge_LogLevel_Warn) {
    fprintf(stderr, "%.*s\n", (int)Log->Message.Length, Log->Message.Buf);
    exit(EXIT_FAILURE);
  }
}

static WasmEdge_Result mix(void *Data,
                           const WasmEdge_CallingFrameContext *Frame,
                           const WasmEdge_Value *In, WasmEdge_Value *Out) {
  (void)Data;
  (void)Frame;
  uint32_t X = (uint32_t)WasmEdge_ValueGetI32(In[0]);
  Out[0] = WasmEdge_ValueGenI32((int32_t)((X ^ (X >> 13)) * 2654435761U));
  return WasmEdge_Result_Success;
}

static WasmEdge_ModuleInstanceContext *createHost(void) {
  WasmEdge_ModuleInstanceContext *Host =
      WasmEdge_ModuleInstanceCreate(WasmEdge_StringWrap("env", 3));
  WasmEdge_ValType I32 = WasmEdge_ValTypeGenI32();
  WasmEdge_FunctionTypeContext *Type =
      WasmEdge_FunctionTypeCreate(&I32, 1, &I32, 1);
  WasmEdge_FunctionInstanceContext *Func =
      WasmEdge_FunctionInstanceCreate(Type, mix, NULL, 13);
  WasmEdge_FunctionTypeDelete(Type);
  check(WasmEdge_ModuleInstanceAddFunction(Host, WasmEdge_StringWrap("mix", 3),
                                           Func));
  return Host;
}

static enum WasmEdge_RunMode runMode(const char *Name) {
  if (strcmp(Name, "interp") == 0) {
    return WasmEdge_RunMode_Interpreter;
  }
  if (strcmp(Name, "jit") == 0) {
    return WasmEdge_RunMode_JIT;
  }
  if (strcmp(Name, "lazy") == 0) {
    return WasmEdge_RunMode_LazyJIT;
  }
  if (strcmp(Name, "aot") == 0) {
    return WasmEdge_RunMode_AOT;
  }
  exit(EXIT_FAILURE);
}

static void prepareSort(WasmEdge_VMContext *VM, const char *Name,
                        uint32_t Size) {
  const WasmEdge_ModuleInstanceContext *Module = WasmEdge_VMGetActiveModule(VM);
  WasmEdge_MemoryInstanceContext *Memory = WasmEdge_ModuleInstanceFindMemory(
      Module, WasmEdge_StringWrap("memory", 6));
  uint8_t Input[4096 * 4];
  if (!Memory || Size == 0 || Size > 4096) {
    exit(EXIT_FAILURE);
  }
  uint32_t X = 0;
  for (uint32_t I = 0; I < Size; ++I) {
    X = X * 1664525U + 1013904223U;
    uint32_t Value;
    if (strncmp(Name, "sort-ascending-", sizeof("sort-ascending-") - 1) == 0) {
      Value = I;
    } else if (strncmp(Name, "sort-reverse-", sizeof("sort-reverse-") - 1) ==
               0) {
      Value = Size - I - 1;
    } else if (strncmp(Name, "sort-random-", sizeof("sort-random-") - 1) == 0) {
      Value = X;
    } else if (strncmp(Name, "sort-duplicates-",
                       sizeof("sort-duplicates-") - 1) == 0) {
      Value = X >> 29;
    } else {
      exit(EXIT_FAILURE);
    }
    for (unsigned Byte = 0; Byte < 4; ++Byte) {
      Input[4 * I + Byte] = (uint8_t)(Value >> (8 * Byte));
    }
  }
  check(WasmEdge_MemoryInstanceSetData(Memory, Input, 16384, 4 * Size));
}

typedef struct {
  WasmEdge_VMContext *VM;
  WasmEdge_ModuleInstanceContext *Host;
  WasmEdge_StatisticsContext *Stats;
#ifdef BENCH_WORKERS
  WasmEdge_ExecutorContext *Executor;
  WasmEdge_FunctionInstanceContext *Func;
  WasmEdge_Value Arg;
  uint32_t Expected;
  unsigned Samples;
  pthread_t Thread;
  uint64_t End;
#endif
} Worker;

#ifdef BENCH_WORKERS
static atomic_uint Ready;
static atomic_uint Round;

static void invoke(Worker *W) {
  WasmEdge_Value Ret;
  check(WasmEdge_ExecutorInvoke(W->Executor, W->Func, &W->Arg, 1, &Ret, 1));
  if ((uint32_t)WasmEdge_ValueGetI32(Ret) != W->Expected) {
    fprintf(stderr, "Unexpected worker result\n");
    exit(EXIT_FAILURE);
  }
}

static void *runWorker(void *Data) {
  Worker *W = Data;
  invoke(W);
  for (unsigned I = 0; I < W->Samples; ++I) {
    ++Ready;
    while (atomic_load(&Round) == I) {
      sched_yield();
    }
    invoke(W);
    W->End = now();
  }
  ++Ready;
  return NULL;
}

static void measureGroup(Worker *Workers, const char *Name,
                         WasmEdge_String Func, WasmEdge_Value Arg,
                         uint32_t Expected, unsigned Samples, const char *Flags,
                         uint64_t Count, uint64_t Cost) {
  const unsigned Contexts = BENCH_SHARED ? 1 : BENCH_WORKERS;
  const unsigned Calls = BENCH_WORKERS / Contexts;
  if (Count > UINT64_MAX / Calls || Cost > UINT64_MAX / Calls) {
    exit(EXIT_FAILURE);
  }
  for (unsigned I = 0; I < BENCH_WORKERS; ++I) {
    Worker *W = &Workers[I];
    WasmEdge_StatisticsClear(W->Stats);
    if (strchr(Flags, 'g')) {
      WasmEdge_StatisticsSetCostLimit(W->Stats, UINT64_C(1) << 48);
    }
    if (I) {
      if (strncmp(Name, "sort-", 5) == 0) {
        prepareSort(W->VM, Name, (uint32_t)WasmEdge_ValueGetI32(Arg));
      }
      WasmEdge_Value Ret;
      check(WasmEdge_VMExecute(W->VM, Func, &Arg, 1, &Ret, 1));
      if ((uint32_t)WasmEdge_ValueGetI32(Ret) != Expected) {
        exit(EXIT_FAILURE);
      }
    }
    W->Arg = Arg;
    W->Expected = Expected;
    W->Func = WasmEdge_ModuleInstanceFindFunction(
        WasmEdge_VMGetActiveModule(W->VM), Func);
    if (!W->Func) {
      exit(EXIT_FAILURE);
    }
    W->Samples = Samples;
    WasmEdge_StatisticsClear(W->Stats);
  }

  atomic_store(&Ready, 0);
  atomic_store(&Round, 0);
  for (unsigned I = 0; I < BENCH_WORKERS; ++I) {
    int Result =
        pthread_create(&Workers[I].Thread, NULL, runWorker, &Workers[I]);
    if (Result) {
      fprintf(stderr, "pthread_create failed with %s\n", strerror(Result));
      exit(EXIT_FAILURE);
    }
  }
  while (atomic_load(&Ready) != BENCH_WORKERS) {
    sched_yield();
  }
  for (unsigned Sample = 1; Sample <= Samples; ++Sample) {
    for (unsigned I = 0; I < Contexts; ++I) {
      WasmEdge_StatisticsClear(Workers[I].Stats);
      if (strchr(Flags, 'b')) {
        WasmEdge_StatisticsSetCostLimit(Workers[I].Stats, Cost * Calls);
      }
    }
    atomic_store(&Ready, 0);
    uint64_t Begin = now(), End = Begin;
    atomic_store(&Round, Sample);
    while (atomic_load(&Ready) != BENCH_WORKERS) {
      sched_yield();
    }
    for (unsigned I = 0; I < BENCH_WORKERS; ++I) {
      if (Workers[I].End > End) {
        End = Workers[I].End;
      }
    }
    for (unsigned I = 0; I < Contexts; ++I) {
      if (WasmEdge_StatisticsGetInstrCount(Workers[I].Stats) != Count * Calls ||
          WasmEdge_StatisticsGetTotalCost(Workers[I].Stats) != Cost * Calls) {
        fprintf(stderr, "%s has inconsistent worker counters\n", Name);
        exit(EXIT_FAILURE);
      }
    }
    printf("%s %u 1 %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", Name, Sample,
           End - Begin, Count, Cost);
  }
  for (unsigned I = 0; I < BENCH_WORKERS; ++I) {
    if (pthread_join(Workers[I].Thread, NULL)) {
      exit(EXIT_FAILURE);
    }
  }
}
#endif

static void measure(Worker *Workers, char **Args, unsigned Samples,
                    const char *Flags) {
  WasmEdge_VMContext *VM = Workers[0].VM;
  const char *Name = Args[0];
  WasmEdge_String Func = WasmEdge_StringWrap(Name, (uint32_t)strlen(Name));
  uint32_t Iterations = (uint32_t)strtoul(Args[1], NULL, 10);
  if (strncmp(Name, "sort-", 5) == 0) {
    prepareSort(VM, Name, Iterations);
    Func = WasmEdge_StringWrap("sort", 4);
  }
  WasmEdge_Value Arg = WasmEdge_ValueGenI32((int32_t)Iterations), Ret;
  uint32_t Expected = (uint32_t)strtoul(Args[2], NULL, 10);
  unsigned Repeats = (unsigned)atoi(Args[3]);
  WasmEdge_StatisticsContext *Stats = Workers[0].Stats;
  uint64_t Count = 0, Cost = 0;
  if (strchr(Flags, 'g')) {
    WasmEdge_StatisticsSetCostLimit(Stats, UINT64_C(1) << 48);
  }

  for (unsigned I = 0; I <= Samples; ++I) {
#ifdef BENCH_WORKERS
    if (I) {
      measureGroup(Workers, Name, Func, Arg, Expected, Samples, Flags, Count,
                   Cost);
      return;
    }
#endif
    unsigned N = I == 0 ? 1 : Repeats;
    WasmEdge_StatisticsClear(Stats);
    if (I && strchr(Flags, 'b')) {
      if (!Cost || !N || Cost > UINT64_MAX / N) {
        exit(EXIT_FAILURE);
      }
      WasmEdge_StatisticsSetCostLimit(Stats, Cost * N);
    }
    uint64_t Start = now();
    for (unsigned J = 0; J < N; ++J) {
      check(WasmEdge_VMExecute(VM, Func, &Arg, 1, &Ret, 1));
      if ((uint32_t)WasmEdge_ValueGetI32(Ret) != Expected) {
        fprintf(stderr, "%s returned %" PRIu32 ", expected %" PRIu32 "\n", Name,
                (uint32_t)WasmEdge_ValueGetI32(Ret), Expected);
        exit(EXIT_FAILURE);
      }
    }
    uint64_t Elapsed = now() - Start;
    if (I == 0) {
      Count = WasmEdge_StatisticsGetInstrCount(Stats);
      Cost = WasmEdge_StatisticsGetTotalCost(Stats);
    } else if (WasmEdge_StatisticsGetInstrCount(Stats) != N * Count ||
               WasmEdge_StatisticsGetTotalCost(Stats) != N * Cost) {
      fprintf(stderr, "%s counters changed between calls\n", Name);
      exit(EXIT_FAILURE);
    }
    printf("%s %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 "\n", Name, I, N,
           Elapsed, Count, Cost);
  }

#ifdef CHECK_SNAPSHOT
  if (Samples == 0) {
    const WasmEdge_StatisticsSnapshot Data =
        WasmEdge_StatisticsGetSnapshot(Stats);
    bool Time = strchr(Flags, 't') != NULL;
    bool Host = strcmp(Name, "host") == 0;
    if (Data.InstrCount != Count || Data.TotalCost != Cost ||
        Data.TotalTimeNs != Data.WasmTimeNs + Data.HostTimeNs ||
        (Data.WasmTimeNs != 0) != Time ||
        (Data.HostTimeNs != 0) != (Time && Host)) {
      fprintf(stderr, "%s has an inconsistent statistics snapshot\n", Name);
      exit(EXIT_FAILURE);
    }
  }
#endif
  if (Samples == 0 && strchr(Flags, 'g')) {
    WasmEdge_StatisticsClear(Stats);
    WasmEdge_StatisticsSetCostLimit(Stats, Cost);
    check(WasmEdge_VMExecute(VM, Func, &Arg, 1, &Ret, 1));
    if (Cost == 0 || (uint32_t)WasmEdge_ValueGetI32(Ret) != Expected ||
        WasmEdge_StatisticsGetTotalCost(Stats) != Cost ||
        WasmEdge_StatisticsGetInstrCount(Stats) != Count) {
      fprintf(stderr, "%s failed with the exact budget\n", Name);
      exit(EXIT_FAILURE);
    }
    WasmEdge_StatisticsClear(Stats);
    WasmEdge_StatisticsSetCostLimit(Stats, Cost - 1);
    WasmEdge_LogOff();
    WasmEdge_Result Result = WasmEdge_VMExecute(VM, Func, &Arg, 1, &Ret, 1);
    WasmEdge_LogSetLevel(WasmEdge_LogLevel_Warn);
    if (WasmEdge_ResultGetCode(Result) != WasmEdge_ErrCode_CostLimitExceeded ||
        WasmEdge_StatisticsGetTotalCost(Stats) >= Cost ||
        WasmEdge_StatisticsGetInstrCount(Stats) != Count) {
      fprintf(stderr, "%s failed the one-unit-short check\n", Name);
      exit(EXIT_FAILURE);
    }
  }
}

int main(int Argc, char **Argv) {
  if (Argc < 9 || (Argc - 5) % 4 != 0) {
    fprintf(stderr, "usage: runner module engine flags samples "
                    "[name iterations expected repeats]...\n");
    return EXIT_FAILURE;
  }
  if (strcmp(WasmEdge_VersionGet(), WASMEDGE_VERSION) != 0) {
    fprintf(stderr, "Loaded WasmEdge %s, built against %s\n",
            WasmEdge_VersionGet(), WASMEDGE_VERSION);
    return EXIT_FAILURE;
  }
  const char *Flags = Argv[3];
  unsigned Samples = (unsigned)atoi(Argv[4]);
  bool Gas = strchr(Flags, 'g') != NULL;
  WasmEdge_LogSetCallback(rejectWarning);
  WasmEdge_LogSetLevel(WasmEdge_LogLevel_Warn);
  WasmEdge_ConfigureContext *Config = WasmEdge_ConfigureCreate();
  WasmEdge_ConfigureSetRunMode(Config, runMode(Argv[2]));
  bool Count = strchr(Flags, 'i') != NULL;
  bool Time = strchr(Flags, 't') != NULL;
  WasmEdge_ConfigureStatisticsSetInstructionCounting(Config, Count);
  WasmEdge_ConfigureStatisticsSetCostMeasuring(Config, Gas);
  WasmEdge_ConfigureStatisticsSetTimeMeasuring(Config, Time);
  if (WasmEdge_ConfigureStatisticsIsInstructionCounting(Config) != Count ||
      WasmEdge_ConfigureStatisticsIsCostMeasuring(Config) != Gas ||
      WasmEdge_ConfigureStatisticsIsTimeMeasuring(Config) != Time) {
    fprintf(stderr, "Unexpected configuration for flags '%s'\n", Flags);
    return EXIT_FAILURE;
  }
#ifdef BENCH_WORKERS
  const unsigned Size = Samples ? BENCH_WORKERS : 1;
#else
  const unsigned Size = 1;
#endif
  Worker *Workers = calloc(Size, sizeof(Worker));
  if (!Workers) {
    return EXIT_FAILURE;
  }
  for (unsigned I = 0; I < Size; ++I) {
    uint64_t Start = now();
    WasmEdge_VMContext *VM = WasmEdge_VMCreate(Config, NULL);
    uint64_t Created = now() - Start;
    WasmEdge_ModuleInstanceContext *Host = createHost();
    check(WasmEdge_VMRegisterModuleFromImport(VM, Host));
    if (strchr(Flags, 'w')) {
      static uint64_t Weights[65536];
      for (unsigned J = 0; J < 65536; ++J) {
        Weights[J] = 1 + J * 17 % 11;
      }
      WasmEdge_StatisticsSetCostTable(WasmEdge_VMGetStatisticsContext(VM),
                                      Weights, 65536);
    }
    Start = now();
    check(WasmEdge_VMLoadWasmFromFile(VM, Argv[1]));
    check(WasmEdge_VMValidate(VM));
    check(WasmEdge_VMInstantiate(VM));
    if (I == 0) {
      printf("%" PRIu64 " %" PRIu64 "\n", Created, now() - Start);
    }
    Workers[I].VM = VM;
    Workers[I].Host = Host;
    Workers[I].Stats = WasmEdge_VMGetStatisticsContext(VM);
#ifdef BENCH_WORKERS
    if (Samples) {
      Workers[I].Executor =
          WasmEdge_ExecutorCreate(Config, Workers[BENCH_SHARED ? 0 : I].Stats);
      if (!Workers[I].Executor) {
        return EXIT_FAILURE;
      }
    }
#endif
  }
  WasmEdge_ConfigureDelete(Config);
  for (int I = 5; I < Argc; I += 4) {
    measure(Workers, Argv + I, Samples, Flags);
  }
  for (unsigned I = Size; I > 0; --I) {
    Worker *W = &Workers[I - 1];
#ifdef BENCH_WORKERS
    if (W->Executor) {
      WasmEdge_ExecutorDelete(W->Executor);
    }
#endif
    WasmEdge_VMDelete(W->VM);
    WasmEdge_ModuleInstanceDelete(W->Host);
  }
  free(Workers);
  return EXIT_SUCCESS;
}
