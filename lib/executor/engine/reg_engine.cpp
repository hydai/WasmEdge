// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

// Wasm rounds a float multiply and an add separately. GCC does not implement
// the FP_CONTRACT pragma, so CMakeLists.txt gives it -ffp-contract=off.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "executor/engine/reg_ir.h"

#include "common/errinfo.h"
#include "common/nan.h"
#include "common/spdlog.h"
#include "executor/executor.h"
#include "experimental/bit.hpp"
#include "experimental/math.hpp"
#include "runtime/instance/data.h"
#include "runtime/instance/elem.h"
#include "runtime/matcher.h"
#include "system/stacktrace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__clang__) && defined(__OPTIMIZE__) &&                             \
    __has_cpp_attribute(clang::musttail)
#define WASMEDGE_REG_USE_MUSTTAIL 1
#elif defined(__GNUC__) && !defined(__clang__) && defined(__OPTIMIZE__)
#define WASMEDGE_REG_USE_COMPUTED_GOTO 1
#else
#define WASMEDGE_REG_USE_SWITCH 1
#endif

namespace WasmEdge {
namespace Executor {

namespace {

struct RegCallFrame {
  const RegInstr *RetIP = nullptr;
  void *RetTarget = nullptr;
  ValVariant *CallerFP = nullptr;
  const RegProgram *CallerProg = nullptr;
};

struct RegStackArena;

struct RegExecState {
  const RegInstr *CurEntry = nullptr;
  void *CurEntryTarget = nullptr;
  ValVariant *CurSlotLimit = nullptr;
  const RegProgram *CurProg = nullptr;
  RegCallFrame *CSP = nullptr;
  RegCallFrame *CallBase = nullptr;
  RegCallFrame *CallEnd = nullptr;
  ValVariant *SlotBase = nullptr;
  ValVariant *SlotEnd = nullptr;
  // The arena of this run, and the most slots and frames that the stack of
  // this run can have.
  RegStackArena *Arena = nullptr;
  size_t MaxSlots = 0;
  size_t MaxFrames = 0;
  std::atomic_uint32_t *StopToken = nullptr;
  Executor *Exec = nullptr;
  ErrCode TrapErr;
  RegInstr ExitSentinel;
  RegInstr RestoreMemSentinel;
  // The return addresses that RestoreMemSentinel stands in for, newest last.
  std::vector<const RegInstr *> SavedRets;
  // Stack for the calls to wasm functions that the engine does not run (AST
  // interpreter or compiled code). Created at the first such call.
  std::optional<Runtime::StackManager> SubStack;
  // After a failed call into a function outside the engine: the stack trace
  // gets an entry for the caller, and the entries of the frames in SubStack.
  bool TraceCaller = false;
  bool TraceSubStack = false;
  // An exception left that function. No register frame has a handler, so no
  // frame is left and the stack trace is empty, as in the AST interpreter.
  bool TraceEmpty = false;
};

static inline void setActiveProg(RegExecState *State,
                                 const RegProgram *Prog) noexcept {
  State->CurProg = Prog;
  if (likely(Prog != nullptr)) {
    const RegInstr *Entry = Prog->Code.data();
    State->CurEntry = Entry;
    State->CurEntryTarget = Entry->Target;
    State->CurSlotLimit = State->SlotEnd - Prog->FrameSlots;
  }
}

struct RegStackArena {
  ValVariant *Slots = nullptr;
  RegCallFrame *Frames = nullptr;
  size_t CapSlots = 0;
  size_t CapFrames = 0;

  RegStackArena() = default;
  RegStackArena(const RegStackArena &) = delete;
  RegStackArena &operator=(const RegStackArena &) = delete;

  ~RegStackArena() noexcept {
    std::free(Slots);
    std::free(Frames);
  }

  static constexpr size_t DefaultSlots = 524288U;
  static constexpr size_t DefaultFrames = 131074U;

  bool ensureDefaultCapacity() noexcept {
    return (CapSlots >= DefaultSlots || growSlots(DefaultSlots, 0)) &&
           (CapFrames >= DefaultFrames || growFrames(DefaultFrames, 0));
  }

  // Replaces the slot buffer and keeps the first UsedSlots slots.
  bool growSlots(size_t NewCap, size_t UsedSlots) noexcept {
    if (unlikely(NewCap >
                 std::numeric_limits<size_t>::max() / sizeof(ValVariant))) {
      return false;
    }
    auto *NewSlots =
        static_cast<ValVariant *>(std::calloc(NewCap, sizeof(ValVariant)));
    if (unlikely(NewSlots == nullptr)) {
      return false;
    }
    std::copy_n(Slots, UsedSlots, NewSlots);
    std::free(Slots);
    Slots = NewSlots;
    CapSlots = NewCap;
    return true;
  }

  // Replaces the frame buffer and keeps the first UsedFrames frames.
  bool growFrames(size_t NewCap, size_t UsedFrames) noexcept {
    if (unlikely(NewCap >
                 std::numeric_limits<size_t>::max() / sizeof(RegCallFrame))) {
      return false;
    }
    auto *NewFrames =
        static_cast<RegCallFrame *>(std::calloc(NewCap, sizeof(RegCallFrame)));
    if (unlikely(NewFrames == nullptr)) {
      return false;
    }
    std::copy_n(Frames, UsedFrames, NewFrames);
    std::free(Frames);
    Frames = NewFrames;
    CapFrames = NewCap;
    return true;
  }

  // Frees the buffers that grew past the default capacity.
  void trim() noexcept {
    if (CapSlots > DefaultSlots) {
      std::free(Slots);
      Slots = nullptr;
      CapSlots = 0;
    }
    if (CapFrames > DefaultFrames) {
      std::free(Frames);
      Frames = nullptr;
      CapFrames = 0;
    }
  }
};

struct RegStackArenaPool {
  static constexpr size_t MaxPooled = sizeof(void *) >= 8 ? 32U : 4U;
  std::mutex Mu;
  std::array<std::unique_ptr<RegStackArena>, MaxPooled> FreeList;
  size_t Count = 0;

  std::unique_ptr<RegStackArena> acquire() noexcept {
    {
      std::lock_guard<std::mutex> Lock(Mu);
      if (Count > 0) {
        return std::move(FreeList[--Count]);
      }
    }
    return std::unique_ptr<RegStackArena>(new (std::nothrow) RegStackArena());
  }

  void release(std::unique_ptr<RegStackArena> Arena) noexcept {
    if (!Arena) {
      return;
    }
    {
      std::lock_guard<std::mutex> Lock(Mu);
      if (Count < MaxPooled) {
        FreeList[Count++] = std::move(Arena);
        return;
      }
    }
  }
};

std::shared_ptr<RegStackArenaPool> getArenaPool() {
  static auto Pool = std::make_shared<RegStackArenaPool>();
  return Pool;
}

struct ThreadArenaCache {
  std::shared_ptr<RegStackArenaPool> Pool;
  std::unique_ptr<RegStackArena> Primary;
  bool PrimaryInUse = false;

  ~ThreadArenaCache() noexcept {
    if (Primary && Pool) {
      Pool->release(std::move(Primary));
    }
  }

  RegStackArenaPool &pool() {
    if (unlikely(!Pool)) {
      Pool = getArenaPool();
    }
    return *Pool;
  }
};

thread_local ThreadArenaCache ThreadArena;

static inline ValVariant &slotAt(ValVariant *FP, uint16_t ByteOff) noexcept {
  return *reinterpret_cast<ValVariant *>(reinterpret_cast<uint8_t *>(FP) +
                                         ByteOff);
}

template <typename T>
static inline T &regAt(ValVariant *FP, uint16_t ByteOff) noexcept {
  return slotAt(FP, ByteOff).get<T>();
}

// The wasm memory is little-endian. Converts a value to or from the host order.
template <typename T> static inline T memOrder(T V) noexcept {
  return EndianValue<T>(V).le();
}

static inline int16_t asSImm16(uint16_t V) noexcept {
  return static_cast<int16_t>(V);
}

static inline void initCalleeLocals(const RegProgram &Prog,
                                    ValVariant *NewFP) noexcept {
  if (!Prog.NeedsAnyLocalInit) {
    return;
  }
  if (!Prog.HasRefLocals) {
    const ValVariant Zero(static_cast<uint128_t>(0U));
    if (Prog.ZeroInitLocalByteOffsets.size() <= 4U) {
      for (uint16_t Off : Prog.ZeroInitLocalByteOffsets) {
        slotAt(NewFP, Off) = Zero;
      }
    } else {
      std::fill_n(NewFP + Prog.ArgsN, Prog.LocalNum, Zero);
    }
  } else {
    std::memcpy(NewFP + Prog.ArgsN, Prog.LocalInitTemplate.data(),
                Prog.LocalNum * sizeof(ValVariant));
  }
}

static inline uint32_t fastClz32(uint32_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return V == 0U ? 32U : static_cast<uint32_t>(__builtin_clz(V));
#else
  if (V == 0U) {
    return 32U;
  }
  uint32_t C = 0;
  for (uint32_t M = 1U << 31; (V & M) == 0U; M >>= 1) {
    ++C;
  }
  return C;
#endif
}

static inline uint64_t fastClz64(uint64_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return V == 0ULL ? 64ULL : static_cast<uint64_t>(__builtin_clzll(V));
#else
  if (V == 0ULL) {
    return 64ULL;
  }
  uint64_t C = 0;
  for (uint64_t M = 1ULL << 63; (V & M) == 0ULL; M >>= 1) {
    ++C;
  }
  return C;
#endif
}

static inline uint32_t fastCtz32(uint32_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return V == 0U ? 32U : static_cast<uint32_t>(__builtin_ctz(V));
#else
  if (V == 0U) {
    return 32U;
  }
  uint32_t C = 0;
  while ((V & 1U) == 0U) {
    ++C;
    V >>= 1;
  }
  return C;
#endif
}

static inline uint64_t fastCtz64(uint64_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return V == 0ULL ? 64ULL : static_cast<uint64_t>(__builtin_ctzll(V));
#else
  if (V == 0ULL) {
    return 64ULL;
  }
  uint64_t C = 0;
  while ((V & 1ULL) == 0ULL) {
    ++C;
    V >>= 1;
  }
  return C;
#endif
}

static inline uint32_t fastPopcnt32(uint32_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_popcount(V));
#else
  uint32_t C = 0;
  while (V != 0U) {
    V &= (V - 1U);
    ++C;
  }
  return C;
#endif
}

static inline uint64_t fastPopcnt64(uint64_t V) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint64_t>(__builtin_popcountll(V));
#else
  uint64_t C = 0;
  while (V != 0ULL) {
    V &= (V - 1ULL);
    ++C;
  }
  return C;
#endif
}

template <typename T> static inline T floatMin(T Z1, T Z2) noexcept {
  const T Zero = static_cast<T>(0.0);
  if (unlikely(std::isnan(Z1) || std::isnan(Z2))) {
    return quietNaN(std::isnan(Z1) ? Z1 : Z2);
  }
  if (Z1 == Zero && Z2 == Zero && std::signbit(Z1) != std::signbit(Z2)) {
    return -Zero;
  }
  return std::min(Z1, Z2);
}

template <typename T> static inline T floatMax(T Z1, T Z2) noexcept {
  const T Zero = static_cast<T>(0.0);
  if (unlikely(std::isnan(Z1) || std::isnan(Z2))) {
    return quietNaN(std::isnan(Z1) ? Z1 : Z2);
  }
  if (Z1 == Zero && Z2 == Zero && std::signbit(Z1) != std::signbit(Z2)) {
    return Zero;
  }
  return std::max(Z1, Z2);
}

template <typename T> static inline T floatAbs(T V) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  if constexpr (sizeof(T) == 4) {
    uint32_t Bits = cxx20::bit_cast<uint32_t>(V) & UINT32_C(0x7fffffff);
    return cxx20::bit_cast<T>(Bits);
  } else {
    uint64_t Bits = cxx20::bit_cast<uint64_t>(V) & UINT64_C(0x7fffffffffffffff);
    return cxx20::bit_cast<T>(Bits);
  }
#else
  return std::fabs(V);
#endif
}

static const AST::Instruction &recoverASTInstr(const RegExecState *State,
                                               const RegInstr *IP) noexcept {
  const RegProgram *P = State->CurProg;
  const auto CodeIdx = static_cast<size_t>(IP - P->Code.data());
  const uint32_t WasmIdx = P->InstrMap[CodeIdx];
  return P->FuncInst->getInstrs()[WasmIdx];
}

#if defined(__GNUC__) || defined(__clang__)
#define WASMEDGE_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define WASMEDGE_NOINLINE __declspec(noinline)
#else
#define WASMEDGE_NOINLINE
#endif

WASMEDGE_NOINLINE static bool failTrap(RegExecState *State,
                                       ErrCode Code) noexcept {
  State->TrapErr = Code;
  return false;
}

#if !WASMEDGE_REG_USE_MUSTTAIL
WASMEDGE_NOINLINE static bool failInterrupt(RegExecState *State) noexcept {
  if (State->StopToken->exchange(0, std::memory_order_relaxed) != 0) {
    spdlog::error(ErrCode::Value::Interrupted);
    return failTrap(State, ErrCode::Value::Interrupted);
  }
  return true;
}
#endif

WASMEDGE_NOINLINE static bool failStackExhausted(RegExecState *State) noexcept {
  spdlog::error(ErrCode::Value::CallStackExhausted);
  return failTrap(State, ErrCode::Value::CallStackExhausted);
}

struct RegStackPos {
  ValVariant *FP;
  RegCallFrame *CSP;
};

// Grows the full stack within the budget. Returns the rebased FP and CSP by
// value, so that the dispatch loop keeps them in registers; null on failure.
WASMEDGE_NOINLINE static RegStackPos
growRegStack(RegExecState *State, ValVariant *FP, RegCallFrame *CSP) noexcept {
  RegStackArena &Arena = *State->Arena;
  const auto UsedSlots =
      static_cast<size_t>(FP - State->SlotBase) + State->CurProg->FrameSlots;
  const auto UsedFrames = static_cast<size_t>(CSP - State->CallBase) + 1U;
  const auto CurSlots = static_cast<size_t>(State->SlotEnd - State->SlotBase);
  const auto CurFrames = static_cast<size_t>(State->CallEnd - State->CallBase);
  // A callee frame starts inside the caller frame and has at most
  // kMaxFastSlots slots.
  const bool NeedFrames = UsedFrames + 1U > CurFrames;
  const bool NeedSlots = UsedSlots + kMaxFastSlots > CurSlots;
  if (unlikely(NeedFrames && CurFrames >= State->MaxFrames)) {
    return {nullptr, nullptr};
  }
  if (NeedSlots && CurSlots < State->MaxSlots) {
    const size_t NewSlots =
        (CurSlots > State->MaxSlots / 2U) ? State->MaxSlots : CurSlots * 2U;
    if (NewSlots > Arena.CapSlots) {
      const auto OldBase = reinterpret_cast<uintptr_t>(Arena.Slots);
      if (unlikely(!Arena.growSlots(NewSlots, UsedSlots))) {
        return {nullptr, nullptr};
      }
      const auto NewBase = reinterpret_cast<uintptr_t>(Arena.Slots);
      const auto Rebase = [OldBase, NewBase](ValVariant *P) noexcept {
        return reinterpret_cast<ValVariant *>(
            NewBase + (reinterpret_cast<uintptr_t>(P) - OldBase));
      };
      FP = Rebase(FP);
      for (RegCallFrame *F = State->CallBase; F <= CSP; ++F) {
        F->CallerFP = Rebase(F->CallerFP);
      }
    }
    State->SlotBase = Arena.Slots;
    State->SlotEnd = Arena.Slots + NewSlots;
    State->CurSlotLimit = State->SlotEnd - State->CurProg->FrameSlots;
  } else if (!NeedFrames) {
    return {nullptr, nullptr};
  }
  // The frames move last. If that fails, the CSP of the caller stays valid.
  if (NeedFrames) {
    const size_t NewFrames =
        (CurFrames > State->MaxFrames / 2U) ? State->MaxFrames : CurFrames * 2U;
    if (NewFrames > Arena.CapFrames) {
      const auto CSPIdx = static_cast<size_t>(CSP - Arena.Frames);
      if (unlikely(!Arena.growFrames(NewFrames, UsedFrames))) {
        return {nullptr, nullptr};
      }
      CSP = Arena.Frames + CSPIdx;
    }
    State->CallBase = Arena.Frames;
    State->CallEnd = Arena.Frames + NewFrames;
  }
  return {FP, CSP};
}

WASMEDGE_NOINLINE static bool failUnreachable(RegExecState *State,
                                              const RegInstr *IP) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(ErrCode::Value::Unreachable);
  spdlog::error(ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
  return failTrap(State, ErrCode::Value::Unreachable);
}

WASMEDGE_NOINLINE static bool failMemOOB(RegExecState *State,
                                         const RegInstr *IP, uint64_t EA,
                                         uint32_t Len,
                                         uint64_t MemSize) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(ErrCode::Value::MemoryOutOfBounds);
  spdlog::error(ErrInfo::InfoBoundary(EA, Len, MemSize));
  spdlog::error(ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
  return failTrap(State, ErrCode::Value::MemoryOutOfBounds);
}

template <typename T>
WASMEDGE_NOINLINE static bool failDivOrOverflow(RegExecState *State,
                                                const RegInstr *IP, ErrCode Err,
                                                T V1, T V2) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(Err);
  spdlog::error(ErrInfo::InfoInstruction(
      Instr.getOpCode(), Instr.getOffset(), {ValVariant(V1), ValVariant(V2)},
      {ValTypeFromType<T>(), ValTypeFromType<T>()}, std::is_signed_v<T>));
  return failTrap(State, Err);
}

template <typename TIn>
WASMEDGE_NOINLINE static bool failFloatTrunc(RegExecState *State,
                                             const RegInstr *IP, ErrCode Err,
                                             TIn Z) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(Err);
  spdlog::error(ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset(),
                                         {ValVariant(Z)},
                                         {ValTypeFromType<TIn>()}));
  return failTrap(State, Err);
}

WASMEDGE_NOINLINE static bool failCastNull(RegExecState *State,
                                           const RegInstr *IP) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(ErrCode::Value::CastNullToNonNull);
  spdlog::error(ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
  return failTrap(State, ErrCode::Value::CastNullToNonNull);
}

WASMEDGE_NOINLINE static bool failNullFunc(RegExecState *State,
                                           const RegInstr *IP) noexcept {
  const auto &Instr = recoverASTInstr(State, IP);
  spdlog::error(ErrCode::Value::AccessNullFunc);
  spdlog::error(ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
  return failTrap(State, ErrCode::Value::AccessNullFunc);
}

template <typename TIn, typename TOut>
static inline bool execTruncOp(RegExecState *State, const RegInstr *IP,
                               ValVariant *FP) noexcept {
  TIn Z = regAt<TIn>(FP, IP->B);
  if (unlikely(std::isnan(Z))) {
    return failFloatTrunc<TIn>(State, IP, ErrCode::Value::InvalidConvToInt, Z);
  }
  if (unlikely(std::isinf(Z))) {
    return failFloatTrunc<TIn>(State, IP, ErrCode::Value::IntegerOverflow, Z);
  }
  Z = std::trunc(Z);
  const TIn OutMin = static_cast<TIn>(std::numeric_limits<TOut>::min());
  const TIn OutMax = static_cast<TIn>(std::numeric_limits<TOut>::max());
  if constexpr (sizeof(TIn) > sizeof(TOut)) {
    if (unlikely(Z < OutMin || Z > OutMax)) {
      return failFloatTrunc<TIn>(State, IP, ErrCode::Value::IntegerOverflow, Z);
    }
  } else {
    if (unlikely(Z < OutMin || Z >= OutMax)) {
      return failFloatTrunc<TIn>(State, IP, ErrCode::Value::IntegerOverflow, Z);
    }
  }
  using UT = std::make_unsigned_t<TOut>;
  regAt<UT>(FP, IP->A) = static_cast<UT>(static_cast<TOut>(Z));
  return true;
}

template <typename TIn, typename TOut>
static inline void execTruncSatOp(ValVariant *FP, const RegInstr *IP) noexcept {
  using UT = std::make_unsigned_t<TOut>;
  TIn Z = regAt<TIn>(FP, IP->B);
  TOut Res;
  if (unlikely(std::isnan(Z))) {
    Res = static_cast<TOut>(0);
  } else if (unlikely(std::isinf(Z))) {
    Res = (Z < static_cast<TIn>(0)) ? std::numeric_limits<TOut>::min()
                                    : std::numeric_limits<TOut>::max();
  } else {
    Z = std::trunc(Z);
    const TIn OutMin = static_cast<TIn>(std::numeric_limits<TOut>::min());
    const TIn OutMax = static_cast<TIn>(std::numeric_limits<TOut>::max());
    if constexpr (sizeof(TIn) > sizeof(TOut)) {
      if (Z < OutMin) {
        Res = std::numeric_limits<TOut>::min();
      } else if (Z > OutMax) {
        Res = std::numeric_limits<TOut>::max();
      } else {
        Res = static_cast<TOut>(Z);
      }
    } else {
      if (Z < OutMin) {
        Res = std::numeric_limits<TOut>::min();
      } else if (Z >= OutMax) {
        Res = std::numeric_limits<TOut>::max();
      } else {
        Res = static_cast<TOut>(Z);
      }
    }
  }
  regAt<UT>(FP, IP->A) = static_cast<UT>(Res);
}

WASMEDGE_NOINLINE static bool execGeneralMemLoad(RegExecState *State,
                                                 const RegInstr *IP,
                                                 ValVariant *FP) noexcept {
  const RegMemAccess &MA = State->CurProg->MemAccesses[IP->UImm32];
  auto *MemInst = MA.MemInst;
  const auto AddrType = MemInst->getMemoryType().getLimit().getAddrType();
  const uint64_t Base = extractAddr(slotAt(FP, IP->B), AddrType);
  uint64_t EA = 0;
#if defined(_MSC_VER) && !defined(__clang__)
  const bool Overflow =
      (std::numeric_limits<uint64_t>::max() - MA.Offset < Base);
  EA = Base + MA.Offset;
#else
  const bool Overflow = __builtin_add_overflow(Base, MA.Offset, &EA);
#endif
  auto ReportOOB = [&](uint32_t Len) {
    const auto &Instr = recoverASTInstr(State, IP);
    spdlog::error(ErrCode::Value::MemoryOutOfBounds);
    spdlog::error(ErrInfo::InfoBoundary(EA, Len, MemInst->getSize(), true));
    spdlog::error(
        ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
    return failTrap(State, ErrCode::Value::MemoryOutOfBounds);
  };
  auto CheckLoad = [&](auto Res) -> bool {
    if (unlikely(!Res)) {
      const auto &Instr = recoverASTInstr(State, IP);
      spdlog::error(
          ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
      return failTrap(State, Res.error());
    }
    return true;
  };

  ValVariant &Dst = slotAt(FP, IP->A);
  switch (MA.OrigOp) {
  case OpCode::I32__load:
    return Overflow ? ReportOOB(4)
                    : CheckLoad(MemInst->loadValue<uint32_t>(
                          Dst.emplace<uint32_t>(), EA));
  case OpCode::I64__load:
    return Overflow ? ReportOOB(8)
                    : CheckLoad(MemInst->loadValue<uint64_t>(
                          Dst.emplace<uint64_t>(), EA));
  case OpCode::F32__load:
    return Overflow
               ? ReportOOB(4)
               : CheckLoad(MemInst->loadValue<float>(Dst.emplace<float>(), EA));
  case OpCode::F64__load:
    return Overflow ? ReportOOB(8)
                    : CheckLoad(MemInst->loadValue<double>(
                          Dst.emplace<double>(), EA));
  case OpCode::I32__load8_s:
    return Overflow ? ReportOOB(1)
                    : CheckLoad(MemInst->loadValue<int32_t, 1>(
                          Dst.emplace<int32_t>(), EA));
  case OpCode::I32__load8_u:
    return Overflow ? ReportOOB(1)
                    : CheckLoad(MemInst->loadValue<uint32_t, 1>(
                          Dst.emplace<uint32_t>(), EA));
  case OpCode::I32__load16_s:
    return Overflow ? ReportOOB(2)
                    : CheckLoad(MemInst->loadValue<int32_t, 2>(
                          Dst.emplace<int32_t>(), EA));
  case OpCode::I32__load16_u:
    return Overflow ? ReportOOB(2)
                    : CheckLoad(MemInst->loadValue<uint32_t, 2>(
                          Dst.emplace<uint32_t>(), EA));
  case OpCode::I64__load8_s:
    return Overflow ? ReportOOB(1)
                    : CheckLoad(MemInst->loadValue<int64_t, 1>(
                          Dst.emplace<int64_t>(), EA));
  case OpCode::I64__load8_u:
    return Overflow ? ReportOOB(1)
                    : CheckLoad(MemInst->loadValue<uint64_t, 1>(
                          Dst.emplace<uint64_t>(), EA));
  case OpCode::I64__load16_s:
    return Overflow ? ReportOOB(2)
                    : CheckLoad(MemInst->loadValue<int64_t, 2>(
                          Dst.emplace<int64_t>(), EA));
  case OpCode::I64__load16_u:
    return Overflow ? ReportOOB(2)
                    : CheckLoad(MemInst->loadValue<uint64_t, 2>(
                          Dst.emplace<uint64_t>(), EA));
  case OpCode::I64__load32_s:
    return Overflow ? ReportOOB(4)
                    : CheckLoad(MemInst->loadValue<int64_t, 4>(
                          Dst.emplace<int64_t>(), EA));
  case OpCode::I64__load32_u:
    return Overflow ? ReportOOB(4)
                    : CheckLoad(MemInst->loadValue<uint64_t, 4>(
                          Dst.emplace<uint64_t>(), EA));
  default:
    return failUnreachable(State, IP);
  }
}

WASMEDGE_NOINLINE static bool execGeneralMemStore(RegExecState *State,
                                                  const RegInstr *IP,
                                                  ValVariant *FP) noexcept {
  const RegMemAccess &MA = State->CurProg->MemAccesses[IP->UImm32];
  auto *MemInst = MA.MemInst;
  const auto AddrType = MemInst->getMemoryType().getLimit().getAddrType();
  const ValVariant Val = slotAt(FP, IP->A);
  const uint64_t Base = extractAddr(slotAt(FP, IP->B), AddrType);
  uint64_t EA = 0;
#if defined(_MSC_VER) && !defined(__clang__)
  const bool Overflow =
      (std::numeric_limits<uint64_t>::max() - MA.Offset < Base);
  EA = Base + MA.Offset;
#else
  const bool Overflow = __builtin_add_overflow(Base, MA.Offset, &EA);
#endif
  auto ReportOOB = [&](uint32_t Len) {
    const auto &Instr = recoverASTInstr(State, IP);
    spdlog::error(ErrCode::Value::MemoryOutOfBounds);
    spdlog::error(ErrInfo::InfoBoundary(EA, Len, MemInst->getSize(), true));
    spdlog::error(
        ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
    return failTrap(State, ErrCode::Value::MemoryOutOfBounds);
  };
  auto CheckStore = [&](auto Res) -> bool {
    if (unlikely(!Res)) {
      const auto &Instr = recoverASTInstr(State, IP);
      spdlog::error(
          ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
      return failTrap(State, Res.error());
    }
    return true;
  };

  switch (MA.OrigOp) {
  case OpCode::I32__store:
    return Overflow ? ReportOOB(4)
                    : CheckStore(MemInst->storeValue<uint32_t>(
                          Val.get<uint32_t>(), EA));
  case OpCode::I64__store:
    return Overflow ? ReportOOB(8)
                    : CheckStore(MemInst->storeValue<uint64_t>(
                          Val.get<uint64_t>(), EA));
  case OpCode::F32__store:
    return Overflow
               ? ReportOOB(4)
               : CheckStore(MemInst->storeValue<float>(Val.get<float>(), EA));
  case OpCode::F64__store:
    return Overflow
               ? ReportOOB(8)
               : CheckStore(MemInst->storeValue<double>(Val.get<double>(), EA));
  case OpCode::I32__store8:
    return Overflow ? ReportOOB(1)
                    : CheckStore(MemInst->storeValue<uint32_t, 1>(
                          Val.get<uint32_t>(), EA));
  case OpCode::I32__store16:
    return Overflow ? ReportOOB(2)
                    : CheckStore(MemInst->storeValue<uint32_t, 2>(
                          Val.get<uint32_t>(), EA));
  case OpCode::I64__store8:
    return Overflow ? ReportOOB(1)
                    : CheckStore(MemInst->storeValue<uint64_t, 1>(
                          Val.get<uint64_t>(), EA));
  case OpCode::I64__store16:
    return Overflow ? ReportOOB(2)
                    : CheckStore(MemInst->storeValue<uint64_t, 2>(
                          Val.get<uint64_t>(), EA));
  case OpCode::I64__store32:
    return Overflow ? ReportOOB(4)
                    : CheckStore(MemInst->storeValue<uint64_t, 4>(
                          Val.get<uint64_t>(), EA));
  default:
    return failUnreachable(State, IP);
  }
}

#if WASMEDGE_REG_USE_MUSTTAIL
using RegHandlerFn = bool (*)(const RegInstr *IP, ValVariant *FP,
                              uint8_t *MemBase, uint64_t MemSize,
                              RegExecState *State, RegCallFrame *CSP);
#endif

// The cache value of a function that the register compiler does not support.
const RegProgram UnsupportedRegProgram{};

} // namespace

/// Holds the instruction handlers and the dispatch code of the register IR.
class Executor::RegEngine {
public:
  WASMEDGE_NOINLINE static const Runtime::Instance::FunctionInstance *
  resolveIndirectCallee(RegExecState *State, const RegInstr *IP, ValVariant *FP,
                        const RegCallSite &Site) noexcept {
    const auto *ModInst = State->CurProg->ModInst;
    const auto *TabInst = Site.TabInst;
    const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
    const uint64_t Idx = extractAddr(slotAt(FP, IP->A), AddrType);
    if (unlikely(Idx >= TabInst->getSize())) {
      const auto &Instr = recoverASTInstr(State, IP);
      spdlog::error(ErrCode::Value::UndefinedElement);
      spdlog::error(
          ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset(), {Idx},
                                   {ValTypeFromAddressType(AddrType)}));
      failTrap(State, ErrCode::Value::UndefinedElement);
      return nullptr;
    }
    const RefVariant Ref = *TabInst->getRefAddr(Idx);
    const auto *FuncInst = retrieveFuncRef(Ref);
    if (unlikely(FuncInst == nullptr)) {
      const auto &Instr = recoverASTInstr(State, IP);
      spdlog::error(ErrCode::Value::UninitializedElement);
      spdlog::error(
          ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset(), {Idx},
                                   {ValTypeFromAddressType(AddrType)}));
      failTrap(State, ErrCode::Value::UninitializedElement);
      return nullptr;
    }
    if (unlikely(!Runtime::Matcher::matchRef(
            ModInst, ValType(TypeCode::Ref, Site.ExpTypeIdx), Ref))) {
      const auto &Instr = recoverASTInstr(State, IP);
      const auto &ExpDefType = *ModInst->unsafeGetType(Site.ExpTypeIdx);
      const auto &ExpFuncType = ExpDefType.getCompositeType().getFuncType();
      const auto &GotFuncType = FuncInst->getFuncType();
      spdlog::error(ErrCode::Value::IndirectCallTypeMismatch);
      spdlog::error(
          ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset(), {Idx},
                                   {ValTypeFromAddressType(AddrType)}));
      spdlog::error(ErrInfo::InfoMismatch(
          ExpFuncType.getParamTypes(), ExpFuncType.getReturnTypes(),
          GotFuncType.getParamTypes(), GotFuncType.getReturnTypes()));
      failTrap(State, ErrCode::Value::IndirectCallTypeMismatch);
      return nullptr;
    }
    return FuncInst;
  }

  WASMEDGE_NOINLINE static bool
  execExternalCall(RegExecState *State,
                   const Runtime::Instance::FunctionInstance &Callee,
                   const Runtime::Instance::ModuleInstance *CallerMod,
                   ValVariant *ArgsPtr, bool IsTailCall = false) noexcept {
    const bool IsHost = Callee.isHostFunction();
    if (!IsHost && !State->SubStack) {
      State->SubStack.emplace();
    }
    auto Res = State->Exec->callExternalFromReg(
        Callee, CallerMod, ArgsPtr,
        State->SubStack ? &*State->SubStack : nullptr);
    if (unlikely(!Res)) {
      const bool HasFrame =
          IsHost || State->SubStack->getFramesSpan().size() > 1U;
      // As in the AST interpreter: the caller is listed if the callee got a
      // frame, and a tail call replaces the frame of the caller.
      State->TraceCaller = !IsTailCall && HasFrame;
      State->TraceSubStack = !IsHost;
      // A host function that returns this code keeps its frame.
      State->TraceEmpty =
          !HasFrame && Res.error() == ErrCode::Value::UncaughtException;
      return failTrap(State, Res.error());
    }
    return true;
  }

  static void bindRegInstrTargets(Span<RegInstr> Code) noexcept {
#if WASMEDGE_REG_USE_MUSTTAIL
    static constexpr RegHandlerFn kMusttailTable[] = {
#define REG_HANDLER_PTR(Name) &op_##Name,
        WASMEDGE_REG_OP_LIST(REG_HANDLER_PTR)
#undef REG_HANDLER_PTR
    };
    for (auto &Instr : Code) {
      Instr.Target = reinterpret_cast<void *>(
          kMusttailTable[static_cast<size_t>(Instr.rawOp())]);
    }
#elif WASMEDGE_REG_USE_COMPUTED_GOTO
    void *const *GotoTable = nullptr;
    executeRegDispatch(nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                       &GotoTable);
    for (auto &Instr : Code) {
      Instr.Target = GotoTable[static_cast<size_t>(Instr.rawOp())];
    }
#else
    (void)Code;
#endif
  }

#if WASMEDGE_REG_USE_MUSTTAIL

#define DEFINE_OP(Name)                                                        \
  static bool op_##Name(                                                       \
      [[maybe_unused]] const RegInstr *IP, [[maybe_unused]] ValVariant *FP,    \
      [[maybe_unused]] uint8_t *MemBase, [[maybe_unused]] uint64_t MemSize,    \
      [[maybe_unused]] RegExecState *State,                                    \
      [[maybe_unused]] RegCallFrame *CSP)

#define DISPATCH_TARGET(NextIP, NextTarget, NextFP, NextMemBase, NextMemSize,  \
                        NextCSP)                                               \
  do {                                                                         \
    [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(NextTarget)(     \
        (NextIP), (NextFP), (NextMemBase), (NextMemSize), State, (NextCSP));   \
  } while (0)

#define DISPATCH_AT_CSP(NextIP, NextFP, NextMemBase, NextMemSize, NextCSP)     \
  do {                                                                         \
    const RegInstr *_NIP = (NextIP);                                           \
    [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(_NIP->Target)(   \
        _NIP, (NextFP), (NextMemBase), (NextMemSize), State, (NextCSP));       \
  } while (0)

#define DISPATCH_AT(NextIP, NextFP, NextMemBase, NextMemSize)                  \
  DISPATCH_AT_CSP((NextIP), (NextFP), (NextMemBase), (NextMemSize), CSP)

#define DISPATCH_NEXT() DISPATCH_AT(IP + 1, FP, MemBase, MemSize)

#endif

// The stack is full. Grows it and runs the call handler again, or traps.
// Use it only before the handler writes a register, a frame, or the memory.
#if WASMEDGE_REG_USE_MUSTTAIL
  WASMEDGE_NOINLINE static bool
  trapStackExhausted(const RegInstr *IP, ValVariant *FP, uint8_t *MemBase,
                     uint64_t MemSize, RegExecState *State, RegCallFrame *CSP) {
    const RegStackPos Pos = growRegStack(State, FP, CSP);
    if (unlikely(Pos.FP == nullptr)) {
      State->CSP = CSP;
      return failStackExhausted(State);
    }
    [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(IP->Target)(
        IP, Pos.FP, MemBase, MemSize, State, Pos.CSP);
  }
#define GROW_STACK_OR_TRAP()                                                   \
  do {                                                                         \
    [[clang::musttail]] return trapStackExhausted(IP, FP, MemBase, MemSize,    \
                                                  State, CSP);                 \
  } while (0)
#else
#define GROW_STACK_OR_TRAP()                                                   \
  do {                                                                         \
    const RegStackPos Pos = growRegStack(State, FP, CSP);                      \
    if (unlikely(Pos.FP == nullptr)) {                                         \
      State->CSP = CSP;                                                        \
      return failStackExhausted(State);                                        \
    }                                                                          \
    FP = Pos.FP;                                                               \
    CSP = Pos.CSP;                                                             \
    DISPATCH_SAME();                                                           \
  } while (0)
#endif

#if WASMEDGE_REG_USE_MUSTTAIL
#define DISPATCH_TRAP(TrapFn)                                                  \
  do {                                                                         \
    [[clang::musttail]] return (TrapFn)(IP, FP, MemBase, MemSize, State, CSP); \
  } while (0)

  WASMEDGE_NOINLINE static bool
  trapInterrupt(const RegInstr *ResumeIP, ValVariant *FP, uint8_t *MemBase,
                uint64_t MemSize, RegExecState *State, RegCallFrame *CSP) {
    if (State->StopToken->exchange(0, std::memory_order_relaxed) != 0) {
      State->CSP = CSP;
      spdlog::error(ErrCode::Value::Interrupted);
      return failTrap(State, ErrCode::Value::Interrupted);
    }
    [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(ResumeIP->Target)(
        ResumeIP, FP, MemBase, MemSize, State, CSP);
  }

  WASMEDGE_NOINLINE static bool
  slowCallSameMod(const RegInstr *IP, ValVariant *FP, uint8_t *MemBase,
                  uint64_t MemSize, RegExecState *State, RegCallFrame *CSP) {
    const RegProgram *CallerProg = State->CurProg;
    const RegCallSite &Site = CallerProg->CallSites[IP->UImm32];
    const RegProgram *CalleeProg = getOrCompileRegProgram(*Site.CalleeFunc);
    if (CalleeProg != nullptr) {
      Site.ResolvedProg.store(CalleeProg, std::memory_order_release);
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      ValVariant *EndFP = NewFP + CalleeProg->FrameSlots;
      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(EndFP > State->SlotEnd || NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      initCalleeLocals(*CalleeProg, NewFP);
      const RegInstr *RetIP = IP + 1;
      NextCSP->RetIP = RetIP;
      NextCSP->RetTarget = RetIP->Target;
      NextCSP->CallerFP = FP;
      NextCSP->CallerProg = CallerProg;
      setActiveProg(State, CalleeProg);
      const RegInstr *Entry = State->CurEntry;
      [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(
          State->CurEntryTarget)(Entry, NewFP, MemBase, MemSize, State,
                                 NextCSP);
    }
    auto *ArgsPtr = reinterpret_cast<ValVariant *>(
        reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
    State->CSP = CSP;
    if (unlikely(!execExternalCall(State, *Site.CalleeFunc, CallerProg->ModInst,
                                   ArgsPtr))) {
      return false;
    }
    if (auto *M0 = CallerProg->ModMem0) {
      MemBase = M0->getDataPtr();
      MemSize = M0->getSize();
    }
    const RegInstr *NextIP = IP + 1;
    [[clang::musttail]] return reinterpret_cast<RegHandlerFn>(NextIP->Target)(
        NextIP, FP, MemBase, MemSize, State, CSP);
  }
#else
#define DISPATCH_TRAP(TrapFn)                                                  \
  return (TrapFn)(IP, FP, MemBase, MemSize, State, CSP)
#endif

  template <typename T>
  WASMEDGE_NOINLINE static bool trapDivZero(const RegInstr *IP, ValVariant *FP,
                                            [[maybe_unused]] uint8_t *MemBase,
                                            [[maybe_unused]] uint64_t MemSize,
                                            RegExecState *State,
                                            RegCallFrame *CSP) {
    State->CSP = CSP;
    return failDivOrOverflow<T>(State, IP, ErrCode::Value::DivideByZero,
                                regAt<T>(FP, IP->B), regAt<T>(FP, IP->C));
  }

  template <typename T>
  WASMEDGE_NOINLINE static bool
  trapDivOverflow(const RegInstr *IP, ValVariant *FP,
                  [[maybe_unused]] uint8_t *MemBase,
                  [[maybe_unused]] uint64_t MemSize, RegExecState *State,
                  RegCallFrame *CSP) {
    State->CSP = CSP;
    return failDivOrOverflow<T>(State, IP, ErrCode::Value::IntegerOverflow,
                                regAt<T>(FP, IP->B), regAt<T>(FP, IP->C));
  }

  template <uint32_t Len>
  WASMEDGE_NOINLINE static bool
  trapMemOOB32(const RegInstr *IP, ValVariant *FP,
               [[maybe_unused]] uint8_t *MemBase, uint64_t MemSize,
               RegExecState *State, RegCallFrame *CSP) {
    State->CSP = CSP;
    const uint32_t Addr = regAt<uint32_t>(FP, IP->B);
    const uint64_t EA =
        static_cast<uint64_t>(Addr) + static_cast<uint64_t>(IP->UImm32);
    return failMemOOB(State, IP, EA, Len, MemSize);
  }

  template <uint32_t Len>
  WASMEDGE_NOINLINE static bool
  trapMemOOBStore8Imm(const RegInstr *IP, ValVariant *FP,
                      [[maybe_unused]] uint8_t *MemBase, uint64_t MemSize,
                      RegExecState *State, RegCallFrame *CSP) {
    State->CSP = CSP;
    const uint32_t Addr = regAt<uint32_t>(FP, IP->A);
    const uint64_t EA =
        static_cast<uint64_t>(Addr) + static_cast<uint64_t>(IP->UImm32);
    return failMemOOB(State, IP, EA, Len, MemSize);
  }

  template <uint32_t Len>
  WASMEDGE_NOINLINE static bool
  trapMemOOBBaseShl(const RegInstr *IP, ValVariant *FP,
                    [[maybe_unused]] uint8_t *MemBase, uint64_t MemSize,
                    RegExecState *State, RegCallFrame *CSP) {
    State->CSP = CSP;
    const uint32_t Addr32 =
        regAt<uint32_t>(FP, IP->B) + (regAt<uint32_t>(FP, IP->C) << IP->D);
    return failMemOOB(State, IP, static_cast<uint64_t>(Addr32), Len, MemSize);
  }

  template <uint32_t Len>
  WASMEDGE_NOINLINE static bool
  trapMemOOBAddrA(const RegInstr *IP, ValVariant *FP,
                  [[maybe_unused]] uint8_t *MemBase, uint64_t MemSize,
                  RegExecState *State, RegCallFrame *CSP) {
    State->CSP = CSP;
    const uint32_t Addr32 = regAt<uint32_t>(FP, IP->A);
    return failMemOOB(State, IP, static_cast<uint64_t>(Addr32), Len, MemSize);
  }

  template <uint32_t Len>
  WASMEDGE_NOINLINE static bool
  trapMemOOBAddrC(const RegInstr *IP, ValVariant *FP,
                  [[maybe_unused]] uint8_t *MemBase, uint64_t MemSize,
                  RegExecState *State, RegCallFrame *CSP) {
    State->CSP = CSP;
    const uint32_t Addr32 = regAt<uint32_t>(FP, IP->C);
    return failMemOOB(State, IP, static_cast<uint64_t>(Addr32), Len, MemSize);
  }

// Polls the stop token. If another execution took the stop request, execution
// continues at ResumeIP. Pass IP only when the handler has written nothing.
#if WASMEDGE_REG_USE_MUSTTAIL
#define POLL_INTERRUPT(ResumeIP)                                               \
  do {                                                                         \
    if (unlikely(State->StopToken->load(std::memory_order_relaxed) != 0)) {    \
      [[clang::musttail]] return trapInterrupt((ResumeIP), FP, MemBase,        \
                                               MemSize, State, CSP);           \
    }                                                                          \
  } while (0)
#else
#define POLL_INTERRUPT(ResumeIP)                                               \
  do {                                                                         \
    if (unlikely(State->StopToken->load(std::memory_order_relaxed) != 0)) {    \
      State->CSP = CSP;                                                        \
      if (!failInterrupt(State)) {                                             \
        return false;                                                          \
      }                                                                        \
    }                                                                          \
  } while (0)
#endif

#define CHECK_BACKEDGE_INTERRUPT(OffsetExpr)                                   \
  do {                                                                         \
    if ((OffsetExpr) <= 0) {                                                   \
      POLL_INTERRUPT(IP + (OffsetExpr));                                       \
    }                                                                          \
  } while (0)

#define CHECK_CALL_INTERRUPT() POLL_INTERRUPT(IP)

#if !WASMEDGE_REG_USE_MUSTTAIL
  static bool executeRegDispatch(const RegInstr *IP, ValVariant *FP,
                                 uint8_t *MemBase, uint64_t MemSize,
                                 RegExecState *State, RegCallFrame *CSP,
                                 void *const **OutTable) noexcept {
#if WASMEDGE_REG_USE_COMPUTED_GOTO
    static void *const kGotoTable[] = {
#define REG_LABEL_PTR(Name) &&lbl_##Name,
        WASMEDGE_REG_OP_LIST(REG_LABEL_PTR)
#undef REG_LABEL_PTR
    };
    if (unlikely(OutTable != nullptr)) {
      *OutTable = kGotoTable;
      return true;
    }
#define DEFINE_OP(Name) lbl_##Name:
#define DISPATCH_TARGET(NextIP, NextTarget, NextFP, NextMemBase, NextMemSize,  \
                        NextCSP)                                               \
  do {                                                                         \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    CSP = (NextCSP);                                                           \
    goto *(NextTarget);                                                        \
  } while (0)
#define DISPATCH_AT_CSP(NextIP, NextFP, NextMemBase, NextMemSize, NextCSP)     \
  do {                                                                         \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    CSP = (NextCSP);                                                           \
    goto *(IP->Target);                                                        \
  } while (0)
#define DISPATCH_AT(NextIP, NextFP, NextMemBase, NextMemSize)                  \
  do {                                                                         \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    goto *(IP->Target);                                                        \
  } while (0)
#define DISPATCH_NEXT()                                                        \
  do {                                                                         \
    ++IP;                                                                      \
    goto *(IP->Target);                                                        \
  } while (0)
#define DISPATCH_SAME() goto *(IP->Target)
    goto *(IP->Target);
#else
    (void)OutTable;
#define DEFINE_OP(Name) case RegOp::Name:
#define DISPATCH_TARGET(NextIP, NextTarget, NextFP, NextMemBase, NextMemSize,  \
                        NextCSP)                                               \
  do {                                                                         \
    (void)(NextTarget);                                                        \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    CSP = (NextCSP);                                                           \
    goto next_switch_iter;                                                     \
  } while (0)
#define DISPATCH_AT_CSP(NextIP, NextFP, NextMemBase, NextMemSize, NextCSP)     \
  do {                                                                         \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    CSP = (NextCSP);                                                           \
    goto next_switch_iter;                                                     \
  } while (0)
#define DISPATCH_AT(NextIP, NextFP, NextMemBase, NextMemSize)                  \
  do {                                                                         \
    IP = (NextIP);                                                             \
    FP = (NextFP);                                                             \
    MemBase = (NextMemBase);                                                   \
    MemSize = (NextMemSize);                                                   \
    goto next_switch_iter;                                                     \
  } while (0)
#define DISPATCH_NEXT()                                                        \
  do {                                                                         \
    ++IP;                                                                      \
    goto next_switch_iter;                                                     \
  } while (0)
#define DISPATCH_SAME() goto next_switch_iter
    for (;;) {
    next_switch_iter:
      switch (IP->rawOp()) {
#endif
#endif

#define DO_FAST_RETURN()                                                       \
  do {                                                                         \
    const RegInstr *_RetIP = CSP->RetIP;                                       \
    void *_RetTarget = CSP->RetTarget;                                         \
    ValVariant *_CallerFP = CSP->CallerFP;                                     \
    const RegProgram *_CallerProg = CSP->CallerProg;                           \
    RegCallFrame *_PrevCSP = CSP - 1;                                          \
    if (unlikely(_CallerProg != State->CurProg)) {                             \
      setActiveProg(State, _CallerProg);                                       \
    }                                                                          \
    DISPATCH_TARGET(_RetIP, _RetTarget, _CallerFP, MemBase, MemSize,           \
                    _PrevCSP);                                                 \
  } while (0)

    DEFINE_OP(ExitSuccess) {
      (void)IP;
      (void)FP;
      (void)MemBase;
      (void)MemSize;
      (void)State;
      (void)CSP;
      return true;
    }

    DEFINE_OP(RestoreCallerMemAndRet) {
      (void)IP;
      uint8_t *NewMemBase = nullptr;
      uint64_t NewMemSize = 0;
      if (auto *M0 = State->CurProg->ModMem0) {
        NewMemBase = M0->getDataPtr();
        NewMemSize = M0->getSize();
      }
      const RegInstr *RealRetIP = State->SavedRets.back();
      State->SavedRets.pop_back();
      DISPATCH_AT(RealRetIP, FP, NewMemBase, NewMemSize);
    }

    DEFINE_OP(Unreachable) {
      (void)FP;
      (void)MemBase;
      (void)MemSize;
      State->CSP = CSP;
      return failUnreachable(State, IP);
    }

    DEFINE_OP(Jump) {
      const int32_t Off = IP->SImm32;
      CHECK_BACKEDGE_INTERRUPT(Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(BrIfZ32) {
      if (regAt<uint32_t>(FP, IP->A) == 0U) {
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(BrIfNZ32) {
      if (regAt<uint32_t>(FP, IP->A) != 0U) {
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(BrTable) {
      const uint32_t Val = regAt<uint32_t>(FP, IP->A);
      const auto &Tab = State->CurProg->BrTables[IP->UImm32];
      const auto DefaultIdx = static_cast<uint32_t>(Tab.size() - 1);
      const int32_t Off = Tab[Val < DefaultIdx ? Val : DefaultIdx];
      CHECK_BACKEDGE_INTERRUPT(Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(BrOnNull) {
      if (slotAt(FP, IP->A).get<RefVariant>().isNull()) {
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(BrOnNonNull) {
      const ValVariant V = slotAt(FP, IP->B);
      if (!V.get<RefVariant>().isNull()) {
        slotAt(FP, IP->A) = V;
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(Ret0) { DO_FAST_RETURN(); }

    DEFINE_OP(RetR0) { DO_FAST_RETURN(); }

    DEFINE_OP(Ret1) {
      FP[0] = slotAt(FP, IP->A);
      DO_FAST_RETURN();
    }

    DEFINE_OP(RetN) {
      const ValVariant *Src = &slotAt(FP, IP->A);
      if (Src != FP) {
        std::memmove(FP, Src, IP->B * sizeof(ValVariant));
      }
      DO_FAST_RETURN();
    }

    DEFINE_OP(Add32Ret) {
      const uint32_t Res =
          regAt<uint32_t>(FP, IP->B) + regAt<uint32_t>(FP, IP->C);
      FP[0].get<uint32_t>() = Res;
      DO_FAST_RETURN();
    }

    DEFINE_OP(Sub32Ret) {
      const uint32_t Res =
          regAt<uint32_t>(FP, IP->B) - regAt<uint32_t>(FP, IP->C);
      FP[0].get<uint32_t>() = Res;
      DO_FAST_RETURN();
    }

    DEFINE_OP(CallSelfFast) {
      CHECK_CALL_INTERRUPT();
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + IP->A);
      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NewFP > State->CurSlotLimit || NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      const RegInstr *RetIP = IP + 1;
      NextCSP->RetIP = RetIP;
      NextCSP->RetTarget = RetIP->Target;
      NextCSP->CallerFP = FP;
      NextCSP->CallerProg = State->CurProg;
      DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP, MemBase,
                      MemSize, NextCSP);
    }

    DEFINE_OP(CallSelf1AddImm) {
      CHECK_CALL_INTERRUPT();
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + IP->A);
      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NewFP > State->CurSlotLimit || NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      NewFP[0].get<uint32_t>() =
          regAt<uint32_t>(FP, IP->C) +
          static_cast<uint32_t>(static_cast<int32_t>(asSImm16(IP->D)));
      const RegInstr *RetIP = IP + 1;
      NextCSP->RetIP = RetIP;
      NextCSP->RetTarget = RetIP->Target;
      NextCSP->CallerFP = FP;
      NextCSP->CallerProg = State->CurProg;
      DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP, MemBase,
                      MemSize, NextCSP);
    }

    DEFINE_OP(CallSelf2Regs) {
      CHECK_CALL_INTERRUPT();
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + IP->A);
      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NewFP > State->CurSlotLimit || NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      const ValVariant V0 = slotAt(FP, IP->C);
      const ValVariant V1 = slotAt(FP, IP->D);
      NewFP[0] = V0;
      NewFP[1] = V1;
      const RegInstr *RetIP = IP + 1;
      NextCSP->RetIP = RetIP;
      NextCSP->RetTarget = RetIP->Target;
      NextCSP->CallerFP = FP;
      NextCSP->CallerProg = State->CurProg;
      DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP, MemBase,
                      MemSize, NextCSP);
    }

    DEFINE_OP(CallSameMod) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CallerProg = State->CurProg;
      const RegCallSite &Site = CallerProg->CallSites[IP->UImm32];
      const RegProgram *CalleeProg =
          Site.ResolvedProg.load(std::memory_order_acquire);
      if (unlikely(CalleeProg == nullptr)) {
#if WASMEDGE_REG_USE_MUSTTAIL
        [[clang::musttail]] return slowCallSameMod(IP, FP, MemBase, MemSize,
                                                   State, CSP);
#else
      CalleeProg = getOrCompileRegProgram(*Site.CalleeFunc);
      if (CalleeProg != nullptr) {
        Site.ResolvedProg.store(CalleeProg, std::memory_order_release);
      } else {
        auto *ArgsPtr = reinterpret_cast<ValVariant *>(
            reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
        State->CSP = CSP;
        if (unlikely(!execExternalCall(State, *Site.CalleeFunc,
                                       CallerProg->ModInst, ArgsPtr))) {
          return false;
        }
        if (auto *M0 = CallerProg->ModMem0) {
          MemBase = M0->getDataPtr();
          MemSize = M0->getSize();
        }
        DISPATCH_NEXT();
      }
#endif
      }

      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      ValVariant *EndFP = NewFP + CalleeProg->FrameSlots;
      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(EndFP > State->SlotEnd || NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      initCalleeLocals(*CalleeProg, NewFP);
      const RegInstr *RetIP = IP + 1;
      NextCSP->RetIP = RetIP;
      NextCSP->RetTarget = RetIP->Target;
      NextCSP->CallerFP = FP;
      NextCSP->CallerProg = CallerProg;
      setActiveProg(State, CalleeProg);
      DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP, MemBase,
                      MemSize, NextCSP);
    }

    DEFINE_OP(CallGeneral) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CallerProg = State->CurProg;
      const RegCallSite &Site = CallerProg->CallSites[IP->UImm32];
      const auto *Callee = Site.CalleeFunc;
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      if (Callee->isWasmFunction()) {
        const RegProgram *CalleeProg =
            Site.ResolvedProg.load(std::memory_order_acquire);
        if (unlikely(CalleeProg == nullptr)) {
          CalleeProg = getOrCompileRegProgram(*Callee);
          if (CalleeProg != nullptr) {
            Site.ResolvedProg.store(CalleeProg, std::memory_order_release);
          }
        }
        if (CalleeProg != nullptr) {
          ValVariant *EndFP = NewFP + CalleeProg->FrameSlots;
          RegCallFrame *NextCSP = CSP + 1;
          if (unlikely(EndFP > State->SlotEnd || NextCSP >= State->CallEnd)) {
            GROW_STACK_OR_TRAP();
          }
          initCalleeLocals(*CalleeProg, NewFP);
          const RegInstr *RetIP = IP + 1;
          NextCSP->RetIP = RetIP;
          NextCSP->RetTarget = RetIP->Target;
          NextCSP->CallerFP = FP;
          NextCSP->CallerProg = CallerProg;
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP,
                          CalleeMemBase, CalleeMemSize, NextCSP);
        }
      }

      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      State->CSP = CSP;
      if (unlikely(
              !execExternalCall(State, *Callee, CallerProg->ModInst, NewFP))) {
        return false;
      }
      if (auto *M0 = CallerProg->ModMem0) {
        MemBase = M0->getDataPtr();
        MemSize = M0->getSize();
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TailCallSameMod) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CurProg = State->CurProg;
      const RegCallSite &Site = CurProg->CallSites[IP->UImm32];
      const RegProgram *CalleeProg =
          Site.ResolvedProg.load(std::memory_order_acquire);
      if (unlikely(CalleeProg == nullptr)) {
        CalleeProg = getOrCompileRegProgram(*Site.CalleeFunc);
        if (CalleeProg != nullptr) {
          Site.ResolvedProg.store(CalleeProg, std::memory_order_release);
        } else {
          auto *ArgsPtr = reinterpret_cast<ValVariant *>(
              reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
          State->CSP = CSP;
          if (unlikely(!execExternalCall(State, *Site.CalleeFunc,
                                         CurProg->ModInst, ArgsPtr,
                                         /*IsTailCall=*/true))) {
            return false;
          }
          if (Site.CallByteOff != 0 && Site.RetsN > 0) {
            std::memmove(FP, ArgsPtr, Site.RetsN * sizeof(ValVariant));
          }
          if (auto *M0 = CurProg->ModMem0) {
            MemBase = M0->getDataPtr();
            MemSize = M0->getSize();
          }
          DO_FAST_RETURN();
        }
      }

      if (unlikely(FP + CalleeProg->FrameSlots > State->SlotEnd)) {
        GROW_STACK_OR_TRAP();
      }
      if (Site.CallByteOff != 0 && Site.ArgsN > 0) {
        std::memmove(FP, reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff,
                     Site.ArgsN * sizeof(ValVariant));
      }
      initCalleeLocals(*CalleeProg, FP);
      setActiveProg(State, CalleeProg);
      DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP, MemBase,
                      MemSize, CSP);
    }

    DEFINE_OP(TailCallGeneral) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CurProg = State->CurProg;
      const RegCallSite &Site = CurProg->CallSites[IP->UImm32];
      const auto *Callee = Site.CalleeFunc;
      auto *ArgsPtr = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);

      if (Callee->isWasmFunction()) {
        const RegProgram *CalleeProg =
            Site.ResolvedProg.load(std::memory_order_acquire);
        if (unlikely(CalleeProg == nullptr)) {
          CalleeProg = getOrCompileRegProgram(*Callee);
          if (CalleeProg != nullptr) {
            Site.ResolvedProg.store(CalleeProg, std::memory_order_release);
          }
        }
        if (CalleeProg != nullptr) {
          if (unlikely(FP + CalleeProg->FrameSlots > State->SlotEnd)) {
            GROW_STACK_OR_TRAP();
          }
          if (Site.CallByteOff != 0 && Site.ArgsN > 0) {
            std::memmove(FP, ArgsPtr, Site.ArgsN * sizeof(ValVariant));
          }
          initCalleeLocals(*CalleeProg, FP);
          if (CSP->CallerProg != nullptr &&
              CalleeProg->ModInst != CSP->CallerProg->ModInst &&
              CSP->RetIP != &State->RestoreMemSentinel) {
            State->SavedRets.push_back(CSP->RetIP);
            CSP->RetIP = &State->RestoreMemSentinel;
            CSP->RetTarget = State->RestoreMemSentinel.Target;
          }
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP,
                          CalleeMemBase, CalleeMemSize, CSP);
        }
      }

      State->CSP = CSP;
      if (unlikely(!execExternalCall(State, *Callee, CurProg->ModInst, ArgsPtr,
                                     /*IsTailCall=*/true))) {
        return false;
      }
      if (Site.CallByteOff != 0 && Site.RetsN > 0) {
        std::memmove(FP, ArgsPtr, Site.RetsN * sizeof(ValVariant));
      }
      const RegInstr *RetIP = CSP->RetIP;
      void *RetTarget = CSP->RetTarget;
      ValVariant *CallerFP = CSP->CallerFP;
      setActiveProg(State, CSP->CallerProg);
      RegCallFrame *PrevCSP = CSP - 1;
      uint8_t *NewMemBase = nullptr;
      uint64_t NewMemSize = 0;
      if (State->CurProg != nullptr && State->CurProg->ModMem0 != nullptr) {
        NewMemBase = State->CurProg->ModMem0->getDataPtr();
        NewMemSize = State->CurProg->ModMem0->getSize();
      }
      DISPATCH_TARGET(RetIP, RetTarget, CallerFP, NewMemBase, NewMemSize,
                      PrevCSP);
    }

    DEFINE_OP(CallIndirect) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CallerProg = State->CurProg;
      const RegCallSite &Site = CallerProg->CallSites[IP->UImm32];
      const auto *Callee = resolveIndirectCallee(State, IP, FP, Site);
      if (unlikely(Callee == nullptr)) {
        State->CSP = CSP;
        return false;
      }
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      if (Callee->isWasmFunction()) {
        if (const RegProgram *CalleeProg = getOrCompileRegProgram(*Callee)) {
          ValVariant *EndFP = NewFP + CalleeProg->FrameSlots;
          RegCallFrame *NextCSP = CSP + 1;
          if (unlikely(EndFP > State->SlotEnd || NextCSP >= State->CallEnd)) {
            GROW_STACK_OR_TRAP();
          }
          initCalleeLocals(*CalleeProg, NewFP);
          NextCSP->CallerFP = FP;
          NextCSP->CallerProg = CallerProg;
          if (CalleeProg->ModInst == CallerProg->ModInst) {
            const RegInstr *RetIP = IP + 1;
            NextCSP->RetIP = RetIP;
            NextCSP->RetTarget = RetIP->Target;
            setActiveProg(State, CalleeProg);
            DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP,
                            MemBase, MemSize, NextCSP);
          }
          State->SavedRets.push_back(IP + 1);
          NextCSP->RetIP = &State->RestoreMemSentinel;
          NextCSP->RetTarget = State->RestoreMemSentinel.Target;
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP,
                          CalleeMemBase, CalleeMemSize, NextCSP);
        }
      }

      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      State->CSP = CSP;
      if (unlikely(
              !execExternalCall(State, *Callee, CallerProg->ModInst, NewFP))) {
        return false;
      }
      if (auto *M0 = CallerProg->ModMem0) {
        MemBase = M0->getDataPtr();
        MemSize = M0->getSize();
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TailCallIndirect) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CurProg = State->CurProg;
      const RegCallSite &Site = CurProg->CallSites[IP->UImm32];
      const auto *Callee = resolveIndirectCallee(State, IP, FP, Site);
      if (unlikely(Callee == nullptr)) {
        State->CSP = CSP;
        return false;
      }
      auto *ArgsPtr = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      if (Callee->isWasmFunction()) {
        if (const RegProgram *CalleeProg = getOrCompileRegProgram(*Callee)) {
          if (unlikely(FP + CalleeProg->FrameSlots > State->SlotEnd)) {
            GROW_STACK_OR_TRAP();
          }
          if (Site.CallByteOff != 0 && Site.ArgsN > 0) {
            std::memmove(FP, ArgsPtr, Site.ArgsN * sizeof(ValVariant));
          }
          initCalleeLocals(*CalleeProg, FP);
          if (CalleeProg->ModInst == CurProg->ModInst) {
            setActiveProg(State, CalleeProg);
            DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP, MemBase,
                            MemSize, CSP);
          }
          if (CSP->CallerProg != nullptr &&
              CalleeProg->ModInst != CSP->CallerProg->ModInst &&
              CSP->RetIP != &State->RestoreMemSentinel) {
            State->SavedRets.push_back(CSP->RetIP);
            CSP->RetIP = &State->RestoreMemSentinel;
            CSP->RetTarget = State->RestoreMemSentinel.Target;
          }
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP,
                          CalleeMemBase, CalleeMemSize, CSP);
        }
      }

      State->CSP = CSP;
      if (unlikely(!execExternalCall(State, *Callee, CurProg->ModInst, ArgsPtr,
                                     /*IsTailCall=*/true))) {
        return false;
      }
      if (Site.CallByteOff != 0 && Site.RetsN > 0) {
        std::memmove(FP, ArgsPtr, Site.RetsN * sizeof(ValVariant));
      }
      const RegInstr *RetIP = CSP->RetIP;
      void *RetTarget = CSP->RetTarget;
      ValVariant *CallerFP = CSP->CallerFP;
      setActiveProg(State, CSP->CallerProg);
      RegCallFrame *PrevCSP = CSP - 1;
      uint8_t *NewMemBase = nullptr;
      uint64_t NewMemSize = 0;
      if (State->CurProg != nullptr && State->CurProg->ModMem0 != nullptr) {
        NewMemBase = State->CurProg->ModMem0->getDataPtr();
        NewMemSize = State->CurProg->ModMem0->getSize();
      }
      DISPATCH_TARGET(RetIP, RetTarget, CallerFP, NewMemBase, NewMemSize,
                      PrevCSP);
    }

    DEFINE_OP(CallRef) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CallerProg = State->CurProg;
      const RegCallSite &Site = CallerProg->CallSites[IP->UImm32];
      const RefVariant Ref = slotAt(FP, IP->A).get<RefVariant>();
      const auto *Callee = retrieveFuncRef(Ref);
      if (unlikely(Callee == nullptr)) {
        State->CSP = CSP;
        return failNullFunc(State, IP);
      }
      auto *NewFP = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      if (Callee->isWasmFunction()) {
        if (const RegProgram *CalleeProg = getOrCompileRegProgram(*Callee)) {
          ValVariant *EndFP = NewFP + CalleeProg->FrameSlots;
          RegCallFrame *NextCSP = CSP + 1;
          if (unlikely(EndFP > State->SlotEnd || NextCSP >= State->CallEnd)) {
            GROW_STACK_OR_TRAP();
          }
          initCalleeLocals(*CalleeProg, NewFP);
          NextCSP->CallerFP = FP;
          NextCSP->CallerProg = CallerProg;
          if (CalleeProg->ModInst == CallerProg->ModInst) {
            const RegInstr *RetIP = IP + 1;
            NextCSP->RetIP = RetIP;
            NextCSP->RetTarget = RetIP->Target;
            setActiveProg(State, CalleeProg);
            DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP,
                            MemBase, MemSize, NextCSP);
          }
          State->SavedRets.push_back(IP + 1);
          NextCSP->RetIP = &State->RestoreMemSentinel;
          NextCSP->RetTarget = State->RestoreMemSentinel.Target;
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, NewFP,
                          CalleeMemBase, CalleeMemSize, NextCSP);
        }
      }

      RegCallFrame *NextCSP = CSP + 1;
      if (unlikely(NextCSP >= State->CallEnd)) {
        GROW_STACK_OR_TRAP();
      }
      State->CSP = CSP;
      if (unlikely(
              !execExternalCall(State, *Callee, CallerProg->ModInst, NewFP))) {
        return false;
      }
      if (auto *M0 = CallerProg->ModMem0) {
        MemBase = M0->getDataPtr();
        MemSize = M0->getSize();
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TailCallRef) {
      CHECK_CALL_INTERRUPT();
      const RegProgram *CurProg = State->CurProg;
      const RegCallSite &Site = CurProg->CallSites[IP->UImm32];
      const RefVariant Ref = slotAt(FP, IP->A).get<RefVariant>();
      const auto *Callee = retrieveFuncRef(Ref);
      if (unlikely(Callee == nullptr)) {
        State->CSP = CSP;
        return failNullFunc(State, IP);
      }
      auto *ArgsPtr = reinterpret_cast<ValVariant *>(
          reinterpret_cast<uint8_t *>(FP) + Site.CallByteOff);
      if (Callee->isWasmFunction()) {
        if (const RegProgram *CalleeProg = getOrCompileRegProgram(*Callee)) {
          if (unlikely(FP + CalleeProg->FrameSlots > State->SlotEnd)) {
            GROW_STACK_OR_TRAP();
          }
          if (Site.CallByteOff != 0 && Site.ArgsN > 0) {
            std::memmove(FP, ArgsPtr, Site.ArgsN * sizeof(ValVariant));
          }
          initCalleeLocals(*CalleeProg, FP);
          if (CalleeProg->ModInst == CurProg->ModInst) {
            setActiveProg(State, CalleeProg);
            DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP, MemBase,
                            MemSize, CSP);
          }
          if (CSP->CallerProg != nullptr &&
              CalleeProg->ModInst != CSP->CallerProg->ModInst &&
              CSP->RetIP != &State->RestoreMemSentinel) {
            State->SavedRets.push_back(CSP->RetIP);
            CSP->RetIP = &State->RestoreMemSentinel;
            CSP->RetTarget = State->RestoreMemSentinel.Target;
          }
          setActiveProg(State, CalleeProg);
          uint8_t *CalleeMemBase = nullptr;
          uint64_t CalleeMemSize = 0;
          if (auto *M0 = CalleeProg->ModMem0) {
            CalleeMemBase = M0->getDataPtr();
            CalleeMemSize = M0->getSize();
          }
          DISPATCH_TARGET(State->CurEntry, State->CurEntryTarget, FP,
                          CalleeMemBase, CalleeMemSize, CSP);
        }
      }

      State->CSP = CSP;
      if (unlikely(!execExternalCall(State, *Callee, CurProg->ModInst, ArgsPtr,
                                     /*IsTailCall=*/true))) {
        return false;
      }
      if (Site.CallByteOff != 0 && Site.RetsN > 0) {
        std::memmove(FP, ArgsPtr, Site.RetsN * sizeof(ValVariant));
      }
      const RegInstr *RetIP = CSP->RetIP;
      void *RetTarget = CSP->RetTarget;
      ValVariant *CallerFP = CSP->CallerFP;
      setActiveProg(State, CSP->CallerProg);
      RegCallFrame *PrevCSP = CSP - 1;
      uint8_t *NewMemBase = nullptr;
      uint64_t NewMemSize = 0;
      if (State->CurProg != nullptr && State->CurProg->ModMem0 != nullptr) {
        NewMemBase = State->CurProg->ModMem0->getDataPtr();
        NewMemSize = State->CurProg->ModMem0->getSize();
      }
      DISPATCH_TARGET(RetIP, RetTarget, CallerFP, NewMemBase, NewMemSize,
                      PrevCSP);
    }

    DEFINE_OP(ReloadMem0) {
      if (auto *M0 = State->CurProg->ModMem0) {
        MemBase = M0->getDataPtr();
        MemSize = M0->getSize();
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MovSlot) {
      const ValVariant V = slotAt(FP, IP->B);
      slotAt(FP, IP->A) = V;
      DISPATCH_NEXT();
    }

    DEFINE_OP(CopySlots) {
      std::memmove(&slotAt(FP, IP->A), &slotAt(FP, IP->B),
                   IP->C * sizeof(ValVariant));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Const32) {
      regAt<uint32_t>(FP, IP->A) = IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Const64SImm32) {
      regAt<int64_t>(FP, IP->A) = static_cast<int64_t>(IP->SImm32);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Const64Pool) {
      regAt<uint64_t>(FP, IP->A) = State->CurProg->Consts64[IP->UImm32];
      DISPATCH_NEXT();
    }

    DEFINE_OP(Const128Pool) {
      slotAt(FP, IP->A) = State->CurProg->Consts128[IP->UImm32];
      DISPATCH_NEXT();
    }

    DEFINE_OP(Select) {
      const uint32_t Cond = regAt<uint32_t>(FP, IP->D);
      const ValVariant Chosen =
          (Cond != 0U) ? slotAt(FP, IP->B) : slotAt(FP, IP->C);
      slotAt(FP, IP->A) = Chosen;
      DISPATCH_NEXT();
    }

    DEFINE_OP(GlobalGet) {
      slotAt(FP, IP->A) = *State->CurProg->Globals[IP->UImm32];
      DISPATCH_NEXT();
    }

    DEFINE_OP(GlobalSet) {
      *State->CurProg->Globals[IP->UImm32] = slotAt(FP, IP->A);
      DISPATCH_NEXT();
    }

#define DEFINE_BR_CMP_REG(Name, T, OpSym)                                      \
  DEFINE_OP(Name) {                                                            \
    if (regAt<T>(FP, IP->A) OpSym regAt<T>(FP, IP->B)) {                       \
      const int32_t Off = IP->SImm32;                                          \
      CHECK_BACKEDGE_INTERRUPT(Off);                                           \
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);                             \
    }                                                                          \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_BR_CMP_REG(BrIfEq32, uint32_t, ==)
    DEFINE_BR_CMP_REG(BrIfNe32, uint32_t, !=)
    DEFINE_BR_CMP_REG(BrIfLtS32, int32_t, <)
    DEFINE_BR_CMP_REG(BrIfLtU32, uint32_t, <)
    DEFINE_BR_CMP_REG(BrIfGtS32, int32_t, >)
    DEFINE_BR_CMP_REG(BrIfGtU32, uint32_t, >)
    DEFINE_BR_CMP_REG(BrIfLeS32, int32_t, <=)
    DEFINE_BR_CMP_REG(BrIfLeU32, uint32_t, <=)
    DEFINE_BR_CMP_REG(BrIfGeS32, int32_t, >=)
    DEFINE_BR_CMP_REG(BrIfGeU32, uint32_t, >=)

    DEFINE_BR_CMP_REG(BrIfEq64, uint64_t, ==)
    DEFINE_BR_CMP_REG(BrIfNe64, uint64_t, !=)
    DEFINE_BR_CMP_REG(BrIfLtS64, int64_t, <)
    DEFINE_BR_CMP_REG(BrIfLtU64, uint64_t, <)
    DEFINE_BR_CMP_REG(BrIfGtS64, int64_t, >)
    DEFINE_BR_CMP_REG(BrIfGtU64, uint64_t, >)
    DEFINE_BR_CMP_REG(BrIfLeS64, int64_t, <=)
    DEFINE_BR_CMP_REG(BrIfLeU64, uint64_t, <=)
    DEFINE_BR_CMP_REG(BrIfGeS64, int64_t, >=)
    DEFINE_BR_CMP_REG(BrIfGeU64, uint64_t, >=)
#undef DEFINE_BR_CMP_REG

#define DEFINE_BR_CMP_IMM(Name, T, SignedImmT, OpSym)                          \
  DEFINE_OP(Name) {                                                            \
    const T Rhs = static_cast<T>(static_cast<SignedImmT>(asSImm16(IP->B)));    \
    if (regAt<T>(FP, IP->A) OpSym Rhs) {                                       \
      const int32_t Off = IP->SImm32;                                          \
      CHECK_BACKEDGE_INTERRUPT(Off);                                           \
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);                             \
    }                                                                          \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_BR_CMP_IMM(BrIfEq32Imm, uint32_t, int32_t, ==)
    DEFINE_BR_CMP_IMM(BrIfNe32Imm, uint32_t, int32_t, !=)
    DEFINE_BR_CMP_IMM(BrIfLtS32Imm, int32_t, int32_t, <)
    DEFINE_BR_CMP_IMM(BrIfLtU32Imm, uint32_t, int32_t, <)
    DEFINE_BR_CMP_IMM(BrIfGtS32Imm, int32_t, int32_t, >)
    DEFINE_BR_CMP_IMM(BrIfGtU32Imm, uint32_t, int32_t, >)
    DEFINE_BR_CMP_IMM(BrIfLeS32Imm, int32_t, int32_t, <=)
    DEFINE_BR_CMP_IMM(BrIfLeU32Imm, uint32_t, int32_t, <=)
    DEFINE_BR_CMP_IMM(BrIfGeS32Imm, int32_t, int32_t, >=)
    DEFINE_BR_CMP_IMM(BrIfGeU32Imm, uint32_t, int32_t, >=)

    DEFINE_BR_CMP_IMM(BrIfEq64Imm, uint64_t, int64_t, ==)
    DEFINE_BR_CMP_IMM(BrIfNe64Imm, uint64_t, int64_t, !=)
    DEFINE_BR_CMP_IMM(BrIfLtS64Imm, int64_t, int64_t, <)
    DEFINE_BR_CMP_IMM(BrIfLtU64Imm, uint64_t, int64_t, <)
    DEFINE_BR_CMP_IMM(BrIfGtS64Imm, int64_t, int64_t, >)
    DEFINE_BR_CMP_IMM(BrIfGtU64Imm, uint64_t, int64_t, >)
    DEFINE_BR_CMP_IMM(BrIfLeS64Imm, int64_t, int64_t, <=)
    DEFINE_BR_CMP_IMM(BrIfLeU64Imm, uint64_t, int64_t, <=)
    DEFINE_BR_CMP_IMM(BrIfGeS64Imm, int64_t, int64_t, >=)
    DEFINE_BR_CMP_IMM(BrIfGeU64Imm, uint64_t, int64_t, >=)
#undef DEFINE_BR_CMP_IMM

    DEFINE_OP(Add32ImmBr) {
      regAt<uint32_t>(FP, IP->A) +=
          static_cast<uint32_t>(static_cast<int32_t>(asSImm16(IP->B)));
      const int32_t Off = IP->SImm32;
      POLL_INTERRUPT(IP + Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(Add64ImmBr) {
      regAt<uint64_t>(FP, IP->A) +=
          static_cast<uint64_t>(static_cast<int64_t>(asSImm16(IP->B)));
      const int32_t Off = IP->SImm32;
      POLL_INTERRUPT(IP + Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(Add32RegBr) {
      regAt<uint32_t>(FP, IP->A) += regAt<uint32_t>(FP, IP->B);
      const int32_t Off = IP->SImm32;
      POLL_INTERRUPT(IP + Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(Add64RegBr) {
      regAt<uint64_t>(FP, IP->A) += regAt<uint64_t>(FP, IP->B);
      const int32_t Off = IP->SImm32;
      POLL_INTERRUPT(IP + Off);
      DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
    }

    DEFINE_OP(Eqz32) {
      regAt<uint32_t>(FP, IP->A) = (regAt<uint32_t>(FP, IP->B) == 0U) ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Clz32) {
      regAt<uint32_t>(FP, IP->A) = fastClz32(regAt<uint32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Ctz32) {
      regAt<uint32_t>(FP, IP->A) = fastCtz32(regAt<uint32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Popcnt32) {
      regAt<uint32_t>(FP, IP->A) = fastPopcnt32(regAt<uint32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Extend8S32) {
      const auto V = static_cast<int8_t>(regAt<uint32_t>(FP, IP->B));
      regAt<uint32_t>(FP, IP->A) =
          static_cast<uint32_t>(static_cast<int32_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Extend16S32) {
      const auto V = static_cast<int16_t>(regAt<uint32_t>(FP, IP->B));
      regAt<uint32_t>(FP, IP->A) =
          static_cast<uint32_t>(static_cast<int32_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(WrapI64) {
      regAt<uint32_t>(FP, IP->A) =
          static_cast<uint32_t>(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Add32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) + regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Sub32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) - regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Mul32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) * regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(DivS32) {
      const int32_t V1 = regAt<int32_t>(FP, IP->B);
      const int32_t V2 = regAt<int32_t>(FP, IP->C);
      if (unlikely(V2 == 0)) {
        DISPATCH_TRAP(trapDivZero<int32_t>);
      }
      if (unlikely(V1 == std::numeric_limits<int32_t>::min() && V2 == -1)) {
        DISPATCH_TRAP(trapDivOverflow<int32_t>);
      }
      regAt<int32_t>(FP, IP->A) = V1 / V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(DivU32) {
      const uint32_t V1 = regAt<uint32_t>(FP, IP->B);
      const uint32_t V2 = regAt<uint32_t>(FP, IP->C);
      if (unlikely(V2 == 0U)) {
        DISPATCH_TRAP(trapDivZero<uint32_t>);
      }
      regAt<uint32_t>(FP, IP->A) = V1 / V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(RemS32) {
      const int32_t V1 = regAt<int32_t>(FP, IP->B);
      const int32_t V2 = regAt<int32_t>(FP, IP->C);
      if (unlikely(V2 == 0)) {
        DISPATCH_TRAP(trapDivZero<int32_t>);
      }
      regAt<int32_t>(FP, IP->A) = unlikely(V2 == -1) ? 0 : (V1 % V2);
      DISPATCH_NEXT();
    }

    DEFINE_OP(RemU32) {
      const uint32_t V1 = regAt<uint32_t>(FP, IP->B);
      const uint32_t V2 = regAt<uint32_t>(FP, IP->C);
      if (unlikely(V2 == 0U)) {
        DISPATCH_TRAP(trapDivZero<uint32_t>);
      }
      regAt<uint32_t>(FP, IP->A) = V1 % V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(And32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) & regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Or32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) | regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) ^ regAt<uint32_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Shl32) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B)
                                   << (regAt<uint32_t>(FP, IP->C) & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrS32) {
      regAt<int32_t>(FP, IP->A) =
          regAt<int32_t>(FP, IP->B) >> (regAt<uint32_t>(FP, IP->C) & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrU32) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) >> (regAt<uint32_t>(FP, IP->C) & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotl32) {
      const uint32_t V = regAt<uint32_t>(FP, IP->B);
      const uint32_t K = regAt<uint32_t>(FP, IP->C) & 31U;
      regAt<uint32_t>(FP, IP->A) =
          (K == 0U) ? V : ((V << K) | (V >> (32U - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotr32) {
      const uint32_t V = regAt<uint32_t>(FP, IP->B);
      const uint32_t K = regAt<uint32_t>(FP, IP->C) & 31U;
      regAt<uint32_t>(FP, IP->A) =
          (K == 0U) ? V : ((V >> K) | (V << (32U - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Add32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) + IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Sub32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) - IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Mul32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) * IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(And32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) & IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Or32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) | IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B) ^ IP->UImm32;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Shl32Imm) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B)
                                   << (IP->UImm32 & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrS32Imm) {
      regAt<int32_t>(FP, IP->A) =
          regAt<int32_t>(FP, IP->B) >> (IP->UImm32 & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrU32Imm) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) >> (IP->UImm32 & 31U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotl32Imm) {
      const uint32_t V = regAt<uint32_t>(FP, IP->B);
      const uint32_t K = IP->UImm32 & 31U;
      regAt<uint32_t>(FP, IP->A) =
          (K == 0U) ? V : ((V << K) | (V >> (32U - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotr32Imm) {
      const uint32_t V = regAt<uint32_t>(FP, IP->B);
      const uint32_t K = IP->UImm32 & 31U;
      regAt<uint32_t>(FP, IP->A) =
          (K == 0U) ? V : ((V >> K) | (V << (32U - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(I32ShlAdd) {
      const uint32_t Base = regAt<uint32_t>(FP, IP->B);
      const uint32_t Idx = regAt<uint32_t>(FP, IP->C);
      regAt<uint32_t>(FP, IP->A) = Base + (Idx << IP->D);
      DISPATCH_NEXT();
    }

    DEFINE_OP(I32MulAdd) {
      const uint32_t M1 = regAt<uint32_t>(FP, IP->B);
      const uint32_t M2 = regAt<uint32_t>(FP, IP->C);
      const uint32_t Add = regAt<uint32_t>(FP, IP->D);
      regAt<uint32_t>(FP, IP->A) = (M1 * M2) + Add;
      DISPATCH_NEXT();
    }

#define DEFINE_REL_REG(Name, T, OpSym)                                         \
  DEFINE_OP(Name) {                                                            \
    regAt<uint32_t>(FP, IP->A) =                                               \
        (regAt<T>(FP, IP->B) OpSym regAt<T>(FP, IP->C)) ? 1U : 0U;             \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_REL_REG(Eq32, uint32_t, ==)
    DEFINE_REL_REG(Ne32, uint32_t, !=)
    DEFINE_REL_REG(LtS32, int32_t, <)
    DEFINE_REL_REG(LtU32, uint32_t, <)
    DEFINE_REL_REG(GtS32, int32_t, >)
    DEFINE_REL_REG(GtU32, uint32_t, >)
    DEFINE_REL_REG(LeS32, int32_t, <=)
    DEFINE_REL_REG(LeU32, uint32_t, <=)
    DEFINE_REL_REG(GeS32, int32_t, >=)
    DEFINE_REL_REG(GeU32, uint32_t, >=)
#undef DEFINE_REL_REG

#define DEFINE_REL32_IMM(Name, T, OpSym)                                       \
  DEFINE_OP(Name) {                                                            \
    regAt<uint32_t>(FP, IP->A) =                                               \
        (regAt<T>(FP, IP->B) OpSym static_cast<T>(IP->SImm32)) ? 1U : 0U;      \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_REL32_IMM(Eq32Imm, uint32_t, ==)
    DEFINE_REL32_IMM(Ne32Imm, uint32_t, !=)
    DEFINE_REL32_IMM(LtS32Imm, int32_t, <)
    DEFINE_REL32_IMM(LtU32Imm, uint32_t, <)
    DEFINE_REL32_IMM(GtS32Imm, int32_t, >)
    DEFINE_REL32_IMM(GtU32Imm, uint32_t, >)
    DEFINE_REL32_IMM(LeS32Imm, int32_t, <=)
    DEFINE_REL32_IMM(LeU32Imm, uint32_t, <=)
    DEFINE_REL32_IMM(GeS32Imm, int32_t, >=)
    DEFINE_REL32_IMM(GeU32Imm, uint32_t, >=)
#undef DEFINE_REL32_IMM

    DEFINE_OP(Eqz64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<uint64_t>(FP, IP->B) == 0ULL) ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(Clz64) {
      regAt<uint64_t>(FP, IP->A) = fastClz64(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Ctz64) {
      regAt<uint64_t>(FP, IP->A) = fastCtz64(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Popcnt64) {
      regAt<uint64_t>(FP, IP->A) = fastPopcnt64(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }

    DEFINE_OP(ExtendI32S) {
      const int32_t V = regAt<int32_t>(FP, IP->B);
      regAt<uint64_t>(FP, IP->A) =
          static_cast<uint64_t>(static_cast<int64_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(ExtendI32U) {
      const uint32_t V = regAt<uint32_t>(FP, IP->B);
      regAt<uint64_t>(FP, IP->A) = static_cast<uint64_t>(V);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Extend8S64) {
      const auto V = static_cast<int8_t>(regAt<uint64_t>(FP, IP->B));
      regAt<uint64_t>(FP, IP->A) =
          static_cast<uint64_t>(static_cast<int64_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Extend16S64) {
      const auto V = static_cast<int16_t>(regAt<uint64_t>(FP, IP->B));
      regAt<uint64_t>(FP, IP->A) =
          static_cast<uint64_t>(static_cast<int64_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Extend32S64) {
      const auto V = static_cast<int32_t>(regAt<uint64_t>(FP, IP->B));
      regAt<uint64_t>(FP, IP->A) =
          static_cast<uint64_t>(static_cast<int64_t>(V));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Add64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) + regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Sub64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) - regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Mul64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) * regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(DivS64) {
      const int64_t V1 = regAt<int64_t>(FP, IP->B);
      const int64_t V2 = regAt<int64_t>(FP, IP->C);
      if (unlikely(V2 == 0)) {
        DISPATCH_TRAP(trapDivZero<int64_t>);
      }
      if (unlikely(V1 == std::numeric_limits<int64_t>::min() && V2 == -1)) {
        DISPATCH_TRAP(trapDivOverflow<int64_t>);
      }
      regAt<int64_t>(FP, IP->A) = V1 / V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(DivU64) {
      const uint64_t V1 = regAt<uint64_t>(FP, IP->B);
      const uint64_t V2 = regAt<uint64_t>(FP, IP->C);
      if (unlikely(V2 == 0ULL)) {
        DISPATCH_TRAP(trapDivZero<uint64_t>);
      }
      regAt<uint64_t>(FP, IP->A) = V1 / V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(RemS64) {
      const int64_t V1 = regAt<int64_t>(FP, IP->B);
      const int64_t V2 = regAt<int64_t>(FP, IP->C);
      if (unlikely(V2 == 0)) {
        DISPATCH_TRAP(trapDivZero<int64_t>);
      }
      regAt<int64_t>(FP, IP->A) = unlikely(V2 == -1) ? 0 : (V1 % V2);
      DISPATCH_NEXT();
    }

    DEFINE_OP(RemU64) {
      const uint64_t V1 = regAt<uint64_t>(FP, IP->B);
      const uint64_t V2 = regAt<uint64_t>(FP, IP->C);
      if (unlikely(V2 == 0ULL)) {
        DISPATCH_TRAP(trapDivZero<uint64_t>);
      }
      regAt<uint64_t>(FP, IP->A) = V1 % V2;
      DISPATCH_NEXT();
    }

    DEFINE_OP(And64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) & regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Or64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) | regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) ^ regAt<uint64_t>(FP, IP->C);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Shl64) {
      regAt<uint64_t>(FP, IP->A) = regAt<uint64_t>(FP, IP->B)
                                   << (regAt<uint64_t>(FP, IP->C) & 63ULL);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrS64) {
      regAt<int64_t>(FP, IP->A) =
          regAt<int64_t>(FP, IP->B) >> (regAt<uint64_t>(FP, IP->C) & 63ULL);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrU64) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) >> (regAt<uint64_t>(FP, IP->C) & 63ULL);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotl64) {
      const uint64_t V = regAt<uint64_t>(FP, IP->B);
      const uint64_t K = regAt<uint64_t>(FP, IP->C) & 63ULL;
      regAt<uint64_t>(FP, IP->A) =
          (K == 0ULL) ? V : ((V << K) | (V >> (64ULL - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotr64) {
      const uint64_t V = regAt<uint64_t>(FP, IP->B);
      const uint64_t K = regAt<uint64_t>(FP, IP->C) & 63ULL;
      regAt<uint64_t>(FP, IP->A) =
          (K == 0ULL) ? V : ((V >> K) | (V << (64ULL - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Add64SImm32) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) +
          static_cast<uint64_t>(static_cast<int64_t>(IP->SImm32));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Sub64SImm32) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) -
          static_cast<uint64_t>(static_cast<int64_t>(IP->SImm32));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Mul64Pool) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) * State->CurProg->Consts64[IP->UImm32];
      DISPATCH_NEXT();
    }

    DEFINE_OP(And64SImm32) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) &
          static_cast<uint64_t>(static_cast<int64_t>(IP->SImm32));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Or64SImm32) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) |
          static_cast<uint64_t>(static_cast<int64_t>(IP->SImm32));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor64SImm32) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) ^
          static_cast<uint64_t>(static_cast<int64_t>(IP->SImm32));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Shl64Imm) {
      regAt<uint64_t>(FP, IP->A) = regAt<uint64_t>(FP, IP->B)
                                   << (IP->UImm32 & 63U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrS64Imm) {
      regAt<int64_t>(FP, IP->A) =
          regAt<int64_t>(FP, IP->B) >> (IP->UImm32 & 63U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ShrU64Imm) {
      regAt<uint64_t>(FP, IP->A) =
          regAt<uint64_t>(FP, IP->B) >> (IP->UImm32 & 63U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotl64Imm) {
      const uint64_t V = regAt<uint64_t>(FP, IP->B);
      const uint32_t K = IP->UImm32 & 63U;
      regAt<uint64_t>(FP, IP->A) =
          (K == 0U) ? V : ((V << K) | (V >> (64U - K)));
      DISPATCH_NEXT();
    }

    DEFINE_OP(Rotr64Imm) {
      const uint64_t V = regAt<uint64_t>(FP, IP->B);
      const uint32_t K = IP->UImm32 & 63U;
      regAt<uint64_t>(FP, IP->A) =
          (K == 0U) ? V : ((V >> K) | (V << (64U - K)));
      DISPATCH_NEXT();
    }

#define DEFINE_REL64_REG(Name, T, OpSym)                                       \
  DEFINE_OP(Name) {                                                            \
    regAt<uint32_t>(FP, IP->A) =                                               \
        (regAt<T>(FP, IP->B) OpSym regAt<T>(FP, IP->C)) ? 1U : 0U;             \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_REL64_REG(Eq64, uint64_t, ==)
    DEFINE_REL64_REG(Ne64, uint64_t, !=)
    DEFINE_REL64_REG(LtS64, int64_t, <)
    DEFINE_REL64_REG(LtU64, uint64_t, <)
    DEFINE_REL64_REG(GtS64, int64_t, >)
    DEFINE_REL64_REG(GtU64, uint64_t, >)
    DEFINE_REL64_REG(LeS64, int64_t, <=)
    DEFINE_REL64_REG(LeU64, uint64_t, <=)
    DEFINE_REL64_REG(GeS64, int64_t, >=)
    DEFINE_REL64_REG(GeU64, uint64_t, >=)
#undef DEFINE_REL64_REG

#define DEFINE_REL64_IMM(Name, T, OpSym)                                       \
  DEFINE_OP(Name) {                                                            \
    const T Rhs = static_cast<T>(static_cast<int64_t>(IP->SImm32));            \
    regAt<uint32_t>(FP, IP->A) = (regAt<T>(FP, IP->B) OpSym Rhs) ? 1U : 0U;    \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_REL64_IMM(Eq64SImm32, uint64_t, ==)
    DEFINE_REL64_IMM(Ne64SImm32, uint64_t, !=)
    DEFINE_REL64_IMM(LtS64SImm32, int64_t, <)
    DEFINE_REL64_IMM(LtU64SImm32, uint64_t, <)
    DEFINE_REL64_IMM(GtS64SImm32, int64_t, >)
    DEFINE_REL64_IMM(GtU64SImm32, uint64_t, >)
    DEFINE_REL64_IMM(LeS64SImm32, int64_t, <=)
    DEFINE_REL64_IMM(LeU64SImm32, uint64_t, <=)
    DEFINE_REL64_IMM(GeS64SImm32, int64_t, >=)
    DEFINE_REL64_IMM(GeU64SImm32, uint64_t, >=)
#undef DEFINE_REL64_IMM

    DEFINE_OP(AbsF32) {
      regAt<float>(FP, IP->A) = floatAbs(regAt<float>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(NegF32) {
      regAt<float>(FP, IP->A) = -regAt<float>(FP, IP->B);
      DISPATCH_NEXT();
    }
    DEFINE_OP(CeilF32) {
      regAt<float>(FP, IP->A) = quietNaN(std::ceil(regAt<float>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(FloorF32) {
      regAt<float>(FP, IP->A) = quietNaN(std::floor(regAt<float>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF32) {
      regAt<float>(FP, IP->A) = quietNaN(std::trunc(regAt<float>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(NearestF32) {
      regAt<float>(FP, IP->A) =
          quietNaN(cxx26::roundeven(regAt<float>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(SqrtF32) {
      regAt<float>(FP, IP->A) = std::sqrt(regAt<float>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(AddF32) {
      regAt<float>(FP, IP->A) =
          regAt<float>(FP, IP->B) + regAt<float>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(SubF32) {
      regAt<float>(FP, IP->A) =
          regAt<float>(FP, IP->B) - regAt<float>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(MulF32) {
      regAt<float>(FP, IP->A) =
          regAt<float>(FP, IP->B) * regAt<float>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(DivF32) {
      regAt<float>(FP, IP->A) =
          regAt<float>(FP, IP->B) / regAt<float>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(MinF32) {
      regAt<float>(FP, IP->A) =
          floatMin(regAt<float>(FP, IP->B), regAt<float>(FP, IP->C));
      DISPATCH_NEXT();
    }
    DEFINE_OP(MaxF32) {
      regAt<float>(FP, IP->A) =
          floatMax(regAt<float>(FP, IP->B), regAt<float>(FP, IP->C));
      DISPATCH_NEXT();
    }
    DEFINE_OP(CopysignF32) {
      const uint32_t B1 = cxx20::bit_cast<uint32_t>(regAt<float>(FP, IP->B));
      const uint32_t B2 = cxx20::bit_cast<uint32_t>(regAt<float>(FP, IP->C));
      regAt<uint32_t>(FP, IP->A) = (B1 & 0x7FFFFFFFU) | (B2 & 0x80000000U);
      DISPATCH_NEXT();
    }
    DEFINE_OP(F32MulAdd) {
      const float Acc = regAt<float>(FP, IP->B);
      const float Prod = regAt<float>(FP, IP->C) * regAt<float>(FP, IP->D);
      regAt<float>(FP, IP->A) = Acc + Prod;
      DISPATCH_NEXT();
    }
    DEFINE_OP(EqF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) == regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(NeF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) != regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(LtF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) < regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(GtF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) > regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(LeF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) <= regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(GeF32) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<float>(FP, IP->B) >= regAt<float>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(AbsF64) {
      regAt<double>(FP, IP->A) = floatAbs(regAt<double>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(NegF64) {
      regAt<double>(FP, IP->A) = -regAt<double>(FP, IP->B);
      DISPATCH_NEXT();
    }
    DEFINE_OP(CeilF64) {
      regAt<double>(FP, IP->A) = quietNaN(std::ceil(regAt<double>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(FloorF64) {
      regAt<double>(FP, IP->A) = quietNaN(std::floor(regAt<double>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF64) {
      regAt<double>(FP, IP->A) = quietNaN(std::trunc(regAt<double>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(NearestF64) {
      regAt<double>(FP, IP->A) =
          quietNaN(cxx26::roundeven(regAt<double>(FP, IP->B)));
      DISPATCH_NEXT();
    }
    DEFINE_OP(SqrtF64) {
      regAt<double>(FP, IP->A) = std::sqrt(regAt<double>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(AddF64) {
      regAt<double>(FP, IP->A) =
          regAt<double>(FP, IP->B) + regAt<double>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(SubF64) {
      regAt<double>(FP, IP->A) =
          regAt<double>(FP, IP->B) - regAt<double>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(MulF64) {
      regAt<double>(FP, IP->A) =
          regAt<double>(FP, IP->B) * regAt<double>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(DivF64) {
      regAt<double>(FP, IP->A) =
          regAt<double>(FP, IP->B) / regAt<double>(FP, IP->C);
      DISPATCH_NEXT();
    }
    DEFINE_OP(MinF64) {
      regAt<double>(FP, IP->A) =
          floatMin(regAt<double>(FP, IP->B), regAt<double>(FP, IP->C));
      DISPATCH_NEXT();
    }
    DEFINE_OP(MaxF64) {
      regAt<double>(FP, IP->A) =
          floatMax(regAt<double>(FP, IP->B), regAt<double>(FP, IP->C));
      DISPATCH_NEXT();
    }
    DEFINE_OP(CopysignF64) {
      const uint64_t B1 = cxx20::bit_cast<uint64_t>(regAt<double>(FP, IP->B));
      const uint64_t B2 = cxx20::bit_cast<uint64_t>(regAt<double>(FP, IP->C));
      regAt<uint64_t>(FP, IP->A) = (B1 & UINT64_C(0x7FFFFFFFFFFFFFFF)) |
                                   (B2 & UINT64_C(0x8000000000000000));
      DISPATCH_NEXT();
    }
    DEFINE_OP(F64MulAdd) {
      const double Acc = regAt<double>(FP, IP->B);
      const double Prod = regAt<double>(FP, IP->C) * regAt<double>(FP, IP->D);
      regAt<double>(FP, IP->A) = Acc + Prod;
      DISPATCH_NEXT();
    }
    DEFINE_OP(EqF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) == regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(NeF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) != regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(LtF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) < regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(GtF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) > regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(LeF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) <= regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }
    DEFINE_OP(GeF64) {
      regAt<uint32_t>(FP, IP->A) =
          (regAt<double>(FP, IP->B) >= regAt<double>(FP, IP->C)) ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(TruncF32ToI32S) {
      if (unlikely((!execTruncOp<float, int32_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF32ToI32U) {
      if (unlikely((!execTruncOp<float, uint32_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF64ToI32S) {
      if (unlikely((!execTruncOp<double, int32_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF64ToI32U) {
      if (unlikely((!execTruncOp<double, uint32_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF32ToI64S) {
      if (unlikely((!execTruncOp<float, int64_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF32ToI64U) {
      if (unlikely((!execTruncOp<float, uint64_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF64ToI64S) {
      if (unlikely((!execTruncOp<double, int64_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncF64ToI64U) {
      if (unlikely((!execTruncOp<double, uint64_t>(State, IP, FP)))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TruncSatF32ToI32S) {
      execTruncSatOp<float, int32_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF32ToI32U) {
      execTruncSatOp<float, uint32_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF64ToI32S) {
      execTruncSatOp<double, int32_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF64ToI32U) {
      execTruncSatOp<double, uint32_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF32ToI64S) {
      execTruncSatOp<float, int64_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF32ToI64U) {
      execTruncSatOp<float, uint64_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF64ToI64S) {
      execTruncSatOp<double, int64_t>(FP, IP);
      DISPATCH_NEXT();
    }
    DEFINE_OP(TruncSatF64ToI64U) {
      execTruncSatOp<double, uint64_t>(FP, IP);
      DISPATCH_NEXT();
    }

    DEFINE_OP(ConvI32SToF32) {
      regAt<float>(FP, IP->A) = static_cast<float>(regAt<int32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI32UToF32) {
      regAt<float>(FP, IP->A) = static_cast<float>(regAt<uint32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI64SToF32) {
      regAt<float>(FP, IP->A) = static_cast<float>(regAt<int64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI64UToF32) {
      regAt<float>(FP, IP->A) = static_cast<float>(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(DemoteF64ToF32) {
      regAt<float>(FP, IP->A) = static_cast<float>(regAt<double>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI32SToF64) {
      regAt<double>(FP, IP->A) = static_cast<double>(regAt<int32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI32UToF64) {
      regAt<double>(FP, IP->A) =
          static_cast<double>(regAt<uint32_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI64SToF64) {
      regAt<double>(FP, IP->A) = static_cast<double>(regAt<int64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ConvI64UToF64) {
      regAt<double>(FP, IP->A) =
          static_cast<double>(regAt<uint64_t>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(PromoteF32ToF64) {
      regAt<double>(FP, IP->A) = static_cast<double>(regAt<float>(FP, IP->B));
      DISPATCH_NEXT();
    }
    DEFINE_OP(ReinterpF32ToI32) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B);
      DISPATCH_NEXT();
    }
    DEFINE_OP(ReinterpF64ToI64) {
      regAt<uint64_t>(FP, IP->A) = regAt<uint64_t>(FP, IP->B);
      DISPATCH_NEXT();
    }
    DEFINE_OP(ReinterpI32ToF32) {
      regAt<uint32_t>(FP, IP->A) = regAt<uint32_t>(FP, IP->B);
      DISPATCH_NEXT();
    }
    DEFINE_OP(ReinterpI64ToF64) {
      regAt<uint64_t>(FP, IP->A) = regAt<uint64_t>(FP, IP->B);
      DISPATCH_NEXT();
    }

#define DEFINE_FAST_LOAD32(OpName, MemT, RegT)                                 \
  DEFINE_OP(OpName) {                                                          \
    const uint32_t Addr = regAt<uint32_t>(FP, IP->B);                          \
    const uint64_t EA =                                                        \
        static_cast<uint64_t>(Addr) + static_cast<uint64_t>(IP->UImm32);       \
    if (unlikely(EA + sizeof(MemT) > MemSize)) {                               \
      DISPATCH_TRAP(trapMemOOB32<sizeof(MemT)>);                               \
    }                                                                          \
    MemT Raw;                                                                  \
    std::memcpy(&Raw, MemBase + EA, sizeof(MemT));                             \
    regAt<RegT>(FP, IP->A) = static_cast<RegT>(memOrder(Raw));                 \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_FAST_LOAD32(I32Load32, uint32_t, uint32_t)
    DEFINE_FAST_LOAD32(I64Load32, uint64_t, uint64_t)
    DEFINE_FAST_LOAD32(F32Load32, float, float)
    DEFINE_FAST_LOAD32(F64Load32, double, double)
    DEFINE_FAST_LOAD32(I32Load8S32, int8_t, int32_t)
    DEFINE_FAST_LOAD32(I32Load8U32, uint8_t, uint32_t)
    DEFINE_FAST_LOAD32(I32Load16S32, int16_t, int32_t)
    DEFINE_FAST_LOAD32(I32Load16U32, uint16_t, uint32_t)
    DEFINE_FAST_LOAD32(I64Load8S32, int8_t, int64_t)
    DEFINE_FAST_LOAD32(I64Load8U32, uint8_t, uint64_t)
    DEFINE_FAST_LOAD32(I64Load16S32, int16_t, int64_t)
    DEFINE_FAST_LOAD32(I64Load16U32, uint16_t, uint64_t)
    DEFINE_FAST_LOAD32(I64Load32S32, int32_t, int64_t)
    DEFINE_FAST_LOAD32(I64Load32U32, uint32_t, uint64_t)
#undef DEFINE_FAST_LOAD32

#define DEFINE_FAST_STORE32(OpName, MemT, RegT)                                \
  DEFINE_OP(OpName) {                                                          \
    const RegT Val = regAt<RegT>(FP, IP->A);                                   \
    const uint32_t Addr = regAt<uint32_t>(FP, IP->B);                          \
    const uint64_t EA =                                                        \
        static_cast<uint64_t>(Addr) + static_cast<uint64_t>(IP->UImm32);       \
    if (unlikely(EA + sizeof(MemT) > MemSize)) {                               \
      DISPATCH_TRAP(trapMemOOB32<sizeof(MemT)>);                               \
    }                                                                          \
    const MemT Raw = memOrder(static_cast<MemT>(Val));                         \
    std::memcpy(MemBase + EA, &Raw, sizeof(MemT));                             \
    DISPATCH_NEXT();                                                           \
  }

    DEFINE_FAST_STORE32(I32Store32, uint32_t, uint32_t)
    DEFINE_FAST_STORE32(I64Store32, uint64_t, uint64_t)
    DEFINE_FAST_STORE32(F32Store32, float, float)
    DEFINE_FAST_STORE32(F64Store32, double, double)
    DEFINE_FAST_STORE32(I32Store8_32, uint8_t, uint32_t)
    DEFINE_FAST_STORE32(I32Store16_32, uint16_t, uint32_t)
    DEFINE_FAST_STORE32(I64Store8_32, uint8_t, uint64_t)
    DEFINE_FAST_STORE32(I64Store16_32, uint16_t, uint64_t)
    DEFINE_FAST_STORE32(I64Store32_32, uint32_t, uint64_t)
#undef DEFINE_FAST_STORE32

    DEFINE_OP(I32LoadBaseShl) {
      const uint32_t Addr32 =
          regAt<uint32_t>(FP, IP->B) + (regAt<uint32_t>(FP, IP->C) << IP->D);
      const uint64_t EA = static_cast<uint64_t>(Addr32);
      if (unlikely(EA + 4U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBBaseShl<4U>);
      }
      uint32_t Raw;
      std::memcpy(&Raw, MemBase + EA, 4U);
      regAt<uint32_t>(FP, IP->A) = memOrder(Raw);
      DISPATCH_NEXT();
    }

    DEFINE_OP(F64LoadBaseShl) {
      const uint32_t Addr32 =
          regAt<uint32_t>(FP, IP->B) + (regAt<uint32_t>(FP, IP->C) << IP->D);
      const uint64_t EA = static_cast<uint64_t>(Addr32);
      if (unlikely(EA + 8U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBBaseShl<8U>);
      }
      double Raw;
      std::memcpy(&Raw, MemBase + EA, 8U);
      regAt<double>(FP, IP->A) = memOrder(Raw);
      DISPATCH_NEXT();
    }

    DEFINE_OP(F64StoreBaseShl) {
      const double Val = regAt<double>(FP, IP->A);
      const uint32_t Addr32 =
          regAt<uint32_t>(FP, IP->B) + (regAt<uint32_t>(FP, IP->C) << IP->D);
      const uint64_t EA = static_cast<uint64_t>(Addr32);
      if (unlikely(EA + 8U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBBaseShl<8U>);
      }
      const double Raw = memOrder(Val);
      std::memcpy(MemBase + EA, &Raw, 8U);
      DISPATCH_NEXT();
    }

    DEFINE_OP(I32Store8Imm32) {
      const uint32_t Addr = regAt<uint32_t>(FP, IP->A);
      const uint64_t EA =
          static_cast<uint64_t>(Addr) + static_cast<uint64_t>(IP->UImm32);
      if (unlikely(EA + 1U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBStore8Imm<1U>);
      }
      MemBase[EA] = static_cast<uint8_t>(IP->B);
      DISPATCH_NEXT();
    }

    DEFINE_OP(I32Load8UBrZ) {
      const uint64_t EA = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->A));
      if (unlikely(EA + 1U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBAddrA<1U>);
      }
      if (MemBase[EA] == 0U) {
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(I32Load8UBrNZ) {
      const uint64_t EA = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->A));
      if (unlikely(EA + 1U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBAddrA<1U>);
      }
      if (MemBase[EA] != 0U) {
        const int32_t Off = IP->SImm32;
        CHECK_BACKEDGE_INTERRUPT(Off);
        DISPATCH_AT(IP + Off, FP, MemBase, MemSize);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(Add32Load8U) {
      const uint64_t EA = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->C));
      if (unlikely(EA + 1U > MemSize)) {
        DISPATCH_TRAP(trapMemOOBAddrC<1U>);
      }
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) + static_cast<uint32_t>(MemBase[EA]);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor32ShlImm) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) ^ (regAt<uint32_t>(FP, IP->C) << IP->D);
      DISPATCH_NEXT();
    }

    DEFINE_OP(Xor32ShrUImm) {
      regAt<uint32_t>(FP, IP->A) =
          regAt<uint32_t>(FP, IP->B) ^ (regAt<uint32_t>(FP, IP->C) >> IP->D);
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemLoadGen) {
      if (unlikely(!execGeneralMemLoad(State, IP, FP))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemStoreGen) {
      if (unlikely(!execGeneralMemStore(State, IP, FP))) {
        State->CSP = CSP;
        return false;
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemSize) {
      auto *MemInst = State->CurProg->ModInst->unsafeGetMemory(IP->UImm32);
      const auto AddrType = MemInst->getMemoryType().getLimit().getAddrType();
      slotAt(FP, IP->A) = emplaceAddr(MemInst->getPageSize(), AddrType);
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemGrow) {
      auto *MemInst = State->CurProg->ModInst->unsafeGetMemory(IP->UImm32);
      const auto AddrType = MemInst->getMemoryType().getLimit().getAddrType();
      const uint64_t N = extractAddr(slotAt(FP, IP->B), AddrType);
      const uint64_t Curr = MemInst->getPageSize();
      if (MemInst->growPage(N)) {
        slotAt(FP, IP->A) = emplaceAddr(Curr, AddrType);
        // Another memory index can name the instance of memory 0.
        if (MemInst == State->CurProg->ModMem0) {
          MemBase = MemInst->getDataPtr();
          MemSize = MemInst->getSize();
        }
      } else {
        slotAt(FP, IP->A) = emplaceAddr(static_cast<uint64_t>(-1), AddrType);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemFill) {
      auto *MemInst = State->CurProg->ModInst->unsafeGetMemory(IP->D);
      const auto AddrType = MemInst->getMemoryType().getLimit().getAddrType();
      const uint64_t Off = extractAddr(slotAt(FP, IP->A), AddrType);
      const auto Val = static_cast<uint8_t>(regAt<uint32_t>(FP, IP->B));
      const uint64_t Len = extractAddr(slotAt(FP, IP->C), AddrType);
      auto Res = MemInst->fillBytes(Val, Off, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemCopy) {
      const RegPairIndices &PI = State->CurProg->PairOps[IP->D];
      auto *DstMem = State->CurProg->ModInst->unsafeGetMemory(PI.TargetIdx);
      auto *SrcMem = State->CurProg->ModInst->unsafeGetMemory(PI.SourceIdx);
      const auto ATSrc = SrcMem->getMemoryType().getLimit().getAddrType();
      const auto ATDst = DstMem->getMemoryType().getLimit().getAddrType();
      const uint64_t Dst = extractAddr(slotAt(FP, IP->A), ATDst);
      const uint64_t Src = extractAddr(slotAt(FP, IP->B), ATSrc);
      const uint64_t Len =
          extractAddr(slotAt(FP, IP->C), std::min(ATSrc, ATDst));
      auto Data = SrcMem->getBytes(Src, Len);
      if (unlikely(!Data)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Data.error());
      }
      auto Res = DstMem->setBytes(*Data, Dst, 0, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(MemInit) {
      const RegPairIndices &PI = State->CurProg->PairOps[IP->D];
      auto *DstMem = State->CurProg->ModInst->unsafeGetMemory(PI.TargetIdx);
      auto *DataInst = State->CurProg->ModInst->unsafeGetData(PI.SourceIdx);
      const auto ATDst = DstMem->getMemoryType().getLimit().getAddrType();
      const uint64_t Dst = extractAddr(slotAt(FP, IP->A), ATDst);
      const uint64_t Src = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->B));
      const uint64_t Len = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->C));
      auto Res = DstMem->setBytes(DataInst->getData(), Dst, Src, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(DataDrop) {
      State->CurProg->ModInst->unsafeGetData(IP->UImm32)->clear();
      DISPATCH_NEXT();
    }

    DEFINE_OP(RefIsNull) {
      regAt<uint32_t>(FP, IP->A) =
          slotAt(FP, IP->B).get<RefVariant>().isNull() ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(RefEq) {
      const void *P1 = slotAt(FP, IP->B).get<RefVariant>().getPtr<void>();
      const void *P2 = slotAt(FP, IP->C).get<RefVariant>().getPtr<void>();
      regAt<uint32_t>(FP, IP->A) = (P1 == P2) ? 1U : 0U;
      DISPATCH_NEXT();
    }

    DEFINE_OP(RefAsNonNull) {
      const ValVariant V = slotAt(FP, IP->B);
      if (unlikely(V.get<RefVariant>().isNull())) {
        State->CSP = CSP;
        return failCastNull(State, IP);
      }
      slotAt(FP, IP->A) = V;
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableGet) {
      auto *TabInst = State->CurProg->ModInst->unsafeGetTable(IP->UImm32);
      const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
      const uint64_t Idx = extractAddr(slotAt(FP, IP->B), AddrType);
      auto Res = TabInst->getRefAddr(Idx);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(ErrInfo::InfoInstruction(
            Instr.getOpCode(), Instr.getOffset(), {Idx},
            {ValTypeFromAddressType(AddrType)}));
        return failTrap(State, Res.error());
      }
      slotAt(FP, IP->A) = ValVariant(*Res);
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableSet) {
      auto *TabInst = State->CurProg->ModInst->unsafeGetTable(IP->UImm32);
      const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
      const uint64_t Idx = extractAddr(slotAt(FP, IP->A), AddrType);
      const RefVariant Ref = slotAt(FP, IP->B).get<RefVariant>();
      auto Res = TabInst->setRefAddr(Idx, Ref);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(ErrInfo::InfoInstruction(
            Instr.getOpCode(), Instr.getOffset(), {Idx},
            {ValTypeFromAddressType(AddrType)}));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableSize) {
      auto *TabInst = State->CurProg->ModInst->unsafeGetTable(IP->UImm32);
      const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
      slotAt(FP, IP->A) = emplaceAddr(TabInst->getSize(), AddrType);
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableGrow) {
      auto *TabInst = State->CurProg->ModInst->unsafeGetTable(IP->D);
      const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
      const RefVariant Ref = slotAt(FP, IP->B).get<RefVariant>();
      const uint64_t Delta = extractAddr(slotAt(FP, IP->C), AddrType);
      const uint64_t Curr = TabInst->getSize();
      if (TabInst->growTable(Delta, Ref)) {
        slotAt(FP, IP->A) = emplaceAddr(Curr, AddrType);
      } else {
        slotAt(FP, IP->A) = emplaceAddr(static_cast<uint64_t>(-1), AddrType);
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableFill) {
      auto *TabInst = State->CurProg->ModInst->unsafeGetTable(IP->D);
      const auto AddrType = TabInst->getTableType().getLimit().getAddrType();
      const uint64_t Off = extractAddr(slotAt(FP, IP->A), AddrType);
      const RefVariant Val = slotAt(FP, IP->B).get<RefVariant>();
      const uint64_t Len = extractAddr(slotAt(FP, IP->C), AddrType);
      auto Res = TabInst->fillRefs(Val, Off, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableCopy) {
      const RegPairIndices &PI = State->CurProg->PairOps[IP->D];
      auto *DstTab = State->CurProg->ModInst->unsafeGetTable(PI.TargetIdx);
      auto *SrcTab = State->CurProg->ModInst->unsafeGetTable(PI.SourceIdx);
      const auto ATSrc = SrcTab->getTableType().getLimit().getAddrType();
      const auto ATDst = DstTab->getTableType().getLimit().getAddrType();
      const uint64_t Dst = extractAddr(slotAt(FP, IP->A), ATDst);
      const uint64_t Src = extractAddr(slotAt(FP, IP->B), ATSrc);
      const uint64_t Len =
          extractAddr(slotAt(FP, IP->C), std::min(ATSrc, ATDst));
      auto Refs = SrcTab->getRefs(Src, Len);
      if (unlikely(!Refs)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Refs.error());
      }
      auto Res = DstTab->setRefs(*Refs, Dst, 0, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(TableInit) {
      const RegPairIndices &PI = State->CurProg->PairOps[IP->D];
      auto *DstTab = State->CurProg->ModInst->unsafeGetTable(PI.TargetIdx);
      auto *ElemInst = State->CurProg->ModInst->unsafeGetElem(PI.SourceIdx);
      const auto ATDst = DstTab->getTableType().getLimit().getAddrType();
      const uint64_t Dst = extractAddr(slotAt(FP, IP->A), ATDst);
      const uint64_t Src = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->B));
      const uint64_t Len = static_cast<uint64_t>(regAt<uint32_t>(FP, IP->C));
      auto Res = DstTab->setRefs(ElemInst->getRefs(), Dst, Src, Len);
      if (unlikely(!Res)) {
        State->CSP = CSP;
        const auto &Instr = recoverASTInstr(State, IP);
        spdlog::error(
            ErrInfo::InfoInstruction(Instr.getOpCode(), Instr.getOffset()));
        return failTrap(State, Res.error());
      }
      DISPATCH_NEXT();
    }

    DEFINE_OP(ElemDrop) {
      State->CurProg->ModInst->unsafeGetElem(IP->UImm32)->clear();
      DISPATCH_NEXT();
    }

#if !WASMEDGE_REG_USE_MUSTTAIL
#if WASMEDGE_REG_USE_SWITCH
  default:
    return false;
  }
}
#endif
}
#endif
};

const RegProgram *Executor::getOrCompileRegProgram(
    const Runtime::Instance::FunctionInstance &Func) noexcept {
  const RegProgram *Cached = Func.getRegProgramPtr();
  if (likely(Cached != nullptr)) {
    return (Cached == &UnsupportedRegProgram) ? nullptr : Cached;
  }

  static std::mutex CompileMutex;
  std::lock_guard<std::mutex> Lock(CompileMutex);
  Cached = Func.getRegProgramPtr();
  if (Cached != nullptr) {
    return (Cached == &UnsupportedRegProgram) ? nullptr : Cached;
  }

  if (!Func.isWasmFunction()) {
    return nullptr;
  }

  std::shared_ptr<RegProgram> Prog = compileRegProgram(Func);
  if (!Prog) {
    Func.setRegProgram(nullptr, &UnsupportedRegProgram);
    return nullptr;
  }
  RegEngine::bindRegInstrTargets(Prog->Code);
  const RegProgram *Raw = Prog.get();
  Func.setRegProgram(std::move(Prog), Raw);
  return Raw;
}

Expect<void> Executor::callExternalFromReg(
    const Runtime::Instance::FunctionInstance &Callee,
    const Runtime::Instance::ModuleInstance *CallerMod, ValVariant *ArgsAndRets,
    Runtime::StackManager *SubStackPtr) {
  const auto &FuncType = Callee.getFuncType();
  const auto &PTypes = FuncType.getParamTypes();
  const auto ArgsN = static_cast<uint32_t>(PTypes.size());
  const auto RetsN = static_cast<uint32_t>(FuncType.getReturnTypes().size());

  if (Callee.isHostFunction()) {
    const auto *ModInst = CallerMod ? CallerMod : Callee.getModule();
    std::array<ValVariant, 8> SmallRets{};
    std::vector<ValVariant> LargeRets;
    Span<ValVariant> RetsSpan;
    if (likely(RetsN <= SmallRets.size())) {
      RetsSpan = Span<ValVariant>(SmallRets.data(), RetsN);
    } else {
      LargeRets.resize(RetsN);
      RetsSpan = Span<ValVariant>(LargeRets.data(), RetsN);
    }
    EXPECTED_TRY(callHostFunction(
        Callee, ModInst, Span<ValVariant>(ArgsAndRets, ArgsN), RetsSpan));
    for (uint32_t I = 0; I < RetsN; ++I) {
      ArgsAndRets[I] = RetsSpan[I];
    }
    return {};
  }

  assuming(SubStackPtr != nullptr);
  Runtime::StackManager &SubStack = *SubStackPtr;
  SubStack.reset();
  SubStack.pushFrame(CallerMod, AST::InstrView::iterator(), 0, 0);
  for (uint32_t I = 0; I < ArgsN; ++I) {
    SubStack.push(ArgsAndRets[I]);
  }
  Expect<void> Res =
      enterFunction(SubStack, Callee, Callee.getInstrs().end(), false, true,
                    CallerMod)
          .and_then([&](AST::InstrView::iterator StartIt) {
            return execute(SubStack, StartIt, Callee.getInstrs().end());
          });
  if (unlikely(!Res)) {
    // The compiler refuses try_table, so no register frame can catch it.
    if (Res.error() == ErrCode::Value::PendingException) {
      assuming(PendingExn.TagInst != nullptr);
      spdlog::error(ErrCode::Value::UncaughtException);
      PendingExn = {};
      return Unexpect(ErrCode::Value::UncaughtException);
    }
    return Res;
  }
  for (uint32_t I = 0; I < RetsN; ++I) {
    ArgsAndRets[RetsN - 1 - I] = SubStack.pop();
  }
  return {};
}

bool Executor::canUseRegFastPath() const noexcept {
  if (!Conf.getRuntimeConfigure().isRegisterInterpreter()) {
    return false;
  }
  if (unlikely(LazyCompilationHandler != nullptr)) {
    return false;
  }
  if (unlikely(Conf.getRuntimeConfigure().isEnableCoredump())) {
    return false;
  }
  if (unlikely(Stat != nullptr &&
               (Conf.getStatisticsConfigure().isInstructionCounting() ||
                Conf.getStatisticsConfigure().isCostMeasuring()))) {
    return false;
  }
  return true;
}

Expect<void> Executor::runRegFunction(const RegProgram &Prog,
                                      Span<const ValVariant> Params,
                                      Span<ValVariant> OutRets) {
  using namespace std::literals;

  if (Stat && Conf.getStatisticsConfigure().isTimeMeasuring()) {
    Stat->startRecordWasm();
  }
  StackTraceSize = 0;

  if (unlikely(StopToken.load(std::memory_order_relaxed) != 0 &&
               StopToken.exchange(0, std::memory_order_relaxed) != 0)) {
    if (Stat) {
      if (Conf.getStatisticsConfigure().isTimeMeasuring()) {
        Stat->stopRecordWasm();
      }
      Stat->dumpToLog(Conf);
    }
    spdlog::error(ErrCode::Value::Interrupted);
    return Unexpect(ErrCode::Value::Interrupted);
  }

  uint64_t StackSizeLimit = Conf.getRuntimeConfigure().getMaxStackSize();
  if (StackSizeLimit == 0) {
    StackSizeLimit = RuntimeConfigure::DefaultInterpreterStackSize;
  }
  constexpr uint64_t SizeMax = std::numeric_limits<size_t>::max();
  const auto BudgetSlots = static_cast<size_t>(
      std::min(StackSizeLimit / sizeof(ValVariant), SizeMax));
  const auto BudgetFrames = std::max<size_t>(
      2U,
      static_cast<size_t>(std::min(StackSizeLimit / 64U, SizeMax - 1U)) + 1U);

  const uint64_t InitialNeeded =
      static_cast<uint64_t>(Prog.ArgsN + Prog.LocalNum) * sizeof(ValVariant) +
      2ULL * sizeof(Runtime::StackManager::Frame);
  if (unlikely(InitialNeeded > StackSizeLimit ||
               Prog.FrameSlots > BudgetSlots)) {
    if (Stat) {
      if (Conf.getStatisticsConfigure().isTimeMeasuring()) {
        Stat->stopRecordWasm();
      }
      Stat->dumpToLog(Conf);
    }
    spdlog::error(ErrCode::Value::CallStackExhausted);
    return Unexpect(ErrCode::Value::CallStackExhausted);
  }

  RegStackArena *Arena = nullptr;
  std::unique_ptr<RegStackArena> BorrowedArena;
  bool UsedPrimary = false;

  if (likely(!ThreadArena.PrimaryInUse)) {
    if (unlikely(!ThreadArena.Primary)) {
      ThreadArena.Primary = ThreadArena.pool().acquire();
    }
    if (likely(ThreadArena.Primary &&
               ThreadArena.Primary->ensureDefaultCapacity())) {
      Arena = ThreadArena.Primary.get();
      ThreadArena.PrimaryInUse = true;
      UsedPrimary = true;
    }
  } else {
    auto Candidate = ThreadArena.pool().acquire();
    if (likely(Candidate && Candidate->ensureDefaultCapacity())) {
      BorrowedArena = std::move(Candidate);
      Arena = BorrowedArena.get();
    } else if (Candidate) {
      ThreadArena.pool().release(std::move(Candidate));
    }
  }

  if (unlikely(Arena == nullptr)) {
    if (Stat) {
      if (Conf.getStatisticsConfigure().isTimeMeasuring()) {
        Stat->stopRecordWasm();
      }
      Stat->dumpToLog(Conf);
    }
    spdlog::error(ErrCode::Value::CallStackExhausted);
    return Unexpect(ErrCode::Value::CallStackExhausted);
  }

  struct ArenaGuard {
    bool IsPrimary;
    std::unique_ptr<RegStackArena> Borrowed;
    ~ArenaGuard() noexcept {
      if (likely(IsPrimary)) {
        ThreadArena.Primary->trim();
        ThreadArena.PrimaryInUse = false;
      } else if (Borrowed) {
        Borrowed->trim();
        ThreadArena.Pool->release(std::move(Borrowed));
      }
    }
  } Guard{UsedPrimary, std::move(BorrowedArena)};

  ValVariant *SlotBase = Arena->Slots;
  RegCallFrame *CallBase = Arena->Frames;

  for (size_t I = 0; I < Params.size(); ++I) {
    SlotBase[I] = Params[I];
  }
  initCalleeLocals(Prog, SlotBase);

  RegExecState State;
  State.CallBase = CallBase;
  State.CallEnd = CallBase + std::min(BudgetFrames, Arena->CapFrames);
  State.SlotBase = SlotBase;
  State.SlotEnd = SlotBase + std::min(BudgetSlots, Arena->CapSlots);
  State.Arena = Arena;
  State.MaxSlots = BudgetSlots;
  State.MaxFrames = BudgetFrames;
  State.StopToken = &StopToken;
  State.Exec = this;
  setActiveProg(&State, &Prog);

  State.ExitSentinel = RegInstr::makeABCD(RegOp::ExitSuccess);
  State.RestoreMemSentinel = RegInstr::makeABCD(RegOp::RestoreCallerMemAndRet);
  RegInstr Sentinels[2] = {State.ExitSentinel, State.RestoreMemSentinel};
  RegEngine::bindRegInstrTargets(Sentinels);
  State.ExitSentinel = Sentinels[0];
  State.RestoreMemSentinel = Sentinels[1];

  CallBase[0].RetIP = &State.ExitSentinel;
  CallBase[0].RetTarget = State.ExitSentinel.Target;
  CallBase[0].CallerFP = SlotBase;
  CallBase[0].CallerProg = nullptr;
  State.CSP = &CallBase[0];

  uint8_t *MemBase = nullptr;
  uint64_t MemSize = 0;
  if (Prog.ModMem0 != nullptr) {
    MemBase = Prog.ModMem0->getDataPtr();
    MemSize = Prog.ModMem0->getSize();
  }

  const RegInstr *StartIP = Prog.Code.data();
#if WASMEDGE_REG_USE_MUSTTAIL
  const bool Ok = reinterpret_cast<RegHandlerFn>(StartIP->Target)(
      StartIP, SlotBase, MemBase, MemSize, &State, &CallBase[0]);
#else
  const bool Ok = RegEngine::executeRegDispatch(
      StartIP, SlotBase, MemBase, MemSize, &State, &CallBase[0], nullptr);
#endif
  SlotBase = State.SlotBase;
  CallBase = State.CallBase;

  if (Stat) {
    if (Conf.getStatisticsConfigure().isTimeMeasuring()) {
      Stat->stopRecordWasm();
    }
    Stat->dumpToLog(Conf);
  }

  if (unlikely(!Ok)) {
    // One entry for each register frame: the function that made the call.
    // Then the entries of the callee outside the engine that failed.
    const size_t Depth = static_cast<size_t>(State.CSP - CallBase);
    const size_t RegN =
        State.TraceEmpty
            ? 0
            : std::min<size_t>(Depth + (State.TraceCaller ? 1U : 0U),
                               StackTrace.size());
    const RegProgram *LastProg = nullptr;
    uint32_t LastIdx = 0;
    for (size_t K = 0; K < RegN; ++K) {
      const RegProgram *P =
          (K < Depth) ? CallBase[K + 1].CallerProg : State.CurProg;
      if (P != LastProg) {
        const auto Funcs = P->ModInst->getFunctionInstances();
        LastIdx = static_cast<uint32_t>(
            std::find(Funcs.begin(), Funcs.end(), P->FuncInst) - Funcs.begin());
        LastProg = P;
      }
      StackTrace[K] = StackTraceEntry{P->ModInst, LastIdx};
    }
    StackTraceSize = RegN;
    if (State.TraceSubStack) {
      StackTraceSize +=
          interpreterStackTrace(*State.SubStack,
                                Span<StackTraceEntry>{StackTrace}.subspan(RegN))
              .size();
    }
    if (State.TrapErr == ErrCode::Value::Terminated) {
      spdlog::debug(" Terminated."sv);
    }
    return Unexpect(State.TrapErr);
  }

  spdlog::debug(" Execution succeeded."sv);
  const auto &RetTypes = Prog.FuncInst->getFuncType().getReturnTypes();
  for (size_t I = 0; I < OutRets.size(); ++I) {
    ValVariant V = SlotBase[I];
    cleanNumericVal(V, RetTypes[I]);
    OutRets[I] = V;
  }
  return {};
}

} // namespace Executor
} // namespace WasmEdge
