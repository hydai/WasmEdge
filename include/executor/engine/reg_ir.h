// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

//===-- wasmedge/executor/engine/reg_ir.h - Register IR definitions -------===//
//
// Part of the WasmEdge Project.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the definitions of the register IR of the WasmEdge
/// interpreter: the opcodes, the instruction, and the program.
///
//===----------------------------------------------------------------------===//
#pragma once

#include "ast/instruction.h"
#include "common/types.h"
#include "runtime/instance/function.h"
#include "runtime/instance/memory.h"
#include "runtime/instance/module.h"
#include "runtime/instance/table.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace WasmEdge {
namespace Executor {

// The largest frame, in slots, that the register compiler accepts.
inline constexpr uint16_t kMaxFastSlots = 4090U;

#define WASMEDGE_REG_OP_LIST(V)                                                \
  V(ExitSuccess)                                                               \
  V(RestoreCallerMemAndRet)                                                    \
  V(Unreachable)                                                               \
  V(Jump)                                                                      \
  V(BrIfZ32)                                                                   \
  V(BrIfNZ32)                                                                  \
  V(BrTable)                                                                   \
  V(BrOnNull)                                                                  \
  V(BrOnNonNull)                                                               \
  V(Ret0)                                                                      \
  V(RetR0)                                                                     \
  V(Ret1)                                                                      \
  V(RetN)                                                                      \
  V(Add32Ret)                                                                  \
  V(Sub32Ret)                                                                  \
  V(CallSelfFast)                                                              \
  V(CallSelf1AddImm)                                                           \
  V(CallSelf2Regs)                                                             \
  V(CallSameMod)                                                               \
  V(CallGeneral)                                                               \
  V(TailCallSameMod)                                                           \
  V(TailCallGeneral)                                                           \
  V(CallIndirect)                                                              \
  V(TailCallIndirect)                                                          \
  V(CallRef)                                                                   \
  V(TailCallRef)                                                               \
  V(ReloadMem0)                                                                \
  V(MovSlot)                                                                   \
  V(CopySlots)                                                                 \
  V(Const32)                                                                   \
  V(Const64SImm32)                                                             \
  V(Const64Pool)                                                               \
  V(Const128Pool)                                                              \
  V(Select)                                                                    \
  V(GlobalGet)                                                                 \
  V(GlobalSet)                                                                 \
  V(BrIfEq32)                                                                  \
  V(BrIfNe32)                                                                  \
  V(BrIfLtS32)                                                                 \
  V(BrIfLtU32)                                                                 \
  V(BrIfGtS32)                                                                 \
  V(BrIfGtU32)                                                                 \
  V(BrIfLeS32)                                                                 \
  V(BrIfLeU32)                                                                 \
  V(BrIfGeS32)                                                                 \
  V(BrIfGeU32)                                                                 \
  V(BrIfEq32Imm)                                                               \
  V(BrIfNe32Imm)                                                               \
  V(BrIfLtS32Imm)                                                              \
  V(BrIfLtU32Imm)                                                              \
  V(BrIfGtS32Imm)                                                              \
  V(BrIfGtU32Imm)                                                              \
  V(BrIfLeS32Imm)                                                              \
  V(BrIfLeU32Imm)                                                              \
  V(BrIfGeS32Imm)                                                              \
  V(BrIfGeU32Imm)                                                              \
  V(BrIfEq64)                                                                  \
  V(BrIfNe64)                                                                  \
  V(BrIfLtS64)                                                                 \
  V(BrIfLtU64)                                                                 \
  V(BrIfGtS64)                                                                 \
  V(BrIfGtU64)                                                                 \
  V(BrIfLeS64)                                                                 \
  V(BrIfLeU64)                                                                 \
  V(BrIfGeS64)                                                                 \
  V(BrIfGeU64)                                                                 \
  V(BrIfEq64Imm)                                                               \
  V(BrIfNe64Imm)                                                               \
  V(BrIfLtS64Imm)                                                              \
  V(BrIfLtU64Imm)                                                              \
  V(BrIfGtS64Imm)                                                              \
  V(BrIfGtU64Imm)                                                              \
  V(BrIfLeS64Imm)                                                              \
  V(BrIfLeU64Imm)                                                              \
  V(BrIfGeS64Imm)                                                              \
  V(BrIfGeU64Imm)                                                              \
  V(Add32ImmBr)                                                                \
  V(Add64ImmBr)                                                                \
  V(Add32RegBr)                                                                \
  V(Add64RegBr)                                                                \
  V(Eqz32)                                                                     \
  V(Clz32)                                                                     \
  V(Ctz32)                                                                     \
  V(Popcnt32)                                                                  \
  V(Extend8S32)                                                                \
  V(Extend16S32)                                                               \
  V(WrapI64)                                                                   \
  V(Add32)                                                                     \
  V(Sub32)                                                                     \
  V(Mul32)                                                                     \
  V(DivS32)                                                                    \
  V(DivU32)                                                                    \
  V(RemS32)                                                                    \
  V(RemU32)                                                                    \
  V(And32)                                                                     \
  V(Or32)                                                                      \
  V(Xor32)                                                                     \
  V(Shl32)                                                                     \
  V(ShrS32)                                                                    \
  V(ShrU32)                                                                    \
  V(Rotl32)                                                                    \
  V(Rotr32)                                                                    \
  V(Add32Imm)                                                                  \
  V(Sub32Imm)                                                                  \
  V(Mul32Imm)                                                                  \
  V(And32Imm)                                                                  \
  V(Or32Imm)                                                                   \
  V(Xor32Imm)                                                                  \
  V(Shl32Imm)                                                                  \
  V(ShrS32Imm)                                                                 \
  V(ShrU32Imm)                                                                 \
  V(Rotl32Imm)                                                                 \
  V(Rotr32Imm)                                                                 \
  V(I32ShlAdd)                                                                 \
  V(I32MulAdd)                                                                 \
  V(Eq32)                                                                      \
  V(Ne32)                                                                      \
  V(LtS32)                                                                     \
  V(LtU32)                                                                     \
  V(GtS32)                                                                     \
  V(GtU32)                                                                     \
  V(LeS32)                                                                     \
  V(LeU32)                                                                     \
  V(GeS32)                                                                     \
  V(GeU32)                                                                     \
  V(Eq32Imm)                                                                   \
  V(Ne32Imm)                                                                   \
  V(LtS32Imm)                                                                  \
  V(LtU32Imm)                                                                  \
  V(GtS32Imm)                                                                  \
  V(GtU32Imm)                                                                  \
  V(LeS32Imm)                                                                  \
  V(LeU32Imm)                                                                  \
  V(GeS32Imm)                                                                  \
  V(GeU32Imm)                                                                  \
  V(Eqz64)                                                                     \
  V(Clz64)                                                                     \
  V(Ctz64)                                                                     \
  V(Popcnt64)                                                                  \
  V(ExtendI32S)                                                                \
  V(ExtendI32U)                                                                \
  V(Extend8S64)                                                                \
  V(Extend16S64)                                                               \
  V(Extend32S64)                                                               \
  V(Add64)                                                                     \
  V(Sub64)                                                                     \
  V(Mul64)                                                                     \
  V(DivS64)                                                                    \
  V(DivU64)                                                                    \
  V(RemS64)                                                                    \
  V(RemU64)                                                                    \
  V(And64)                                                                     \
  V(Or64)                                                                      \
  V(Xor64)                                                                     \
  V(Shl64)                                                                     \
  V(ShrS64)                                                                    \
  V(ShrU64)                                                                    \
  V(Rotl64)                                                                    \
  V(Rotr64)                                                                    \
  V(Add64SImm32)                                                               \
  V(Sub64SImm32)                                                               \
  V(Mul64Pool)                                                                 \
  V(And64SImm32)                                                               \
  V(Or64SImm32)                                                                \
  V(Xor64SImm32)                                                               \
  V(Shl64Imm)                                                                  \
  V(ShrS64Imm)                                                                 \
  V(ShrU64Imm)                                                                 \
  V(Rotl64Imm)                                                                 \
  V(Rotr64Imm)                                                                 \
  V(Eq64)                                                                      \
  V(Ne64)                                                                      \
  V(LtS64)                                                                     \
  V(LtU64)                                                                     \
  V(GtS64)                                                                     \
  V(GtU64)                                                                     \
  V(LeS64)                                                                     \
  V(LeU64)                                                                     \
  V(GeS64)                                                                     \
  V(GeU64)                                                                     \
  V(Eq64SImm32)                                                                \
  V(Ne64SImm32)                                                                \
  V(LtS64SImm32)                                                               \
  V(LtU64SImm32)                                                               \
  V(GtS64SImm32)                                                               \
  V(GtU64SImm32)                                                               \
  V(LeS64SImm32)                                                               \
  V(LeU64SImm32)                                                               \
  V(GeS64SImm32)                                                               \
  V(GeU64SImm32)                                                               \
  V(AbsF32)                                                                    \
  V(NegF32)                                                                    \
  V(CeilF32)                                                                   \
  V(FloorF32)                                                                  \
  V(TruncF32)                                                                  \
  V(NearestF32)                                                                \
  V(SqrtF32)                                                                   \
  V(AddF32)                                                                    \
  V(SubF32)                                                                    \
  V(MulF32)                                                                    \
  V(DivF32)                                                                    \
  V(MinF32)                                                                    \
  V(MaxF32)                                                                    \
  V(CopysignF32)                                                               \
  V(F32MulAdd)                                                                 \
  V(EqF32)                                                                     \
  V(NeF32)                                                                     \
  V(LtF32)                                                                     \
  V(GtF32)                                                                     \
  V(LeF32)                                                                     \
  V(GeF32)                                                                     \
  V(AbsF64)                                                                    \
  V(NegF64)                                                                    \
  V(CeilF64)                                                                   \
  V(FloorF64)                                                                  \
  V(TruncF64)                                                                  \
  V(NearestF64)                                                                \
  V(SqrtF64)                                                                   \
  V(AddF64)                                                                    \
  V(SubF64)                                                                    \
  V(MulF64)                                                                    \
  V(DivF64)                                                                    \
  V(MinF64)                                                                    \
  V(MaxF64)                                                                    \
  V(CopysignF64)                                                               \
  V(F64MulAdd)                                                                 \
  V(EqF64)                                                                     \
  V(NeF64)                                                                     \
  V(LtF64)                                                                     \
  V(GtF64)                                                                     \
  V(LeF64)                                                                     \
  V(GeF64)                                                                     \
  V(TruncF32ToI32S)                                                            \
  V(TruncF32ToI32U)                                                            \
  V(TruncF64ToI32S)                                                            \
  V(TruncF64ToI32U)                                                            \
  V(TruncF32ToI64S)                                                            \
  V(TruncF32ToI64U)                                                            \
  V(TruncF64ToI64S)                                                            \
  V(TruncF64ToI64U)                                                            \
  V(TruncSatF32ToI32S)                                                         \
  V(TruncSatF32ToI32U)                                                         \
  V(TruncSatF64ToI32S)                                                         \
  V(TruncSatF64ToI32U)                                                         \
  V(TruncSatF32ToI64S)                                                         \
  V(TruncSatF32ToI64U)                                                         \
  V(TruncSatF64ToI64S)                                                         \
  V(TruncSatF64ToI64U)                                                         \
  V(ConvI32SToF32)                                                             \
  V(ConvI32UToF32)                                                             \
  V(ConvI64SToF32)                                                             \
  V(ConvI64UToF32)                                                             \
  V(DemoteF64ToF32)                                                            \
  V(ConvI32SToF64)                                                             \
  V(ConvI32UToF64)                                                             \
  V(ConvI64SToF64)                                                             \
  V(ConvI64UToF64)                                                             \
  V(PromoteF32ToF64)                                                           \
  V(ReinterpF32ToI32)                                                          \
  V(ReinterpF64ToI64)                                                          \
  V(ReinterpI32ToF32)                                                          \
  V(ReinterpI64ToF64)                                                          \
  V(I32Load32)                                                                 \
  V(I64Load32)                                                                 \
  V(F32Load32)                                                                 \
  V(F64Load32)                                                                 \
  V(I32Load8S32)                                                               \
  V(I32Load8U32)                                                               \
  V(I32Load16S32)                                                              \
  V(I32Load16U32)                                                              \
  V(I64Load8S32)                                                               \
  V(I64Load8U32)                                                               \
  V(I64Load16S32)                                                              \
  V(I64Load16U32)                                                              \
  V(I64Load32S32)                                                              \
  V(I64Load32U32)                                                              \
  V(I32Store32)                                                                \
  V(I64Store32)                                                                \
  V(F32Store32)                                                                \
  V(F64Store32)                                                                \
  V(I32Store8_32)                                                              \
  V(I32Store16_32)                                                             \
  V(I64Store8_32)                                                              \
  V(I64Store16_32)                                                             \
  V(I64Store32_32)                                                             \
  V(I32LoadBaseShl)                                                            \
  V(F64LoadBaseShl)                                                            \
  V(F64StoreBaseShl)                                                           \
  V(I32Store8Imm32)                                                            \
  V(I32Load8UBrZ)                                                              \
  V(I32Load8UBrNZ)                                                             \
  V(Add32Load8U)                                                               \
  V(Xor32ShlImm)                                                               \
  V(Xor32ShrUImm)                                                              \
  V(MemLoadGen)                                                                \
  V(MemStoreGen)                                                               \
  V(MemSize)                                                                   \
  V(MemGrow)                                                                   \
  V(MemFill)                                                                   \
  V(MemCopy)                                                                   \
  V(MemInit)                                                                   \
  V(DataDrop)                                                                  \
  V(RefIsNull)                                                                 \
  V(RefEq)                                                                     \
  V(RefAsNonNull)                                                              \
  V(TableGet)                                                                  \
  V(TableSet)                                                                  \
  V(TableSize)                                                                 \
  V(TableGrow)                                                                 \
  V(TableFill)                                                                 \
  V(TableCopy)                                                                 \
  V(TableInit)                                                                 \
  V(ElemDrop)

enum class RegOp : uint16_t {
#define WASMEDGE_REG_OP_ENUM(Name) Name,
  WASMEDGE_REG_OP_LIST(WASMEDGE_REG_OP_ENUM)
#undef WASMEDGE_REG_OP_ENUM
      Count
};

struct alignas(16) RegInstr {
  void *Target = nullptr;
  uint16_t A = 0;
  uint16_t B = 0;
  union {
    struct {
      uint16_t C;
      uint16_t D;
    };
    int32_t SImm32;
    uint32_t UImm32;
    float FImm32;
  };

  constexpr RegInstr() noexcept : C(0), D(0) {}

  static RegInstr makeABCD(RegOp Op, uint16_t OpA = 0, uint16_t OpB = 0,
                           uint16_t OpC = 0, uint16_t OpD = 0) noexcept {
    RegInstr I;
    I.Target = reinterpret_cast<void *>(static_cast<uintptr_t>(Op));
    I.A = OpA;
    I.B = OpB;
    I.C = OpC;
    I.D = OpD;
    return I;
  }

  static RegInstr makeSImm32(RegOp Op, uint16_t OpA, uint16_t OpB,
                             int32_t Imm) noexcept {
    RegInstr I;
    I.Target = reinterpret_cast<void *>(static_cast<uintptr_t>(Op));
    I.A = OpA;
    I.B = OpB;
    I.SImm32 = Imm;
    return I;
  }

  static RegInstr makeUImm32(RegOp Op, uint16_t OpA, uint16_t OpB,
                             uint32_t Imm) noexcept {
    RegInstr I;
    I.Target = reinterpret_cast<void *>(static_cast<uintptr_t>(Op));
    I.A = OpA;
    I.B = OpB;
    I.UImm32 = Imm;
    return I;
  }

  RegOp rawOp() const noexcept {
    return static_cast<RegOp>(reinterpret_cast<uintptr_t>(Target));
  }

  void setRawOp(RegOp Op) noexcept {
    Target = reinterpret_cast<void *>(static_cast<uintptr_t>(Op));
  }
};
static_assert(sizeof(RegInstr) == 16, "RegInstr must be 16 bytes");

struct RegProgram;

struct RegCallSite {
  mutable std::atomic<const RegProgram *> ResolvedProg{nullptr};
  const Runtime::Instance::FunctionInstance *CalleeFunc = nullptr;
  const Runtime::Instance::TableInstance *TabInst = nullptr;
  uint32_t ExpTypeIdx = 0;
  uint16_t CallByteOff = 0;
  uint16_t ArgsN = 0;
  uint16_t RetsN = 0;
  uint32_t OrigInstrIdx = 0;

  RegCallSite() noexcept = default;
  RegCallSite(const RegCallSite &O) noexcept
      : ResolvedProg(O.ResolvedProg.load(std::memory_order_relaxed)),
        CalleeFunc(O.CalleeFunc), TabInst(O.TabInst), ExpTypeIdx(O.ExpTypeIdx),
        CallByteOff(O.CallByteOff), ArgsN(O.ArgsN), RetsN(O.RetsN),
        OrigInstrIdx(O.OrigInstrIdx) {}
  RegCallSite &operator=(const RegCallSite &O) noexcept {
    if (this != &O) {
      ResolvedProg.store(O.ResolvedProg.load(std::memory_order_relaxed),
                         std::memory_order_relaxed);
      CalleeFunc = O.CalleeFunc;
      TabInst = O.TabInst;
      ExpTypeIdx = O.ExpTypeIdx;
      CallByteOff = O.CallByteOff;
      ArgsN = O.ArgsN;
      RetsN = O.RetsN;
      OrigInstrIdx = O.OrigInstrIdx;
    }
    return *this;
  }
};

struct RegMemAccess {
  Runtime::Instance::MemoryInstance *MemInst = nullptr;
  uint64_t Offset = 0;
  OpCode OrigOp = OpCode::I32__load;
  uint32_t OrigInstrIdx = 0;
};

struct RegPairIndices {
  uint32_t TargetIdx = 0;
  uint32_t SourceIdx = 0;
  uint32_t OrigInstrIdx = 0;
};

struct RegProgram {
  const Runtime::Instance::FunctionInstance *FuncInst = nullptr;
  const Runtime::Instance::ModuleInstance *ModInst = nullptr;
  Runtime::Instance::MemoryInstance *ModMem0 = nullptr;

  std::vector<RegInstr> Code;
  std::vector<uint32_t> InstrMap;
  std::vector<uint64_t> Consts64;
  std::vector<ValVariant> Consts128;
  std::vector<ValVariant *> Globals;
  std::vector<RegCallSite> CallSites;
  std::vector<std::vector<int32_t>> BrTables;
  std::vector<RegMemAccess> MemAccesses;
  std::vector<RegPairIndices> PairOps;

  uint16_t ArgsN = 0;
  uint16_t LocalNum = 0;
  uint16_t RetsN = 0;
  uint16_t FrameSlots = 0;
  uint32_t FrameBytes = 0;

  bool NeedsAnyLocalInit = false;
  bool HasRefLocals = false;
  std::vector<ValVariant> LocalInitTemplate;
  std::vector<uint16_t> ZeroInitLocalByteOffsets;
};

} // namespace Executor
} // namespace WasmEdge
