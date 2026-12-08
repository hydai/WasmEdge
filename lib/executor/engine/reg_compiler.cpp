// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "executor/engine/reg_ir.h"

#include "ast/type.h"
#include "common/configure.h"
#include "executor/executor.h"
#include "experimental/bit.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace WasmEdge {
namespace Executor {

// Operand D of TableGrow, TableFill, and MemFill holds a table or memory
// index. The validator limits the count of each, so the index fits.
static_assert(RuntimeConfigure::DefaultMaxTableCount <=
                  std::numeric_limits<uint16_t>::max() &&
              RuntimeConfigure::DefaultMaxMemoryCount <=
                  std::numeric_limits<uint16_t>::max());

namespace {

inline uint16_t slotOff(uint16_t Slot) noexcept {
  return static_cast<uint16_t>(Slot * sizeof(ValVariant));
}

inline bool fitsInt16(int64_t V) noexcept {
  return V >= std::numeric_limits<int16_t>::min() &&
         V <= std::numeric_limits<int16_t>::max();
}

inline bool fitsInt32(int64_t V) noexcept {
  return V >= std::numeric_limits<int32_t>::min() &&
         V <= std::numeric_limits<int32_t>::max();
}

TypeCode computeBottomType(const Runtime::Instance::ModuleInstance *ModInst,
                           const ValType &Type) noexcept {
  if (!Type.isRefType()) {
    return Type.getCode();
  }
  Span<const AST::SubType *const> TypeList;
  if (ModInst != nullptr) {
    TypeList = ModInst->getTypeList();
  }
  return AST::TypeMatcher::getBottomHeapType(TypeList, Type);
}

void computeLocalInitInfo(const Runtime::Instance::FunctionInstance &Func,
                          RegProgram &Prog) noexcept {
  const auto *ModInst = Func.getModule();
  const uint32_t ArgsN = Prog.ArgsN;
  const uint32_t LocalNum = Prog.LocalNum;
  if (LocalNum == 0) {
    Prog.NeedsAnyLocalInit = false;
    Prog.HasRefLocals = false;
    return;
  }

  Prog.LocalInitTemplate.reserve(LocalNum);
  for (const auto &Def : Func.getLocals()) {
    if (Def.second.isRefType()) {
      Prog.HasRefLocals = true;
      const auto BotCode = computeBottomType(ModInst, Def.second);
      RefVariant InitVal(ValType(TypeCode::RefNull, BotCode));
      for (uint32_t I = 0; I < Def.first; ++I) {
        Prog.LocalInitTemplate.emplace_back(InitVal);
      }
    } else {
      const ValVariant Zero(static_cast<uint128_t>(0U));
      for (uint32_t I = 0; I < Def.first; ++I) {
        Prog.LocalInitTemplate.emplace_back(Zero);
      }
    }
  }

  const uint32_t TotalLocals = ArgsN + LocalNum;
  std::vector<uint8_t> IsAssigned(TotalLocals, 0U);
  for (uint32_t I = 0; I < ArgsN; ++I) {
    IsAssigned[I] = 1U;
  }
  std::vector<uint8_t> NeedsInit(LocalNum, 0U);
  std::vector<uint32_t> AssignLog;
  struct InitFrame {
    size_t LogMark;
    bool Unreachable;
    bool DeadFromEntry;
  };
  std::vector<InitFrame> Frames;
  Frames.push_back({0U, false, false});

  const auto Instrs = Func.getInstrs();
  for (size_t I = 0; I < Instrs.size(); ++I) {
    const auto &Instr = Instrs[I];
    const OpCode Op = Instr.getOpCode();
    auto &Cur = Frames.back();

    switch (Op) {
    case OpCode::Block:
    case OpCode::Loop:
    case OpCode::If:
    case OpCode::Try_table:
      Frames.push_back({AssignLog.size(), Cur.Unreachable, Cur.Unreachable});
      break;
    case OpCode::Else:
      while (AssignLog.size() > Cur.LogMark) {
        IsAssigned[AssignLog.back()] = 0U;
        AssignLog.pop_back();
      }
      if (!Cur.DeadFromEntry) {
        Cur.Unreachable = false;
      }
      break;
    case OpCode::End:
      while (AssignLog.size() > Cur.LogMark) {
        IsAssigned[AssignLog.back()] = 0U;
        AssignLog.pop_back();
      }
      Frames.pop_back();
      break;
    case OpCode::Br:
    case OpCode::Br_table:
    case OpCode::Return:
    case OpCode::Return_call:
    case OpCode::Return_call_indirect:
    case OpCode::Return_call_ref:
    case OpCode::Unreachable:
    case OpCode::Throw:
    case OpCode::Throw_ref:
      Cur.Unreachable = true;
      break;
    case OpCode::Local__get:
      if (!Cur.Unreachable) {
        const uint32_t Idx = Instr.getTargetIndex();
        if (Idx >= ArgsN && !IsAssigned[Idx]) {
          NeedsInit[Idx - ArgsN] = 1U;
        }
      }
      break;
    case OpCode::Local__set:
    case OpCode::Local__tee:
      if (!Cur.Unreachable) {
        const uint32_t Idx = Instr.getTargetIndex();
        if (Idx >= ArgsN && !IsAssigned[Idx]) {
          IsAssigned[Idx] = 1U;
          AssignLog.push_back(Idx);
        }
      }
      break;
    default:
      break;
    }
  }

  for (uint32_t I = 0; I < LocalNum; ++I) {
    if (NeedsInit[I]) {
      Prog.ZeroInitLocalByteOffsets.push_back(
          slotOff(static_cast<uint16_t>(ArgsN + I)));
    }
  }
  Prog.NeedsAnyLocalInit = !Prog.ZeroInitLocalByteOffsets.empty();
}

enum class SymKind : uint8_t {
  Temp,
  Local,
  ConstI32,
  ConstI64,
  ConstF32,
  ConstF64,
};

struct SymVal {
  SymKind Kind = SymKind::Temp;
  uint16_t Reg = 0;
  uint64_t Bits = 0;

  static SymVal makeTemp(uint16_t Slot) noexcept {
    SymVal V;
    V.Kind = SymKind::Temp;
    V.Reg = Slot;
    return V;
  }
  static SymVal makeLocal(uint16_t Slot) noexcept {
    SymVal V;
    V.Kind = SymKind::Local;
    V.Reg = Slot;
    return V;
  }
  static SymVal makeI32(uint32_t C) noexcept {
    SymVal V;
    V.Kind = SymKind::ConstI32;
    V.Bits = C;
    return V;
  }
  static SymVal makeI64(uint64_t C) noexcept {
    SymVal V;
    V.Kind = SymKind::ConstI64;
    V.Bits = C;
    return V;
  }
  static SymVal makeF32(float C) noexcept {
    SymVal V;
    V.Kind = SymKind::ConstF32;
    V.Bits = cxx20::bit_cast<uint32_t>(C);
    return V;
  }
  static SymVal makeF64(double C) noexcept {
    SymVal V;
    V.Kind = SymKind::ConstF64;
    V.Bits = cxx20::bit_cast<uint64_t>(C);
    return V;
  }

  uint32_t u32() const noexcept { return static_cast<uint32_t>(Bits); }
  int32_t s32() const noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(Bits));
  }
  uint64_t u64() const noexcept { return Bits; }
  int64_t s64() const noexcept { return static_cast<int64_t>(Bits); }
  float f32() const noexcept {
    return cxx20::bit_cast<float>(static_cast<uint32_t>(Bits));
  }
  double f64() const noexcept { return cxx20::bit_cast<double>(Bits); }
};

} // namespace

/// Holds the translation state of one wasm function to register IR.
class Executor::RegCompiler {
public:
  explicit RegCompiler(const Runtime::Instance::FunctionInstance &F) noexcept
      : Func(F), ModInst(F.getModule()), Instrs(F.getInstrs()) {}

  std::shared_ptr<RegProgram> compile() {
    if (ModInst == nullptr || Instrs.empty()) {
      return nullptr;
    }

    const auto &FuncType = Func.getFuncType();
    const size_t ArgsCount = FuncType.getParamTypes().size();
    const size_t RetsCount = FuncType.getReturnTypes().size();
    const uint32_t LocCount = Func.getLocalNum();
    if (ArgsCount + LocCount > kMaxFastSlots || RetsCount > kMaxFastSlots) {
      return nullptr;
    }

    auto ProgPtr = std::make_shared<RegProgram>();
    RegProgram &P = *ProgPtr;
    P.FuncInst = &Func;
    P.ModInst = ModInst;
    if (ModInst->getMemoryNum() > 0) {
      P.ModMem0 = ModInst->unsafeGetMemory(0);
    }
    P.ArgsN = static_cast<uint16_t>(ArgsCount);
    P.LocalNum = static_cast<uint16_t>(LocCount);
    P.RetsN = static_cast<uint16_t>(RetsCount);
    NumLocals = static_cast<uint16_t>(ArgsCount + LocCount);
    MaxSlotSeen =
        std::max<uint32_t>(NumLocals, static_cast<uint32_t>(RetsCount));
    if (MaxSlotSeen == 0) {
      MaxSlotSeen = 1;
    }

    computeLocalInitInfo(Func, P);
    CanFastSelfCall = !P.NeedsAnyLocalInit;

    MatchingEndIdx.assign(Instrs.size(), 0U);
    {
      std::vector<uint32_t> OpenStack;
      OpenStack.reserve(16);
      for (uint32_t I = 0; I < Instrs.size(); ++I) {
        const OpCode Op = Instrs[I].getOpCode();
        if (Op == OpCode::Block || Op == OpCode::Loop || Op == OpCode::If ||
            Op == OpCode::Try_table) {
          OpenStack.push_back(I);
        } else if (Op == OpCode::End && !OpenStack.empty()) {
          MatchingEndIdx[OpenStack.back()] = I;
          OpenStack.pop_back();
        }
      }
    }

    P.Code.reserve(Instrs.size());
    P.InstrMap.reserve(Instrs.size());

    CtrlFrame Root;
    Root.Kind = OpCode::Block;
    Root.IsTailReturn = true;
    Root.BaseHeight = 0;
    Root.ParamArity = 0;
    Root.ResultArity = P.RetsN;
    Root.EndIdx = static_cast<uint32_t>(Instrs.size() - 1);
    Root.LabelId = allocLabelId(0);
    CtrlStack.push_back(std::move(Root));

    for (size_t Idx = 0; Idx < Instrs.size(); ++Idx) {
      CurWasmIdx = static_cast<uint32_t>(Idx);
      if (!compileInstruction(P, Idx)) {
        return nullptr;
      }
      // The limit on the stack keeps each scan of spillLocalBelow short.
      if (Failed || MaxSlotSeen > kMaxFastSlots ||
          SymStack.size() > kMaxFastSlots) {
        return nullptr;
      }
    }

    if (!CtrlStack.empty()) {
      return nullptr;
    }

    P.FrameSlots = static_cast<uint16_t>(MaxSlotSeen);
    P.FrameBytes = static_cast<uint32_t>(P.FrameSlots * sizeof(ValVariant));

    for (const auto &Tramp : DeferredTrampolines) {
      const uint32_t TrampPC = static_cast<uint32_t>(P.Code.size());
      if (Tramp.FromTable) {
        P.BrTables[Tramp.TableIdx][Tramp.EntryIdx] =
            static_cast<int32_t>(TrampPC) -
            static_cast<int32_t>(Tramp.SourceCodeIdx);
      } else {
        P.Code[Tramp.SourceCodeIdx].SImm32 =
            static_cast<int32_t>(TrampPC) -
            static_cast<int32_t>(Tramp.SourceCodeIdx);
      }
      CurWasmIdx = Tramp.WasmIdx;
      if (Tramp.ExtraSingleCopy) {
        if (Tramp.Arity > 1) {
          emit(P, RegInstr::makeABCD(RegOp::CopySlots, Tramp.DstByteOff,
                                     Tramp.SrcByteOff,
                                     static_cast<uint16_t>(Tramp.Arity - 1)));
        }
        emit(P, RegInstr::makeABCD(RegOp::MovSlot,
                                   static_cast<uint16_t>(
                                       Tramp.DstByteOff +
                                       (Tramp.Arity - 1) * sizeof(ValVariant)),
                                   Tramp.ExtraSrcByteOff));
      } else {
        emit(P, RegInstr::makeABCD(RegOp::CopySlots, Tramp.DstByteOff,
                                   Tramp.SrcByteOff, Tramp.Arity));
      }
      const uint32_t TargetPC = TrampTargetPCs[Tramp.TargetLabelId];
      const int32_t Rel =
          static_cast<int32_t>(TargetPC) - static_cast<int32_t>(P.Code.size());
      emit(P, RegInstr::makeSImm32(RegOp::Jump, 0, 0, Rel));
    }

    return ProgPtr;
  }

private:
  struct PatchSite {
    uint32_t CodeIdx;
  };
  struct BrTablePatch {
    uint32_t TableIdx;
    uint32_t EntryIdx;
    uint32_t BrTableCodeIdx;
  };
  struct TrampolineReq {
    bool FromTable = false;
    bool ExtraSingleCopy = false;
    uint32_t SourceCodeIdx = 0;
    uint32_t TableIdx = 0;
    uint32_t EntryIdx = 0;
    uint32_t TargetLabelId = 0;
    uint16_t DstByteOff = 0;
    uint16_t SrcByteOff = 0;
    uint16_t ExtraSrcByteOff = 0;
    uint16_t Arity = 0;
    uint32_t WasmIdx = 0;
  };
  struct CtrlFrame {
    OpCode Kind = OpCode::Block;
    bool InElse = false;
    bool Unreachable = false;
    bool DeadFromEntry = false;
    bool HasBranch = false;
    bool ThenReachable = false;
    bool IsTailReturn = false;
    uint32_t BaseHeight = 0;
    uint16_t ParamArity = 0;
    uint16_t ResultArity = 0;
    uint32_t EndIdx = 0;
    uint32_t LoopHeaderPC = 0;
    uint32_t LabelId = 0;
    uint32_t IfFalsePatchIdx = UINT32_MAX;
    uint32_t ElseSkipPatchIdx = UINT32_MAX;
    std::vector<PatchSite> EndPatches;
    std::vector<BrTablePatch> EndTablePatches;
  };

  const Runtime::Instance::FunctionInstance &Func;
  const Runtime::Instance::ModuleInstance *ModInst = nullptr;
  AST::InstrView Instrs;
  uint16_t NumLocals = 0;
  uint32_t MaxSlotSeen = 0;
  uint32_t CurWasmIdx = 0;
  size_t BarrierIdx = 0;
  bool CanFastSelfCall = false;
  bool Failed = false;

  // The index of each value in the pools Consts64 and Globals. A module
  // chooses its constants, so their map must not be a hash map.
  std::map<uint64_t, uint32_t> Const64Index;
  std::unordered_map<const ValVariant *, uint32_t> GlobalIndex;
  std::vector<uint32_t> MatchingEndIdx;
  std::vector<SymVal> SymStack;
  std::vector<CtrlFrame> CtrlStack;
  std::vector<uint32_t> TrampTargetPCs;
  std::vector<TrampolineReq> DeferredTrampolines;

  uint16_t canonicalSlot(size_t StackIdx) noexcept {
    const uint32_t S = static_cast<uint32_t>(NumLocals + StackIdx);
    if (S + 1 > MaxSlotSeen) {
      MaxSlotSeen = S + 1;
    }
    if (S > kMaxFastSlots) {
      Failed = true;
      return 0;
    }
    return static_cast<uint16_t>(S);
  }

  void touchSlot(uint32_t Slot) noexcept {
    if (Slot + 1 > MaxSlotSeen) {
      MaxSlotSeen = Slot + 1;
    }
    if (Slot > kMaxFastSlots) {
      Failed = true;
    }
  }

  uint32_t emit(RegProgram &P, const RegInstr &I) {
    const auto Idx = static_cast<uint32_t>(P.Code.size());
    P.Code.push_back(I);
    P.InstrMap.push_back(CurWasmIdx);
    return Idx;
  }

  void setBarrier(const RegProgram &P) noexcept { BarrierIdx = P.Code.size(); }

  uint32_t addConst64(RegProgram &P, uint64_t Val) {
    const auto [It, IsNew] =
        Const64Index.try_emplace(Val, static_cast<uint32_t>(P.Consts64.size()));
    if (IsNew) {
      P.Consts64.push_back(Val);
    }
    return It->second;
  }

  uint32_t addConst128(RegProgram &P, const ValVariant &Val) {
    const auto Idx = static_cast<uint32_t>(P.Consts128.size());
    P.Consts128.push_back(Val);
    return Idx;
  }

  uint32_t addGlobal(RegProgram &P, uint32_t GlobIdx) {
    auto *GlobInst = ModInst->unsafeGetGlobal(GlobIdx);
    ValVariant *Ptr = &GlobInst->getValue();
    const auto [It, IsNew] =
        GlobalIndex.try_emplace(Ptr, static_cast<uint32_t>(P.Globals.size()));
    if (IsNew) {
      P.Globals.push_back(Ptr);
    }
    return It->second;
  }

  // Adds the two indexes of a bulk instruction to PairOps. False if the
  // position of the pair does not fit in operand D.
  bool addPairOp(RegProgram &P, const AST::Instruction &Instr, uint16_t &PIdx) {
    if (P.PairOps.size() > std::numeric_limits<uint16_t>::max()) {
      return false;
    }
    PIdx = static_cast<uint16_t>(P.PairOps.size());
    P.PairOps.push_back(
        {Instr.getTargetIndex(), Instr.getSourceIndex(), CurWasmIdx});
    return true;
  }

  void emitConstToSlot(RegProgram &P, uint16_t DstSlot, const SymVal &V) {
    touchSlot(DstSlot);
    const uint16_t DstOff = slotOff(DstSlot);
    switch (V.Kind) {
    case SymKind::ConstI32:
    case SymKind::ConstF32:
      emit(P, RegInstr::makeUImm32(RegOp::Const32, DstOff, 0, V.u32()));
      break;
    case SymKind::ConstI64:
      if (fitsInt32(V.s64())) {
        emit(P, RegInstr::makeSImm32(RegOp::Const64SImm32, DstOff, 0,
                                     static_cast<int32_t>(V.s64())));
      } else {
        emit(P, RegInstr::makeUImm32(RegOp::Const64Pool, DstOff, 0,
                                     addConst64(P, V.u64())));
      }
      break;
    case SymKind::ConstF64:
      emit(P, RegInstr::makeUImm32(RegOp::Const64Pool, DstOff, 0,
                                   addConst64(P, V.u64())));
      break;
    default:
      break;
    }
  }

  uint16_t ensureInSlot(RegProgram &P, SymVal &V, uint16_t ScratchSlot) {
    if (V.Kind == SymKind::Temp || V.Kind == SymKind::Local) {
      return V.Reg;
    }
    emitConstToSlot(P, ScratchSlot, V);
    V = SymVal::makeTemp(ScratchSlot);
    return ScratchSlot;
  }

  void materializeAt(RegProgram &P, size_t StackIdx) {
    const uint16_t DstSlot = canonicalSlot(StackIdx);
    SymVal &V = SymStack[StackIdx];
    if (V.Kind == SymKind::Temp && V.Reg == DstSlot) {
      return;
    }
    if (V.Kind == SymKind::Temp || V.Kind == SymKind::Local) {
      emit(P, RegInstr::makeABCD(RegOp::MovSlot, slotOff(DstSlot),
                                 slotOff(V.Reg)));
    } else {
      emitConstToSlot(P, DstSlot, V);
    }
    V = SymVal::makeTemp(DstSlot);
  }

  void materializeRange(RegProgram &P, size_t BeginIdx, size_t EndIdx) {
    for (size_t I = BeginIdx; I < EndIdx; ++I) {
      materializeAt(P, I);
    }
  }

  void materializeAll(RegProgram &P) {
    materializeRange(P, 0, SymStack.size());
  }

  void spillLocalBelow(RegProgram &P, uint16_t LocalSlot, size_t LimitIdx) {
    const size_t Start = CtrlStack.empty()
                             ? 0U
                             : static_cast<size_t>(CtrlStack.back().BaseHeight);
    for (size_t I = Start; I < LimitIdx && I < SymStack.size(); ++I) {
      if (SymStack[I].Kind == SymKind::Local && SymStack[I].Reg == LocalSlot) {
        materializeAt(P, I);
      }
    }
  }

  void copyTopArityToHeight(RegProgram &P, uint32_t DstHeight, uint16_t Arity) {
    if (Arity == 0) {
      return;
    }
    const size_t SrcBase = SymStack.size() - Arity;
    for (uint16_t K = 0; K < Arity; ++K) {
      const uint16_t DstSlot = canonicalSlot(DstHeight + K);
      const SymVal &V = SymStack[SrcBase + K];
      if (V.Kind == SymKind::Temp && V.Reg == DstSlot) {
        continue;
      }
      if (V.Kind == SymKind::Temp || V.Kind == SymKind::Local) {
        emit(P, RegInstr::makeABCD(RegOp::MovSlot, slotOff(DstSlot),
                                   slotOff(V.Reg)));
      } else {
        emitConstToSlot(P, DstSlot, V);
      }
    }
  }

  SymVal popSym() noexcept {
    SymVal V = SymStack.back();
    SymStack.pop_back();
    return V;
  }

  struct DestChoice {
    uint16_t DstSlot = 0;
    bool ConsumedSet = false;
    bool ConsumedTee = false;
  };

  DestChoice chooseResultDest(RegProgram &P, size_t &Idx) {
    const size_t StackTop = SymStack.size();
    if (Idx + 1 < Instrs.size()) {
      const auto &Next = Instrs[Idx + 1];
      const OpCode NextOp = Next.getOpCode();
      if (NextOp == OpCode::Local__set || NextOp == OpCode::Local__tee) {
        const auto LocalSlot = static_cast<uint16_t>(Next.getTargetIndex());
        spillLocalBelow(P, LocalSlot, StackTop);
        ++Idx;
        DestChoice C;
        C.DstSlot = LocalSlot;
        C.ConsumedSet = (NextOp == OpCode::Local__set);
        C.ConsumedTee = (NextOp == OpCode::Local__tee);
        return C;
      }
    }
    DestChoice C;
    C.DstSlot = canonicalSlot(StackTop);
    return C;
  }

  void finishResultDest(const DestChoice &C) {
    if (C.ConsumedSet) {
      return;
    }
    if (C.ConsumedTee) {
      SymStack.push_back(SymVal::makeLocal(C.DstSlot));
    } else {
      SymStack.push_back(SymVal::makeTemp(C.DstSlot));
    }
  }

  // Gives the parameter and result counts of a function type. False if a
  // count is larger than kMaxFastSlots.
  static bool narrowArity(const AST::FunctionType &FType, uint16_t &ArgsN,
                          uint16_t &RetsN) noexcept {
    const size_t Args = FType.getParamTypes().size();
    const size_t Rets = FType.getReturnTypes().size();
    if (Args > kMaxFastSlots || Rets > kMaxFastSlots) {
      return false;
    }
    ArgsN = static_cast<uint16_t>(Args);
    RetsN = static_cast<uint16_t>(Rets);
    return true;
  }

  // Gives the parameter and result counts of a block type. False if a count
  // is larger than kMaxFastSlots.
  bool resolveBlockArity(const BlockType &BType, uint16_t &ParamN,
                         uint16_t &ResultN) const noexcept {
    ParamN = 0;
    ResultN = 0;
    if (BType.isEmpty()) {
      return true;
    }
    if (BType.isValType()) {
      ResultN = 1;
      return true;
    }
    const auto &FType = ModInst->unsafeGetType(BType.getTypeIndex())
                            ->getCompositeType()
                            .getFuncType();
    return narrowArity(FType, ParamN, ResultN);
  }

  static uint16_t labelArity(const CtrlFrame &F) noexcept {
    return F.Kind == OpCode::Loop ? F.ParamArity : F.ResultArity;
  }

  uint32_t allocLabelId(uint32_t InitialPC = 0) {
    const auto Id = static_cast<uint32_t>(TrampTargetPCs.size());
    TrampTargetPCs.push_back(InitialPC);
    return Id;
  }

  uint32_t emitCondBranch(RegProgram &P, SymVal Cond, bool BranchWhenZero) {
    if (Cond.Kind == SymKind::Temp && P.Code.size() > BarrierIdx) {
      RegInstr &Prev = P.Code.back();
      const uint16_t CondOff = slotOff(Cond.Reg);
      if (Prev.A == CondOff) {
        const RegOp Op = Prev.rawOp();
        if (Op == RegOp::I32Load8U32 && Prev.UImm32 == 0U) {
          Prev.setRawOp(BranchWhenZero ? RegOp::I32Load8UBrZ
                                       : RegOp::I32Load8UBrNZ);
          Prev.A = Prev.B;
          Prev.B = 0;
          Prev.SImm32 = 0;
          return static_cast<uint32_t>(P.Code.size() - 1);
        }
        if (Op == RegOp::Eqz32) {
          Prev.setRawOp(BranchWhenZero ? RegOp::BrIfNZ32 : RegOp::BrIfZ32);
          Prev.A = Prev.B;
          Prev.B = 0;
          Prev.SImm32 = 0;
          return static_cast<uint32_t>(P.Code.size() - 1);
        }
        RegOp FusedOp = RegOp::Count;
        bool IsRegReg = false;
        bool IsImm16 = false;
        switch (Op) {
        case RegOp::Eq32:
          FusedOp = BranchWhenZero ? RegOp::BrIfNe32 : RegOp::BrIfEq32;
          IsRegReg = true;
          break;
        case RegOp::Ne32:
          FusedOp = BranchWhenZero ? RegOp::BrIfEq32 : RegOp::BrIfNe32;
          IsRegReg = true;
          break;
        case RegOp::LtS32:
          FusedOp = BranchWhenZero ? RegOp::BrIfGeS32 : RegOp::BrIfLtS32;
          IsRegReg = true;
          break;
        case RegOp::LtU32:
          FusedOp = BranchWhenZero ? RegOp::BrIfGeU32 : RegOp::BrIfLtU32;
          IsRegReg = true;
          break;
        case RegOp::GtS32:
          FusedOp = BranchWhenZero ? RegOp::BrIfLeS32 : RegOp::BrIfGtS32;
          IsRegReg = true;
          break;
        case RegOp::GtU32:
          FusedOp = BranchWhenZero ? RegOp::BrIfLeU32 : RegOp::BrIfGtU32;
          IsRegReg = true;
          break;
        case RegOp::LeS32:
          FusedOp = BranchWhenZero ? RegOp::BrIfGtS32 : RegOp::BrIfLeS32;
          IsRegReg = true;
          break;
        case RegOp::LeU32:
          FusedOp = BranchWhenZero ? RegOp::BrIfGtU32 : RegOp::BrIfLeU32;
          IsRegReg = true;
          break;
        case RegOp::GeS32:
          FusedOp = BranchWhenZero ? RegOp::BrIfLtS32 : RegOp::BrIfGeS32;
          IsRegReg = true;
          break;
        case RegOp::GeU32:
          FusedOp = BranchWhenZero ? RegOp::BrIfLtU32 : RegOp::BrIfGeU32;
          IsRegReg = true;
          break;
        case RegOp::Eq64:
          FusedOp = BranchWhenZero ? RegOp::BrIfNe64 : RegOp::BrIfEq64;
          IsRegReg = true;
          break;
        case RegOp::Ne64:
          FusedOp = BranchWhenZero ? RegOp::BrIfEq64 : RegOp::BrIfNe64;
          IsRegReg = true;
          break;
        case RegOp::LtS64:
          FusedOp = BranchWhenZero ? RegOp::BrIfGeS64 : RegOp::BrIfLtS64;
          IsRegReg = true;
          break;
        case RegOp::LtU64:
          FusedOp = BranchWhenZero ? RegOp::BrIfGeU64 : RegOp::BrIfLtU64;
          IsRegReg = true;
          break;
        case RegOp::GtS64:
          FusedOp = BranchWhenZero ? RegOp::BrIfLeS64 : RegOp::BrIfGtS64;
          IsRegReg = true;
          break;
        case RegOp::GtU64:
          FusedOp = BranchWhenZero ? RegOp::BrIfLeU64 : RegOp::BrIfGtU64;
          IsRegReg = true;
          break;
        case RegOp::LeS64:
          FusedOp = BranchWhenZero ? RegOp::BrIfGtS64 : RegOp::BrIfLeS64;
          IsRegReg = true;
          break;
        case RegOp::LeU64:
          FusedOp = BranchWhenZero ? RegOp::BrIfGtU64 : RegOp::BrIfLeU64;
          IsRegReg = true;
          break;
        case RegOp::GeS64:
          FusedOp = BranchWhenZero ? RegOp::BrIfLtS64 : RegOp::BrIfGeS64;
          IsRegReg = true;
          break;
        case RegOp::GeU64:
          FusedOp = BranchWhenZero ? RegOp::BrIfLtU64 : RegOp::BrIfGeU64;
          IsRegReg = true;
          break;
        case RegOp::Eq32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp = BranchWhenZero ? RegOp::BrIfNe32Imm : RegOp::BrIfEq32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::Ne32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp = BranchWhenZero ? RegOp::BrIfEq32Imm : RegOp::BrIfNe32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LtS32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGeS32Imm : RegOp::BrIfLtS32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LtU32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGeU32Imm : RegOp::BrIfLtU32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GtS32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLeS32Imm : RegOp::BrIfGtS32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GtU32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLeU32Imm : RegOp::BrIfGtU32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LeS32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGtS32Imm : RegOp::BrIfLeS32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LeU32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGtU32Imm : RegOp::BrIfLeU32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GeS32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLtS32Imm : RegOp::BrIfGeS32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GeU32Imm:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLtU32Imm : RegOp::BrIfGeU32Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::Eq64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp = BranchWhenZero ? RegOp::BrIfNe64Imm : RegOp::BrIfEq64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::Ne64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp = BranchWhenZero ? RegOp::BrIfEq64Imm : RegOp::BrIfNe64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LtS64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGeS64Imm : RegOp::BrIfLtS64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LtU64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGeU64Imm : RegOp::BrIfLtU64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GtS64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLeS64Imm : RegOp::BrIfGtS64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GtU64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLeU64Imm : RegOp::BrIfGtU64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LeS64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGtS64Imm : RegOp::BrIfLeS64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::LeU64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfGtU64Imm : RegOp::BrIfLeU64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GeS64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLtS64Imm : RegOp::BrIfGeS64Imm;
            IsImm16 = true;
          }
          break;
        case RegOp::GeU64SImm32:
          if (fitsInt16(Prev.SImm32)) {
            FusedOp =
                BranchWhenZero ? RegOp::BrIfLtU64Imm : RegOp::BrIfGeU64Imm;
            IsImm16 = true;
          }
          break;
        default:
          break;
        }
        if (IsRegReg) {
          const uint16_t LhsOff = Prev.B;
          const uint16_t RhsOff = Prev.C;
          Prev.setRawOp(FusedOp);
          Prev.A = LhsOff;
          Prev.B = RhsOff;
          Prev.SImm32 = 0;
          return static_cast<uint32_t>(P.Code.size() - 1);
        }
        if (IsImm16) {
          const uint16_t LhsOff = Prev.B;
          const auto Imm16 =
              static_cast<uint16_t>(static_cast<int16_t>(Prev.SImm32));
          Prev.setRawOp(FusedOp);
          Prev.A = LhsOff;
          Prev.B = Imm16;
          Prev.SImm32 = 0;
          return static_cast<uint32_t>(P.Code.size() - 1);
        }
      }
    }

    const uint16_t CondSlot =
        ensureInSlot(P, Cond, canonicalSlot(SymStack.size()));
    return emit(P, RegInstr::makeSImm32(BranchWhenZero ? RegOp::BrIfZ32
                                                       : RegOp::BrIfNZ32,
                                        slotOff(CondSlot), 0, 0));
  }

  void emitReturnFromTop(RegProgram &P) {
    const uint16_t RetsN = P.RetsN;
    if (RetsN == 0) {
      emit(P, RegInstr::makeABCD(RegOp::Ret0));
      return;
    }
    if (RetsN == 1) {
      SymVal V = SymStack.back();
      if ((V.Kind == SymKind::Local || V.Kind == SymKind::Temp) && V.Reg == 0) {
        emit(P, RegInstr::makeABCD(RegOp::RetR0));
        return;
      }
      if (V.Kind == SymKind::Temp && P.Code.size() > BarrierIdx) {
        RegInstr &Prev = P.Code.back();
        if (Prev.A == slotOff(V.Reg)) {
          if (Prev.rawOp() == RegOp::Add32) {
            Prev.setRawOp(RegOp::Add32Ret);
            Prev.A = 0;
            return;
          }
          if (Prev.rawOp() == RegOp::Sub32) {
            Prev.setRawOp(RegOp::Sub32Ret);
            Prev.A = 0;
            return;
          }
        }
      }
      if (V.Kind == SymKind::Local || V.Kind == SymKind::Temp) {
        emit(P, RegInstr::makeABCD(RegOp::Ret1, slotOff(V.Reg)));
        return;
      }
      emitConstToSlot(P, 0, V);
      emit(P, RegInstr::makeABCD(RegOp::RetR0));
      return;
    }

    const size_t Base = SymStack.size() - RetsN;
    materializeRange(P, Base, SymStack.size());
    emit(P,
         RegInstr::makeABCD(RegOp::RetN, slotOff(canonicalSlot(Base)), RetsN));
  }

  void attachJumpToCtrlTarget(RegProgram &P, CtrlFrame &Target,
                              uint32_t BranchCodeIdx) {
    if (Target.Kind == OpCode::Loop) {
      P.Code[BranchCodeIdx].SImm32 = static_cast<int32_t>(Target.LoopHeaderPC) -
                                     static_cast<int32_t>(BranchCodeIdx);
    } else {
      Target.HasBranch = true;
      Target.EndPatches.push_back({BranchCodeIdx});
    }
  }

  void emitUnconditionalLoopJump(RegProgram &P, uint32_t LoopHeaderPC,
                                 uint16_t Arity) {
    if (Arity == 0 && P.Code.size() > BarrierIdx) {
      RegInstr &Prev = P.Code.back();
      const uint32_t PrevIdx = static_cast<uint32_t>(P.Code.size() - 1);
      const int32_t Rel =
          static_cast<int32_t>(LoopHeaderPC) - static_cast<int32_t>(PrevIdx);
      const RegOp Op = Prev.rawOp();
      if (Op == RegOp::Add32Imm && Prev.A == Prev.B && fitsInt16(Prev.SImm32)) {
        const auto Imm16 =
            static_cast<uint16_t>(static_cast<int16_t>(Prev.SImm32));
        Prev.setRawOp(RegOp::Add32ImmBr);
        Prev.B = Imm16;
        Prev.SImm32 = Rel;
        return;
      }
      if (Op == RegOp::Sub32Imm && Prev.A == Prev.B &&
          fitsInt16(-static_cast<int64_t>(Prev.SImm32))) {
        const auto Imm16 = static_cast<uint16_t>(
            static_cast<int16_t>(-static_cast<int64_t>(Prev.SImm32)));
        Prev.setRawOp(RegOp::Add32ImmBr);
        Prev.B = Imm16;
        Prev.SImm32 = Rel;
        return;
      }
      if (Op == RegOp::Add64SImm32 && Prev.A == Prev.B &&
          fitsInt16(Prev.SImm32)) {
        const auto Imm16 =
            static_cast<uint16_t>(static_cast<int16_t>(Prev.SImm32));
        Prev.setRawOp(RegOp::Add64ImmBr);
        Prev.B = Imm16;
        Prev.SImm32 = Rel;
        return;
      }
      if (Op == RegOp::Sub64SImm32 && Prev.A == Prev.B &&
          fitsInt16(-static_cast<int64_t>(Prev.SImm32))) {
        const auto Imm16 = static_cast<uint16_t>(
            static_cast<int16_t>(-static_cast<int64_t>(Prev.SImm32)));
        Prev.setRawOp(RegOp::Add64ImmBr);
        Prev.B = Imm16;
        Prev.SImm32 = Rel;
        return;
      }
      if (Op == RegOp::Add32 && Prev.A == Prev.B) {
        const uint16_t StepOff = Prev.C;
        Prev.setRawOp(RegOp::Add32RegBr);
        Prev.B = StepOff;
        Prev.SImm32 = Rel;
        return;
      }
      if (Op == RegOp::Add64 && Prev.A == Prev.B) {
        const uint16_t StepOff = Prev.C;
        Prev.setRawOp(RegOp::Add64RegBr);
        Prev.B = StepOff;
        Prev.SImm32 = Rel;
        return;
      }
    }
    const int32_t Rel = static_cast<int32_t>(LoopHeaderPC) -
                        static_cast<int32_t>(P.Code.size());
    emit(P, RegInstr::makeSImm32(RegOp::Jump, 0, 0, Rel));
  }

  void emitBin32(RegProgram &P, size_t &Idx, RegOp RegRegOp, RegOp RegImmOp,
                 bool Commutative) {
    SymVal Rhs = popSym();
    SymVal Lhs = popSym();
    const DestChoice Dest = chooseResultDest(P, Idx);
    const uint16_t DstOff = slotOff(Dest.DstSlot);

    if (RegImmOp != RegOp::Count) {
      if (Rhs.Kind == SymKind::ConstI32) {
        const uint16_t LhsSlot =
            ensureInSlot(P, Lhs, canonicalSlot(SymStack.size()));
        emit(P, RegInstr::makeSImm32(RegImmOp, DstOff, slotOff(LhsSlot),
                                     Rhs.s32()));
        finishResultDest(Dest);
        return;
      }
      if (Commutative && Lhs.Kind == SymKind::ConstI32) {
        const uint16_t RhsSlot =
            ensureInSlot(P, Rhs, canonicalSlot(SymStack.size()));
        emit(P, RegInstr::makeSImm32(RegImmOp, DstOff, slotOff(RhsSlot),
                                     Lhs.s32()));
        finishResultDest(Dest);
        return;
      }
    }

    if (RegRegOp == RegOp::Add32 && P.Code.size() > BarrierIdx) {
      RegInstr &Prev = P.Code.back();
      const RegOp PrevOp = Prev.rawOp();
      if (Rhs.Kind == SymKind::Temp && Prev.A == slotOff(Rhs.Reg) &&
          (Lhs.Kind == SymKind::Local || Lhs.Kind == SymKind::Temp)) {
        if (PrevOp == RegOp::Shl32Imm &&
            (static_cast<uint32_t>(Prev.SImm32) & 31U) <= 3U) {
          const uint16_t IdxOff = Prev.B;
          const auto Shift =
              static_cast<uint16_t>(static_cast<uint32_t>(Prev.SImm32) & 31U);
          Prev = RegInstr::makeABCD(RegOp::I32ShlAdd, DstOff, slotOff(Lhs.Reg),
                                    IdxOff, Shift);
          finishResultDest(Dest);
          return;
        }
        if (PrevOp == RegOp::Mul32) {
          const uint16_t M1 = Prev.B;
          const uint16_t M2 = Prev.C;
          Prev = RegInstr::makeABCD(RegOp::I32MulAdd, DstOff, M1, M2,
                                    slotOff(Lhs.Reg));
          finishResultDest(Dest);
          return;
        }
        if (PrevOp == RegOp::I32Load8U32 && Prev.UImm32 == 0U) {
          const uint16_t AddrOff = Prev.B;
          Prev = RegInstr::makeABCD(RegOp::Add32Load8U, DstOff,
                                    slotOff(Lhs.Reg), AddrOff);
          finishResultDest(Dest);
          return;
        }
      }
      if (Lhs.Kind == SymKind::Temp && Prev.A == slotOff(Lhs.Reg) &&
          Rhs.Kind == SymKind::Local) {
        if (PrevOp == RegOp::Shl32Imm &&
            (static_cast<uint32_t>(Prev.SImm32) & 31U) <= 3U) {
          const uint16_t IdxOff = Prev.B;
          const auto Shift =
              static_cast<uint16_t>(static_cast<uint32_t>(Prev.SImm32) & 31U);
          Prev = RegInstr::makeABCD(RegOp::I32ShlAdd, DstOff, slotOff(Rhs.Reg),
                                    IdxOff, Shift);
          finishResultDest(Dest);
          return;
        }
        if (PrevOp == RegOp::Mul32) {
          const uint16_t M1 = Prev.B;
          const uint16_t M2 = Prev.C;
          Prev = RegInstr::makeABCD(RegOp::I32MulAdd, DstOff, M1, M2,
                                    slotOff(Rhs.Reg));
          finishResultDest(Dest);
          return;
        }
      }
    }

    if (RegRegOp == RegOp::Xor32 && P.Code.size() > BarrierIdx) {
      RegInstr &Prev = P.Code.back();
      const RegOp PrevOp = Prev.rawOp();
      if (PrevOp == RegOp::Shl32Imm || PrevOp == RegOp::ShrU32Imm) {
        const RegOp FusedOp = (PrevOp == RegOp::Shl32Imm) ? RegOp::Xor32ShlImm
                                                          : RegOp::Xor32ShrUImm;
        const auto Shift =
            static_cast<uint16_t>(static_cast<uint32_t>(Prev.SImm32) & 31U);
        if (Rhs.Kind == SymKind::Temp && Prev.A == slotOff(Rhs.Reg) &&
            (Lhs.Kind == SymKind::Local || Lhs.Kind == SymKind::Temp)) {
          Prev = RegInstr::makeABCD(FusedOp, DstOff, slotOff(Lhs.Reg), Prev.B,
                                    Shift);
          finishResultDest(Dest);
          return;
        }
        if (Lhs.Kind == SymKind::Temp && Prev.A == slotOff(Lhs.Reg) &&
            Rhs.Kind == SymKind::Local) {
          Prev = RegInstr::makeABCD(FusedOp, DstOff, slotOff(Rhs.Reg), Prev.B,
                                    Shift);
          finishResultDest(Dest);
          return;
        }
      }
    }

    const size_t Base = SymStack.size();
    const uint16_t LhsSlot = ensureInSlot(P, Lhs, canonicalSlot(Base));
    const uint16_t RhsSlot = ensureInSlot(P, Rhs, canonicalSlot(Base + 1));
    emit(P, RegInstr::makeABCD(RegRegOp, DstOff, slotOff(LhsSlot),
                               slotOff(RhsSlot)));
    finishResultDest(Dest);
  }

  void emitBin64(RegProgram &P, size_t &Idx, RegOp RegRegOp, RegOp RegSImm32Op,
                 bool Commutative) {
    SymVal Rhs = popSym();
    SymVal Lhs = popSym();
    const DestChoice Dest = chooseResultDest(P, Idx);
    const uint16_t DstOff = slotOff(Dest.DstSlot);

    if (RegRegOp == RegOp::Mul64) {
      if (Rhs.Kind == SymKind::ConstI64) {
        const uint16_t LhsSlot =
            ensureInSlot(P, Lhs, canonicalSlot(SymStack.size()));
        emit(P, RegInstr::makeUImm32(RegOp::Mul64Pool, DstOff, slotOff(LhsSlot),
                                     addConst64(P, Rhs.u64())));
        finishResultDest(Dest);
        return;
      }
      if (Lhs.Kind == SymKind::ConstI64) {
        const uint16_t RhsSlot =
            ensureInSlot(P, Rhs, canonicalSlot(SymStack.size()));
        emit(P, RegInstr::makeUImm32(RegOp::Mul64Pool, DstOff, slotOff(RhsSlot),
                                     addConst64(P, Lhs.u64())));
        finishResultDest(Dest);
        return;
      }
    }

    if (RegSImm32Op != RegOp::Count) {
      const bool IsShiftOrRot =
          (RegRegOp == RegOp::Shl64 || RegRegOp == RegOp::ShrS64 ||
           RegRegOp == RegOp::ShrU64 || RegRegOp == RegOp::Rotl64 ||
           RegRegOp == RegOp::Rotr64);
      if (Rhs.Kind == SymKind::ConstI64 &&
          (IsShiftOrRot || fitsInt32(Rhs.s64()))) {
        const uint16_t LhsSlot =
            ensureInSlot(P, Lhs, canonicalSlot(SymStack.size()));
        const int32_t Imm = IsShiftOrRot ? static_cast<int32_t>(Rhs.u64() & 63U)
                                         : static_cast<int32_t>(Rhs.s64());
        emit(P,
             RegInstr::makeSImm32(RegSImm32Op, DstOff, slotOff(LhsSlot), Imm));
        finishResultDest(Dest);
        return;
      }
      if (Commutative && Lhs.Kind == SymKind::ConstI64 &&
          fitsInt32(Lhs.s64())) {
        const uint16_t RhsSlot =
            ensureInSlot(P, Rhs, canonicalSlot(SymStack.size()));
        emit(P, RegInstr::makeSImm32(RegSImm32Op, DstOff, slotOff(RhsSlot),
                                     static_cast<int32_t>(Lhs.s64())));
        finishResultDest(Dest);
        return;
      }
    }

    const size_t Base = SymStack.size();
    const uint16_t LhsSlot = ensureInSlot(P, Lhs, canonicalSlot(Base));
    const uint16_t RhsSlot = ensureInSlot(P, Rhs, canonicalSlot(Base + 1));
    emit(P, RegInstr::makeABCD(RegRegOp, DstOff, slotOff(LhsSlot),
                               slotOff(RhsSlot)));
    finishResultDest(Dest);
  }

  void emitUnary(RegProgram &P, size_t &Idx, RegOp Op) {
    SymVal Src = popSym();
    const uint16_t SrcSlot =
        ensureInSlot(P, Src, canonicalSlot(SymStack.size()));
    const DestChoice Dest = chooseResultDest(P, Idx);
    emit(P, RegInstr::makeABCD(Op, slotOff(Dest.DstSlot), slotOff(SrcSlot)));
    finishResultDest(Dest);
  }

  void emitBinFloat(RegProgram &P, size_t &Idx, RegOp Op) {
    SymVal Rhs = popSym();
    SymVal Lhs = popSym();
    const DestChoice Dest = chooseResultDest(P, Idx);
    const uint16_t DstOff = slotOff(Dest.DstSlot);

    if ((Op == RegOp::AddF64 || Op == RegOp::AddF32) &&
        P.Code.size() > BarrierIdx) {
      const RegOp MulOp = (Op == RegOp::AddF64) ? RegOp::MulF64 : RegOp::MulF32;
      const RegOp MulAddOp =
          (Op == RegOp::AddF64) ? RegOp::F64MulAdd : RegOp::F32MulAdd;
      RegInstr &Prev = P.Code.back();
      if (Prev.rawOp() == MulOp) {
        if (Rhs.Kind == SymKind::Temp && Prev.A == slotOff(Rhs.Reg) &&
            (Lhs.Kind == SymKind::Local || Lhs.Kind == SymKind::Temp)) {
          const uint16_t M1 = Prev.B;
          const uint16_t M2 = Prev.C;
          Prev = RegInstr::makeABCD(MulAddOp, DstOff, slotOff(Lhs.Reg), M1, M2);
          finishResultDest(Dest);
          return;
        }
        if (Lhs.Kind == SymKind::Temp && Prev.A == slotOff(Lhs.Reg) &&
            Rhs.Kind == SymKind::Local) {
          const uint16_t M1 = Prev.B;
          const uint16_t M2 = Prev.C;
          Prev = RegInstr::makeABCD(MulAddOp, DstOff, slotOff(Rhs.Reg), M1, M2);
          finishResultDest(Dest);
          return;
        }
      }
    }

    const size_t Base = SymStack.size();
    const uint16_t LhsSlot = ensureInSlot(P, Lhs, canonicalSlot(Base));
    const uint16_t RhsSlot = ensureInSlot(P, Rhs, canonicalSlot(Base + 1));
    emit(P, RegInstr::makeABCD(Op, DstOff, slotOff(LhsSlot), slotOff(RhsSlot)));
    finishResultDest(Dest);
  }

  // The fast instructions are for memory 0 and keep its size in the handler
  // arguments. A shared memory is excluded: another thread can grow it.
  static bool isFastMem0(uint32_t MemIdx,
                         const Runtime::Instance::MemoryInstance &MemInst,
                         uint64_t Offset) noexcept {
    return MemIdx == 0 && MemInst.getMemoryType().getLimit().is32() &&
           !MemInst.isShared() &&
           Offset <= std::numeric_limits<uint32_t>::max();
  }

  void emitMemLoad(RegProgram &P, size_t &Idx, const AST::Instruction &Instr,
                   RegOp Fast32Op) {
    SymVal Addr = popSym();
    const uint32_t MemIdx = Instr.getTargetIndex();
    const uint64_t Offset = Instr.getMemoryOffset();
    auto *MemInst = ModInst->unsafeGetMemory(MemIdx);
    const bool IsFastMem0 = isFastMem0(MemIdx, *MemInst, Offset);

    const DestChoice Dest = chooseResultDest(P, Idx);
    const uint16_t DstOff = slotOff(Dest.DstSlot);

    if (IsFastMem0 && Offset == 0 && Addr.Kind == SymKind::Temp &&
        P.Code.size() > BarrierIdx &&
        (Fast32Op == RegOp::I32Load32 || Fast32Op == RegOp::F64Load32)) {
      RegInstr &Prev = P.Code.back();
      if (Prev.A == slotOff(Addr.Reg)) {
        if (Prev.rawOp() == RegOp::I32ShlAdd) {
          Prev = RegInstr::makeABCD(Fast32Op == RegOp::I32Load32
                                        ? RegOp::I32LoadBaseShl
                                        : RegOp::F64LoadBaseShl,
                                    DstOff, Prev.B, Prev.C, Prev.D);
          P.InstrMap.back() = CurWasmIdx;
          finishResultDest(Dest);
          return;
        }
      }
    }

    const uint16_t AddrSlot =
        ensureInSlot(P, Addr, canonicalSlot(SymStack.size()));
    if (IsFastMem0) {
      emit(P, RegInstr::makeUImm32(Fast32Op, DstOff, slotOff(AddrSlot),
                                   static_cast<uint32_t>(Offset)));
    } else {
      const auto AccessIdx = static_cast<uint32_t>(P.MemAccesses.size());
      P.MemAccesses.push_back({MemInst, Offset, Instr.getOpCode(), CurWasmIdx});
      emit(P, RegInstr::makeUImm32(RegOp::MemLoadGen, DstOff, slotOff(AddrSlot),
                                   AccessIdx));
    }
    finishResultDest(Dest);
  }

  void emitMemStore(RegProgram &P, const AST::Instruction &Instr,
                    RegOp Fast32Op) {
    SymVal Val = popSym();
    SymVal Addr = popSym();
    const uint32_t MemIdx = Instr.getTargetIndex();
    const uint64_t Offset = Instr.getMemoryOffset();
    auto *MemInst = ModInst->unsafeGetMemory(MemIdx);
    const bool IsFastMem0 = isFastMem0(MemIdx, *MemInst, Offset);

    if (IsFastMem0 && Fast32Op == RegOp::I32Store8_32 &&
        Val.Kind == SymKind::ConstI32) {
      const uint16_t AddrSlot =
          ensureInSlot(P, Addr, canonicalSlot(SymStack.size()));
      emit(P, RegInstr::makeUImm32(RegOp::I32Store8Imm32, slotOff(AddrSlot),
                                   static_cast<uint16_t>(Val.u32() & 0xFFU),
                                   static_cast<uint32_t>(Offset)));
      return;
    }

    if (IsFastMem0 && Offset == 0 && Addr.Kind == SymKind::Temp &&
        P.Code.size() > BarrierIdx &&
        (Val.Kind == SymKind::Local || Val.Kind == SymKind::Temp)) {
      RegInstr &Prev = P.Code.back();
      if (Prev.A == slotOff(Addr.Reg)) {
        if (Fast32Op == RegOp::F64Store32 && Prev.rawOp() == RegOp::I32ShlAdd) {
          Prev = RegInstr::makeABCD(RegOp::F64StoreBaseShl, slotOff(Val.Reg),
                                    Prev.B, Prev.C, Prev.D);
          P.InstrMap.back() = CurWasmIdx;
          return;
        }
      }
      if (Val.Kind == SymKind::Temp && P.Code.size() >= BarrierIdx + 2 &&
          Prev.A == slotOff(Val.Reg)) {
        const RegInstr Prev2 = P.Code[P.Code.size() - 2];
        const RegOp Prev1Op = Prev.rawOp();
        const bool Prev1SafeSingleSrc =
            (Prev1Op == RegOp::F64Load32 || Prev1Op == RegOp::ConvI32UToF64 ||
             Prev1Op == RegOp::ConvI32SToF64);
        const bool Prev1SafeTwoSrc =
            (Prev1Op == RegOp::F64LoadBaseShl || Prev1Op == RegOp::MulF64 ||
             Prev1Op == RegOp::AddF64);
        const bool NoAlias =
            (Prev1SafeSingleSrc && Prev.B != Prev2.A && Prev.A != Prev2.B) ||
            (Prev1SafeTwoSrc && Prev.B != Prev2.A && Prev.C != Prev2.A &&
             Prev.A != Prev2.B && Prev.A != Prev2.C);
        if (NoAlias && Prev2.A == slotOff(Addr.Reg)) {
          if (Fast32Op == RegOp::F64Store32 &&
              Prev2.rawOp() == RegOp::I32ShlAdd && Prev.A != Prev2.C) {
            P.Code[P.Code.size() - 2] = Prev;
            P.InstrMap[P.InstrMap.size() - 2] = P.InstrMap.back();
            P.Code.back() =
                RegInstr::makeABCD(RegOp::F64StoreBaseShl, slotOff(Val.Reg),
                                   Prev2.B, Prev2.C, Prev2.D);
            P.InstrMap.back() = CurWasmIdx;
            return;
          }
        }
      }
    }

    const size_t Base = SymStack.size();
    const uint16_t AddrSlot = ensureInSlot(P, Addr, canonicalSlot(Base));
    const uint16_t ValSlot = ensureInSlot(P, Val, canonicalSlot(Base + 1));
    if (IsFastMem0) {
      emit(P,
           RegInstr::makeUImm32(Fast32Op, slotOff(ValSlot), slotOff(AddrSlot),
                                static_cast<uint32_t>(Offset)));
    } else {
      const auto AccessIdx = static_cast<uint32_t>(P.MemAccesses.size());
      P.MemAccesses.push_back({MemInst, Offset, Instr.getOpCode(), CurWasmIdx});
      emit(P, RegInstr::makeUImm32(RegOp::MemStoreGen, slotOff(ValSlot),
                                   slotOff(AddrSlot), AccessIdx));
    }
  }

  bool compileCallCommon(RegProgram &P, const AST::Instruction &Instr,
                         bool IsTailCall) {
    const OpCode Op = Instr.getOpCode();
    if (Op == OpCode::Call || Op == OpCode::Return_call) {
      const auto *Callee = ModInst->unsafeGetFunction(Instr.getTargetIndex());
      const auto &FType = Callee->getFuncType();
      uint16_t ArgsN = 0;
      uint16_t RetsN = 0;
      if (!narrowArity(FType, ArgsN, RetsN)) {
        return false;
      }
      const size_t CallBaseIdx = SymStack.size() - ArgsN;
      const uint16_t CallSlot = canonicalSlot(CallBaseIdx);
      touchSlot(uint32_t{CallSlot} + std::max(ArgsN, RetsN));

      if (!IsTailCall && Callee == &Func && CanFastSelfCall) {
        if (ArgsN == 1) {
          const SymVal Arg0 = SymStack[CallBaseIdx];
          if (Arg0.Kind == SymKind::Temp && Arg0.Reg == CallSlot &&
              P.Code.size() > BarrierIdx) {
            RegInstr &Prev = P.Code.back();
            if (Prev.A == slotOff(CallSlot) &&
                (Prev.rawOp() == RegOp::Add32Imm ||
                 Prev.rawOp() == RegOp::Sub32Imm)) {
              const int64_t Delta = (Prev.rawOp() == RegOp::Sub32Imm)
                                        ? -static_cast<int64_t>(Prev.SImm32)
                                        : static_cast<int64_t>(Prev.SImm32);
              if (fitsInt16(Delta)) {
                const uint16_t SrcOff = Prev.B;
                const auto Imm16 =
                    static_cast<uint16_t>(static_cast<int16_t>(Delta));
                Prev = RegInstr::makeABCD(RegOp::CallSelf1AddImm,
                                          slotOff(CallSlot), 0, SrcOff, Imm16);
                P.InstrMap.back() = CurWasmIdx;
                SymStack.resize(CallBaseIdx);
                for (uint16_t R = 0; R < RetsN; ++R) {
                  SymStack.push_back(
                      SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
                }
                setBarrier(P);
                return true;
              }
            }
          }
        }
        if (ArgsN == 2) {
          const SymVal Arg0 = SymStack[CallBaseIdx];
          const SymVal Arg1 = SymStack[CallBaseIdx + 1];
          if ((Arg0.Kind == SymKind::Local || Arg0.Kind == SymKind::Temp) &&
              (Arg1.Kind == SymKind::Local || Arg1.Kind == SymKind::Temp)) {
            SymStack.resize(CallBaseIdx);
            emit(P,
                 RegInstr::makeABCD(RegOp::CallSelf2Regs, slotOff(CallSlot), 0,
                                    slotOff(Arg0.Reg), slotOff(Arg1.Reg)));
            for (uint16_t R = 0; R < RetsN; ++R) {
              SymStack.push_back(
                  SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
            }
            setBarrier(P);
            return true;
          }
        }
        materializeRange(P, CallBaseIdx, SymStack.size());
        SymStack.resize(CallBaseIdx);
        emit(P, RegInstr::makeABCD(RegOp::CallSelfFast, slotOff(CallSlot), 0));
        for (uint16_t R = 0; R < RetsN; ++R) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
        }
        setBarrier(P);
        return true;
      }

      materializeRange(P, CallBaseIdx, SymStack.size());
      SymStack.resize(CallBaseIdx);

      RegCallSite Site;
      Site.CalleeFunc = Callee;
      Site.CallByteOff = slotOff(CallSlot);
      Site.ArgsN = ArgsN;
      Site.RetsN = RetsN;
      Site.OrigInstrIdx = CurWasmIdx;
      const auto SiteIdx = static_cast<uint32_t>(P.CallSites.size());
      P.CallSites.push_back(Site);

      const bool SameModWasm =
          Callee->isWasmFunction() && (Callee->getModule() == ModInst);
      if (IsTailCall) {
        emit(P, RegInstr::makeUImm32(SameModWasm ? RegOp::TailCallSameMod
                                                 : RegOp::TailCallGeneral,
                                     0, 0, SiteIdx));
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
      } else {
        emit(P, RegInstr::makeUImm32(SameModWasm ? RegOp::CallSameMod
                                                 : RegOp::CallGeneral,
                                     0, 0, SiteIdx));
        if (!SameModWasm && P.ModMem0 != nullptr) {
          emit(P, RegInstr::makeABCD(RegOp::ReloadMem0));
        }
        for (uint16_t R = 0; R < RetsN; ++R) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
        }
      }
      setBarrier(P);
      return true;
    }

    if (Op == OpCode::Call_indirect || Op == OpCode::Return_call_indirect) {
      SymVal IdxVal = popSym();
      const auto *TabInst = ModInst->unsafeGetTable(Instr.getSourceIndex());
      const uint32_t ExpTypeIdx = Instr.getTargetIndex();
      const auto &FType =
          ModInst->unsafeGetType(ExpTypeIdx)->getCompositeType().getFuncType();
      uint16_t ArgsN = 0;
      uint16_t RetsN = 0;
      if (!narrowArity(FType, ArgsN, RetsN)) {
        return false;
      }
      const size_t CallBaseIdx = SymStack.size() - ArgsN;
      materializeRange(P, CallBaseIdx, SymStack.size());
      const uint16_t IdxSlot =
          ensureInSlot(P, IdxVal, canonicalSlot(SymStack.size()));
      SymStack.resize(CallBaseIdx);
      const uint16_t CallSlot = canonicalSlot(CallBaseIdx);
      touchSlot(uint32_t{CallSlot} + std::max(ArgsN, RetsN));

      RegCallSite Site;
      Site.TabInst = TabInst;
      Site.ExpTypeIdx = ExpTypeIdx;
      Site.CallByteOff = slotOff(CallSlot);
      Site.ArgsN = ArgsN;
      Site.RetsN = RetsN;
      Site.OrigInstrIdx = CurWasmIdx;
      const auto SiteIdx = static_cast<uint32_t>(P.CallSites.size());
      P.CallSites.push_back(Site);

      if (IsTailCall) {
        emit(P, RegInstr::makeUImm32(RegOp::TailCallIndirect, slotOff(IdxSlot),
                                     0, SiteIdx));
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
      } else {
        emit(P, RegInstr::makeUImm32(RegOp::CallIndirect, slotOff(IdxSlot), 0,
                                     SiteIdx));
        for (uint16_t R = 0; R < RetsN; ++R) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
        }
      }
      setBarrier(P);
      return true;
    }

    if (Op == OpCode::Call_ref || Op == OpCode::Return_call_ref) {
      SymVal RefVal = popSym();
      const uint32_t ExpTypeIdx = Instr.getTargetIndex();
      const auto &FType =
          ModInst->unsafeGetType(ExpTypeIdx)->getCompositeType().getFuncType();
      uint16_t ArgsN = 0;
      uint16_t RetsN = 0;
      if (!narrowArity(FType, ArgsN, RetsN)) {
        return false;
      }
      const size_t CallBaseIdx = SymStack.size() - ArgsN;
      materializeRange(P, CallBaseIdx, SymStack.size());
      const uint16_t RefSlot =
          ensureInSlot(P, RefVal, canonicalSlot(SymStack.size()));
      SymStack.resize(CallBaseIdx);
      const uint16_t CallSlot = canonicalSlot(CallBaseIdx);
      touchSlot(uint32_t{CallSlot} + std::max(ArgsN, RetsN));

      RegCallSite Site;
      Site.ExpTypeIdx = ExpTypeIdx;
      Site.CallByteOff = slotOff(CallSlot);
      Site.ArgsN = ArgsN;
      Site.RetsN = RetsN;
      Site.OrigInstrIdx = CurWasmIdx;
      const auto SiteIdx = static_cast<uint32_t>(P.CallSites.size());
      P.CallSites.push_back(Site);

      if (IsTailCall) {
        emit(P, RegInstr::makeUImm32(RegOp::TailCallRef, slotOff(RefSlot), 0,
                                     SiteIdx));
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
      } else {
        emit(P, RegInstr::makeUImm32(RegOp::CallRef, slotOff(RefSlot), 0,
                                     SiteIdx));
        for (uint16_t R = 0; R < RetsN; ++R) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(CallBaseIdx + R)));
        }
      }
      setBarrier(P);
      return true;
    }
    return false;
  }

  bool compileInstruction(RegProgram &P, size_t &Idx) {
    const AST::Instruction &Instr = Instrs[Idx];
    const OpCode Op = Instr.getOpCode();

    if (CtrlStack.back().Unreachable) {
      switch (Op) {
      case OpCode::Block:
      case OpCode::Loop:
      case OpCode::If: {
        uint16_t PArity = 0;
        uint16_t RArity = 0;
        if (!resolveBlockArity(Instr.getBlockType(), PArity, RArity)) {
          return false;
        }
        CtrlFrame Dead;
        Dead.Kind = Op;
        Dead.Unreachable = true;
        Dead.DeadFromEntry = true;
        Dead.BaseHeight = CtrlStack.back().BaseHeight;
        Dead.ParamArity = PArity;
        Dead.ResultArity = RArity;
        CtrlStack.push_back(std::move(Dead));
        return true;
      }
      case OpCode::Else: {
        CtrlFrame &F = CtrlStack.back();
        F.InElse = true;
        if (!F.DeadFromEntry) {
          F.ThenReachable = false;
          P.Code[F.IfFalsePatchIdx].SImm32 =
              static_cast<int32_t>(P.Code.size()) -
              static_cast<int32_t>(F.IfFalsePatchIdx);
          setBarrier(P);
          F.Unreachable = false;
          SymStack.resize(F.BaseHeight);
          for (uint16_t K = 0; K < F.ParamArity; ++K) {
            SymStack.push_back(
                SymVal::makeTemp(canonicalSlot(F.BaseHeight + K)));
          }
        }
        return true;
      }
      case OpCode::End:
        break;
      case OpCode::Try_table:
      case OpCode::Throw:
      case OpCode::Throw_ref:
        return false;
      default:
        return true;
      }
    }

    switch (Op) {
    case OpCode::Unreachable:
      emit(P, RegInstr::makeABCD(RegOp::Unreachable));
      CtrlStack.back().Unreachable = true;
      SymStack.resize(CtrlStack.back().BaseHeight);
      return true;

    case OpCode::Nop:
      return true;

    case OpCode::Block:
    case OpCode::Loop: {
      uint16_t PArity = 0;
      uint16_t RArity = 0;
      if (!resolveBlockArity(Instr.getBlockType(), PArity, RArity)) {
        return false;
      }
      materializeAll(P);
      CtrlFrame F;
      F.Kind = Op;
      F.BaseHeight = static_cast<uint32_t>(SymStack.size() - PArity);
      F.ParamArity = PArity;
      F.ResultArity = RArity;
      F.EndIdx = MatchingEndIdx[Idx];
      if (Op == OpCode::Loop) {
        F.LoopHeaderPC = static_cast<uint32_t>(P.Code.size());
        F.LabelId = allocLabelId(F.LoopHeaderPC);
        setBarrier(P);
      } else {
        const CtrlFrame &Parent = CtrlStack.back();
        F.IsTailReturn = (Parent.IsTailReturn && F.BaseHeight == 0 &&
                          PArity == 0 && RArity == P.RetsN && F.EndIdx > Idx &&
                          (F.EndIdx + 1 == Parent.EndIdx ||
                           Instrs[F.EndIdx + 1].getOpCode() == OpCode::Return));
        F.LabelId = allocLabelId(0);
      }
      CtrlStack.push_back(std::move(F));
      return true;
    }

    case OpCode::If: {
      uint16_t PArity = 0;
      uint16_t RArity = 0;
      if (!resolveBlockArity(Instr.getBlockType(), PArity, RArity)) {
        return false;
      }
      SymVal Cond = popSym();
      materializeAll(P);
      CtrlFrame F;
      F.Kind = OpCode::If;
      F.BaseHeight = static_cast<uint32_t>(SymStack.size() - PArity);
      F.ParamArity = PArity;
      F.ResultArity = RArity;
      F.EndIdx = MatchingEndIdx[Idx];
      const CtrlFrame &Parent = CtrlStack.back();
      F.IsTailReturn = (Parent.IsTailReturn && F.BaseHeight == 0 &&
                        PArity == 0 && RArity == P.RetsN && F.EndIdx > Idx &&
                        (F.EndIdx + 1 == Parent.EndIdx ||
                         Instrs[F.EndIdx + 1].getOpCode() == OpCode::Return));
      F.LabelId = allocLabelId(0);
      F.IfFalsePatchIdx = emitCondBranch(P, Cond, true);
      setBarrier(P);
      CtrlStack.push_back(std::move(F));
      return true;
    }

    case OpCode::Else: {
      CtrlFrame &F = CtrlStack.back();
      F.InElse = true;
      if (F.IsTailReturn) {
        emitReturnFromTop(P);
        F.ThenReachable = false;
      } else {
        F.ThenReachable = !F.Unreachable;
        if (F.ThenReachable) {
          copyTopArityToHeight(P, F.BaseHeight, F.ResultArity);
          F.ElseSkipPatchIdx =
              emit(P, RegInstr::makeSImm32(RegOp::Jump, 0, 0, 0));
        }
      }
      P.Code[F.IfFalsePatchIdx].SImm32 =
          static_cast<int32_t>(P.Code.size()) -
          static_cast<int32_t>(F.IfFalsePatchIdx);
      setBarrier(P);
      F.Unreachable = false;
      SymStack.resize(F.BaseHeight);
      for (uint16_t K = 0; K < F.ParamArity; ++K) {
        SymStack.push_back(SymVal::makeTemp(canonicalSlot(F.BaseHeight + K)));
      }
      return true;
    }

    case OpCode::End: {
      CtrlFrame F = std::move(CtrlStack.back());
      CtrlStack.pop_back();
      if (F.DeadFromEntry) {
        return true;
      }

      if (CtrlStack.empty()) {
        if (!F.HasBranch) {
          if (!F.Unreachable) {
            emitReturnFromTop(P);
          }
          return true;
        }
        if (!F.Unreachable) {
          copyTopArityToHeight(P, 0, F.ResultArity);
        }
        const auto EndPC = static_cast<uint32_t>(P.Code.size());
        TrampTargetPCs[F.LabelId] = EndPC;
        for (const auto &Patch : F.EndPatches) {
          P.Code[Patch.CodeIdx].SImm32 =
              static_cast<int32_t>(EndPC) - static_cast<int32_t>(Patch.CodeIdx);
        }
        for (const auto &TP : F.EndTablePatches) {
          P.BrTables[TP.TableIdx][TP.EntryIdx] =
              static_cast<int32_t>(EndPC) -
              static_cast<int32_t>(TP.BrTableCodeIdx);
        }
        setBarrier(P);
        SymStack.clear();
        for (uint16_t K = 0; K < F.ResultArity; ++K) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(K)));
        }
        emitReturnFromTop(P);
        return true;
      }

      if (F.IsTailReturn && !F.HasBranch) {
        if (F.Kind == OpCode::If && !F.InElse) {
          const auto EndPC = static_cast<uint32_t>(P.Code.size());
          P.Code[F.IfFalsePatchIdx].SImm32 =
              static_cast<int32_t>(EndPC) -
              static_cast<int32_t>(F.IfFalsePatchIdx);
          setBarrier(P);
          SymStack.resize(F.BaseHeight);
          emitReturnFromTop(P);
        } else if (!F.Unreachable) {
          emitReturnFromTop(P);
        }
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
        return true;
      }

      bool EndReachable = false;
      if (F.Kind == OpCode::If && !F.InElse) {
        if (!F.Unreachable) {
          copyTopArityToHeight(P, F.BaseHeight, F.ResultArity);
        }
        const auto EndPC = static_cast<uint32_t>(P.Code.size());
        P.Code[F.IfFalsePatchIdx].SImm32 =
            static_cast<int32_t>(EndPC) -
            static_cast<int32_t>(F.IfFalsePatchIdx);
        EndReachable = true;
        setBarrier(P);
      } else if (F.Kind == OpCode::If && F.InElse) {
        if (!F.Unreachable) {
          copyTopArityToHeight(P, F.BaseHeight, F.ResultArity);
        }
        const auto EndPC = static_cast<uint32_t>(P.Code.size());
        if (F.ElseSkipPatchIdx != UINT32_MAX) {
          P.Code[F.ElseSkipPatchIdx].SImm32 =
              static_cast<int32_t>(EndPC) -
              static_cast<int32_t>(F.ElseSkipPatchIdx);
          setBarrier(P);
        }
        EndReachable = F.ThenReachable || !F.Unreachable || F.HasBranch;
      } else if (F.Kind == OpCode::Block) {
        if (!F.Unreachable) {
          copyTopArityToHeight(P, F.BaseHeight, F.ResultArity);
        }
        EndReachable = !F.Unreachable || F.HasBranch;
      } else {
        if (!F.Unreachable) {
          copyTopArityToHeight(P, F.BaseHeight, F.ResultArity);
        }
        EndReachable = !F.Unreachable;
      }

      const auto EndPC = static_cast<uint32_t>(P.Code.size());
      if (F.Kind != OpCode::Loop) {
        TrampTargetPCs[F.LabelId] = EndPC;
      }
      if (F.HasBranch || !F.EndPatches.empty() || !F.EndTablePatches.empty()) {
        for (const auto &Patch : F.EndPatches) {
          P.Code[Patch.CodeIdx].SImm32 =
              static_cast<int32_t>(EndPC) - static_cast<int32_t>(Patch.CodeIdx);
        }
        for (const auto &TP : F.EndTablePatches) {
          P.BrTables[TP.TableIdx][TP.EntryIdx] =
              static_cast<int32_t>(EndPC) -
              static_cast<int32_t>(TP.BrTableCodeIdx);
        }
        setBarrier(P);
      }

      if (EndReachable) {
        SymStack.resize(F.BaseHeight);
        for (uint16_t K = 0; K < F.ResultArity; ++K) {
          SymStack.push_back(SymVal::makeTemp(canonicalSlot(F.BaseHeight + K)));
        }
      } else {
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
      }
      return true;
    }

    case OpCode::Return:
      emitReturnFromTop(P);
      CtrlStack.back().Unreachable = true;
      SymStack.resize(CtrlStack.back().BaseHeight);
      return true;

    case OpCode::Br: {
      const uint32_t Depth = Instr.getJump().TargetIndex;
      const size_t TargetIdx = CtrlStack.size() - 1 - Depth;
      CtrlFrame &T = CtrlStack[TargetIdx];
      if (TargetIdx == 0 || T.IsTailReturn) {
        emitReturnFromTop(P);
        CtrlStack.back().Unreachable = true;
        SymStack.resize(CtrlStack.back().BaseHeight);
        return true;
      }
      const uint16_t Arity = labelArity(T);
      copyTopArityToHeight(P, T.BaseHeight, Arity);
      if (T.Kind == OpCode::Loop) {
        emitUnconditionalLoopJump(P, T.LoopHeaderPC, Arity);
      } else {
        T.HasBranch = true;
        const uint32_t BrIdx =
            emit(P, RegInstr::makeSImm32(RegOp::Jump, 0, 0, 0));
        T.EndPatches.push_back({BrIdx});
      }
      CtrlStack.back().Unreachable = true;
      SymStack.resize(CtrlStack.back().BaseHeight);
      return true;
    }

    case OpCode::Br_if: {
      SymVal Cond = popSym();
      const uint32_t Depth = Instr.getJump().TargetIndex;
      const size_t TargetIdx = CtrlStack.size() - 1 - Depth;
      CtrlFrame &T = CtrlStack[TargetIdx];
      const uint16_t Arity = labelArity(T);
      const size_t H = SymStack.size();
      if (Arity == 0) {
        const uint32_t BrIdx = emitCondBranch(P, Cond, false);
        attachJumpToCtrlTarget(P, T, BrIdx);
        setBarrier(P);
        return true;
      }
      materializeRange(P, H - Arity, H);
      const uint32_t BrIdx = emitCondBranch(P, Cond, false);
      if (T.BaseHeight == H - Arity) {
        attachJumpToCtrlTarget(P, T, BrIdx);
      } else {
        if (T.Kind != OpCode::Loop) {
          T.HasBranch = true;
        }
        TrampolineReq Req;
        Req.FromTable = false;
        Req.SourceCodeIdx = BrIdx;
        Req.TargetLabelId = T.LabelId;
        Req.DstByteOff = slotOff(canonicalSlot(T.BaseHeight));
        Req.SrcByteOff = slotOff(canonicalSlot(H - Arity));
        Req.Arity = Arity;
        Req.WasmIdx = CurWasmIdx;
        DeferredTrampolines.push_back(Req);
      }
      setBarrier(P);
      return true;
    }

    case OpCode::Br_table: {
      SymVal IdxVal = popSym();
      const auto Labels = Instr.getLabelList();
      uint16_t MaxArity = 0;
      for (const auto &L : Labels) {
        const CtrlFrame &T = CtrlStack[CtrlStack.size() - 1 - L.TargetIndex];
        MaxArity = std::max(MaxArity, labelArity(T));
      }
      const size_t H = SymStack.size();
      if (MaxArity > 0) {
        materializeRange(P, H - MaxArity, H);
      }
      const uint16_t IdxSlot = ensureInSlot(P, IdxVal, canonicalSlot(H));
      const auto TableIdx = static_cast<uint32_t>(P.BrTables.size());
      P.BrTables.emplace_back(Labels.size(), 0);
      const uint32_t BrTabCodeIdx =
          emit(P, RegInstr::makeUImm32(RegOp::BrTable, slotOff(IdxSlot), 0,
                                       TableIdx));

      for (uint32_t E = 0; E < Labels.size(); ++E) {
        CtrlFrame &T = CtrlStack[CtrlStack.size() - 1 - Labels[E].TargetIndex];
        const uint16_t Arity = labelArity(T);
        if (Arity == 0 || T.BaseHeight == H - Arity) {
          if (T.Kind == OpCode::Loop) {
            P.BrTables[TableIdx][E] = static_cast<int32_t>(T.LoopHeaderPC) -
                                      static_cast<int32_t>(BrTabCodeIdx);
          } else {
            T.HasBranch = true;
            T.EndTablePatches.push_back({TableIdx, E, BrTabCodeIdx});
          }
        } else {
          if (T.Kind != OpCode::Loop) {
            T.HasBranch = true;
          }
          TrampolineReq Req;
          Req.FromTable = true;
          Req.SourceCodeIdx = BrTabCodeIdx;
          Req.TableIdx = TableIdx;
          Req.EntryIdx = E;
          Req.TargetLabelId = T.LabelId;
          Req.DstByteOff = slotOff(canonicalSlot(T.BaseHeight));
          Req.SrcByteOff = slotOff(canonicalSlot(H - Arity));
          Req.Arity = Arity;
          Req.WasmIdx = CurWasmIdx;
          DeferredTrampolines.push_back(Req);
        }
      }
      CtrlStack.back().Unreachable = true;
      SymStack.resize(CtrlStack.back().BaseHeight);
      return true;
    }

    case OpCode::Br_on_null: {
      const size_t H = SymStack.size();
      materializeAt(P, H - 1);
      const uint16_t RefSlot = canonicalSlot(H - 1);
      CtrlFrame &T =
          CtrlStack[CtrlStack.size() - 1 - Instr.getJump().TargetIndex];
      const uint16_t Arity = labelArity(T);
      if (Arity > 0) {
        materializeRange(P, H - 1 - Arity, H - 1);
      }
      const uint32_t BrIdx = emit(
          P, RegInstr::makeSImm32(RegOp::BrOnNull, slotOff(RefSlot), 0, 0));
      if (Arity == 0 || T.BaseHeight == H - 1 - Arity) {
        attachJumpToCtrlTarget(P, T, BrIdx);
      } else {
        if (T.Kind != OpCode::Loop) {
          T.HasBranch = true;
        }
        TrampolineReq Req;
        Req.FromTable = false;
        Req.SourceCodeIdx = BrIdx;
        Req.TargetLabelId = T.LabelId;
        Req.DstByteOff = slotOff(canonicalSlot(T.BaseHeight));
        Req.SrcByteOff = slotOff(canonicalSlot(H - 1 - Arity));
        Req.Arity = Arity;
        Req.WasmIdx = CurWasmIdx;
        DeferredTrampolines.push_back(Req);
      }
      setBarrier(P);
      return true;
    }

    case OpCode::Br_on_non_null: {
      SymVal RefVal = popSym();
      const size_t H = SymStack.size();
      CtrlFrame &T =
          CtrlStack[CtrlStack.size() - 1 - Instr.getJump().TargetIndex];
      const uint16_t Arity = labelArity(T);
      if (Arity > 1) {
        materializeRange(P, H - (Arity - 1), H);
      }
      const uint16_t RefSlot = ensureInSlot(P, RefVal, canonicalSlot(H));
      if (T.BaseHeight == H - (Arity - 1)) {
        const uint16_t DstSlot = canonicalSlot(T.BaseHeight + Arity - 1);
        const uint32_t BrIdx =
            emit(P, RegInstr::makeSImm32(RegOp::BrOnNonNull, slotOff(DstSlot),
                                         slotOff(RefSlot), 0));
        attachJumpToCtrlTarget(P, T, BrIdx);
      } else {
        if (T.Kind != OpCode::Loop) {
          T.HasBranch = true;
        }
        const uint32_t BrIdx =
            emit(P, RegInstr::makeSImm32(RegOp::BrOnNonNull, slotOff(RefSlot),
                                         slotOff(RefSlot), 0));
        TrampolineReq Req;
        Req.FromTable = false;
        Req.ExtraSingleCopy = true;
        Req.SourceCodeIdx = BrIdx;
        Req.TargetLabelId = T.LabelId;
        Req.DstByteOff = slotOff(canonicalSlot(T.BaseHeight));
        Req.SrcByteOff =
            (Arity > 1) ? slotOff(canonicalSlot(H - (Arity - 1))) : 0;
        Req.ExtraSrcByteOff = slotOff(RefSlot);
        Req.Arity = Arity;
        Req.WasmIdx = CurWasmIdx;
        DeferredTrampolines.push_back(Req);
      }
      setBarrier(P);
      return true;
    }

    case OpCode::Call:
    case OpCode::Call_indirect:
    case OpCode::Call_ref:
      return compileCallCommon(P, Instr, false);

    case OpCode::Return_call:
    case OpCode::Return_call_indirect:
    case OpCode::Return_call_ref:
      return compileCallCommon(P, Instr, true);

    case OpCode::Drop:
      popSym();
      return true;

    case OpCode::Select:
    case OpCode::Select_t: {
      SymVal Cond = popSym();
      SymVal Val2 = popSym();
      SymVal Val1 = popSym();
      const size_t Base = SymStack.size();
      const uint16_t S1 = ensureInSlot(P, Val1, canonicalSlot(Base));
      const uint16_t S2 = ensureInSlot(P, Val2, canonicalSlot(Base + 1));
      const uint16_t SC = ensureInSlot(P, Cond, canonicalSlot(Base + 2));
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeABCD(RegOp::Select, slotOff(Dest.DstSlot),
                                 slotOff(S1), slotOff(S2), slotOff(SC)));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Local__get:
      SymStack.push_back(
          SymVal::makeLocal(static_cast<uint16_t>(Instr.getTargetIndex())));
      return true;

    case OpCode::Local__set: {
      SymVal Val = popSym();
      const auto DstLocal = static_cast<uint16_t>(Instr.getTargetIndex());
      spillLocalBelow(P, DstLocal, SymStack.size());
      if (Val.Kind == SymKind::Local || Val.Kind == SymKind::Temp) {
        if (Val.Reg != DstLocal) {
          emit(P, RegInstr::makeABCD(RegOp::MovSlot, slotOff(DstLocal),
                                     slotOff(Val.Reg)));
        }
      } else {
        emitConstToSlot(P, DstLocal, Val);
      }
      return true;
    }

    case OpCode::Local__tee: {
      SymVal Val = popSym();
      const auto DstLocal = static_cast<uint16_t>(Instr.getTargetIndex());
      spillLocalBelow(P, DstLocal, SymStack.size());
      if (Val.Kind == SymKind::Local || Val.Kind == SymKind::Temp) {
        if (Val.Reg != DstLocal) {
          emit(P, RegInstr::makeABCD(RegOp::MovSlot, slotOff(DstLocal),
                                     slotOff(Val.Reg)));
        }
      } else {
        emitConstToSlot(P, DstLocal, Val);
      }
      SymStack.push_back(SymVal::makeLocal(DstLocal));
      return true;
    }

    case OpCode::Global__get: {
      const uint32_t GIdx = addGlobal(P, Instr.getTargetIndex());
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::GlobalGet, slotOff(Dest.DstSlot), 0,
                                   GIdx));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Global__set: {
      SymVal Val = popSym();
      const uint16_t SrcSlot =
          ensureInSlot(P, Val, canonicalSlot(SymStack.size()));
      const uint32_t GIdx = addGlobal(P, Instr.getTargetIndex());
      emit(P,
           RegInstr::makeUImm32(RegOp::GlobalSet, slotOff(SrcSlot), 0, GIdx));
      return true;
    }

    case OpCode::Ref__null: {
      const ValVariant RefV(
          RefVariant(computeBottomType(ModInst, Instr.getValType())));
      const uint32_t CIdx = addConst128(P, RefV);
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::Const128Pool, slotOff(Dest.DstSlot),
                                   0, CIdx));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Ref__func: {
      const auto *FInst = ModInst->unsafeGetFunction(Instr.getTargetIndex());
      const ValVariant RefV(
          RefVariant(ValType(TypeCode::Ref, TypeCode::FuncRef), FInst));
      const uint32_t CIdx = addConst128(P, RefV);
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::Const128Pool, slotOff(Dest.DstSlot),
                                   0, CIdx));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Ref__is_null:
      emitUnary(P, Idx, RegOp::RefIsNull);
      return true;

    case OpCode::Ref__eq:
      emitBin32(P, Idx, RegOp::RefEq, RegOp::Count, false);
      return true;

    case OpCode::Ref__as_non_null:
      emitUnary(P, Idx, RegOp::RefAsNonNull);
      return true;

    case OpCode::Table__get: {
      SymVal IdxVal = popSym();
      const uint16_t IdxSlot =
          ensureInSlot(P, IdxVal, canonicalSlot(SymStack.size()));
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::TableGet, slotOff(Dest.DstSlot),
                                   slotOff(IdxSlot), Instr.getTargetIndex()));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Table__set: {
      SymVal RefVal = popSym();
      SymVal IdxVal = popSym();
      const size_t Base = SymStack.size();
      const uint16_t IdxSlot = ensureInSlot(P, IdxVal, canonicalSlot(Base));
      const uint16_t RefSlot = ensureInSlot(P, RefVal, canonicalSlot(Base + 1));
      emit(P, RegInstr::makeUImm32(RegOp::TableSet, slotOff(IdxSlot),
                                   slotOff(RefSlot), Instr.getTargetIndex()));
      return true;
    }

    case OpCode::Table__size: {
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::TableSize, slotOff(Dest.DstSlot), 0,
                                   Instr.getTargetIndex()));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Table__grow: {
      SymVal Delta = popSym();
      SymVal InitRef = popSym();
      const size_t Base = SymStack.size();
      const uint16_t RefSlot = ensureInSlot(P, InitRef, canonicalSlot(Base));
      const uint16_t DeltaSlot =
          ensureInSlot(P, Delta, canonicalSlot(Base + 1));
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P,
           RegInstr::makeABCD(RegOp::TableGrow, slotOff(Dest.DstSlot),
                              slotOff(RefSlot), slotOff(DeltaSlot),
                              static_cast<uint16_t>(Instr.getTargetIndex())));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Table__fill: {
      SymVal Len = popSym();
      SymVal RefVal = popSym();
      SymVal Off = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SOff = ensureInSlot(P, Off, canonicalSlot(Base));
      const uint16_t SRef = ensureInSlot(P, RefVal, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      emit(P, RegInstr::makeABCD(
                  RegOp::TableFill, slotOff(SOff), slotOff(SRef), slotOff(SLen),
                  static_cast<uint16_t>(Instr.getTargetIndex())));
      return true;
    }

    case OpCode::Table__copy: {
      SymVal Len = popSym();
      SymVal Src = popSym();
      SymVal Dst = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SDst = ensureInSlot(P, Dst, canonicalSlot(Base));
      const uint16_t SSrc = ensureInSlot(P, Src, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      uint16_t PIdx = 0;
      if (!addPairOp(P, Instr, PIdx)) {
        return false;
      }
      emit(P, RegInstr::makeABCD(RegOp::TableCopy, slotOff(SDst), slotOff(SSrc),
                                 slotOff(SLen), PIdx));
      return true;
    }

    case OpCode::Table__init: {
      SymVal Len = popSym();
      SymVal Src = popSym();
      SymVal Dst = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SDst = ensureInSlot(P, Dst, canonicalSlot(Base));
      const uint16_t SSrc = ensureInSlot(P, Src, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      uint16_t PIdx = 0;
      if (!addPairOp(P, Instr, PIdx)) {
        return false;
      }
      emit(P, RegInstr::makeABCD(RegOp::TableInit, slotOff(SDst), slotOff(SSrc),
                                 slotOff(SLen), PIdx));
      return true;
    }

    case OpCode::Elem__drop:
      emit(P,
           RegInstr::makeUImm32(RegOp::ElemDrop, 0, 0, Instr.getTargetIndex()));
      return true;

    case OpCode::I32__load:
      emitMemLoad(P, Idx, Instr, RegOp::I32Load32);
      return true;
    case OpCode::I64__load:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load32);
      return true;
    case OpCode::F32__load:
      emitMemLoad(P, Idx, Instr, RegOp::F32Load32);
      return true;
    case OpCode::F64__load:
      emitMemLoad(P, Idx, Instr, RegOp::F64Load32);
      return true;
    case OpCode::I32__load8_s:
      emitMemLoad(P, Idx, Instr, RegOp::I32Load8S32);
      return true;
    case OpCode::I32__load8_u:
      emitMemLoad(P, Idx, Instr, RegOp::I32Load8U32);
      return true;
    case OpCode::I32__load16_s:
      emitMemLoad(P, Idx, Instr, RegOp::I32Load16S32);
      return true;
    case OpCode::I32__load16_u:
      emitMemLoad(P, Idx, Instr, RegOp::I32Load16U32);
      return true;
    case OpCode::I64__load8_s:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load8S32);
      return true;
    case OpCode::I64__load8_u:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load8U32);
      return true;
    case OpCode::I64__load16_s:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load16S32);
      return true;
    case OpCode::I64__load16_u:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load16U32);
      return true;
    case OpCode::I64__load32_s:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load32S32);
      return true;
    case OpCode::I64__load32_u:
      emitMemLoad(P, Idx, Instr, RegOp::I64Load32U32);
      return true;

    case OpCode::I32__store:
      emitMemStore(P, Instr, RegOp::I32Store32);
      return true;
    case OpCode::I64__store:
      emitMemStore(P, Instr, RegOp::I64Store32);
      return true;
    case OpCode::F32__store:
      emitMemStore(P, Instr, RegOp::F32Store32);
      return true;
    case OpCode::F64__store:
      emitMemStore(P, Instr, RegOp::F64Store32);
      return true;
    case OpCode::I32__store8:
      emitMemStore(P, Instr, RegOp::I32Store8_32);
      return true;
    case OpCode::I32__store16:
      emitMemStore(P, Instr, RegOp::I32Store16_32);
      return true;
    case OpCode::I64__store8:
      emitMemStore(P, Instr, RegOp::I64Store8_32);
      return true;
    case OpCode::I64__store16:
      emitMemStore(P, Instr, RegOp::I64Store16_32);
      return true;
    case OpCode::I64__store32:
      emitMemStore(P, Instr, RegOp::I64Store32_32);
      return true;

    case OpCode::Memory__size: {
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::MemSize, slotOff(Dest.DstSlot), 0,
                                   Instr.getTargetIndex()));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Memory__grow: {
      SymVal Delta = popSym();
      const uint16_t DSlot =
          ensureInSlot(P, Delta, canonicalSlot(SymStack.size()));
      const DestChoice Dest = chooseResultDest(P, Idx);
      emit(P, RegInstr::makeUImm32(RegOp::MemGrow, slotOff(Dest.DstSlot),
                                   slotOff(DSlot), Instr.getTargetIndex()));
      finishResultDest(Dest);
      return true;
    }

    case OpCode::Memory__fill: {
      SymVal Len = popSym();
      SymVal Val = popSym();
      SymVal Off = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SOff = ensureInSlot(P, Off, canonicalSlot(Base));
      const uint16_t SVal = ensureInSlot(P, Val, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      emit(P, RegInstr::makeABCD(
                  RegOp::MemFill, slotOff(SOff), slotOff(SVal), slotOff(SLen),
                  static_cast<uint16_t>(Instr.getTargetIndex())));
      return true;
    }

    case OpCode::Memory__copy: {
      SymVal Len = popSym();
      SymVal Src = popSym();
      SymVal Dst = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SDst = ensureInSlot(P, Dst, canonicalSlot(Base));
      const uint16_t SSrc = ensureInSlot(P, Src, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      uint16_t PIdx = 0;
      if (!addPairOp(P, Instr, PIdx)) {
        return false;
      }
      emit(P, RegInstr::makeABCD(RegOp::MemCopy, slotOff(SDst), slotOff(SSrc),
                                 slotOff(SLen), PIdx));
      return true;
    }

    case OpCode::Memory__init: {
      SymVal Len = popSym();
      SymVal Src = popSym();
      SymVal Dst = popSym();
      const size_t Base = SymStack.size();
      const uint16_t SDst = ensureInSlot(P, Dst, canonicalSlot(Base));
      const uint16_t SSrc = ensureInSlot(P, Src, canonicalSlot(Base + 1));
      const uint16_t SLen = ensureInSlot(P, Len, canonicalSlot(Base + 2));
      uint16_t PIdx = 0;
      if (!addPairOp(P, Instr, PIdx)) {
        return false;
      }
      emit(P, RegInstr::makeABCD(RegOp::MemInit, slotOff(SDst), slotOff(SSrc),
                                 slotOff(SLen), PIdx));
      return true;
    }

    case OpCode::Data__drop:
      emit(P,
           RegInstr::makeUImm32(RegOp::DataDrop, 0, 0, Instr.getTargetIndex()));
      return true;

    case OpCode::I32__const:
      SymStack.push_back(SymVal::makeI32(Instr.getNum().get<uint32_t>()));
      return true;
    case OpCode::I64__const:
      SymStack.push_back(SymVal::makeI64(Instr.getNum().get<uint64_t>()));
      return true;
    case OpCode::F32__const:
      SymStack.push_back(SymVal::makeF32(Instr.getNum().get<float>()));
      return true;
    case OpCode::F64__const:
      SymStack.push_back(SymVal::makeF64(Instr.getNum().get<double>()));
      return true;

    case OpCode::I32__eqz:
      emitUnary(P, Idx, RegOp::Eqz32);
      return true;
    case OpCode::I32__clz:
      emitUnary(P, Idx, RegOp::Clz32);
      return true;
    case OpCode::I32__ctz:
      emitUnary(P, Idx, RegOp::Ctz32);
      return true;
    case OpCode::I32__popcnt:
      emitUnary(P, Idx, RegOp::Popcnt32);
      return true;
    case OpCode::I32__extend8_s:
      emitUnary(P, Idx, RegOp::Extend8S32);
      return true;
    case OpCode::I32__extend16_s:
      emitUnary(P, Idx, RegOp::Extend16S32);
      return true;
    case OpCode::I32__wrap_i64:
      emitUnary(P, Idx, RegOp::WrapI64);
      return true;

    case OpCode::I32__add:
      emitBin32(P, Idx, RegOp::Add32, RegOp::Add32Imm, true);
      return true;
    case OpCode::I32__sub:
      emitBin32(P, Idx, RegOp::Sub32, RegOp::Sub32Imm, false);
      return true;
    case OpCode::I32__mul:
      emitBin32(P, Idx, RegOp::Mul32, RegOp::Mul32Imm, true);
      return true;
    case OpCode::I32__div_s:
      emitBin32(P, Idx, RegOp::DivS32, RegOp::Count, false);
      return true;
    case OpCode::I32__div_u:
      emitBin32(P, Idx, RegOp::DivU32, RegOp::Count, false);
      return true;
    case OpCode::I32__rem_s:
      emitBin32(P, Idx, RegOp::RemS32, RegOp::Count, false);
      return true;
    case OpCode::I32__rem_u:
      emitBin32(P, Idx, RegOp::RemU32, RegOp::Count, false);
      return true;
    case OpCode::I32__and:
      emitBin32(P, Idx, RegOp::And32, RegOp::And32Imm, true);
      return true;
    case OpCode::I32__or:
      emitBin32(P, Idx, RegOp::Or32, RegOp::Or32Imm, true);
      return true;
    case OpCode::I32__xor:
      emitBin32(P, Idx, RegOp::Xor32, RegOp::Xor32Imm, true);
      return true;
    case OpCode::I32__shl:
      emitBin32(P, Idx, RegOp::Shl32, RegOp::Shl32Imm, false);
      return true;
    case OpCode::I32__shr_s:
      emitBin32(P, Idx, RegOp::ShrS32, RegOp::ShrS32Imm, false);
      return true;
    case OpCode::I32__shr_u:
      emitBin32(P, Idx, RegOp::ShrU32, RegOp::ShrU32Imm, false);
      return true;
    case OpCode::I32__rotl:
      emitBin32(P, Idx, RegOp::Rotl32, RegOp::Rotl32Imm, false);
      return true;
    case OpCode::I32__rotr:
      emitBin32(P, Idx, RegOp::Rotr32, RegOp::Rotr32Imm, false);
      return true;

    case OpCode::I32__eq:
      emitBin32(P, Idx, RegOp::Eq32, RegOp::Eq32Imm, true);
      return true;
    case OpCode::I32__ne:
      emitBin32(P, Idx, RegOp::Ne32, RegOp::Ne32Imm, true);
      return true;
    case OpCode::I32__lt_s:
      emitBin32(P, Idx, RegOp::LtS32, RegOp::LtS32Imm, false);
      return true;
    case OpCode::I32__lt_u:
      emitBin32(P, Idx, RegOp::LtU32, RegOp::LtU32Imm, false);
      return true;
    case OpCode::I32__gt_s:
      emitBin32(P, Idx, RegOp::GtS32, RegOp::GtS32Imm, false);
      return true;
    case OpCode::I32__gt_u:
      emitBin32(P, Idx, RegOp::GtU32, RegOp::GtU32Imm, false);
      return true;
    case OpCode::I32__le_s:
      emitBin32(P, Idx, RegOp::LeS32, RegOp::LeS32Imm, false);
      return true;
    case OpCode::I32__le_u:
      emitBin32(P, Idx, RegOp::LeU32, RegOp::LeU32Imm, false);
      return true;
    case OpCode::I32__ge_s:
      emitBin32(P, Idx, RegOp::GeS32, RegOp::GeS32Imm, false);
      return true;
    case OpCode::I32__ge_u:
      emitBin32(P, Idx, RegOp::GeU32, RegOp::GeU32Imm, false);
      return true;

    case OpCode::I64__eqz:
      emitUnary(P, Idx, RegOp::Eqz64);
      return true;
    case OpCode::I64__clz:
      emitUnary(P, Idx, RegOp::Clz64);
      return true;
    case OpCode::I64__ctz:
      emitUnary(P, Idx, RegOp::Ctz64);
      return true;
    case OpCode::I64__popcnt:
      emitUnary(P, Idx, RegOp::Popcnt64);
      return true;
    case OpCode::I64__extend_i32_s:
      emitUnary(P, Idx, RegOp::ExtendI32S);
      return true;
    case OpCode::I64__extend_i32_u:
      emitUnary(P, Idx, RegOp::ExtendI32U);
      return true;
    case OpCode::I64__extend8_s:
      emitUnary(P, Idx, RegOp::Extend8S64);
      return true;
    case OpCode::I64__extend16_s:
      emitUnary(P, Idx, RegOp::Extend16S64);
      return true;
    case OpCode::I64__extend32_s:
      emitUnary(P, Idx, RegOp::Extend32S64);
      return true;

    case OpCode::I64__add:
      emitBin64(P, Idx, RegOp::Add64, RegOp::Add64SImm32, true);
      return true;
    case OpCode::I64__sub:
      emitBin64(P, Idx, RegOp::Sub64, RegOp::Sub64SImm32, false);
      return true;
    case OpCode::I64__mul:
      emitBin64(P, Idx, RegOp::Mul64, RegOp::Count, true);
      return true;
    case OpCode::I64__div_s:
      emitBin64(P, Idx, RegOp::DivS64, RegOp::Count, false);
      return true;
    case OpCode::I64__div_u:
      emitBin64(P, Idx, RegOp::DivU64, RegOp::Count, false);
      return true;
    case OpCode::I64__rem_s:
      emitBin64(P, Idx, RegOp::RemS64, RegOp::Count, false);
      return true;
    case OpCode::I64__rem_u:
      emitBin64(P, Idx, RegOp::RemU64, RegOp::Count, false);
      return true;
    case OpCode::I64__and:
      emitBin64(P, Idx, RegOp::And64, RegOp::And64SImm32, true);
      return true;
    case OpCode::I64__or:
      emitBin64(P, Idx, RegOp::Or64, RegOp::Or64SImm32, true);
      return true;
    case OpCode::I64__xor:
      emitBin64(P, Idx, RegOp::Xor64, RegOp::Xor64SImm32, true);
      return true;
    case OpCode::I64__shl:
      emitBin64(P, Idx, RegOp::Shl64, RegOp::Shl64Imm, false);
      return true;
    case OpCode::I64__shr_s:
      emitBin64(P, Idx, RegOp::ShrS64, RegOp::ShrS64Imm, false);
      return true;
    case OpCode::I64__shr_u:
      emitBin64(P, Idx, RegOp::ShrU64, RegOp::ShrU64Imm, false);
      return true;
    case OpCode::I64__rotl:
      emitBin64(P, Idx, RegOp::Rotl64, RegOp::Rotl64Imm, false);
      return true;
    case OpCode::I64__rotr:
      emitBin64(P, Idx, RegOp::Rotr64, RegOp::Rotr64Imm, false);
      return true;

    case OpCode::I64__eq:
      emitBin64(P, Idx, RegOp::Eq64, RegOp::Eq64SImm32, true);
      return true;
    case OpCode::I64__ne:
      emitBin64(P, Idx, RegOp::Ne64, RegOp::Ne64SImm32, true);
      return true;
    case OpCode::I64__lt_s:
      emitBin64(P, Idx, RegOp::LtS64, RegOp::LtS64SImm32, false);
      return true;
    case OpCode::I64__lt_u:
      emitBin64(P, Idx, RegOp::LtU64, RegOp::LtU64SImm32, false);
      return true;
    case OpCode::I64__gt_s:
      emitBin64(P, Idx, RegOp::GtS64, RegOp::GtS64SImm32, false);
      return true;
    case OpCode::I64__gt_u:
      emitBin64(P, Idx, RegOp::GtU64, RegOp::GtU64SImm32, false);
      return true;
    case OpCode::I64__le_s:
      emitBin64(P, Idx, RegOp::LeS64, RegOp::LeS64SImm32, false);
      return true;
    case OpCode::I64__le_u:
      emitBin64(P, Idx, RegOp::LeU64, RegOp::LeU64SImm32, false);
      return true;
    case OpCode::I64__ge_s:
      emitBin64(P, Idx, RegOp::GeS64, RegOp::GeS64SImm32, false);
      return true;
    case OpCode::I64__ge_u:
      emitBin64(P, Idx, RegOp::GeU64, RegOp::GeU64SImm32, false);
      return true;

    case OpCode::F32__abs:
      emitUnary(P, Idx, RegOp::AbsF32);
      return true;
    case OpCode::F32__neg:
      emitUnary(P, Idx, RegOp::NegF32);
      return true;
    case OpCode::F32__ceil:
      emitUnary(P, Idx, RegOp::CeilF32);
      return true;
    case OpCode::F32__floor:
      emitUnary(P, Idx, RegOp::FloorF32);
      return true;
    case OpCode::F32__trunc:
      emitUnary(P, Idx, RegOp::TruncF32);
      return true;
    case OpCode::F32__nearest:
      emitUnary(P, Idx, RegOp::NearestF32);
      return true;
    case OpCode::F32__sqrt:
      emitUnary(P, Idx, RegOp::SqrtF32);
      return true;
    case OpCode::F32__add:
      emitBinFloat(P, Idx, RegOp::AddF32);
      return true;
    case OpCode::F32__sub:
      emitBinFloat(P, Idx, RegOp::SubF32);
      return true;
    case OpCode::F32__mul:
      emitBinFloat(P, Idx, RegOp::MulF32);
      return true;
    case OpCode::F32__div:
      emitBinFloat(P, Idx, RegOp::DivF32);
      return true;
    case OpCode::F32__min:
      emitBinFloat(P, Idx, RegOp::MinF32);
      return true;
    case OpCode::F32__max:
      emitBinFloat(P, Idx, RegOp::MaxF32);
      return true;
    case OpCode::F32__copysign:
      emitBinFloat(P, Idx, RegOp::CopysignF32);
      return true;
    case OpCode::F32__eq:
      emitBinFloat(P, Idx, RegOp::EqF32);
      return true;
    case OpCode::F32__ne:
      emitBinFloat(P, Idx, RegOp::NeF32);
      return true;
    case OpCode::F32__lt:
      emitBinFloat(P, Idx, RegOp::LtF32);
      return true;
    case OpCode::F32__gt:
      emitBinFloat(P, Idx, RegOp::GtF32);
      return true;
    case OpCode::F32__le:
      emitBinFloat(P, Idx, RegOp::LeF32);
      return true;
    case OpCode::F32__ge:
      emitBinFloat(P, Idx, RegOp::GeF32);
      return true;

    case OpCode::F64__abs:
      emitUnary(P, Idx, RegOp::AbsF64);
      return true;
    case OpCode::F64__neg:
      emitUnary(P, Idx, RegOp::NegF64);
      return true;
    case OpCode::F64__ceil:
      emitUnary(P, Idx, RegOp::CeilF64);
      return true;
    case OpCode::F64__floor:
      emitUnary(P, Idx, RegOp::FloorF64);
      return true;
    case OpCode::F64__trunc:
      emitUnary(P, Idx, RegOp::TruncF64);
      return true;
    case OpCode::F64__nearest:
      emitUnary(P, Idx, RegOp::NearestF64);
      return true;
    case OpCode::F64__sqrt:
      emitUnary(P, Idx, RegOp::SqrtF64);
      return true;
    case OpCode::F64__add:
      emitBinFloat(P, Idx, RegOp::AddF64);
      return true;
    case OpCode::F64__sub:
      emitBinFloat(P, Idx, RegOp::SubF64);
      return true;
    case OpCode::F64__mul:
      emitBinFloat(P, Idx, RegOp::MulF64);
      return true;
    case OpCode::F64__div:
      emitBinFloat(P, Idx, RegOp::DivF64);
      return true;
    case OpCode::F64__min:
      emitBinFloat(P, Idx, RegOp::MinF64);
      return true;
    case OpCode::F64__max:
      emitBinFloat(P, Idx, RegOp::MaxF64);
      return true;
    case OpCode::F64__copysign:
      emitBinFloat(P, Idx, RegOp::CopysignF64);
      return true;
    case OpCode::F64__eq:
      emitBinFloat(P, Idx, RegOp::EqF64);
      return true;
    case OpCode::F64__ne:
      emitBinFloat(P, Idx, RegOp::NeF64);
      return true;
    case OpCode::F64__lt:
      emitBinFloat(P, Idx, RegOp::LtF64);
      return true;
    case OpCode::F64__gt:
      emitBinFloat(P, Idx, RegOp::GtF64);
      return true;
    case OpCode::F64__le:
      emitBinFloat(P, Idx, RegOp::LeF64);
      return true;
    case OpCode::F64__ge:
      emitBinFloat(P, Idx, RegOp::GeF64);
      return true;

    case OpCode::I32__trunc_f32_s:
      emitUnary(P, Idx, RegOp::TruncF32ToI32S);
      return true;
    case OpCode::I32__trunc_f32_u:
      emitUnary(P, Idx, RegOp::TruncF32ToI32U);
      return true;
    case OpCode::I32__trunc_f64_s:
      emitUnary(P, Idx, RegOp::TruncF64ToI32S);
      return true;
    case OpCode::I32__trunc_f64_u:
      emitUnary(P, Idx, RegOp::TruncF64ToI32U);
      return true;
    case OpCode::I64__trunc_f32_s:
      emitUnary(P, Idx, RegOp::TruncF32ToI64S);
      return true;
    case OpCode::I64__trunc_f32_u:
      emitUnary(P, Idx, RegOp::TruncF32ToI64U);
      return true;
    case OpCode::I64__trunc_f64_s:
      emitUnary(P, Idx, RegOp::TruncF64ToI64S);
      return true;
    case OpCode::I64__trunc_f64_u:
      emitUnary(P, Idx, RegOp::TruncF64ToI64U);
      return true;
    case OpCode::I32__trunc_sat_f32_s:
      emitUnary(P, Idx, RegOp::TruncSatF32ToI32S);
      return true;
    case OpCode::I32__trunc_sat_f32_u:
      emitUnary(P, Idx, RegOp::TruncSatF32ToI32U);
      return true;
    case OpCode::I32__trunc_sat_f64_s:
      emitUnary(P, Idx, RegOp::TruncSatF64ToI32S);
      return true;
    case OpCode::I32__trunc_sat_f64_u:
      emitUnary(P, Idx, RegOp::TruncSatF64ToI32U);
      return true;
    case OpCode::I64__trunc_sat_f32_s:
      emitUnary(P, Idx, RegOp::TruncSatF32ToI64S);
      return true;
    case OpCode::I64__trunc_sat_f32_u:
      emitUnary(P, Idx, RegOp::TruncSatF32ToI64U);
      return true;
    case OpCode::I64__trunc_sat_f64_s:
      emitUnary(P, Idx, RegOp::TruncSatF64ToI64S);
      return true;
    case OpCode::I64__trunc_sat_f64_u:
      emitUnary(P, Idx, RegOp::TruncSatF64ToI64U);
      return true;
    case OpCode::F32__convert_i32_s:
      emitUnary(P, Idx, RegOp::ConvI32SToF32);
      return true;
    case OpCode::F32__convert_i32_u:
      emitUnary(P, Idx, RegOp::ConvI32UToF32);
      return true;
    case OpCode::F32__convert_i64_s:
      emitUnary(P, Idx, RegOp::ConvI64SToF32);
      return true;
    case OpCode::F32__convert_i64_u:
      emitUnary(P, Idx, RegOp::ConvI64UToF32);
      return true;
    case OpCode::F32__demote_f64:
      emitUnary(P, Idx, RegOp::DemoteF64ToF32);
      return true;
    case OpCode::F64__convert_i32_s:
      emitUnary(P, Idx, RegOp::ConvI32SToF64);
      return true;
    case OpCode::F64__convert_i32_u:
      emitUnary(P, Idx, RegOp::ConvI32UToF64);
      return true;
    case OpCode::F64__convert_i64_s:
      emitUnary(P, Idx, RegOp::ConvI64SToF64);
      return true;
    case OpCode::F64__convert_i64_u:
      emitUnary(P, Idx, RegOp::ConvI64UToF64);
      return true;
    case OpCode::F64__promote_f32:
      emitUnary(P, Idx, RegOp::PromoteF32ToF64);
      return true;
    case OpCode::I32__reinterpret_f32:
      emitUnary(P, Idx, RegOp::ReinterpF32ToI32);
      return true;
    case OpCode::I64__reinterpret_f64:
      emitUnary(P, Idx, RegOp::ReinterpF64ToI64);
      return true;
    case OpCode::F32__reinterpret_i32:
      emitUnary(P, Idx, RegOp::ReinterpI32ToF32);
      return true;
    case OpCode::F64__reinterpret_i64:
      emitUnary(P, Idx, RegOp::ReinterpI64ToF64);
      return true;

    default:
      return false;
    }
  }
};

std::shared_ptr<RegProgram> Executor::compileRegProgram(
    const Runtime::Instance::FunctionInstance &Func) noexcept {
  RegCompiler Compiler(Func);
  return Compiler.compile();
}

} // namespace Executor
} // namespace WasmEdge
