// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "compiler/context.h"
#include "common/endian.h"
#include "common/int128.h"
#include "common/statistics.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

using namespace std::literals;

namespace WasmEdge::LLVM {

Compiler::CompileContext::CompileContext(LLVM::Context C, LLVM::Module &M,
                                         bool IsGenericBinary) noexcept
    : LLContext(C), LLModule(M),
      Cold(LLVM::Attribute::createEnum(C, LLVM::Core::Cold, 0)),
      NoAlias(LLVM::Attribute::createEnum(C, LLVM::Core::NoAlias, 0)),
      NoInline(LLVM::Attribute::createEnum(C, LLVM::Core::NoInline, 0)),
      NoReturn(LLVM::Attribute::createEnum(C, LLVM::Core::NoReturn, 0)),
      ReadOnly(LLVM::Attribute::createEnum(C, LLVM::Core::ReadOnly, 0)),
      StrictFP(LLVM::Attribute::createEnum(C, LLVM::Core::StrictFP, 0)),
      UWTable(LLVM::Attribute::createEnum(C, LLVM::Core::UWTable,
                                          LLVM::Core::UWTableDefault)),
      NoStackArgProbe(
          LLVM::Attribute::createString(C, "no-stack-arg-probe"sv, {})),
      VoidTy(LLContext.getVoidTy()), Int8Ty(LLContext.getInt8Ty()),
      Int16Ty(LLContext.getInt16Ty()), Int32Ty(LLContext.getInt32Ty()),
      Int64Ty(LLContext.getInt64Ty()), Int128Ty(LLContext.getInt128Ty()),
      FloatTy(LLContext.getFloatTy()), DoubleTy(LLContext.getDoubleTy()),
      Int8x16Ty(LLVM::Type::getVectorType(Int8Ty, 16)),
      Int16x8Ty(LLVM::Type::getVectorType(Int16Ty, 8)),
      Int32x4Ty(LLVM::Type::getVectorType(Int32Ty, 4)),
      Floatx4Ty(LLVM::Type::getVectorType(FloatTy, 4)),
      Int64x2Ty(LLVM::Type::getVectorType(Int64Ty, 2)),
      Doublex2Ty(LLVM::Type::getVectorType(DoubleTy, 2)),
      Int128x1Ty(LLVM::Type::getVectorType(Int128Ty, 1)),
      Int8PtrTy(Int8Ty.getPointerTo()), Int32PtrTy(Int32Ty.getPointerTo()),
      Int64PtrTy(Int64Ty.getPointerTo()), Int128PtrTy(Int128Ty.getPointerTo()),
      Int8PtrPtrTy(Int8PtrTy.getPointerTo()),
      ModCtxTy(
          LLVM::Type::getStructType("ModCtx",
                                    std::initializer_list<LLVM::Type>{
                                        // MemoryPtrs
                                        Int8PtrTy.getPointerTo(),
                                        // MemorySizes
                                        Int64PtrTy.getPointerTo(),
                                        // TableRefs
                                        Int64x2Ty.getPointerTo().getPointerTo(),
                                        // TableSizes
                                        Int64PtrTy.getPointerTo(),
                                        // Globals
                                        Int128PtrTy.getPointerTo(),
                                        // ModuleInst
                                        Int8PtrTy,
                                        // Tags
                                        Int8PtrPtrTy,
                                    })),
      ModCtxPtrTy(ModCtxTy.getPointerTo()),
      ExecCtxTy(LLVM::Type::getStructType(
          "ExecCtx",
          std::initializer_list<LLVM::Type>{
              // InstrCount
              Int64PtrTy,
              // CostTable
              LLVM::Type::getArrayType(Int64Ty, UINT16_MAX + 1).getPointerTo(),
              // Gas
              Int64PtrTy,
              // GasLimit
              Int64Ty,
              // StopToken
              Int32PtrTy,
              // PendingExnTagAddr
              Int8PtrPtrTy,
              // StackLimit
              Int8PtrTy,
          })),
      ExecCtxPtrTy(ExecCtxTy.getPointerTo()),
      IntrinsicsTableTy(LLVM::Type::getArrayType(
          Int8Ty.getPointerTo(),
          static_cast<uint32_t>(Executable::Intrinsics::kIntrinsicMax))),
      IntrinsicsTablePtrTy(IntrinsicsTableTy.getPointerTo()),
      IntrinsicsTable(LLModule.get().addGlobal(IntrinsicsTablePtrTy, true,
                                               LLVMExternalLinkage,
                                               LLVM::Value(), "intrinsics")) {
  Trap.Ty = LLVM::Type::getFunctionType(VoidTy, {Int32Ty});
  Trap.Fn = LLModule.get().addFunction(Trap.Ty, LLVMPrivateLinkage, "trap");
  Trap.Fn.setDSOLocal(true);
  Trap.Fn.addFnAttr(NoStackArgProbe);
  Trap.Fn.addFnAttr(StrictFP);
  Trap.Fn.addFnAttr(UWTable);
  Trap.Fn.addFnAttr(NoReturn);
  Trap.Fn.addFnAttr(Cold);
  Trap.Fn.addFnAttr(NoInline);

  if (!IsGenericBinary) {
    SubtargetFeatures = LLVM::getHostCPUFeatures();
    auto Features = SubtargetFeatures.string_view();
    while (!Features.empty()) {
      std::string_view Feature;
      if (auto Pos = Features.find(','); Pos != std::string_view::npos) {
        Feature = Features.substr(0, Pos);
        Features = Features.substr(Pos + 1);
      } else {
        Feature = std::exchange(Features, std::string_view());
      }
      if (Feature[0] != '+') {
        continue;
      }
      Feature = Feature.substr(1);

#if defined(__x86_64__)
      if (!SupportXOP && Feature == "xop"sv) {
        SupportXOP = true;
      }
      if (!SupportSSE4_1 && Feature == "sse4.1"sv) {
        SupportSSE4_1 = true;
      }
      if (!SupportSSSE3 && Feature == "ssse3"sv) {
        SupportSSSE3 = true;
      }
      if (!SupportSSE2 && Feature == "sse2"sv) {
        SupportSSE2 = true;
      }
#elif defined(__aarch64__)
      if (!SupportNEON && Feature == "neon"sv) {
        SupportNEON = true;
      }
#endif
    }
  }

  compileTrap();
}

LLVM::Value
Compiler::CompileContext::loadGasWriters(LLVM::Builder &Builder,
                                         LLVM::Value Total) noexcept {
  auto State = Builder.createLoad(
      Int64Ty, Builder.createConstInBoundsGEP1_64(Int64Ty, Total, 1));
  State.setAlignment(8);
  State.setOrdering(LLVMAtomicOrderingMonotonic);
  return State;
}

LLVM::Value Compiler::CompileContext::emitGasCharge(
    LLVM::Builder &Builder, LLVM::Value Fn, LLVM::Value Total,
    LLVM::Value Limit, LLVM::Value Cost, LLVM::BasicBlock Success,
    LLVM::BasicBlock Fail, GasInlining Inline, LLVM::Value Retries) noexcept {
  const bool InlineShared = Inline == GasInlining::Both;
  using Budget = Statistics::ExecutionBudget;
  auto State = loadGasWriters(Builder, Total);
  if (InlineShared && GasMode == GasModule::Standalone) {
    auto Owned = LLVM::BasicBlock::create(LLContext, Fn, "gas_owner");
    auto Shared = LLVM::BasicBlock::create(LLContext, Fn, "gas_shared");
    auto HasOwner =
        Builder.createICmpUGE(State, LLContext.getInt64(Budget::Exclusive));
    Builder.createCondBr(Builder.createLikely(HasOwner), Owned, Shared);
    Builder.positionAtEnd(Shared);
    emitSharedCharge(Builder, Fn, Total, Limit, Cost, Success, Fail, Retries);
    Builder.positionAtEnd(Owned);
  }
  auto Alone =
      Builder.createICmpEQ(State, LLContext.getInt64(Budget::SoleWriter));
  const bool CheckOwnerFirst = GasMode == GasModule::Infrastructure;
  if (CheckOwnerFirst) {
    auto Owned = LLVM::BasicBlock::create(LLContext, Fn, "gas_owner");
    Builder.createCondBr(Builder.createLikely(Alone), Owned, Fail);
    Builder.positionAtEnd(Owned);
  }
  auto Old = Builder.createLoad(Int64Ty, Total);
  Old.setAlignment(8);
  Old.setOrdering(LLVMAtomicOrderingMonotonic);
  auto WideOld = Builder.createZExt(Old, Int128Ty);
  auto New = Builder.createAdd(WideOld, Cost);
  auto WideLimit = Builder.createZExt(Limit, Int128Ty);
  auto Fits =
      Inline == GasInlining::ExclusiveFixedCost
          ? Builder.createICmpSLE(WideOld, Builder.createSub(WideLimit, Cost))
          : Builder.createICmpULE(New, WideLimit);
  if (!CheckOwnerFirst) {
    Fits = Builder.createAnd(Alone, Fits);
  }
  auto Reject = Fail;
  LLVM::BasicBlock Shared;
  if (InlineShared && GasMode == GasModule::Batch) {
    Reject = LLVM::BasicBlock::create(LLContext, Fn, "gas_check");
    Shared = LLVM::BasicBlock::create(LLContext, Fn, "gas_shared");
  }
  auto Commit = LLVM::BasicBlock::create(LLContext, Fn, "gas_owned");
  Builder.createCondBr(Builder.createLikely(Fits), Commit, Reject);
  if (Shared) {
    Builder.positionAtEnd(Reject);
    auto CanShare = Builder.createICmpULT(
        loadGasWriters(Builder, Total), LLContext.getInt64(Budget::Exclusive));
    Builder.createCondBr(CanShare, Shared, Fail);
    Builder.positionAtEnd(Shared);
    emitSharedCharge(Builder, Fn, Total, Limit, Cost, Success, Fail, Retries);
  }
  Builder.positionAtEnd(Commit);
  auto Store = Builder.createStore(Builder.createTrunc(New, Int64Ty), Total);
  Store.setAlignment(8);
  Store.setOrdering(LLVMAtomicOrderingMonotonic);
  Builder.createBr(Success);
  return State;
}

void Compiler::CompileContext::emitSharedCharge(
    LLVM::Builder &Builder, LLVM::Value Fn, LLVM::Value Total,
    LLVM::Value Limit, LLVM::Value Cost, LLVM::BasicBlock Success,
    LLVM::BasicBlock Fail, [[maybe_unused]] LLVM::Value Retries) noexcept {
#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  if (GasMode != GasModule::Standalone) {
    using Budget = Statistics::ExecutionBudget;
    const auto Charge =
        +[](Budget::Counter *Counter, uint64_t Bound, uint128_t Sum,
            uint32_t *Remaining) noexcept -> uint32_t {
      if (unlikely(Sum > Bound)) {
        return 0;
      }
      return Budget::chargeCounter<Budget::CompiledBackoff>(
          Counter, Bound, static_cast<uint64_t>(Sum), Remaining);
    };
    auto Ty = LLVM::Type::getFunctionType(
        Int32Ty, {Int64PtrTy, Int64Ty, Int128Ty, Int32PtrTy});
    auto Address = LLContext.getInt64(reinterpret_cast<uintptr_t>(Charge));
    auto Callee = Builder.createIntToPtr(Address, Ty.getPointerTo());
    auto Accepted = Builder.createCall(LLVM::FunctionCallee{Ty, Callee},
                                       {Total, Limit, Cost, Retries});
    auto OK = Builder.createICmpNE(Accepted, LLContext.getInt32(0));
    Builder.createCondBr(Builder.createLikely(OK), Success, Fail);
    return;
  }
#endif

  const auto LoadTotal = [&]() {
    auto Value = Builder.createLoad(Int64Ty, Total);
    Value.setAlignment(8);
    Value.setOrdering(LLVMAtomicOrderingMonotonic);
    return Value;
  };
  const auto Attempt = [&](LLVM::Value Old) {
    auto Commit = LLVM::BasicBlock::create(LLContext, Fn, "gas_commit");
    auto New = Builder.createAdd(Builder.createZExt(Old, Int128Ty), Cost);
    auto Fits = Builder.createICmpULE(New, Builder.createZExt(Limit, Int128Ty));
    Builder.createCondBr(Builder.createLikely(Fits), Commit, Fail);
    Builder.positionAtEnd(Commit);
    auto Updated = Builder.createAtomicCmpXchg(
        Total, Old, Builder.createTrunc(New, Int64Ty),
        LLVMAtomicOrderingMonotonic, LLVMAtomicOrderingMonotonic);
#if LLVM_VERSION_MAJOR >= 13
    Updated.setAlignment(8);
#endif
    return Updated;
  };

#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  auto First = Attempt(LoadTotal());
  auto Miss = LLVM::BasicBlock::create(LLContext, Fn, "gas_miss");
  Builder.createCondBr(
      Builder.createLikely(Builder.createExtractValue(First, 1)), Success,
      Miss);
  Builder.positionAtEnd(Miss);
  auto Initial = Builder.createCall(GasBackoff, {Total, Retries});
#else
  auto Initial = LoadTotal();
#endif

  auto Entry = Builder.getInsertBlock();
  auto Check = LLVM::BasicBlock::create(LLContext, Fn, "gas_check");
  Builder.createBr(Check);
  Builder.positionAtEnd(Check);
  auto Old = Builder.createPHI(Int64Ty);
  Old.addIncoming(Initial, Entry);
  auto Updated = Attempt(Old);
  Updated.setWeak(true);
  Old.addIncoming(Builder.createExtractValue(Updated, 0),
                  Builder.getInsertBlock());
  Builder.createCondBr(
      Builder.createLikely(Builder.createExtractValue(Updated, 1)), Success,
      Check);
}

void Compiler::CompileContext::declareGasCharge(GasModule Kind) noexcept {
  GasMode = Kind;
  const bool Local = Kind == GasModule::Standalone;
  const auto Linkage = Local ? LLVMPrivateLinkage : LLVMExternalLinkage;
  const auto OpsTy = Local ? Int64Ty : Int16Ty.getPointerTo();
  if (Kind == GasModule::Batch) {
    GasOpsBase = LLModule.get().addGlobal(OpsTy, true, LLVMPrivateLinkage, {},
                                          "gas_ops_base");
  }
  auto Declare = [this, Linkage, Local](LLVM::FunctionCallee &Func,
                                        LLVM::Type Ty, const char *Name) {
    Func.Ty = Ty;
    Func.Fn = LLModule.get().addFunction(Ty, Linkage, Name);
    Func.Fn.setDSOLocal(Local);
    Func.Fn.addFnAttr(NoStackArgProbe);
    Func.Fn.addFnAttr(StrictFP);
    Func.Fn.addFnAttr(UWTable);
  };
  const std::array Params{ExecCtxPtrTy, Int128Ty, OpsTy,
                          Int64Ty,      Int64Ty,  Int32PtrTy};
  auto Arity = Params.size();
  if constexpr (Statistics::ExecutionBudget::CompiledBackoff.retries() == 0) {
    --Arity;
  }
  Declare(ChargeGas,
          LLVM::Type::getFunctionType(
              VoidTy, Span<const LLVM::Type>(Params).first(Arity)),
          "charge_gas");
  ChargeGas.Fn.addFnAttr(NoInline);
  if (Local) {
    Declare(
        SumGas,
        LLVM::Type::getFunctionType(
            Int128Ty, {LLContext.getInt1Ty(), ExecCtxPtrTy, OpsTy, Int64Ty}),
        "sum_gas");
    SumGas.Fn.addFnAttr(NoInline);
  }
#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  if (Local) {
    Declare(GasBackoff,
            LLVM::Type::getFunctionType(Int64Ty, {Int64PtrTy, Int32PtrTy}),
            "gas_backoff");
  }
#endif
}

LLVM::Value Compiler::CompileContext::emitGasOps() noexcept {
  auto Data = LLVM::Value::getConstArray16(LLContext, GasOps);
  auto Codes = LLModule.get().addGlobal(Data.getType(), true,
                                        LLVMPrivateLinkage, Data, "gas_ops");
  LLVM::Builder Builder(LLContext);
  return Builder.createConstInBoundsGEP2_64(Data.getType(), Codes, 0, 0);
}

LLVM::Value
Compiler::CompileContext::gasOpsArgument(LLVM::Builder &Builder,
                                         LLVM::Value Offset) noexcept {
  if (!GasOpsBase) {
    return Offset;
  }
  auto Base = Builder.createLoad(Int16Ty.getPointerTo(), GasOpsBase);
  return Builder.createInBoundsGEP1(Int16Ty, Base, Offset);
}

LLVM::Value Compiler::CompileContext::emitNativeGasSum(
    LLVM::Builder &Builder, LLVM::Value Table, LLVM::Value Ops,
    LLVM::Value Size, LLVM::Value Slot) noexcept {
  // LazyJIT does not optimize the machine code of its IR helpers, so a native
  // function adds the weights. Its address is valid only in this process.
  const auto Sum = +[](const uint64_t *Weights, const uint16_t *Codes,
                       uint64_t Count, uint64_t *Out) noexcept {
    uint64_t Low = 0;
    uint64_t High = 0;
    for (uint64_t I = 0; I < Count; ++I) {
      const uint64_t Weight = Weights[Codes[I]];
      Low += Weight;
      High += Low < Weight;
    }
    Out[Endian::native == Endian::little ? 0 : 1] = Low;
    Out[Endian::native == Endian::little ? 1 : 0] = High;
  };
  auto Ty = LLVM::Type::getFunctionType(
      VoidTy, {Table.getType(), Ops.getType(), Int64Ty, Slot.getType()});
  auto Address = LLContext.getInt64(reinterpret_cast<uintptr_t>(Sum));
  auto Callee = Builder.createIntToPtr(Address, Ty.getPointerTo());
  Builder.createCall(LLVM::FunctionCallee{Ty, Callee},
                     {Table, Ops, Size, Slot});
  // Read both halves with one load. Two 64-bit loads joined by a shift make
  // the unoptimized code generation of each function slower.
  return Builder.createLoad(Int128Ty, Slot);
}

#if WASMEDGE_OS_MACOS && defined(__aarch64__)
void Compiler::CompileContext::compileGasBackoff() noexcept {
  LLVM::Builder Builder(LLContext);
  auto Fn = GasBackoff.Fn;
  if (Fn.hasMultipleUses()) {
    Fn.addFnAttr(NoInline);
  }
  auto Total = Fn.getFirstParam();
  auto Retries = Total.getNextParam();
  auto Miss = LLVM::BasicBlock::create(LLContext, Fn, "entry");
  auto Wait = LLVM::BasicBlock::create(LLContext, Fn, "gas_backoff");
  auto Reload = LLVM::BasicBlock::create(LLContext, Fn, "gas_reload");
  Builder.positionAtEnd(Miss);
  using Budget = Statistics::ExecutionBudget;
  constexpr auto Policy = Budget::CompiledBackoff;
  auto Remaining = Builder.createLoad(Int32Ty, Retries);
  auto Exhausted = Builder.createIsNull(Remaining);
  auto Writers = Builder.createAnd(loadGasWriters(Builder, Total),
                                   LLContext.getInt64(Budget::WriterMask));
  auto Pair = Builder.createICmpULE(Writers, LLContext.getInt64(2));
  auto Sustained =
      Builder.createSelect(Pair, LLContext.getInt32(Budget::PairYields),
                           LLContext.getInt32(Budget::MaxYields));
  auto Delay = Builder.createSelect(Exhausted, Sustained,
                                    LLContext.getInt32(Policy.Yields));
  auto Decreased = Builder.createSub(Remaining, LLContext.getInt32(1));
  Builder.createStore(Builder.createSelect(Exhausted, Remaining, Decreased),
                      Retries);
  auto ShouldWait =
      Builder.createICmpULE(Remaining, LLContext.getInt32(Policy.Delayed));
  Builder.createCondBr(ShouldWait, Wait, Reload);
  Builder.positionAtEnd(Wait);
  auto Left = Builder.createPHI(Int32Ty);
  Left.addIncoming(Delay, Miss);
  Builder.createIntrinsic(LLVM::Core::AArch64Hint, {}, {LLContext.getInt32(1)});
  auto Next = Builder.createSub(Left, LLContext.getInt32(1));
  Left.addIncoming(Next, Wait);
  Builder.createCondBr(Builder.createIsNull(Next), Reload, Wait);
  Builder.positionAtEnd(Reload);
  auto Current = Builder.createLoad(Int64Ty, Total);
  Current.setAlignment(8);
  Current.setOrdering(LLVMAtomicOrderingMonotonic);
  Builder.createRet(Current);
}
#endif

void Compiler::CompileContext::compileGasCharge(
    bool CountInstructions) noexcept {
#if WASMEDGE_OS_MACOS && defined(__aarch64__)
  if (GasBackoff.Fn) {
    compileGasBackoff();
  }
#endif
  const auto Codes =
      GasMode == GasModule::Standalone ? emitGasOps() : LLVM::Value{};
  LLVM::Builder Builder(LLContext);
  auto LoadCost = [&](LLVM::Value Exec, LLVM::Value Offset, LLVM::Value Index) {
    auto Addr = Codes ? Builder.createInBoundsGEP1(
                            Int16Ty, Codes, Builder.createAdd(Offset, Index))
                      : Builder.createInBoundsGEP1(Int16Ty, Offset, Index);
    auto Code = Builder.createLoad(Int16Ty, Addr);
    auto Ptr = Builder.createInBoundsGEP2(
        LLVM::Type::getArrayType(Int64Ty, UINT16_MAX + 1),
        getCostTable(Builder, Exec), LLContext.getInt64(0),
        Builder.createZExt(Code, Int64Ty));
    return Builder.createZExt(Builder.createLoad(Int64Ty, Ptr), Int128Ty);
  };
  if (SumGas.Fn) {
    auto Fn = SumGas.Fn;
    auto Unit = Fn.getFirstParam();
    auto Ctx = Unit.getNextParam();
    auto Offset = Ctx.getNextParam();
    auto Size = Offset.getNextParam();
    auto Entry = LLVM::BasicBlock::create(LLContext, Fn, "entry");
    auto Count = LLVM::BasicBlock::create(LLContext, Fn, "count");
    auto Table = LLVM::BasicBlock::create(LLContext, Fn, "table");
    auto Loop = LLVM::BasicBlock::create(LLContext, Fn, "loop");
    auto Done = LLVM::BasicBlock::create(LLContext, Fn, "done");
    // With unit costs the sum of a sequence is its size.
    Builder.positionAtEnd(Entry);
    Builder.createCondBr(Builder.createLikely(Unit), Count, Table);
    Builder.positionAtEnd(Count);
    Builder.createRet(Builder.createZExt(Size, Int128Ty));
    Builder.positionAtEnd(Table);
    auto Exec = Builder.createLoad(ExecCtxTy, Ctx);
    Builder.createBr(Loop);
    Builder.positionAtEnd(Loop);
    auto Index = Builder.createPHI(Int64Ty);
    auto Sum = Builder.createPHI(Int128Ty);
    Index.addIncoming(LLContext.getInt64(0), Table);
    Sum.addIncoming(LLVM::Value::getConstInt(Int128Ty, 0), Table);
    auto Total = Builder.createAdd(Sum, LoadCost(Exec, Offset, Index));
    auto Next = Builder.createAdd(Index, LLContext.getInt64(1));
    Sum.addIncoming(Total, Loop);
    Index.addIncoming(Next, Loop);
    Builder.createCondBr(Builder.createICmpEQ(Next, Size), Done, Loop);
    Builder.positionAtEnd(Done);
    Builder.createRet(Total);
  }
  auto Fn = ChargeGas.Fn;
  auto Ctx = Fn.getFirstParam();
  auto Sum = Ctx.getNextParam();
  auto Offset = Sum.getNextParam();
  auto Size = Offset.getNextParam();
  auto Count = Size.getNextParam();
  auto Retries = Count.getNextParam();
  auto Entry = LLVM::BasicBlock::create(LLContext, Fn, "entry");
  auto Retry = LLVM::BasicBlock::create(LLContext, Fn, "retry");
  auto Loop = LLVM::BasicBlock::create(LLContext, Fn, "loop");
  auto Next = LLVM::BasicBlock::create(LLContext, Fn, "next");
  auto Success = LLVM::BasicBlock::create(LLContext, Fn, "success");
  auto Fail = LLVM::BasicBlock::create(LLContext, Fn, "fail");
  Builder.positionAtEnd(Entry);
  auto Exec = Builder.createLoad(ExecCtxTy, Ctx);
  auto Gas = getGas(Builder, Exec);
  auto Limit = getGasLimit(Builder, Exec);
  using Budget = Statistics::ExecutionBudget;
  auto Check = LLVM::BasicBlock::create(LLContext, Fn, "gas_check_owner");
  auto State = emitGasCharge(Builder, Fn, Gas, Limit, Sum, Success, Check);
  Builder.positionAtEnd(Check);
  auto Pending =
      Builder.createICmpUGT(State, LLContext.getInt64(Budget::SoleWriter));
  auto Release = LLVM::BasicBlock::create(LLContext, Fn, "gas_release");
  auto Shared = LLVM::BasicBlock::create(LLContext, Fn, "gas_shared");
  Builder.createCondBr(Pending, Release, Shared);
  Builder.positionAtEnd(Release);
  auto Writers = Builder.createConstInBoundsGEP1_64(Int64Ty, Gas, 1);
  auto Handoff [[maybe_unused]] = Builder.createAtomicRMW(
      LLVMAtomicRMWBinOpAnd, Writers, LLContext.getInt64(~Budget::Exclusive),
      LLVMAtomicOrderingRelease);
#if LLVM_VERSION_MAJOR >= 13
  Handoff.setAlignment(8);
#endif
  Builder.createBr(Shared);
  Builder.positionAtEnd(Shared);
  auto Attempt = LLVM::BasicBlock::create(LLContext, Fn, "gas_attempt");
  Builder.createBr(Attempt);

  auto Zero = LLContext.getInt64(0);
  auto One = LLContext.getInt64(1);
  Builder.positionAtEnd(Attempt);
  auto Cost = Builder.createPHI(Int128Ty);
  auto Width = Builder.createPHI(Int64Ty);
  auto Prefix = Builder.createPHI(Int64Ty);
  Cost.addIncoming(Sum, Shared);
  Width.addIncoming(Size, Shared);
  Prefix.addIncoming(Zero, Shared);
  emitSharedCharge(Builder, Fn, Gas, Limit, Cost, Next, Retry, Retries);

  Builder.positionAtEnd(Retry);
  Builder.createCondBr(Builder.createICmpEQ(Width, One), Fail, Loop);
  Builder.positionAtEnd(Next);
  auto Accepted = Builder.createAdd(Prefix, Width);
  Builder.createCondBr(
      Builder.createLikely(Builder.createICmpEQ(Accepted, Size)), Success,
      Loop);

  Builder.positionAtEnd(Loop);
  auto Index = Builder.createPHI(Int64Ty);
  Index.addIncoming(Zero, Retry);
  Index.addIncoming(Accepted, Next);
  Cost.addIncoming(LoadCost(Exec, Offset, Index), Loop);
  Width.addIncoming(One, Loop);
  Prefix.addIncoming(Index, Loop);
  Builder.createBr(Attempt);

  Builder.positionAtEnd(Success);
  Builder.createRetVoid();
  Builder.positionAtEnd(Fail);
  if (CountInstructions) {
    auto Attempts = Builder.createAdd(Count, Builder.createAdd(Prefix, One));
    auto Updated [[maybe_unused]] = Builder.createAtomicRMW(
        LLVMAtomicRMWBinOpAdd, getInstrCount(Builder, Exec), Attempts,
        LLVMAtomicOrderingMonotonic);
#if LLVM_VERSION_MAJOR >= 13
    Updated.setAlignment(8);
#endif
  }
  auto Call =
      Builder.createCall(Trap, {LLContext.getInt32(static_cast<uint32_t>(
                                   ErrCode::Value::CostLimitExceeded))});
  Call.addCallSiteAttribute(NoReturn);
  Builder.createUnreachable();
}

bool isVoidReturn(Span<const ValType> ValTypes) noexcept {
  return ValTypes.empty();
}

LLVM::Type toLLVMType(LLVM::Context LLContext,
                      const ValType &ValType) noexcept {
  switch (ValType.getCode()) {
  case TypeCode::I32:
    return LLContext.getInt32Ty();
  case TypeCode::I64:
    return LLContext.getInt64Ty();
  case TypeCode::Ref:
  case TypeCode::RefNull:
  case TypeCode::V128:
    return LLVM::Type::getVectorType(LLContext.getInt64Ty(), 2);
  case TypeCode::F32:
    return LLContext.getFloatTy();
  case TypeCode::F64:
    return LLContext.getDoubleTy();
  default:
    assumingUnreachable();
  }
}

LLVM::Type toLLVMType(LLVM::Context LLContext,
                      const AddressType AddrType) noexcept {
  switch (AddrType) {
  case AddressType::I32:
    return LLContext.getInt32Ty();
  case AddressType::I64:
    return LLContext.getInt64Ty();
  default:
    assumingUnreachable();
  }
}

std::vector<LLVM::Type>
toLLVMTypeVector(LLVM::Context LLContext,
                 Span<const ValType> ValTypes) noexcept {
  std::vector<LLVM::Type> Result;
  Result.reserve(ValTypes.size());
  for (const auto &Type : ValTypes) {
    Result.push_back(toLLVMType(LLContext, Type));
  }
  return Result;
}

LLVM::Type toLLVMType(LLVM::Context LLContext, LLVM::Type ModCtxPtrTy,
                      LLVM::Type ExecCtxPtrTy,
                      const AST::FunctionType &FuncType) noexcept {
  const auto &ReturnTypes = FuncType.getReturnTypes();
  auto ArgsTy = toLLVMTypeVector(LLContext, FuncType.getParamTypes());
  ArgsTy.insert(ArgsTy.begin(), ExecCtxPtrTy);
  ArgsTy.insert(ArgsTy.begin(), ModCtxPtrTy);
  if (ReturnTypes.size() > 1) {
    ArgsTy.push_back(LLContext.getInt8Ty().getPointerTo());
  }
  auto RetTy = ReturnTypes.size() == 1
                   ? toLLVMType(LLContext, ReturnTypes.front())
                   : LLContext.getVoidTy();
  return LLVM::Type::getFunctionType(RetTy, ArgsTy);
}

LLVM::Value toLLVMConstantZero(
    LLVM::Context LLContext, const ValType &ValType,
    Span<const AST::CompositeType *const> CompositeTypes) noexcept {
  switch (ValType.getCode()) {
  case TypeCode::I32:
    return LLVM::Value::getConstNull(LLContext.getInt32Ty());
  case TypeCode::I64:
    return LLVM::Value::getConstNull(LLContext.getInt64Ty());
  case TypeCode::Ref:
  case TypeCode::RefNull: {
    // Type the null refs with the bottom heap type of their hierarchy, which
    // is the type an invocation reports for a null result.
    TypeCode HTCode = ValType.getHeapTypeCode();
    if (!ValType.isAbsHeapType()) {
      assuming(ValType.getTypeIndex() < CompositeTypes.size());
      const auto *CompType = CompositeTypes[ValType.getTypeIndex()];
      assuming(CompType != nullptr);
      HTCode = CompType->expand();
    }
    const WasmEdge::ValType VType(TypeCode::RefNull,
                                  AST::TypeMatcher::getBottomHeapType(HTCode));
    const auto Raw = VType.getRawData();
    std::array<uint64_t, 2> Data{};
    std::memcpy(Data.data(), Raw.data(), Raw.size());
    return LLVM::Value::getConstVector64(LLContext, Data);
  }
  case TypeCode::V128:
    return LLVM::Value::getConstNull(
        LLVM::Type::getVectorType(LLContext.getInt64Ty(), 2));
  case TypeCode::F32:
    return LLVM::Value::getConstNull(LLContext.getFloatTy());
  case TypeCode::F64:
    return LLVM::Value::getConstNull(LLContext.getDoubleTy());
  default:
    assumingUnreachable();
  }
}

} // namespace WasmEdge::LLVM
