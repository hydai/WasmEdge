// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "compiler/function_compiler.h"

#include <algorithm>
#include <limits>

namespace WasmEdge {

Expect<void> FunctionCompiler::compileMemoryOp(const AST::Instruction &Instr,
                                               const GasBatch *Batch) noexcept {
  auto Load = [&](LLVM::Type Ty, LLVM::Type ExtendTy = {},
                  bool Signed = false) {
    compileLoadOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                  Instr.getMemoryAlign(), Ty, ExtendTy, Signed, Batch);
  };
  switch (Instr.getOpCode()) {
  case OpCode::I32__load:
    Load(Context.Int32Ty);
    break;
  case OpCode::I64__load:
    Load(Context.Int64Ty);
    break;
  case OpCode::F32__load:
    Load(Context.FloatTy);
    break;
  case OpCode::F64__load:
    Load(Context.DoubleTy);
    break;
  case OpCode::I32__load8_s:
    Load(Context.Int8Ty, Context.Int32Ty, true);
    break;
  case OpCode::I32__load8_u:
    Load(Context.Int8Ty, Context.Int32Ty);
    break;
  case OpCode::I32__load16_s:
    Load(Context.Int16Ty, Context.Int32Ty, true);
    break;
  case OpCode::I32__load16_u:
    Load(Context.Int16Ty, Context.Int32Ty);
    break;
  case OpCode::I64__load8_s:
    Load(Context.Int8Ty, Context.Int64Ty, true);
    break;
  case OpCode::I64__load8_u:
    Load(Context.Int8Ty, Context.Int64Ty);
    break;
  case OpCode::I64__load16_s:
    Load(Context.Int16Ty, Context.Int64Ty, true);
    break;
  case OpCode::I64__load16_u:
    Load(Context.Int16Ty, Context.Int64Ty);
    break;
  case OpCode::I64__load32_s:
    Load(Context.Int32Ty, Context.Int64Ty, true);
    break;
  case OpCode::I64__load32_u:
    Load(Context.Int32Ty, Context.Int64Ty);
    break;
  case OpCode::I32__store:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.Int32Ty);
    break;
  case OpCode::I64__store:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.Int64Ty);
    break;
  case OpCode::F32__store:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.FloatTy);
    break;
  case OpCode::F64__store:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.DoubleTy);
    break;
  case OpCode::I32__store8:
  case OpCode::I64__store8:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.Int8Ty, true);
    break;
  case OpCode::I32__store16:
  case OpCode::I64__store16:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.Int16Ty, true);
    break;
  case OpCode::I64__store32:
    compileStoreOp(Instr.getTargetIndex(), Instr.getMemoryOffset(),
                   Instr.getMemoryAlign(), Context.Int32Ty, true);
    break;
  case OpCode::Memory__size:
    stackPush(Builder.createTrunc(
        Context.getMemorySize(Builder, ModCtx, Instr.getTargetIndex()),
        Context.MemoryAddrTypes[Instr.getTargetIndex()]));
    break;
  case OpCode::Memory__grow: {
    auto NewPageSize = Builder.createZExt(stackPop(), Context.Int64Ty);
    stackPush(Builder.createTrunc(
        Builder.createCall(
            Context.getIntrinsic(
                Builder, Executable::Intrinsics::kMemGrow,
                LLVM::Type::getFunctionType(
                    Context.Int64Ty,
                    {Context.Int8PtrTy, Context.Int32Ty, Context.Int64Ty},
                    false)),
            {Context.getModuleInst(Builder, ModCtx),
             LLContext.getInt32(Instr.getTargetIndex()), NewPageSize}),
        Context.MemoryAddrTypes[Instr.getTargetIndex()]));
    break;
  }
  case OpCode::Memory__init: {
    auto Len = stackPop();
    auto Src = stackPop();
    auto Dst = Builder.createZExt(stackPop(), Context.Int64Ty);
    Builder.createCall(
        Context.getIntrinsic(
            Builder, Executable::Intrinsics::kMemInit,
            LLVM::Type::getFunctionType(Context.VoidTy,
                                        {Context.Int8PtrTy, Context.Int32Ty,
                                         Context.Int32Ty, Context.Int64Ty,
                                         Context.Int32Ty, Context.Int32Ty},
                                        false)),
        {Context.getModuleInst(Builder, ModCtx),
         LLContext.getInt32(Instr.getTargetIndex()),
         LLContext.getInt32(Instr.getSourceIndex()), Dst, Src, Len});
    break;
  }
  case OpCode::Data__drop: {
    Builder.createCall(
        Context.getIntrinsic(
            Builder, Executable::Intrinsics::kDataDrop,
            LLVM::Type::getFunctionType(
                Context.VoidTy, {Context.Int8PtrTy, Context.Int32Ty}, false)),
        {Context.getModuleInst(Builder, ModCtx),
         LLContext.getInt32(Instr.getTargetIndex())});
    break;
  }
  case OpCode::Memory__copy: {
    auto Len = Builder.createZExt(stackPop(), Context.Int64Ty);
    auto Src = Builder.createZExt(stackPop(), Context.Int64Ty);
    auto Dst = Builder.createZExt(stackPop(), Context.Int64Ty);
    Builder.createCall(
        Context.getIntrinsic(
            Builder, Executable::Intrinsics::kMemCopy,
            LLVM::Type::getFunctionType(Context.VoidTy,
                                        {Context.Int8PtrTy, Context.Int32Ty,
                                         Context.Int32Ty, Context.Int64Ty,
                                         Context.Int64Ty, Context.Int64Ty},
                                        false)),
        {Context.getModuleInst(Builder, ModCtx),
         LLContext.getInt32(Instr.getTargetIndex()),
         LLContext.getInt32(Instr.getSourceIndex()), Dst, Src, Len});
    break;
  }
  case OpCode::Memory__fill: {
    auto Len = Builder.createZExt(stackPop(), Context.Int64Ty);
    auto Val = Builder.createTrunc(stackPop(), Context.Int8Ty);
    auto Off = Builder.createZExt(stackPop(), Context.Int64Ty);
    Builder.createCall(
        Context.getIntrinsic(
            Builder, Executable::Intrinsics::kMemFill,
            LLVM::Type::getFunctionType(Context.VoidTy,
                                        {Context.Int8PtrTy, Context.Int32Ty,
                                         Context.Int64Ty, Context.Int8Ty,
                                         Context.Int64Ty},
                                        false)),
        {Context.getModuleInst(Builder, ModCtx),
         LLContext.getInt32(Instr.getTargetIndex()), Off, Val, Len});
    break;
  }

  // Const Numeric Instructions
  case OpCode::I32__const:
    stackPush(LLContext.getInt32(Instr.getNum().get<uint32_t>()));
    break;
  case OpCode::I64__const:
    stackPush(LLContext.getInt64(Instr.getNum().get<uint64_t>()));
    break;
  case OpCode::F32__const:
    stackPush(LLContext.getFloat(Instr.getNum().get<float>()));
    break;
  case OpCode::F64__const:
    stackPush(LLContext.getDouble(Instr.getNum().get<double>()));
    break;

  default:
    assumingUnreachable();
  }
  return {};
}

LLVM::Value FunctionCompiler::descendingLoopGuard(AST::InstrView Body,
                                                  LLVM::Value Pages) noexcept {
  if (Body.size() < 9 || !Body.front().getBlockType().isEmpty()) {
    return {};
  }
  const auto Tail = Body.last(5);
  const bool TestAtEnd = Tail.back().getOpCode() == OpCode::Br_if;
  if (Tail[0].getOpCode() != OpCode::Local__get ||
      Tail[1].getOpCode() != OpCode::I32__const ||
      Tail[2].getOpCode() != OpCode::I32__sub ||
      Tail[3].getOpCode() !=
          (TestAtEnd ? OpCode::Local__tee : OpCode::Local__set) ||
      Tail[3].getTargetIndex() != Tail[0].getTargetIndex() ||
      (!TestAtEnd && Tail.back().getOpCode() != OpCode::Br) ||
      Tail.back().getJump().TargetIndex) {
    return {};
  }
  const auto Index = Tail[0].getTargetIndex();
  if (!TestAtEnd && (Body[1].getOpCode() != OpCode::Local__get ||
                     Body[1].getTargetIndex() != Index ||
                     Body[2].getOpCode() != OpCode::I32__eqz ||
                     Body[3].getOpCode() != OpCode::Br_if ||
                     !Body[3].getJump().TargetIndex)) {
    return {};
  }
  const auto Step = Tail[1].getNum().get<uint32_t>();
  if (!Step || (Step & (Step - 1))) {
    return {};
  }
  uint32_t MaxScale = 0;
  uint64_t MaxOffset = 0;
  uint64_t MaxConstantAddress = 0;
  const size_t Begin = TestAtEnd ? 1 : 4;
  for (size_t I = Begin; I < Body.size() - Tail.size(); ++I) {
    const auto &Instr = Body[I];
    const auto Op = Instr.getOpCode();
    if (Op == OpCode::Br ||
        (Op == OpCode::Br_if && !Instr.getJump().TargetIndex) ||
        ((Op == OpCode::Local__set || Op == OpCode::Local__tee) &&
         Instr.getTargetIndex() == Index)) {
      return {};
    }
    if (Op < OpCode::I32__load || Op > OpCode::I64__store32) {
      continue;
    }
    if (Instr.getMemoryOffset() > UINT32_MAX) {
      return {};
    }
    size_t Pos = I;
    if (Op >= OpCode::I32__store) {
      const auto Value = Body[--Pos].getOpCode();
      if (Value != OpCode::Local__get && Value != OpCode::I32__const &&
          Value != OpCode::I64__const && Value != OpCode::F32__const &&
          Value != OpCode::F64__const) {
        return {};
      }
    }
    if (Pos <= Begin) {
      return {};
    }
    if (Body[Pos - 1].getOpCode() == OpCode::I32__const) {
      const auto Addr = Body[Pos - 1].getNum().get<uint32_t>();
      MaxConstantAddress =
          std::max(MaxConstantAddress, Instr.getMemoryOffset() + Addr);
      continue;
    }
    uint32_t Scale = 1;
    if (Pos >= Begin + 3 && Body[Pos - 1].getOpCode() == OpCode::I32__mul &&
        Body[Pos - 2].getOpCode() == OpCode::I32__const) {
      Scale = Body[Pos - 2].getNum().get<uint32_t>();
      Pos -= 2;
    }
    if (Pos >= Begin + 3 && Body[Pos - 1].getOpCode() == OpCode::I32__sub &&
        Body[Pos - 2].getOpCode() == OpCode::I32__const &&
        Body[Pos - 2].getNum().get<uint32_t>() <= Step) {
      Pos -= 2;
    }
    if (Body[Pos - 1].getOpCode() != OpCode::Local__get ||
        Body[Pos - 1].getTargetIndex() != Index) {
      return {};
    }
    MaxScale = std::max(MaxScale, Scale);
    MaxOffset = std::max(MaxOffset, Instr.getMemoryOffset());
  }
  if (MaxScale == 0) {
    return {};
  }
  auto Start = Builder.createLoad(Context.Int32Ty, Local[Index].second);
  auto InBounds = Builder.createICmpEQ(
      Builder.createAnd(Start, LLContext.getInt32(Step - 1)),
      LLContext.getInt32(0));
  if (TestAtEnd) {
    InBounds = Builder.createAnd(
        InBounds, Builder.createICmpNE(Start, LLContext.getInt32(0)));
  }
  auto Addr = Builder.createZExt(Start, Context.Int64Ty);
  if (MaxScale != 1) {
    Addr = Builder.createMul(Addr, LLContext.getInt64(MaxScale));
  }
  auto Last = Builder.createAdd(
      Addr, LLContext.getInt64(MaxOffset + sizeof(uint64_t) - 1));
  auto Page = Builder.createLShr(Last, LLContext.getInt64(16));
  if (MaxConstantAddress != 0) {
    auto ConstantPage =
        LLContext.getInt64((MaxConstantAddress + sizeof(uint64_t) - 1) >> 16);
    InBounds =
        Builder.createAnd(InBounds, Builder.createICmpULT(ConstantPage, Pages));
  }
  return Builder.createAnd(InBounds, Builder.createICmpULT(Page, Pages));
}

void FunctionCompiler::boundsCheckMemory(unsigned MemoryIndex, LLVM::Value Addr,
                                         uint64_t Offset, uint64_t AccessSize,
                                         const GasBatch *Batch) noexcept {
  const bool IsMemory64 =
      Context.MemoryAddrTypes[MemoryIndex].getIntegerBitWidth() == 64;
  const auto *Loop = MemoryIndex == 0 && !ControlStack.empty()
                         ? &ControlStack.back()
                         : nullptr;
  if (!Batch && !IsMemory64 &&
      (!LocalInstrCount ||
       (Loop && Loop->MemoryChecked && AccessSize <= sizeof(uint64_t)))) {
    return;
  }
  auto InBounds = LLContext.getFalse();
  if (Offset <= std::numeric_limits<uint64_t>::max() - AccessSize) {
    auto Pages = Loop && Loop->MemoryPages
                     ? Loop->MemoryPages
                     : Context.getMemorySize(Builder, ModCtx, MemoryIndex);
    const uint64_t Last = Offset + AccessSize - 1;
    if (!IsMemory64 && Last <= UINT64_MAX - UINT32_MAX) {
      auto End = Builder.createAdd(Addr, LLContext.getInt64(Last));
      auto Page = Builder.createLShr(End, LLContext.getInt64(16));
      InBounds = Builder.createICmpULT(Page, Pages);
    } else {
      auto SizeBytes = Builder.createShl(Pages, LLContext.getInt64(16));
      auto Limit =
          Builder.createIntrinsic(LLVM::Core::USubSat, {Context.Int64Ty},
                                  {SizeBytes, LLContext.getInt64(Last)});
      InBounds = Builder.createICmpULT(Addr, Limit);
    }
  }
  if (Batch) {
    accountInstructions(*Batch, Builder.createNot(InBounds));
  }
  auto OkBB = LLVM::BasicBlock::create(LLContext, F.Fn, "mem.ok");
  Builder.createCondBr(Builder.createLikely(InBounds), OkBB,
                       getTrapBB(ErrCode::Value::MemoryOutOfBounds));
  Builder.positionAtEnd(OkBB);
}

void FunctionCompiler::compileLoadOp(unsigned MemoryIndex, uint64_t Offset,
                                     unsigned Alignment, LLVM::Type LoadTy,
                                     LLVM::Type ExtendTy, bool Signed,
                                     const GasBatch *Batch) noexcept {
  if constexpr (LLVM::kForceUnalignment) {
    Alignment = 0;
  }
  auto Address = stackPop();
  auto Off = Builder.createZExt(Address, Context.Int64Ty);
#if defined(__aarch64__) && LLVM_VERSION_MAJOR == 23
  if (Context.MemoryAddrTypes[MemoryIndex].getIntegerBitWidth() == 32 &&
      LLVMGetValueKind(Address.unwrap()) == LLVMInstructionValueKind) {
    const auto Op = LLVMGetInstructionOpcode(Address.unwrap());
    if (Op == LLVMMul || Op == LLVMShl) {
      Off = Builder.createAnd(Off, LLContext.getInt64(UINT32_MAX));
    }
  }
#endif
  boundsCheckMemory(MemoryIndex, Off, Offset,
                    LoadTy.getPrimitiveSizeInBits() / 8, Batch);
  if (Offset != 0) {
    Off = Builder.createAdd(Off, LLContext.getInt64(Offset));
  }

  auto VPtr = Builder.createInBoundsGEP1(
      Context.Int8Ty, Context.getMemory(Builder, ModCtx, MemoryIndex), Off);
  auto Ptr = Builder.createBitCast(VPtr, LoadTy.getPointerTo());
  auto LoadInst = Builder.createLoad(LoadTy, Ptr, true);
  LoadInst.setAlignment(1 << Alignment);
  auto Value = switchEndian(LoadInst);
  if (ExtendTy) {
    Value = Signed ? Builder.createSExt(Value, ExtendTy)
                   : Builder.createZExt(Value, ExtendTy);
  }
  stackPush(Value);
}

void FunctionCompiler::compileStoreOp(uint32_t MemoryIndex, uint64_t Offset,
                                      uint32_t Alignment, LLVM::Type LoadTy,
                                      bool Trunc, bool BitCast) noexcept {
  if constexpr (LLVM::kForceUnalignment) {
    Alignment = 0;
  }
  auto V = stackPop();
  auto Address = stackPop();
  auto Off = Builder.createZExt(Address, Context.Int64Ty);
#if defined(__aarch64__) && LLVM_VERSION_MAJOR == 23
  if (Context.MemoryAddrTypes[MemoryIndex].getIntegerBitWidth() == 32 &&
      LLVMGetValueKind(Address.unwrap()) == LLVMInstructionValueKind) {
    const auto Op = LLVMGetInstructionOpcode(Address.unwrap());
    if (Op == LLVMMul || Op == LLVMShl) {
      Off = Builder.createAnd(Off, LLContext.getInt64(UINT32_MAX));
    }
  }
#endif
  boundsCheckMemory(MemoryIndex, Off, Offset,
                    LoadTy.getPrimitiveSizeInBits() / 8);
  if (Offset != 0) {
    Off = Builder.createAdd(Off, LLContext.getInt64(Offset));
  }

  if (Trunc) {
    V = Builder.createTrunc(V, LoadTy);
  }
  if (BitCast) {
    V = Builder.createBitCast(V, LoadTy);
  }
  V = switchEndian(V);
  auto VPtr = Builder.createInBoundsGEP1(
      Context.Int8Ty, Context.getMemory(Builder, ModCtx, MemoryIndex), Off);
  auto Ptr = Builder.createBitCast(VPtr, LoadTy.getPointerTo());
  auto StoreInst = Builder.createStore(V, Ptr, true);
  StoreInst.setAlignment(1 << Alignment);
}

} // namespace WasmEdge
