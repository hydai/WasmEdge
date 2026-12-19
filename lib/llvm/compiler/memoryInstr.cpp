// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "compiler/function_compiler.h"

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

void FunctionCompiler::boundsCheckMemory(unsigned MemoryIndex, LLVM::Value Addr,
                                         uint64_t Offset, uint64_t AccessSize,
                                         const GasBatch *Batch) noexcept {
  const bool IsMemory64 =
      Context.MemoryAddrTypes[MemoryIndex].getIntegerBitWidth() == 64;
  if (!Batch && !LocalInstrCount && !IsMemory64) {
    return;
  }
  auto InBounds = LLContext.getFalse();
  if (Offset <= std::numeric_limits<uint64_t>::max() - AccessSize) {
    auto Pages = Context.getMemorySize(Builder, ModCtx, MemoryIndex);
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
  auto Off = Builder.createZExt(stackPop(), Context.Int64Ty);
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
  auto Off = Builder.createZExt(stackPop(), Context.Int64Ty);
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
