// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include <wasmedge/wasmedge.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum ValueKind { Unknown, I32, I64, F32, F64, V128, FuncRef, ExternRef };

typedef struct {
  union {
    int32_t I32Value;
    int64_t I64Value;
    float F32Value;
    double F64Value;
    uint8_t Bytes[16];
  } Data;
  uint8_t Kind;
} ValueSlot;

typedef void (*PythonCallback)(const WasmEdge_CallingFrameContext *Frame,
                               const ValueSlot *Params, uint32_t ParamLen,
                               ValueSlot *Returns, uint32_t ReturnLen,
                               uint8_t *Success);

static uint8_t kindOf(WasmEdge_ValType Type) {
  if (WasmEdge_ValTypeIsI32(Type)) {
    return I32;
  }
  if (WasmEdge_ValTypeIsI64(Type)) {
    return I64;
  }
  if (WasmEdge_ValTypeIsF32(Type)) {
    return F32;
  }
  if (WasmEdge_ValTypeIsF64(Type)) {
    return F64;
  }
  if (WasmEdge_ValTypeIsV128(Type)) {
    return V128;
  }
  if (WasmEdge_ValTypeIsEqual(Type, WasmEdge_ValTypeGenFuncRef())) {
    return FuncRef;
  }
  if (WasmEdge_ValTypeIsEqual(Type, WasmEdge_ValTypeGenExternRef())) {
    return ExternRef;
  }
  return Unknown;
}

static bool decodeValue(ValueSlot *Slot, WasmEdge_Value Val) {
  Slot->Kind = kindOf(Val.Type);
  switch (Slot->Kind) {
  case I32:
    Slot->Data.I32Value = WasmEdge_ValueGetI32(Val);
    return true;
  case I64:
    Slot->Data.I64Value = WasmEdge_ValueGetI64(Val);
    return true;
  case F32:
    Slot->Data.F32Value = WasmEdge_ValueGetF32(Val);
    return true;
  case F64:
    Slot->Data.F64Value = WasmEdge_ValueGetF64(Val);
    return true;
  case V128: {
    int128_t Bits = WasmEdge_ValueGetV128(Val);
    memcpy(Slot->Data.Bytes, &Bits, sizeof(Bits));
    return true;
  }
  default:
    return false;
  }
}

static bool encodeValue(WasmEdge_Value *Val, const ValueSlot *Slot) {
  switch (Slot->Kind) {
  case I32:
    *Val = WasmEdge_ValueGenI32(Slot->Data.I32Value);
    return true;
  case I64:
    *Val = WasmEdge_ValueGenI64(Slot->Data.I64Value);
    return true;
  case F32:
    *Val = WasmEdge_ValueGenF32(Slot->Data.F32Value);
    return true;
  case F64:
    *Val = WasmEdge_ValueGenF64(Slot->Data.F64Value);
    return true;
  case V128: {
    int128_t Bits;
    memcpy(&Bits, Slot->Data.Bytes, sizeof(Bits));
    *Val = WasmEdge_ValueGenV128(Bits);
    return true;
  }
  default:
    return false;
  }
}

bool wepy_signature(const WasmEdge_FunctionTypeContext *Type, bool Returns,
                    uint8_t *Kinds, uint32_t Length) {
  if (Length == 0) {
    return true;
  }
  WasmEdge_ValType *Types = calloc(Length, sizeof(*Types));
  if (!Types) {
    return false;
  }
  if (Returns) {
    WasmEdge_FunctionTypeGetReturns(Type, Types, Length);
  } else {
    WasmEdge_FunctionTypeGetParameters(Type, Types, Length);
  }
  for (uint32_t I = 0; I < Length; ++I) {
    Kinds[I] = kindOf(Types[I]);
  }
  free(Types);
  return true;
}

uint32_t wepy_invoke(WasmEdge_ExecutorContext *Executor,
                     const WasmEdge_FunctionInstanceContext *Func,
                     const ValueSlot *Params, uint32_t ParamLen,
                     ValueSlot *Returns, uint32_t ReturnLen) {
  size_t Length = (size_t)ParamLen + ReturnLen;
  WasmEdge_Value *Args = calloc(Length ? Length : 1, sizeof(*Args));
  if (!Args) {
    return WasmEdge_Result_Fail.Code;
  }
  WasmEdge_Value *Results = Args + ParamLen;
  for (uint32_t I = 0; I < ParamLen; ++I) {
    if (!encodeValue(Args + I, Params + I)) {
      free(Args);
      return WasmEdge_Result_Fail.Code;
    }
  }
  WasmEdge_Result Status = WasmEdge_ExecutorInvoke(
      Executor, Func, Args, ParamLen, Results, ReturnLen);
  if (Status.Code == WasmEdge_Result_Success.Code) {
    for (uint32_t I = 0; I < ReturnLen; ++I) {
      if (!decodeValue(Returns + I, Results[I])) {
        Status = WasmEdge_Result_Fail;
        break;
      }
    }
  }
  free(Args);
  return Status.Code;
}

static WasmEdge_Result hostCall(void *Binding, void *Data,
                                const WasmEdge_CallingFrameContext *Frame,
                                const WasmEdge_Value *Args, uint32_t ParamLen,
                                WasmEdge_Value *Results, uint32_t ReturnLen) {
  (void)Binding;
  size_t Length = (size_t)ParamLen + ReturnLen;
  ValueSlot *Slots = calloc(Length ? Length : 1, sizeof(*Slots));
  if (!Slots) {
    return WasmEdge_Result_Fail;
  }
  ValueSlot *Out = Slots + ParamLen;
  for (uint32_t I = 0; I < ParamLen; ++I) {
    if (!decodeValue(Slots + I, Args[I])) {
      free(Slots);
      return WasmEdge_Result_Fail;
    }
  }
  uint8_t Success = 0;
  (*(PythonCallback *)Data)(Frame, Slots, ParamLen, Out, ReturnLen, &Success);
  if (Success) {
    for (uint32_t I = 0; I < ReturnLen; ++I) {
      if (!encodeValue(Results + I, Out + I)) {
        Success = 0;
        break;
      }
    }
  }
  free(Slots);
  return Success ? WasmEdge_Result_Success
                 : WasmEdge_ResultGen(WasmEdge_ErrCategory_UserLevelError, 1);
}

WasmEdge_FunctionInstanceContext *wepy_host_function(const uint8_t *ParamKinds,
                                                     uint32_t ParamLen,
                                                     const uint8_t *ReturnKinds,
                                                     uint32_t ReturnLen,
                                                     PythonCallback *Callback) {
  size_t Length = (size_t)ParamLen + ReturnLen;
  WasmEdge_ValType *Types = calloc(Length ? Length : 1, sizeof(*Types));
  if (!Types) {
    return NULL;
  }
  for (size_t I = 0; I < Length; ++I) {
    uint8_t Kind = I < ParamLen ? ParamKinds[I] : ReturnKinds[I - ParamLen];
    switch (Kind) {
    case I32:
      Types[I] = WasmEdge_ValTypeGenI32();
      break;
    case I64:
      Types[I] = WasmEdge_ValTypeGenI64();
      break;
    case F32:
      Types[I] = WasmEdge_ValTypeGenF32();
      break;
    case F64:
      Types[I] = WasmEdge_ValTypeGenF64();
      break;
    case V128:
      Types[I] = WasmEdge_ValTypeGenV128();
      break;
    default:
      free(Types);
      return NULL;
    }
  }
  WasmEdge_FunctionTypeContext *Type =
      WasmEdge_FunctionTypeCreate(Types, ParamLen, Types + ParamLen, ReturnLen);
  free(Types);
  if (!Type) {
    return NULL;
  }
  WasmEdge_FunctionInstanceContext *Function =
      WasmEdge_FunctionInstanceCreateBinding(Type, hostCall, NULL, Callback, 0);
  WasmEdge_FunctionTypeDelete(Type);
  return Function;
}

static WasmEdge_LimitContext *createLimit32(uint64_t Min, uint64_t Max,
                                            bool HasMax, uint64_t Bound) {
  if (Min > Bound || (HasMax && (Max < Min || Max > Bound))) {
    return NULL;
  }
  return HasMax ? WasmEdge_LimitCreateWithMax(Min, Max, false, false)
                : WasmEdge_LimitCreate(Min, false);
}

WasmEdge_MemoryInstanceContext *wepy_create_memory(uint64_t Min, uint64_t Max,
                                                   bool HasMax) {
  WasmEdge_LimitContext *Limit = createLimit32(Min, Max, HasMax, 65536);
  if (!Limit) {
    return NULL;
  }
  WasmEdge_MemoryTypeContext *Type = WasmEdge_MemoryTypeCreate(Limit);
  WasmEdge_LimitDelete(Limit);
  if (!Type) {
    return NULL;
  }
  WasmEdge_MemoryInstanceContext *Memory = WasmEdge_MemoryInstanceCreate(Type);
  WasmEdge_MemoryTypeDelete(Type);
  if (Memory && (WasmEdge_MemoryInstanceGetPageSize(Memory) != Min ||
                 !WasmEdge_MemoryInstanceGetPointer(Memory, 0, 0))) {
    WasmEdge_MemoryInstanceDelete(Memory);
    return NULL;
  }
  return Memory;
}

WasmEdge_TableInstanceContext *wepy_create_table(uint64_t Min, uint64_t Max,
                                                 bool HasMax) {
  WasmEdge_LimitContext *Limit = createLimit32(Min, Max, HasMax, UINT32_MAX);
  if (!Limit) {
    return NULL;
  }
  WasmEdge_TableTypeContext *Type =
      WasmEdge_TableTypeCreate(WasmEdge_ValTypeGenFuncRef(), Limit);
  WasmEdge_LimitDelete(Limit);
  if (!Type) {
    return NULL;
  }
  WasmEdge_TableInstanceContext *Table = WasmEdge_TableInstanceCreate(Type);
  WasmEdge_TableTypeDelete(Type);
  return Table;
}

WasmEdge_GlobalInstanceContext *wepy_create_global(const ValueSlot *Slot,
                                                   bool Mutable) {
  WasmEdge_Value Val;
  if (!encodeValue(&Val, Slot)) {
    return NULL;
  }
  WasmEdge_GlobalTypeContext *Type = WasmEdge_GlobalTypeCreate(
      Val.Type, Mutable ? WasmEdge_Mutability_Var : WasmEdge_Mutability_Const);
  if (!Type) {
    return NULL;
  }
  WasmEdge_GlobalInstanceContext *Global =
      WasmEdge_GlobalInstanceCreate(Type, Val);
  WasmEdge_GlobalTypeDelete(Type);
  return Global;
}

uint8_t wepy_global_kind(const WasmEdge_GlobalTypeContext *Type) {
  return kindOf(WasmEdge_GlobalTypeGetValType(Type));
}

bool wepy_global_get(const WasmEdge_GlobalInstanceContext *Global,
                     ValueSlot *Slot) {
  return decodeValue(Slot, WasmEdge_GlobalInstanceGetValue(Global));
}

uint32_t wepy_global_set(WasmEdge_GlobalInstanceContext *Global,
                         const ValueSlot *Slot) {
  WasmEdge_Value Val;
  if (!encodeValue(&Val, Slot)) {
    return WasmEdge_Result_Fail.Code;
  }
  return WasmEdge_GlobalInstanceSetValue(Global, Val).Code;
}

uint8_t wepy_table_kind(const WasmEdge_TableTypeContext *Type) {
  return kindOf(WasmEdge_TableTypeGetRefType(Type));
}

uint32_t wepy_table_get(const WasmEdge_TableInstanceContext *Table,
                        uint64_t Index,
                        const WasmEdge_FunctionInstanceContext **Function) {
  WasmEdge_Value Val;
  WasmEdge_Result Status = WasmEdge_TableInstanceGetData(Table, &Val, Index);
  if (Status.Code == WasmEdge_Result_Success.Code) {
    if (kindOf(Val.Type) != FuncRef) {
      return WasmEdge_Result_Fail.Code;
    }
    *Function =
        WasmEdge_ValueIsNullRef(Val) ? NULL : WasmEdge_ValueGetFuncRef(Val);
  }
  return Status.Code;
}

uint32_t wepy_table_set(WasmEdge_TableInstanceContext *Table, uint64_t Index,
                        const WasmEdge_FunctionInstanceContext *Function) {
  if (wepy_table_kind(WasmEdge_TableInstanceGetTableType(Table)) != FuncRef) {
    return WasmEdge_Result_Fail.Code;
  }
  return WasmEdge_TableInstanceSetData(
             Table, WasmEdge_ValueGenFuncRef(Function), Index)
      .Code;
}
