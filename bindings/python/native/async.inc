// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

static WasmEdge_Value *encodeParams(const ValueSlot *Params,
                                    uint32_t ParamLen) {
  WasmEdge_Value *Args = calloc(ParamLen ? ParamLen : 1, sizeof(*Args));
  if (!Args) {
    return NULL;
  }
  for (uint32_t I = 0; I < ParamLen; ++I) {
    if (!encodeValue(&Args[I], &Params[I])) {
      free(Args);
      return NULL;
    }
  }
  return Args;
}

WasmEdge_Async *wepy_async_invoke(WasmEdge_ExecutorContext *Executor,
                                  const WasmEdge_FunctionInstanceContext *Func,
                                  const ValueSlot *Params, uint32_t ParamLen) {
  WasmEdge_Value *Args = encodeParams(Params, ParamLen);
  if (!Args) {
    return NULL;
  }
  WasmEdge_Async *Call =
      WasmEdge_ExecutorAsyncInvoke(Executor, Func, Args, ParamLen);
  free(Args);
  return Call;
}

WasmEdge_Async *wepy_async_run_module(WasmEdge_VMContext *VM,
                                      const WasmEdge_ASTModuleContext *Module,
                                      WasmEdge_String Name,
                                      const ValueSlot *Params,
                                      uint32_t ParamLen) {
  WasmEdge_Value *Args = encodeParams(Params, ParamLen);
  if (!Args) {
    return NULL;
  }
  WasmEdge_Async *Call =
      WasmEdge_VMAsyncRunWasmFromASTModule(VM, Module, Name, Args, ParamLen);
  free(Args);
  return Call;
}

uint32_t wepy_async_get(const WasmEdge_Async *Call, ValueSlot *Returns,
                        uint32_t ReturnLen) {
  WasmEdge_Value *Results = calloc(ReturnLen ? ReturnLen : 1, sizeof(*Results));
  if (!Results) {
    return WasmEdge_Result_Fail.Code;
  }
  WasmEdge_Result Status = WasmEdge_AsyncGet(Call, Results, ReturnLen);
  if (Status.Code == WasmEdge_Result_Success.Code) {
    for (uint32_t I = 0; I < ReturnLen; ++I) {
      if (!decodeResult(&Returns[I], Results[I])) {
        Status = WasmEdge_Result_Fail;
        break;
      }
    }
  }
  free(Results);
  return Status.Code;
}
