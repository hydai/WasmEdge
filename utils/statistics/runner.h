// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#pragma once

#include <wasmedge/wasmedge.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static enum WasmEdge_CompilerOptimizationLevel
optimizationLevel(const char *Name) {
  if (strlen(Name) == 1) {
    switch (Name[0]) {
    case '0':
      return WasmEdge_CompilerOptimizationLevel_O0;
    case '1':
      return WasmEdge_CompilerOptimizationLevel_O1;
    case '2':
      return WasmEdge_CompilerOptimizationLevel_O2;
    case '3':
      return WasmEdge_CompilerOptimizationLevel_O3;
    case 's':
      return WasmEdge_CompilerOptimizationLevel_Os;
    case 'z':
      return WasmEdge_CompilerOptimizationLevel_Oz;
    default:
      break;
    }
  }
  exit(EXIT_FAILURE);
}
