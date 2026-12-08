# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

wasmedge_add_library(wasmedgeExecutor
  instantiate/import.cpp
  instantiate/function.cpp
  instantiate/global.cpp
  instantiate/table.cpp
  instantiate/memory.cpp
  instantiate/elem.cpp
  instantiate/data.cpp
  instantiate/export.cpp
  instantiate/tag.cpp
  instantiate/module.cpp
  component/component_executor.cpp
  component/component_task.cpp
  component/component_module.cpp
  component/component_import.cpp
  component/component_export.cpp
  component/component_alias.cpp
  component/component_type.cpp
  component/component_instance.cpp
  component/component_start.cpp
  component/component_value.cpp
  component/component_canon.cpp
  component/component_canon_layout.cpp
  component/component_canon_loadstore.cpp
  component/component_canon_string.cpp
  component/component_canon_liftlower.cpp
  component/component_canon_handle.cpp
  component/component_canon_lower.cpp
  component/component_canon_resource.cpp
  component/component_canon_async.cpp
  component/component_host.cpp
  engine/proxy.cpp
  engine/controlInstr.cpp
  engine/tableInstr.cpp
  engine/threadInstr.cpp
  engine/memoryInstr.cpp
  engine/variableInstr.cpp
  engine/refInstr.cpp
  engine/reg_compiler.cpp
  engine/reg_engine.cpp
  engine/engine.cpp
  helper.cpp
  executor.cpp
  coredump.cpp
  restore.cpp
)

# Wasm rounds a float multiply and an add separately, so a handler must not
# contract them. GCC does not implement the FP_CONTRACT pragma of the file.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(engine/reg_engine.cpp
    PROPERTIES COMPILE_OPTIONS -ffp-contract=off
  )
endif()

target_link_libraries(wasmedgeExecutor
  PUBLIC
  wasmedgeCommon
  wasmedgeSystem
  wasmedgeLoader
)
