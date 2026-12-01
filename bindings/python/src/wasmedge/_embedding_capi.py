# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""C declarations used by the core embedding API."""

import ctypes as ct
from functools import lru_cache

from ._capi import Result, String


class Bytes(ct.Structure):
    _fields_ = [("length", ct.c_uint32), ("buf", ct.POINTER(ct.c_uint8))]

    @classmethod
    def wrap(cls, data: bytes | bytearray | memoryview):
        with memoryview(data) as view:
            if view.nbytes > 0xFFFFFFFF:
                raise OverflowError("WebAssembly buffer exceeds uint32 length")
            contents = view.tobytes()
        return cls(
            len(contents), ct.cast(ct.c_char_p(contents), ct.POINTER(ct.c_uint8))
        )


KINDS = ("function", "table", "memory", "global", "tag")


@lru_cache(maxsize=1)
def embedding_api(runtime):
    return EmbeddingAPI(runtime)


class EmbeddingAPI:
    def __init__(self, runtime):
        ptr = ct.c_void_p
        out = ct.POINTER(ptr)
        u32 = ct.c_uint32

        declare = runtime.declare

        self.parse_bytes = declare("LoaderParseFromBytes", Result, ptr, out, Bytes)
        self.serialize = declare(
            "LoaderSerializeASTModule", Result, ptr, ptr, ct.POINTER(Bytes)
        )
        self.bytes_delete = declare("BytesDelete", None, Bytes)
        self.store_create = declare("StoreCreate", ptr)
        self.store_delete = declare("StoreDelete", None, ptr)
        self.executor_create = declare("ExecutorCreate", ptr, ptr, ptr)
        self.executor_delete = declare("ExecutorDelete", None, ptr)
        self.invoke_void = declare(
            "ExecutorInvoke", Result, ptr, ptr, ptr, u32, ptr, u32
        )
        self.validator_create = declare("ValidatorCreate", ptr, ptr)
        self.validator_delete = declare("ValidatorDelete", None, ptr)
        self.validate = declare("ValidatorValidate", Result, ptr, ptr)
        self.instantiate = declare("ExecutorInstantiate", Result, ptr, out, ptr, ptr)
        self.register = declare("ExecutorRegister", Result, ptr, out, ptr, ptr, String)
        self.register_host = declare(
            "ExecutorRegisterImportWithAlias", Result, ptr, ptr, ptr, String
        )
        self.module_name = declare("ModuleInstanceGetModuleName", String, ptr)
        self.frame_executor = declare("CallingFrameGetExecutor", ptr, ptr)
        self.frame_module = declare("CallingFrameGetModuleInstance", ptr, ptr)
        self.module_create = declare("ModuleInstanceCreate", ptr, String)
        self.module_delete = declare("ModuleInstanceDelete", None, ptr)
        self.function_type = declare("FunctionInstanceGetFunctionType", ptr, ptr)
        self.host_exports = {}
        for kind in ("Function", "Memory", "Global", "Table"):
            self.host_exports[kind] = (
                declare("ModuleInstanceFind" + kind, ptr, ptr, String),
                declare("ModuleInstanceAdd" + kind, Result, ptr, String, ptr),
                declare(kind + "InstanceDelete", None, ptr),
            )
        self.find_function = self.host_exports["Function"][0]
        self.import_module_name = runtime.import_name
        self.module_descriptors = {}
        for role in ("Import", "Export"):
            prefix = "ASTModuleList" + role + "s"
            properties = role + "TypeGet"
            self.module_descriptors[role] = (
                declare(prefix + "Length", u32, ptr),
                declare(prefix, u32, ptr, out, u32),
                declare(properties + "ExternalName", String, ptr),
                declare(properties + "ExternalType", ct.c_int, ptr),
                {
                    kind: declare(properties + kind.title() + "Type", ptr, ptr, ptr)
                    for kind in KINDS
                },
            )
        self.export_function_type = self.module_descriptors["Export"][4]["function"]
        self.instance_names = []
        for kind in KINDS:
            prefix = "ModuleInstanceList" + kind.title()
            self.instance_names.append(
                (
                    declare(prefix + "Length", u32, ptr),
                    declare(prefix, u32, ptr, ct.POINTER(String), u32),
                )
            )

    def export_descriptors(self, module):
        count, listing, get_name, _, _ = self.module_descriptors["Export"]
        items = (ct.c_void_p * count(module))()
        listing(module, items, len(items))
        exports = {}
        for item in items:
            name = get_name(item)
            exports[ct.string_at(name.buf, name.length).decode("utf-8")] = item
        return exports
