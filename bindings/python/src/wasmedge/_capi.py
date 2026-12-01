# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Private WasmEdge 0.18.1 C API loader and command declarations."""

import ctypes as ct
import os
import operator
import platform
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Self


WASI_HOST_REGISTRATION = 0
TERMINATED = 1
_INTERRUPTED = 0x07
_PENDING_EXCEPTION = 0x041A
_USER_ERROR_CATEGORY = 1


class WasmEdgeError(RuntimeError):
    """A runtime or plugin failure, with native error details when available."""

    def __init__(
        self,
        operation: str,
        message: str,
        *,
        category: int | None = None,
        code: int | None = None,
    ) -> None:
        self.operation = operation
        self.category = category
        self.code = code
        self.message = message
        super().__init__(f"{operation}: {message}")


class _ExecutionInterrupted(WasmEdgeError):
    """The native executor consumed an interruption request."""


def unsigned(value, bits: int) -> int:
    number = operator.index(value)
    if not 0 <= number < 1 << bits:
        raise OverflowError(f"{number} is outside the unsigned {bits}-bit range")
    return number


class HostTermination(Exception):
    """Raise from a host function to terminate the current guest execution normally."""


class HostError(WasmEdgeError):
    """Raise from a host function to report an error to the native caller."""

    def __init__(self, code: int, message: str = "host function failed") -> None:
        self._initialize(code, message, _USER_ERROR_CATEGORY)

    def _initialize(self, code: int, message: str, category: int) -> None:
        self._native_category = category
        super().__init__("host callback", message, category=category, code=code)

    @classmethod
    def from_wasm(cls, code: int, message: str = "host function failed") -> Self:
        """Report a failure code defined by the bundled WasmEdge runtime."""
        error = cls.__new__(cls)
        error._initialize(code, message, 0)
        return error

    @property
    def code(self) -> int:
        return self._error_code

    @code.setter
    def code(self, value: int) -> None:
        code = unsigned(value, 24)
        if self._native_category == 0 and (
            code in (0, TERMINATED, _PENDING_EXCEPTION)
            or not get_runtime().describe(Result(code))
        ):
            raise ValueError(f"{code:#x} cannot be reported as a WasmEdge host failure")
        self._error_code = code


class String(ct.Structure):
    _fields_ = [("length", ct.c_uint32), ("buf", ct.POINTER(ct.c_char))]

    @classmethod
    def wrap(cls, value: bytes):
        return cls(len(value), ct.create_string_buffer(value))


class Result(ct.Structure):
    _fields_ = [("code", ct.c_uint32)]


@dataclass(frozen=True, slots=True)
class ResultCode:
    """Inspect the status of a native result using the release's error catalog."""

    code: int
    category: int = field(default=0, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "code", unsigned(self.code, 24))
        category = operator.index(self.category)
        if category not in (0, _USER_ERROR_CATEGORY):
            raise ValueError("expected a WASM or user error category")
        object.__setattr__(self, "category", category)

    def __bool__(self) -> bool:
        runtime = get_runtime()
        return runtime.result_ok(runtime.result_gen(self.category, self.code))

    @property
    def message(self) -> str | None:
        """Native message, or None for an unassigned WASM code."""
        runtime = get_runtime()
        message = runtime.describe(runtime.result_gen(self.category, self.code))
        return message.decode("utf-8") if message is not None else None

    def __str__(self) -> str:
        return self.message or f"WasmEdge result {self.category}/{self.code:#x}"


class Runtime:
    def __init__(self) -> None:
        self.plugin: Path | None = None
        self.root = Path(__file__).resolve().parent / "_native"
        library = (
            "libwasmedge.0.dylib" if sys.platform == "darwin" else "libwasmedge.so.0"
        )
        path = self.root / "lib" / library
        try:
            mode = ct.RTLD_GLOBAL if sys.platform == "linux" else ct.DEFAULT_MODE
            self.lib = ct.CDLL(str(path), mode=mode)
        except OSError as exc:
            raise WasmEdgeError("load runtime", str(exc)) from exc

        declare = self.declare
        string = ct.c_char_p
        strings = ct.POINTER(string)
        ptr = ct.c_void_p
        u32 = ct.c_uint32
        i32 = ct.c_int32
        self.configure_create = declare("ConfigureCreate", ptr)
        self.configure_delete = declare("ConfigureDelete", None, ptr)
        self.enable_host = declare("ConfigureAddHostRegistration", None, ptr, ct.c_int)
        self.vm_create = declare("VMCreate", ptr, ptr, ptr)
        self.vm_delete = declare("VMDelete", None, ptr)
        self.import_module = declare("VMGetImportModuleContext", ptr, ptr, ct.c_int)
        wasi_args = (strings, u32, strings, u32, strings, u32, i32, i32, i32)
        self.create_wasi = declare("ModuleInstanceCreateWASIWithFds", ptr, *wasi_args)
        self.init_wasi = declare("ModuleInstanceInitWASIWithFds", None, ptr, *wasi_args)
        self.native_fd = declare(
            "ModuleInstanceWASIGetNativeHandler", u32, ptr, i32, ct.POINTER(ct.c_uint64)
        )
        self.exit_code = declare("ModuleInstanceWASIGetExitCode", u32, ptr)
        self.loader_create = declare("LoaderCreate", ptr, ptr)
        self.loader_delete = declare("LoaderDelete", None, ptr)
        self.parse_file = declare(
            "LoaderParseFromFile", Result, ptr, ct.POINTER(ptr), string
        )
        self.ast_delete = declare("ASTModuleDelete", None, ptr)
        self.import_count = declare("ASTModuleListImportsLength", u32, ptr)
        self.imports = declare("ASTModuleListImports", u32, ptr, ct.POINTER(ptr), u32)
        self.import_name = declare("ImportTypeGetModuleName", String, ptr)
        self.load = declare("VMLoadWasmFromASTModule", Result, ptr, ptr)
        self.validate = declare("VMValidate", Result, ptr)
        self.instantiate = declare("VMInstantiate", Result, ptr)
        self.signature = declare("VMGetFunctionType", ptr, ptr, String)
        self.arity = declare("FunctionTypeGetParametersLength", u32, ptr)
        self.results = declare("FunctionTypeGetReturnsLength", u32, ptr)
        self.execute = declare("VMExecute", Result, ptr, String, ptr, u32, ptr, u32)
        self.result_ok = declare("ResultOK", ct.c_bool, Result)
        self.result_gen = declare("ResultGen", Result, ct.c_int, u32)
        self.category = declare("ResultGetCategory", ct.c_int, Result)
        self.code = declare("ResultGetCode", u32, Result)
        self.describe = declare("ResultGetMessage", string, Result)
        self.plugin_load = declare("PluginLoadFromPath", None, string)
        self.plugin_find = declare("PluginFind", ptr, String)
        self.plugin_create_module = declare("PluginCreateModule", ptr, ptr, String)
        self.set_preloads = declare("PluginInitWASINN", None, strings, u32)

    def declare(self, name, restype, *argtypes):
        function = getattr(self.lib, f"WasmEdge_{name}")
        function.restype = restype
        function.argtypes = argtypes
        return function

    def check(self, operation: str, result: Result) -> None:
        if not self.result_ok(result):
            error = (
                _ExecutionInterrupted if result.code == _INTERRUPTED else WasmEdgeError
            )
            raise error(
                operation,
                self.describe(result).decode("utf-8", "replace"),
                code=self.code(result),
                category=self.category(result),
            )

    @contextmanager
    def parsed_module(self, path: Path, config=None):
        encoded = os.fsencode(path)
        if b"\0" in encoded:
            raise ValueError("module path cannot contain a NUL byte")
        loader = self.loader_create(config)
        if not loader:
            raise WasmEdgeError("create loader", "native allocation failed")
        module = ct.c_void_p()
        try:
            self.check("load", self.parse_file(loader, ct.byref(module), encoded))
            yield module
        finally:
            self.ast_delete(module)
            self.loader_delete(loader)

    def import_modules(self, module) -> set[str]:
        items = (ct.c_void_p * self.import_count(module))()
        self.imports(module, items, len(items))
        names = set()
        for item in items:
            name = self.import_name(item)
            names.add(ct.string_at(name.buf, name.length).decode("utf-8"))
        return names

    def needs_nn(self, module) -> bool:
        return "wasi_ephemeral_nn" in self.import_modules(module)

    def select_plugin(self, cuda: bool) -> None:
        root = self.root
        if cuda:
            spec = find_spec("wasmedge_ggml_cuda")
            if spec is None or not spec.submodule_search_locations:
                raise WasmEdgeError("load CUDA plugin", "install the SDK's cuda extra")
            root = Path(next(iter(spec.submodule_search_locations))) / "_native"
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        path = root / "plugin" / f"libwasmedgePluginWasiNN{suffix}"
        if self.plugin == path:
            return
        if sys.platform == "linux" and platform.machine() == "x86_64":
            try:
                with open(
                    "/proc/cpuinfo", encoding="ascii", errors="replace"
                ) as cpuinfo:
                    flags = [
                        line.split(":", 1)[1].split()
                        for line in cpuinfo
                        if line.partition(":")[0].strip() == "flags"
                    ]
            except OSError as exc:
                raise WasmEdgeError(
                    "load plugin", "could not check for CPU feature BMI2"
                ) from exc
            if not flags or not all("bmi2" in features for features in flags):
                raise WasmEdgeError(
                    "load plugin", "the packaged GGML backend requires x86 BMI2"
                )
        if self.plugin is not None:
            raise WasmEdgeError(
                "load plugin",
                "a different WASI-NN plugin is already active. Use a fresh process",
            )
        name = String.wrap(b"wasi_nn")
        if self.plugin_find(name):
            raise WasmEdgeError(
                "load plugin", "another embedder has already registered wasi_nn"
            )
        if not path.is_file():
            raise WasmEdgeError("load plugin", f"packaged plugin missing: {path}")
        self.plugin_load(os.fsencode(path))
        if not self.plugin_find(name):
            raise WasmEdgeError(
                "load plugin", f"cannot load {path}. Check its native dependencies"
            )
        self.plugin = path


_creation_lock = Lock()
_runtime: Runtime | None = None


def get_runtime() -> Runtime:
    global _runtime
    with _creation_lock:
        if _runtime is None:
            _runtime = Runtime()
        return _runtime


@contextmanager
def _plugin_preloads(runtime: Runtime, preloads, use_nn: bool, cuda: bool):
    with _creation_lock:
        if use_nn:
            runtime.select_plugin(cuda)
        if runtime.plugin is None:
            yield
            return
        try:
            runtime.set_preloads(preloads, len(preloads))
            yield
        finally:
            runtime.set_preloads((ct.c_char_p * 0)(), 0)


def new_vm(
    runtime: Runtime,
    preloads,
    use_nn: bool,
    cuda: bool,
    config=None,
    *,
    wasi=True,
    store=None,
) -> int:
    with ExitStack() as resources:
        if config is None:
            config = runtime.configure_create()
            if not config:
                raise WasmEdgeError("create configuration", "native allocation failed")
            resources.callback(runtime.configure_delete, config)
        if wasi:
            runtime.enable_host(config, WASI_HOST_REGISTRATION)
        with _plugin_preloads(runtime, preloads, use_nn, cuda):
            vm = runtime.vm_create(config, store)
        if not vm:
            raise WasmEdgeError("create VM", "native allocation failed")
        return vm


def new_wasi_nn(runtime: Runtime, preloads, cuda: bool) -> int:
    with _plugin_preloads(runtime, preloads, True, cuda):
        name = String.wrap(b"wasi_nn")
        plugin = runtime.plugin_find(name)
        module = runtime.plugin_create_module(plugin, name)
        if not module:
            raise WasmEdgeError("create WASI-NN module", "plugin module unavailable")
        return module
