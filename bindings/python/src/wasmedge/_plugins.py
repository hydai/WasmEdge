# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Version information and process-wide native plugin discovery."""

import ctypes as ct
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from ._capi import String, WasmEdgeError, _creation_lock, get_runtime
from ._logging import native_activity


@dataclass(frozen=True, slots=True)
class RuntimeVersion:
    major: int
    minor: int
    patch: int
    string: str


@cache
def runtime_version() -> RuntimeVersion:
    declare = get_runtime().declare
    return RuntimeVersion(
        *(
            declare("VersionGet" + suffix, ct.c_uint32)()
            for suffix in ("Major", "Minor", "Patch")
        ),
        declare("VersionGet", ct.c_char_p)().decode("utf-8"),
    )


@dataclass(frozen=True, slots=True)
class Plugin:
    name: str
    modules: tuple[str, ...]


@cache
def _api(runtime):
    ptr, u32 = ct.c_void_p, ct.c_uint32
    declare = runtime.declare
    return (
        declare("PluginListPluginsLength", u32),
        declare("PluginListPlugins", u32, ct.POINTER(String), u32),
        declare("PluginListModuleLength", u32, ptr),
        declare("PluginListModule", u32, ptr, ct.POINTER(String), u32),
        declare("PluginLoadWithDefaultPaths", None),
    )


def _names(count, listing, *args) -> tuple[str, ...]:
    items = (String * count(*args))()
    listing(*args, items, len(items))
    return tuple(ct.string_at(s.buf, s.length).decode() for s in items)


def _snapshot(runtime):
    count, listing, module_count, modules, _ = _api(runtime)
    result = []
    for name in sorted(_names(count, listing)):
        native = runtime.plugin_find(String.wrap(name.encode()))
        result.append(
            Plugin(name, tuple(sorted(_names(module_count, modules, native))))
        )
    return tuple(result)


def plugins() -> tuple[Plugin, ...]:
    """Return immutable descriptions of currently loaded plugins."""
    runtime = get_runtime()
    with native_activity(), _creation_lock:
        return _snapshot(runtime)


def load_plugins(path: str | os.PathLike[str] | None = None) -> tuple[Plugin, ...]:
    """Search the native default paths, or load a library/directory. Return new plugins."""
    runtime = get_runtime()
    source = None if path is None else Path(path).resolve(strict=True)
    with native_activity(), _creation_lock:
        before = {plugin.name for plugin in _snapshot(runtime)}
        if source is None:
            _api(runtime)[-1]()
        else:
            runtime.plugin_load(os.fsencode(source))
        return tuple(p for p in _snapshot(runtime) if p.name not in before)


def create_plugin_module(runtime, plugin: str, module: str):
    with _creation_lock:
        pointer = runtime.plugin_find(String.wrap(plugin.encode()))
        if not pointer:
            raise KeyError(plugin)
        if module not in _names(_api(runtime)[2], _api(runtime)[3], pointer):
            raise KeyError(module)
        instance = runtime.plugin_create_module(pointer, String.wrap(module.encode()))
        if not instance:
            raise WasmEdgeError(
                "create plugin module", f"could not create {plugin}.{module}"
            )
        return instance
