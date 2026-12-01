# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""GGML model preload configuration for a WASI-NN host module."""

import os
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ._wasi import PathLike, _strings


_Accelerator = Literal["cpu", "metal", "cuda"]


@dataclass(frozen=True, slots=True)
class Model:
    """A host GGUF file registered under the guest's WASI-NN model alias."""

    alias: str
    path: PathLike
    backend: Literal["ggml"] = "ggml"


def _preloads(models: Sequence[Model], accelerator: _Accelerator):
    if accelerator not in ("cpu", "metal", "cuda"):
        raise ValueError(f"unknown accelerator: {accelerator}")
    if accelerator == "metal" and sys.platform != "darwin":
        raise ValueError("the Metal plugin requires macOS")
    if accelerator == "cuda" and (
        sys.platform != "linux" or platform.machine() != "x86_64"
    ):
        raise ValueError("the packaged CUDA plugin requires Linux x86_64")
    device = b"cpu" if accelerator == "cpu" else b"gpu"
    aliases = set()
    values = []
    for model in models:
        if model.backend != "ggml":
            raise ValueError(f"unsupported model backend: {model.backend}")
        if not model.alias or ":" in model.alias or model.alias in aliases:
            raise ValueError(f"invalid or duplicate model alias: {model.alias!r}")
        aliases.add(model.alias)
        path = Path(model.path).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"expected a regular GGUF model file: {path}")
        with path.open("rb"):
            pass
        encoded_path = os.fsencode(path)
        sections = encoded_path.split(b":")
        if not sections[-1] or sections[-1] in sections[:-1]:
            raise ValueError(f"WasmEdge 0.18.1 cannot encode this model path: {path}")
        values.append(b":".join((model.alias.encode(), b"ggml", device, encoded_path)))
    return _strings(values)
