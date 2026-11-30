"""Package the selected official release libraries in a platform wheel."""

import hashlib
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


RELEASE = "0.18.1"
RELEASE_URL = f"https://github.com/WasmEdge/WasmEdge/releases/download/{RELEASE}"
MAC_CORE = (
    f"WasmEdge-{RELEASE}-darwin_arm64.tar.gz",
    "32165a058abee03718f8fa3b7ffd64e5133443486f54a5b79221910fb1ae0628",
)
MAC_PLUGIN = (
    f"WasmEdge-plugin-wasi_nn-ggml-{RELEASE}-darwin_arm64.tar.gz",
    "c7e7c908dd015f4f50b61938c953446f806594d9f295b175575711708c299291",
)
LINUX_CORE = (
    f"WasmEdge-{RELEASE}-manylinux_2_28_x86_64.tar.gz",
    "ec97ccfc172a1fbb2116e9dd00ca12d41f9f9ad3d7b1c89a63b8477703fa67c9",
)
LINUX_PLUGIN = (
    f"WasmEdge-plugin-wasi_nn-ggml-noavx-{RELEASE}-ubuntu20.04_x86_64.tar.gz",
    "a8bc8a285a2b3cb5bffc10330fcf6498146e562a35c78f67c50804c5f2f79b6b",
)
CUDA_PLUGIN = (
    f"WasmEdge-plugin-wasi_nn-ggml-cuda-{RELEASE}-ubuntu20.04_x86_64.tar.gz",
    "d35bd0500703c006143536b334ecc34cfefa2f07e692a876525e19b83ba9bb9d",
)


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def get_archive(cache, asset):
    filename, digest = asset
    destination = cache / filename
    if destination.is_file():
        verify(destination, digest)
        return destination

    cache.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
        temporary = Path(file.name)
    try:
        with urllib.request.urlopen(f"{RELEASE_URL}/{filename}", timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        verify(temporary, digest)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def extract(cache, asset, name, destination):
    with tarfile.open(get_archive(cache, asset), "r|gz") as archive:
        for member in archive:
            if member.name == name and member.isfile():
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
                return
    raise ValueError(f"{name} missing from verified archive {asset[0]}")


class NativeWheelHook(BuildHookInterface):
    def initialize(self, version, build_data):
        cuda = self.metadata.core.name == "wasmedge-wasi-ggml-cuda"
        host = platform.system(), platform.machine()
        if host == ("Linux", "x86_64"):
            tag = "manylinux_2_31_x86_64"
        elif host == ("Darwin", "arm64") and not cuda:
            tag = "macosx_15_0_arm64"
        else:
            raise ValueError(f"No {self.metadata.core.name} wheel available for {host}")

        self.staging = tempfile.TemporaryDirectory(prefix="wasmedge-wheel-")
        native = Path(self.staging.name)
        cache = Path(os.environ.get("WASMEDGE_RELEASE_CACHE", native / "downloads"))
        package = "wasmedge_ggml_cuda" if cuda else "wasmedge"
        if host[0] == "Darwin":
            plugin_name = "libwasmedgePluginWasiNN.dylib"
            plugin = native / "plugin" / plugin_name
            core = native / "lib/libwasmedge.0.dylib"
            extract(cache, MAC_CORE, "lib/libwasmedge.0.1.1.dylib", core)
            extract(cache, MAC_PLUGIN, plugin_name, plugin)
            subprocess.run(
                [
                    "install_name_tool",
                    "-rpath",
                    "/Users/runner/work/wasi-nn-ggml-plugin/wasi-nn-ggml-plugin/build/lib/api",
                    "@loader_path/../lib",
                    str(plugin),
                ],
                check=True,
            )
            subprocess.run(["codesign", "--force", "--sign", "-", str(plugin)], check=True)
        else:
            plugin_name = "libwasmedgePluginWasiNN.so"
            plugin = native / "plugin" / plugin_name
            extract(cache, CUDA_PLUGIN if cuda else LINUX_PLUGIN, plugin_name, plugin)
            if cuda:
                rpath = "$ORIGIN/../../../nvidia/cuda_runtime/lib:$ORIGIN/../../../nvidia/cublas/lib"
            else:
                core = native / "lib/libwasmedge.so.0"
                extract(cache, LINUX_CORE, "lib64/libwasmedge.so.0.1.1", core)
                rpath = "$ORIGIN/../lib"
            subprocess.run(["patchelf", "--set-rpath", rpath, str(plugin)], check=True)

        include = build_data["force_include"]
        include[str(plugin)] = f"{package}/_native/plugin/{plugin.name}"
        if not cuda:
            include[str(core)] = f"{package}/_native/lib/{core.name}"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"

    def finalize(self, version, build_data, artifact_path):
        self.staging.cleanup()
