# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Record the host, the builds and the options of a benchmark run."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "environment.json"
CACHE = re.compile(
    r"(CMAKE_(?:BUILD_TYPE|C_COMPILER|CXX_COMPILER|C_FLAGS\w*|CXX_FLAGS\w*"
    r"|GENERATOR|HOME_DIRECTORY|INTERPROCEDURAL_OPTIMIZATION|OSX_\w+)"
    r"|LLVM_DIR|LLD_DIR|WASMEDGE_\w+):\w+=(.*)"
)
VARIABLES = re.compile(r"CC|CXX|DYLD_\w+|LD_LIBRARY_PATH|LD_PRELOAD|WASMEDGE_\w+")
SOURCES = ("CMakeLists.txt", "cmake", "include", "lib", "thirdparty")
COMMANDS = []


def capture(*command, cwd=None, strip=True):
    """Returns the output of a command. Returns None if the command fails."""
    try:
        text = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return text.strip() if strip else text


def read(file):
    try:
        return Path(file).read_text(encoding="utf-8")
    except OSError:
        return None


def field(file, pattern):
    """Returns the first group of a pattern in a file. Returns None without a match."""
    match = re.search(pattern, read(file) or "", re.M)
    return match[1] if match else None


def sysctl(name):
    return capture("sysctl", "-n", name)


def digest(file):
    value = hashlib.sha256()
    with open(file, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds")


def note(command, env=None):
    """Records a child command and its changed variables once. Returns the command."""
    changed = {k: v for k, v in (env or {}).items() if os.environ.get(k) != v}
    entry = {"argv": [str(x) for x in command], "environment": changed}
    if entry not in COMMANDS:
        COMMANDS.append(entry)
    return command


def host():
    record = {
        "platform": platform.platform(),
        "kernel": platform.version(),
        "machine": platform.machine(),
        "logical_cores": os.cpu_count(),
    }
    if sys.platform == "darwin":
        source = re.search(r"'(.*)'", capture("pmset", "-g", "batt") or "")
        modes = re.findall(
            r"^\s*(\w*powermode)\s+(\d+)", capture("pmset", "-g") or "", re.M
        )
        record.update(
            model=sysctl("hw.model"),
            cpu=sysctl("machdep.cpu.brand_string"),
            memory_bytes=int(sysctl("hw.memsize") or 0),
            core_types={
                sysctl(f"hw.perflevel{i}.name"): int(
                    sysctl(f"hw.perflevel{i}.physicalcpu") or 0
                )
                for i in range(int(sysctl("hw.nperflevels") or 0))
            },
            os_build=capture("sw_vers", "-buildVersion"),
            power_source=source[1] if source else None,
            power_modes={name: int(value) for name, value in modes},
        )
    elif sys.platform.startswith("linux"):
        cpu = "/sys/devices/system/cpu"
        record.update(
            cpu=field("/proc/cpuinfo", r"^(?:model name|Model)\s*:\s*(.+)$"),
            memory_bytes=1024 * int(field("/proc/meminfo", r"^MemTotal:\s*(\d+)") or 0),
            os=field("/etc/os-release", r'^PRETTY_NAME="?([^"\n]*)'),
            usable_cores=len(os.sched_getaffinity(0)),
            governor=(read(f"{cpu}/cpu0/cpufreq/scaling_governor") or "").strip(),
            no_turbo=(read(f"{cpu}/intel_pstate/no_turbo") or "").strip(),
            boost=(read(f"{cpu}/cpufreq/boost") or "").strip(),
        )
    return record


def state():
    """Returns the load and, on macOS, the thermal limits at this moment."""
    record = {"load_average": [round(x, 2) for x in os.getloadavg()]}
    if sys.platform == "darwin":
        record["thermal"] = (capture("pmset", "-g", "therm") or "").splitlines()
    return record


def program(name):
    """Returns the path and the version line of a program."""
    file = shutil.which(name)
    version = capture(file, "--version") if file else None
    return {"path": file, "version": version.splitlines()[0] if version else None}


def tree(source):
    """Returns the revision and the local changes of a git work tree, or {}."""
    revision = capture("git", "rev-parse", "HEAD", cwd=source)
    if not revision:
        return {}
    changes = capture("git", "status", "--porcelain", cwd=source, strip=False)
    return {"revision": revision, "changes": (changes or "").splitlines()}


def newer(source, library):
    """Returns the tracked sources that changed after the library was linked."""
    files = capture("git", "ls-files", "-z", *SOURCES, cwd=source) or ""
    limit = library.stat().st_mtime
    paths = (Path(source, name) for name in files.split("\0") if name)
    return sorted(str(p) for p in paths if p.is_file() and p.stat().st_mtime > limit)


def describe(label, build, revision, output):
    """Returns the settings, the library and the source revision of a build."""
    darwin = sys.platform == "darwin"
    library = (
        build / "lib/api" / f"libwasmedge.{'dylib' if darwin else 'so'}"
    ).resolve()
    cache = dict(
        match.groups()
        for line in (read(build / "CMakeCache.txt") or "").splitlines()
        if (match := CACHE.fullmatch(line))
    )
    compilers = sorted(
        build.glob("CMakeFiles/*/CMakeCXXCompiler.cmake"),
        key=lambda file: file.stat().st_mtime,
    )
    compiler = re.findall(
        r'^set\(CMAKE_CXX_COMPILER_(?:ID|VERSION) "(.*)"\)',
        (read(compilers[-1]) if compilers else None) or "",
        re.M,
    )
    links = capture("otool", "-L", library) if darwin else capture("ldd", library)
    links = [
        re.sub(r" \(0x[0-9a-f]+\)$", "", line.strip())
        for line in (links or "").splitlines()[darwin:]
    ]
    llvm = re.search(r"/\S*libLLVM\S*", "\n".join(links))
    llvm = Path(llvm[0]).resolve() if llvm else None
    record = {
        "directory": str(build),
        "version": field(
            build / "include/api/wasmedge/version.h",
            r'^#define WASMEDGE_VERSION "(.*)"',
        ),
        "library": {
            "file": str(library),
            "sha256": digest(library),
            "modified": stamp(library.stat().st_mtime),
        },
        "llvm": {"file": str(llvm), "sha256": digest(llvm)} if llvm else None,
        "compiler": " ".join(compiler),
        "links": links,
        "cmake": cache,
    }
    patch = output / f"{label}.diff"
    patch.unlink(missing_ok=True)
    source = cache.get("CMAKE_HOME_DIRECTORY")
    if revision:
        commit = f"{revision}^{{commit}}"
        full = capture("git", "rev-parse", "--verify", "--quiet", commit, cwd=HERE)
        record["source"] = {"revision": full or revision, "from": "option"}
    elif source and (found := tree(source)):
        if stale := newer(source, library):
            raise SystemExit(
                f"{label}: {library} is older than its sources ({len(stale)} files, "
                f"for example {stale[0]}). Rebuild, or pass --{label}-revision."
            )
        diff = capture("git", "diff", "--binary", "HEAD", cwd=source, strip=False)
        if diff:
            patch.write_text(diff, encoding="utf-8")
            found["diff"] = patch.name
        record["source"] = {**found, "from": source}
    else:
        print(f"{label}: unknown revision, pass --{label}-revision", file=sys.stderr)
        record["source"] = None
    return record


def write(output, record):
    with (output / NAME).open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")


def start(output, options, builds, revisions, programs):
    """Writes the record of a run before the first measurement. Returns the record."""
    record = {
        "command": sys.argv,
        "directory": os.getcwd(),
        "options": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in options.items()
        },
        "started": stamp(time.time()),
        "state": {"start": state()},
        "python": platform.python_version(),
        "host": host(),
        "variables": {
            key: value
            for key, value in sorted(os.environ.items())
            if VARIABLES.fullmatch(key)
        },
        "programs": {name: program(name) for name in programs},
        "scripts": {
            **tree(HERE),
            "files": {
                file.name: digest(file)
                for file in sorted(HERE.iterdir())
                if file.is_file()
            },
        },
        "builds": {
            label: describe(label, build, revisions.get(label), output)
            for label, build in builds.items()
        },
    }
    write(output, record)
    return record


def finish(output, record):
    """Adds the end state, the child commands and the output hashes to the record."""
    record["finished"] = stamp(time.time())
    record["state"]["finish"] = state()
    record["commands"] = COMMANDS
    record["outputs"] = {
        file.name: digest(file)
        for file in sorted(output.iterdir())
        if file.is_file() and file.name != NAME
    }
    write(output, record)
