# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Compare two local WasmEdge builds using identical, checked Wasm inputs."""

import argparse
import csv
import os
import platform
import random
import subprocess
import sys
import time
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from environment import finish, note, start

HERE = Path(__file__).resolve().parent
ENGINES = ("interp", "jit", "lazy", "aot")
LEVELS = ("0", "1", "2", "3", "s", "z")
PROFILES = {
    "off": "",
    "stats": "it",
    "all": "igt",
    "gas": "g",
    "count": "i",
    "time": "t",
    "weighted": "gw",
}
MASK = (1 << 32) - 1


def rotate(x, n):
    return ((x << n) | (x >> (32 - n))) & MASK


def reference(iterations):
    branch = memory = indirect = host = 0
    words = [0] * 4096
    lanes = [1, 2, 3, 4]
    for n in range(iterations, 0, -1):
        branch = (branch * 1664525 + 1013904223) & MASK
        if branch >> 30 == 0:
            branch ^= n
        elif branch >> 30 == 1:
            branch = rotate(branch, 7)
        else:
            branch = (branch + (n if branch & 1 else -n)) & MASK

        index = (memory >> 2) & 4095
        memory = words[index] ^ rotate((memory + n) & MASK, 9)
        words[index] = memory

        x = (indirect + n) & MASK
        if indirect & 3 == 1:
            indirect = rotate(x, 13)
        elif indirect & 3 == 2:
            indirect = x ^ (x >> 16)
        else:
            indirect = (x * 1664525 + 1013904223) & MASK

        lanes = [((x * k) & MASK) ^ n for x, k in zip(lanes, (3, 5, 7, 11))]

    for n in range(iterations // 8, 0, -1):
        x = (host + n) & MASK
        host = (x ^ (x >> 13)) * 2654435761 & MASK
    values = []
    x = digest = 0
    for _ in range(256):
        x = (x * 1664525 + 1013904223) & MASK
        values.append(x)
    for x in sorted(values):
        digest = (digest * 31 + x) & MASK
    return {
        "sort": (len(values), digest),
        "branch": (iterations, branch),
        "memory": (iterations, memory),
        "indirect": (iterations, indirect),
        "simd": (iterations, sum(lanes) & MASK),
        "host": (iterations // 8, host),
    }


def sort_cases(sizes, seen):
    cases = {}
    for size in sizes:
        x = 0
        values = []
        for _ in range(size):
            x = (x * 1664525 + 1013904223) & MASK
            values.append(x)
        for pattern, data in (
            ("ascending", range(size)),
            ("reverse", reversed(range(size))),
            ("random", values),
            ("duplicates", [v >> 29 for v in values]),
        ):
            ordered = []
            shifts = comparisons = 0
            for value in data:
                pos = bisect_right(ordered, value)
                shifts += len(ordered) - pos
                comparisons += len(ordered) - pos + (pos != 0)
                ordered.insert(pos, value)
            digest = 0
            for value in ordered:
                digest = (digest * 31 + value) & MASK
            name = f"sort-{pattern}-{size}"
            cases[name] = (size, digest)
            seen[name, "instructions"] = 10 + 37 * size + 8 * comparisons + 12 * shifts
    return cases


def load_cases(iterations, seen, source):
    loads = (
        ("sum", "local.get $n i32.const 1 i32.sub i32.const 4 i32.mul i32.load", 6, 1),
        ("zero", "i32.const 0 i32.load", 2, iterations),
        (
            "byte",
            "local.get $n i32.const 1023 i32.and i32.load8_u",
            4,
            iterations // 1024,
        ),
        (
            "unaligned",
            "local.get $n i32.const 2047 i32.and i32.load i32.eqz i32.eqz",
            6,
            iterations // 2048,
        ),
    )
    suffixes = (
        ("plain", "", 0),
        ("store", "i32.const 65536 local.get $v i32.store", 3),
        ("branch", "local.get $v i32.const -1 i32.eq br_if $out", 4),
        ("twice", "local.get $v i32.const 0 i32.load i32.add local.set $v", 5),
    )
    cases = {}
    module = [r'(module (memory 2) (data (i32.const 0) "\01")']
    for kind, load, length, value in loads:
        for pattern, suffix, extra in suffixes:
            name = f"{kind}-{pattern}"
            result = value + (iterations if pattern == "twice" else 0)
            cases[name] = (iterations, result)
            seen[name, "instructions"] = 5 + (9 + length + extra) * iterations
            body = f"local.get $v {load} i32.add local.set $v"
            if suffix:
                body += f"\n        {suffix}"
            module.append(f"""  (func (export "{name}") (param $n i32) (result i32)
    (local $v i32)
    block $out
      loop $again
        {body}
        local.get $n i32.const 1 i32.sub local.tee $n br_if $again
      end
    end
    local.get $v)""")
    source.write_text("\n".join(module) + ")\n", encoding="utf-8")
    return cases


SHORT_LOOPS = {
    "skip": """(param $n i32) (param $k i32) (result i32)
    (local $j i32) (local $z i32) (local $t i32)
    local.get $n local.set $j
    loop $outer
      block $none
        local.get $k i32.eqz br_if $none
        i32.const 2 local.set $t
        loop $inner
          local.get $z i32.const 3 i32.mul local.get $j i32.add
          i32.const 5 i32.xor local.set $z
          local.get $t i32.const 1 i32.sub local.tee $t br_if $inner
        end
        local.get $z i32.const 7 i32.mul i32.const 1 i32.add
        i32.const 9 i32.xor local.set $z
      end
      local.get $z i32.const 1 i32.add local.set $z
      local.get $j i32.const 1 i32.sub local.tee $j br_if $outer
    end
    local.get $z""",
    "arms": """(param $n i32) (param $k i32) (result i32)
    (local $j i32) (local $z i32)
    local.get $n local.set $j
    loop $outer
      local.get $j i32.const 1 i32.and
      if
        local.get $z i32.const 3 i32.mul i32.const 1 i32.add
        i32.const 5 i32.xor i32.const 7 i32.mul i32.const 11 i32.add
        i32.const 2 i32.rotl local.set $z
      else
        local.get $z i32.const 5 i32.mul i32.const 3 i32.add
        i32.const 9 i32.xor i32.const 3 i32.mul i32.const 13 i32.add
        i32.const 3 i32.rotl local.set $z
      end
      local.get $z i32.const 1 i32.add local.set $z
      local.get $j i32.const 1 i32.sub local.tee $j br_if $outer
    end
    local.get $z""",
    "small-arms": """(param $n i32) (result i32) (local $j i32) (local $z i32)
    local.get $n local.set $j
    loop $outer
      local.get $j i32.const 17 i32.eq
      if
        local.get $j i32.const 2 i32.mul local.set $z
      else
        local.get $z i32.const 1 i32.add local.set $z
      end
      local.get $j i32.const 1 i32.sub local.tee $j br_if $outer
    end
    local.get $z""",
    "small-take": """(param $n i32) (result i32) (local $j i32) (local $z i32)
    local.get $n local.set $j
    loop $outer
      i32.const 2 local.set $z
      loop $inner
        local.get $z i32.const 1 i32.sub local.tee $z br_if $inner
      end
      local.get $j i32.const 1 i32.sub local.tee $j br_if $outer
    end
    local.get $n""",
    "early": """(param $n i32) (result i32) (local $z i32)
    block $out
      loop $again
        local.get $n br_if $out
        local.get $n i32.const 7 i32.add local.set $z
        local.get $z i32.const 1 i32.sub local.tee $z br_if $again
      end
    end
    local.get $n""",
    "exit": f"""(param $n i32) (result i32) (local $z i32)
    block $out
      loop $again
        local.get $n br_if $out
        {"local.get $z i32.const 3 i32.mul local.set $z " * 12}
        br $again
      end
    end
    local.get $n""",
    "split": """(param $n i32) (result i32)
    local.get $n i32.const 1 i32.eq
    if (result i32)
      local.get $n i32.const 0 i32.add
    else
      i32.const 4
    end""",
    "straight": f"""(param $n i32) (result i32)
    local.get $n {"i32.const 1 i32.mul " * 22}""",
}


def short_model(shape, count):
    z = 0
    for j in range(count, 0, -1):
        if shape == "take":
            for _ in range(2):
                z = ((z * 3 + j) & MASK) ^ 5
            z = ((z * 7 + 1) & MASK) ^ 9
        elif shape == "arms" and j & 1:
            z = rotate(((((z * 3 + 1) & MASK) ^ 5) * 7 + 11) & MASK, 2)
        elif shape == "arms":
            z = rotate(((((z * 5 + 3) & MASK) ^ 9) * 3 + 13) & MASK, 3)
        z = (z + 1) & MASK
    return z


def short_cases(iterations, source):
    shapes = (
        ("skip", "skip", " i32.const 0", (1, 2, 16)),
        ("take", "skip", " i32.const 1", (1, 2, 16)),
        ("arms", "arms", " i32.const 0", (1, 2, 16)),
        ("small-arms", "small-arms", "", (1, 2, 16)),
        ("small-take", "small-take", "", (1, 2, 16)),
        ("early", "early", "", (1,)),
        ("exit", "exit", "", (1,)),
        ("split", "split", "", (1,)),
        ("straight", "straight", "", (1,)),
    )
    cases = {}
    module = ["(module"]
    for shape, callee, extra, counts in shapes:
        for count in counts:
            name = f"{shape}-{count}" if len(counts) > 1 else shape
            cases[name] = (iterations, short_model(shape, count) * iterations & MASK)
            module.append(f"""  (func $c-{name} {SHORT_LOOPS[callee]})
  (func (export "{name}") (param $i i32) (result i32) (local $out i32)
    loop $next
      local.get $out i32.const {count}{extra} call $c-{name}
      i32.add local.set $out
      local.get $i i32.const 1 i32.sub local.tee $i br_if $next
    end
    local.get $out)""")
    source.write_text("\n".join(module) + ")\n", encoding="utf-8")
    return cases


def workload_args(cases, engine, flags):
    for name, (iterations, expected) in cases.items():
        repeats = 1
        if engine != "interp" and name != "host":
            repeats = 8 if "g" in flags else 32
            if name.startswith("sort-") and not name.startswith("sort-ascending-"):
                repeats = max(1, repeats * 256**2 // max(256, iterations) ** 2)
        yield from (name, str(iterations), str(expected), str(repeats))


def compile_benchmark(build, target, compiler, source, flags):
    lib = build / "lib/api"
    suffix = "dylib" if sys.platform == "darwin" else "so"
    if not (lib / f"libwasmedge.{suffix}").is_file():
        raise FileNotFoundError(f"Missing shared WasmEdge library under {lib}")
    subprocess.run(
        note(
            [
                compiler,
                "-O2",
                "-Wall",
                "-Wextra",
                *flags,
                "-I",
                build / "include/api",
                HERE / source,
                "-L",
                lib,
                "-lwasmedge",
                "-o",
                target,
            ]
        ),
        check=True,
    )
    key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    return {
        **os.environ,
        key: os.pathsep.join(filter(None, [str(lib), os.getenv(key)])),
    }


def compile_runner(build, target, snapshot=False, workers=None, shared=False):
    flags = ["-std=c11"]
    if snapshot:
        flags.append("-DCHECK_SNAPSHOT")
    if workers:
        flags.extend(
            [f"-DBENCH_WORKERS={workers}", f"-DBENCH_SHARED={int(shared)}", "-pthread"]
        )
    return compile_benchmark(
        build, target, os.environ.get("CC", "cc"), "runner.c", flags
    )


def compile_aot(build, env, wasm, output, flags, level):
    switches = {
        "i": "--enable-instruction-count",
        "g": "--enable-gas-measuring",
        "t": "--enable-time-measuring",
    }
    command = [
        build / "tools/wasmedge/wasmedgec",
        "--optimize",
        level,
        *(opt for k, opt in switches.items() if k in flags),
        wasm,
        output,
    ]
    note(command, env)
    start = time.monotonic_ns()
    result = subprocess.run(
        command, check=False, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    elapsed = time.monotonic_ns() - start
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        result.check_returncode()
    return elapsed, output.stat().st_size


def check_counters(seen, name, flags, iterations, count, cost):
    if bool(count) != ("i" in flags) or bool(cost) != ("g" in flags):
        raise ValueError(f"Unexpected counters for {name} ({flags}): {count}, {cost}")
    units = cost - (13 * iterations if name == "host" else 0)
    checks = {"instructions": count} if count else {}
    if "w" in flags:
        checks["weighted"] = cost
    elif "g" in flags:
        checks["unit"] = units
    for key, value in checks.items():
        metric = "instructions" if key == "unit" else key
        expected = seen.setdefault((name, metric), value)
        if expected != value:
            raise ValueError(f"{name} {key} ({flags}): {value}, expected {expected}")


def run(build, env, runner, wasm, engine, profile, samples, cases, seen, tight, level):
    flags = PROFILES[profile]
    if engine == "aot":
        output = runner.with_suffix(f".{profile}.wasm")
        duration, size = compile_aot(build, env, wasm, output, flags, level)
        yield "compile_ns", "", 0, 1, duration, "", ""
        yield "aot_bytes", "", 0, 1, size, "", ""
        wasm = output
    command = [
        runner,
        wasm,
        engine,
        level,
        flags + ("b" if tight and "g" in flags else ""),
        str(samples),
        *workload_args(cases, engine, flags),
    ]
    lines = subprocess.check_output(note(command, env), env=env, text=True).splitlines()
    created, setup = map(int, lines[0].split())
    yield "create_ns", "", 0, 1, created, "", ""
    yield "setup_ns", "", 0, 1, setup, "", ""
    if len(lines) != 1 + len(cases) * (samples + 1):
        raise ValueError(f"Incomplete output from {runner}")
    first_calls = {}
    for line in lines[1:]:
        name, *values = line.split()
        sample, repeats, elapsed, count, cost = map(int, values)
        if sample == 0:
            first_calls[name] = elapsed
        if seen is not None:
            check_counters(seen, name, flags, cases[name][0], count, cost)
        yield (
            "steady_ns" if sample else "first_ns",
            name,
            sample,
            repeats,
            elapsed,
            count,
            cost,
        )
    if first_calls.keys() != cases.keys():
        raise ValueError(f"Unexpected first calls from {runner}")
    first = next(iter(first_calls))
    yield "setup_plus_first_ns", first, 0, 1, setup + first_calls[first], "", ""
    yield "setup_plus_all_first_ns", "", 0, 1, setup + sum(first_calls.values()), "", ""


def worker_columns(layout, phase):
    if not layout:
        return ()
    if phase == "steady_ns":
        return tuple(layout.values())
    return (0, 0) if phase in {"compile_ns", "aot_bytes"} else (1, 1)


def summarize(rows, output, max_ratio, tight, layout):
    regressions = []
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for engine, profile, rnd, label, phase, name, _, repeats, elapsed, _, _ in rows:
        groups[engine, profile, phase, name][rnd][label].append(elapsed / repeats)

    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "engine",
                "profile",
                "phase",
                "workload",
                "baseline",
                "candidate",
                "ratio",
                "q1",
                "q3",
                "gas_enabled",
                "instruction_counting",
                "time_measuring",
                "tight_limit",
                *layout,
            ]
        )
        for key, rounds in sorted(groups.items()):
            before = [median(x["baseline"]) for x in rounds.values()]
            after = [median(x["candidate"]) for x in rounds.values()]
            if min(before + after) <= 0:
                raise ValueError(f"{key} below clock resolution, increase --iterations")
            ratios = [b / a for a, b in zip(before, after)]
            q1, ratio, q3 = quantiles(ratios, n=4, method="inclusive")
            flags = PROFILES[key[1]]
            writer.writerow(
                [
                    *key,
                    median(before),
                    median(after),
                    ratio,
                    q1,
                    q3,
                    "g" in flags,
                    "i" in flags,
                    "t" in flags,
                    tight and "g" in flags,
                    *worker_columns(layout, key[2]),
                ]
            )
            if key[2] == "steady_ns":
                if max_ratio is not None and q1 > max_ratio:
                    regressions.append("/".join([key[0], key[1], key[3]]))
                print(
                    f"{key[0]:6} {key[1]:9} {key[3]:9} "
                    f"{median(before) / 1000:9.2f} {median(after) / 1000:9.2f} "
                    f"{ratio:6.2f}x [{q1:.2f}, {q3:.2f}]"
                )

    if regressions:
        raise SystemExit(
            f"Steady-state Q1 exceeded {max_ratio}x in " + ", ".join(regressions)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, default=Path("build/statistics-matrix"))
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=16384)
    workloads = parser.add_mutually_exclusive_group()
    workloads.add_argument(
        "--load-loops",
        action="store_true",
        help="Run only scalar load loops with up to 16384 iterations.",
    )
    workloads.add_argument(
        "--short-loops",
        action="store_true",
        help="Run only callees that leave after 1, 2 or 16 loop iterations, an early exit or a branch.",
    )
    workloads.add_argument(
        "--sort-sizes",
        nargs="+",
        type=int,
        metavar="N",
        help="Run only insertion sort on four input distributions, with 1 to 4096 elements per size.",
    )
    parser.add_argument(
        "--tight-limit",
        action="store_true",
        help="Limit each timed gas sample to the cost of its calls, measured during warm-up.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Time a group of concurrent executors, each with its own module and statistics context.",
    )
    parser.add_argument(
        "--shared-budget",
        action="store_true",
        help="Give all workers the same statistics context, including the gas limit.",
    )
    parser.add_argument(
        "--optimize",
        nargs="+",
        choices=LEVELS,
        default=["3"],
        metavar="LEVEL",
        help="Optimization level for AOT, JIT and LazyJIT code: 0, 1, 2, 3, s or z. Give two levels to set the baseline and the candidate apart. Default: 3.",
    )
    for label in ("baseline", "candidate"):
        parser.add_argument(
            f"--{label}-revision",
            metavar="REV",
            help=f"Source revision of the {label} build. Default: the HEAD of its source directory.",
        )
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=PROFILES,
        default=["off", "stats", "all", "gas"],
        help="Default: off, stats (instruction count and time), all (stats and gas), gas. Optional: count, time, weighted.",
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        help="Fail when the lower quartile of a steady-state time ratio exceeds this value",
    )
    args = parser.parse_args()
    if args.max_ratio is not None and not 0 < args.max_ratio < float("inf"):
        parser.error("--max-ratio must be finite and positive")
    if args.rounds < 2 or args.samples < 1 or not 8 <= args.iterations <= 2147483647:
        parser.error("Use >= 2 rounds, >= 1 sample and 8 to 2147483647 iterations")
    if args.load_loops and args.iterations > 16384:
        parser.error("Use at most 16384 iterations for --load-loops")
    if args.sort_sizes and any(not 1 <= n <= 4096 for n in args.sort_sizes):
        parser.error("Use sort sizes between 1 and 4096")
    if args.workers is not None and not 1 <= args.workers <= MASK:
        parser.error("--workers must be a positive 32-bit integer")
    if args.shared_budget and not args.workers:
        parser.error("--shared-budget requires --workers")
    if len(args.optimize) > 2:
        parser.error("Use one or two optimization levels")
    layout = {}
    if args.workers:
        layout = {
            "workers": args.workers,
            "contexts": 1 if args.shared_budget else args.workers,
        }
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    wasm = output / "workloads.wasm"
    seen = {}
    if args.load_loops:
        source = output / "loads.wat"
        cases = load_cases(args.iterations, seen, source)
    elif args.short_loops:
        source = output / "short.wat"
        cases = short_cases(args.iterations, source)
    elif args.sort_sizes:
        source = HERE / "sort.wat"
        cases = sort_cases(args.sort_sizes, seen)
    else:
        source = HERE / "workloads.wat"
        cases = reference(args.iterations)
    subprocess.run(note(["wat2wasm", source, "-o", wasm]), check=True)
    builds = {
        "baseline": args.baseline.resolve(),
        "candidate": args.candidate.resolve(),
    }
    levels = dict(zip(builds, args.optimize * 2))
    record = start(
        output,
        vars(args),
        builds,
        {label: getattr(args, f"{label}_revision") for label in builds},
        ("wat2wasm", os.environ.get("CC", "cc")),
    )
    preflight = output / "preflight"
    compile_runner(builds["candidate"], preflight, snapshot=True)
    env = {
        label: compile_runner(
            build, output / label, workers=args.workers, shared=args.shared_budget
        )
        for label, build in builds.items()
    }
    print(platform.platform(), builds, levels, cases, flush=True)
    pairs = list(dict.fromkeys((e, p) for e in args.engines for p in args.profiles))
    rng = random.Random(42)

    def measure(label, engine, profile, samples):
        return run(
            builds[label],
            env[label],
            output / label if samples else preflight,
            wasm,
            engine,
            profile,
            samples,
            cases,
            seen if label == "candidate" else None,
            args.tight_limit,
            levels[label],
        )

    for engine, profile in pairs:
        list(measure("candidate", engine, profile, 0))
    print("Candidate snapshot, counter and budget checks passed", flush=True)

    rows = []
    with (output / "samples.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "engine",
                "profile",
                "round",
                "build",
                "phase",
                "workload",
                "sample",
                "repeats",
                "value",
                "instructions",
                "gas",
                *layout,
            ]
        )
        for rnd in range(args.rounds):
            print(f"Round {rnd + 1}/{args.rounds}", flush=True)
            order = list(enumerate(pairs))
            rng.shuffle(order)
            for index, (engine, profile) in order:
                labels = list(builds)
                if (rnd + index) % 2:
                    labels.reverse()
                for label in labels:
                    for data in measure(label, engine, profile, args.samples):
                        row = (engine, profile, rnd, label, *data)
                        writer.writerow([*row, *worker_columns(layout, data[0])])
                        rows.append(row)
            file.flush()
    if layout:
        print(
            f"Group wall time for {layout['workers']} workers with {layout['contexts']} statistics contexts"
        )
    print("Engine Profile   Workload   Base (us)  New (us)  Ratio  [Q1, Q3]")
    try:
        summarize(rows, output, args.max_ratio, args.tight_limit, layout)
    finally:
        finish(output, record)


if __name__ == "__main__":
    main()
