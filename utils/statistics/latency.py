# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The WasmEdge Authors

"""Measure short calls competing with longer calls on a shared gas budget."""

import argparse
import csv
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare import ENGINES, LEVELS, compile_aot, compile_benchmark
from environment import finish, note, start

COUNTDOWN = """(module
  (func (export "repeat") (param i32)
    loop
      local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0
    end))"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--short-iterations", type=int, default=1)
    parser.add_argument("--long-iterations", type=int, default=1024)
    parser.add_argument(
        "--optimize",
        choices=LEVELS,
        default="3",
        help="Optimization level for AOT, JIT and LazyJIT code. Default: 3.",
    )
    for label in ("baseline", "candidate"):
        parser.add_argument(f"--{label}-revision", metavar="REV")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use an even number of rounds >= 2")
    if not 1 <= args.short_iterations <= args.long_iterations <= 2147483647:
        parser.error("Use 1 <= short iterations <= long iterations <= 2147483647")

    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    wasm = output / "countdown.wasm"
    subprocess.run(
        note(["wat2wasm", "-", "-o", wasm]), input=COUNTDOWN, text=True, check=True
    )
    labels = ("baseline", "candidate")
    compiler = os.environ.get("CXX", "c++")
    record = start(
        output,
        vars(args),
        {label: getattr(args, label).resolve() for label in labels},
        {label: getattr(args, f"{label}_revision") for label in labels},
        ("wat2wasm", compiler),
    )
    env = {}
    for label in labels:
        build = getattr(args, label).resolve()
        env[label] = compile_benchmark(
            build,
            output / label,
            compiler,
            "latency.cpp",
            ["-std=c++17", "-pthread"],
        )
        compile_aot(
            build, env[label], wasm, output / f"{label}.wasm", "g", args.optimize
        )

    first = defaultdict(list)
    highest = defaultdict(list)
    with (
        (output / "samples.csv").open("w", newline="") as stream,
        (output / "workers.csv").open("w", newline="") as details,
    ):
        writer = csv.writer(stream)
        workers_writer = csv.writer(details)
        columns = [
            "round",
            "build",
            "engine",
            "short_iterations",
            "long_iterations",
            "workers",
            "gas",
        ]
        times = ["p50_ns", "p95_ns", "p99_ns", "max_ns"]
        worker_times = [*times, "finish_ns"]
        width = len(worker_times)
        writer.writerow([*columns, *times, "short_ns", "group_ns"])
        workers_writer.writerow([*columns, "worker", *worker_times])
        for block in range(args.rounds):
            for engine in ENGINES:
                for label in labels[::-1] if block % 2 else labels:
                    module = output / f"{label}.wasm" if engine == "aot" else wasm
                    command = [
                        output / label,
                        engine,
                        args.optimize,
                        module,
                        str(args.short_iterations),
                        str(args.long_iterations),
                    ]
                    rows = subprocess.check_output(
                        note(command, env[label]), env=env[label], text=True
                    ).splitlines()
                    if len(rows) != 2:
                        raise ValueError(f"Invalid output for {engine} {label}")
                    for workers, row in zip((2, 4), rows):
                        size, gas, *values = map(int, row.split())
                        expected = 1024 * (
                            6 * args.short_iterations
                            + 2
                            + (workers - 1) * (6 * args.long_iterations + 2)
                        )
                        samples = [
                            values[i : i + width] for i in range(0, len(values), width)
                        ]
                        if (
                            size != workers
                            or gas != expected
                            or len(values) != workers * width
                            or any(t[0] < 0 or t != sorted(t) for t in samples)
                        ):
                            raise ValueError(
                                f"Invalid sample for {engine} {label} {row}"
                            )
                        group = [
                            block,
                            label,
                            engine,
                            args.short_iterations,
                            args.long_iterations,
                            size,
                            gas,
                        ]
                        for index, sample in enumerate(samples):
                            workers_writer.writerow([*group, index, *sample])
                        end = max(t[-1] for t in samples)
                        writer.writerow([*group, *samples[0], end])
                        first[engine, workers, label].append(samples[0][2])
                        highest[engine, workers, label].append(
                            max(t[2] for t in samples)
                        )
            stream.flush()
            details.flush()

    for title, series in [
        ("Median p99 for the first worker", first),
        ("Median of the highest worker p99 per round", highest),
    ]:
        print(f"{title} in microseconds")
        print("Engine  Workers  Baseline  Candidate")
        for engine in ENGINES:
            for workers in (2, 4):
                before, after = (
                    median(series[engine, workers, label]) / 1000 for label in labels
                )
                print(f"{engine:7} {workers:7} {before:9.2f} {after:10.2f}")
    finish(output, record)


if __name__ == "__main__":
    main()
