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

from compare import ENGINES, compile_aot, compile_benchmark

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
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use an even number of rounds >= 2")
    if not 1 <= args.short_iterations <= args.long_iterations <= 2147483647:
        parser.error("Use 1 <= short iterations <= long iterations <= 2147483647")

    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    wasm = output / "countdown.wasm"
    subprocess.run(
        ["wat2wasm", "-", "-o", wasm], input=COUNTDOWN, text=True, check=True
    )
    labels = ("baseline", "candidate")
    env = {}
    for label in labels:
        build = getattr(args, label).resolve()
        env[label] = compile_benchmark(
            build,
            output / label,
            os.environ.get("CXX", "c++"),
            "latency.cpp",
            ["-std=c++17", "-pthread"],
        )
        compile_aot(build, env[label], wasm, output / f"{label}.wasm", "g")

    p99 = defaultdict(list)
    with (output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "round",
                "build",
                "engine",
                "short_iterations",
                "long_iterations",
                "workers",
                "gas",
                "p50_ns",
                "p95_ns",
                "p99_ns",
                "max_ns",
                "short_ns",
                "group_ns",
            ]
        )
        for block in range(args.rounds):
            for engine in ENGINES:
                for label in labels[::-1] if block % 2 else labels:
                    module = output / f"{label}.wasm" if engine == "aot" else wasm
                    rows = subprocess.check_output(
                        [
                            output / label,
                            engine,
                            module,
                            str(args.short_iterations),
                            str(args.long_iterations),
                        ],
                        env=env[label],
                        text=True,
                    ).splitlines()
                    if len(rows) != 2:
                        raise ValueError(f"Invalid output for {engine} {label}")
                    for workers, row in zip((2, 4), rows):
                        values = [int(value) for value in row.split()]
                        size, gas, *times = values
                        expected = 1024 * (
                            6 * args.short_iterations
                            + 2
                            + (workers - 1) * (6 * args.long_iterations + 2)
                        )
                        if (
                            size != workers
                            or gas != expected
                            or len(times) != 6
                            or times != sorted(times)
                        ):
                            raise ValueError(
                                f"Invalid sample for {engine} {label} {row}"
                            )
                        writer.writerow(
                            [
                                block,
                                label,
                                engine,
                                args.short_iterations,
                                args.long_iterations,
                                *values,
                            ]
                        )
                        p99[engine, workers, label].append(times[2])
            stream.flush()

    print("Median p99 for the first worker in microseconds")
    print("Engine  Workers  Baseline  Candidate")
    for engine in ENGINES:
        for workers in (2, 4):
            before, after = (
                median(p99[engine, workers, label]) / 1000 for label in labels
            )
            print(f"{engine:7} {workers:7} {before:9.2f} {after:10.2f}")


if __name__ == "__main__":
    main()
