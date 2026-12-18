#!/usr/bin/env python3
"""Sweep tile sizes for the stage-5 kernel.  Usage: python3 tune.py [size] [--dry-run]"""
import csv, itertools, re, subprocess, sys

size = next((a for a in sys.argv[1:] if a.isdigit()), "4096")
dry_run = "--dry-run" in sys.argv

def valid(BM, BN, BK, TM, TN):
    threads = (BM // TM) * (BN // TN)
    return (BM % TM == 0 and BN % TN == 0
            and int(size) % BM == 0 and int(size) % BN == 0 and int(size) % BK == 0
            and 32 <= threads <= 1024 and threads % 32 == 0   # whole warps, within the block limit
            and 4 * BK * (BM + BN) <= 48 * 1024               # static shared memory limit
            and TM * TN <= 128)                               # search heuristic, no guarantee against spills

grid = itertools.product([32, 64, 128, 256], [32, 64, 128, 256], [8, 16, 32, 64], [4, 8, 16], [4, 8, 16])
configs = [c for c in grid if valid(*c)]
print(f"{len(configs)} candidate configurations")
if dry_run:
    sys.exit(0)

rows = []
for BM, BN, BK, TM, TN in configs:
    flags = [f"-DTUNE_BM={BM}", f"-DTUNE_BN={BN}", f"-DTUNE_BK={BK}", f"-DTUNE_TM={TM}", f"-DTUNE_TN={TN}"]
    build = subprocess.run(["nvcc", "-O3", "-arch=native", "-std=c++17", "bench.cu", "-o", "bench_tune", "-lcublas", *flags],
                           capture_output=True, text=True)
    if build.returncode != 0:
        print("build failed:", *flags, build.stderr, file=sys.stderr)
        continue
    run = subprocess.run(["./bench_tune", "5", size], capture_output=True, text=True)
    m = re.search(r"mine:\s+([\d.]+) ms\s+([\d.]+) GFLOP/s", run.stdout)
    if run.returncode != 0 or not m:      # wrong result or crash: skip, but keep a trace
        print("failed:", BM, BN, BK, TM, TN, run.stdout, run.stderr, file=sys.stderr)
        continue
    rows.append((float(m.group(2)), BM, BN, BK, TM, TN))
    print(rows[-1])

rows.sort(reverse=True)
with open("tune.csv", "w", newline="") as f:
    csv.writer(f).writerows([("gflops", "BM", "BN", "BK", "TM", "TN"), *rows])
print("best:", rows[0] if rows else "none")
