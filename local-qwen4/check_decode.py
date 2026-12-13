"""Greedy correctness run with a fixed expert placement. This is not a throughput test."""

import argparse
import hashlib
import os
import re
import sys

import bench
from paths import ENGINE, WORK


def check(tag, rows, fixed):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
        raise ValueError(tag)
    out = WORK / "perf" / tag
    out.mkdir(parents=True)
    flags = {"dump-routing": str(out / "routing.bin")}
    policy = {}
    if fixed:
        # Adaptive migration changes which device rounds a row, even on two runs
        # of one binary. Lookup also chooses the verifier width by elapsed time.
        # Freeze both sources of variation only in this separate equality check.
        flags.update({"adapt-async": 0, "adapt-swaps": 0, "adapt-every": 0, "pcie-frac": 0})
        policy["STRATA_SPEC_FIXED"] = "1"
    os.environ["Q4_BENCH_RECORD"] = "1"
    bench.run(tag, dict(tuned=True, rows=rows, extra=True, n=256, timeout=1200,
                        flags=flags, env={
                            **policy,
                            "STRATA_SPEC_TRACE": str(out / "windows.log"),
                            "STRATA_ROUTE_DUMP": str(out / "placement.log"),
                            "STRATA_DUMP_FIRST_LOGITS": str(out / "logits"),
                            "STRATA_DUMP_TOKENS_DIR": str(out),
                            "STRATA_STATE_HASH": "1",
                        }))
    log = (bench.work / (tag + ".log")).read_text("utf-8", errors="replace")
    states = [line for line in log.splitlines() if "STATE_HASH L=" in line]
    (out / "states.log").write_text("\n".join(states), encoding="utf-8")
    validate(out)
    print(ENGINE, tag, flush=True)


def validate(path):
    sizes = sorted(len(f.read_bytes().strip().split(b",")) for f in path.glob("*.txt"))
    if (sizes != [3, 192, 256, 256] or len(list(path.glob("logits.*"))) != 4
            or len((path / "states.log").read_text("utf-8").splitlines()) != 4
            or not (path / "routing.bin").stat().st_size
            or not (path / "placement.log").stat().st_size):
        raise RuntimeError(f"Incomplete diagnostics in {path}")


def compare(a, b):
    root = WORK / "perf"
    left, right = root / a, root / b
    validate(left)
    validate(right)
    ok = True
    for file in sorted(left.iterdir()):
        if file.name == "windows.log":
            continue
        x = file.read_bytes()
        y = (right / file.name).read_bytes()
        ok &= bool(x) and x == y
        print(file.name, len(x), hashlib.sha256(x).hexdigest()[:16], "match" if x == y else "DIFF")
        if x != y and file.name == "placement.log":
            for i, (l, r) in enumerate(zip(x.splitlines(), y.splitlines()), start=1):
                if l != r:
                    print(f"  first placement difference, line {i}", l, r)
                    break
        if file.suffix == ".txt":
            p, q = x.strip().split(b","), y.strip().split(b",")
            prefix = next((i for i, (u, v) in enumerate(zip(p, q)) if u != v), min(len(p), len(q)))
            print(f"  matched prefix {prefix} of {len(p)} and {len(q)} tokens")

    def windows(path):
        # The server is terminated by bench.py. The last buffered line may be incomplete.
        data = (path / "windows.log").read_text("utf-8").split("\n")[:-1]
        return [s.split()[:5] + s.split()[6:] for s in data if s.startswith("R ")]

    x, y = windows(left), windows(right)
    n = min(len(x), len(y))
    rejected = sum(int(w[3]) < int(w[2]) - 1 for w in x[:n])
    same = x[:n] == y[:n]
    print(f"Complete recorded rounds {len(x)}/{len(y)}, first {n} equal {same}, "
          f"with rejected drafts {rejected}")
    return ok and rejected > 0 and same


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--rows", type=int, default=1270)
    parser.add_argument("--async-placement", action="store_true")
    parser.add_argument("--compare-to", metavar="TAG")
    args = parser.parse_args()
    if args.compare_to:
        sys.exit(0 if compare(args.tag, args.compare_to) else 1)
    check(args.tag, args.rows, not args.async_placement)
