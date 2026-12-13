"""Summarize complete --tuned or --sustained runs recorded with Q4_BENCH_RECORD=1."""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def diagnostics(path):
    """Separate suffix/lookup drafts from native MTP in the engine totals."""
    log = path.with_suffix("").with_suffix(".log").read_text("utf-8", errors="replace")
    requests = re.split(r"strata serve: prompt (?=\d+ tokens = )", log)[1:]
    if len(requests) != (2 if "_sustained_" in path.name else 4) or "OVERFLOW (too few resident cells)" in log:
        raise ValueError(f"Unexpected engine log in {path}")
    slots = int(re.search(r"expert cache (\d+) slots,", log)[1])
    file_mb = [float(re.search(r"expert tiers: .*?files \d+ blobs ([\d.]+) MB read", r)[1])
               for r in requests]
    for i, part in enumerate(requests[1:], start=1):
        other = re.findall(r"(?:suffix drafts|lookup chain): [^\n]*?windows, (\d+) of (\d+) ", part)
        kv = re.search(r"KV streaming: ([\d.]+)% .*? ([\d.]+) MiB read", part)
        ram = re.search(r"resident RAM: ([\d.]+) GiB", part)
        counts = re.search(r"^(\d+) tokens = .*?drafts accepted (\d+) of (\d+)", part)
        n, accepted, offered = map(int, counts.groups())
        yield dict(prompt=n, accepted=accepted, offered=offered, vram_slots=slots,
                   expert_source_gb=(file_mb[i] - file_mb[i - 1]) / 1000,
                   mtp_ok=accepted - sum(int(a) for a, _ in other),
                   mtp_total=offered - sum(int(b) for _, b in other),
                   kv_hit=float(kv[1]), kv_read_mib=float(kv[2]), resident_gib=float(ram[1]))


def load(folder):
    paths = sorted(folder.glob("*_mtp.measure.jsonl"))
    sustained = len(paths) == 1 and "_1270_sustained_" in paths[0].name
    if not sustained and (len(paths) != 2 or sum("_1270_" in p.name for p in paths) != 1
            or sum("_3750_" in p.name for p in paths) != 1):
        raise ValueError(f"Expected both prompt lengths in {folder}")
    for path in paths:
        meta, warm, *rows = map(json.loads, path.read_text("utf-8").splitlines())
        if (warm["request"]["prompt_tokens"] != 35 or warm["finish"] != "stop"
                or warm["request"]["output_tokens"] != 3 or warm["request"]["reused"]):
            raise ValueError(f"Unexpected warm-up in {path}")
        n = 32834 if "_1270_" in path.name else 98985
        if [r["request"]["prompt_tokens"] for r in rows] != ([n] if sustained else [n, 43, 39]):
            raise ValueError(f"Unexpected inputs in {path}")
        for row, diag in zip(rows, diagnostics(path), strict=True):
            r = row["request"]
            prompt = r["prompt_tokens"]
            out = 1024 if sustained else (192 if prompt == 39 else 256)
            if (r["reused"] != 0 or r["output_tokens"] != out or r["engine_generated"] != out
                    or row["finish"] != "length" or row["usage"]["completion_tokens"] != out
                    or row["usage"]["prompt_tokens_details"]["cached_tokens"] != 0):
                raise ValueError(f"Unexpected output in {path}: {r}")
            samples = row["samples"]
            if not samples:
                raise ValueError(f"No hardware samples in {path}")
            if (prompt, r["drafts_accepted"], r["drafts_offered"]) != (
                    diag["prompt"], diag["accepted"], diag["offered"]):
                raise ValueError(f"Different draft counts in {path}")
            yield dict(
                **diag, tag=folder.name, sha=meta["sha256"], after=n,
                arguments=tuple(meta["arguments"]), control=meta["control"],
                output=out, prefill=1000 * prompt / r["prompt_ms"],
                ttft_ms=r["first_engine_token_s"] * 1000, decode=1000 * out / r["decode_ms"],
                ms_per_token=r["decode_ms"] / out, file_mb=r["file_mb"],
                hit=100 * r["hit_rate"], system_disk_gb=row["system_disk_bytes"] / 1e9,
                rss_gib=max(s[2] for s in samples) / 2**30, vram_mib=max(s[3] for s in samples),
                gpu_c=max(s[4] for s in samples), clock_mhz=statistics.median(s[5] for s in samples),
                free_gib=min(s[1] for s in samples) / 2**30,
            )


def summarize(rows):
    if len({(r["arguments"], r["control"]) for r in rows}) != 1:
        raise ValueError("Different engine arguments or Control directories")
    groups = defaultdict(list)
    for record in rows:
        groups[record["tag"][0], record["prompt"], record["output"]].append(record)
    for (variant, prompt, output), group in sorted(groups.items()):
        if len({r["sha"] for r in group}) != 1:
            raise ValueError(f"Multiple binaries for {variant}")

        def values(key):
            return [r[key] for r in group]

        def spread(key):
            v = values(key)
            return f"{statistics.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"

        print(f"{variant} {prompt}/{output} n={len(group)}  decode {spread('decode')}  "
              f"prefill {spread('prefill')}  TTFT(ms) {spread('ttft_ms')}  "
              f"accepted {sum(values('accepted'))}/{sum(values('offered'))}  "
              f"MTP {sum(values('mtp_ok'))}/{sum(values('mtp_total'))} "
              f"({100 * sum(values('mtp_ok')) / sum(values('mtp_total')):.2f}%)  "
              f"hit(%) {statistics.median(values('hit')):.1f}  "
              f"KV hit(%) {statistics.median(values('kv_hit')):.2f}  "
              f"KV read(MiB) {statistics.median(values('kv_read_mib')):.1f}  "
              f"slots {min(values('vram_slots'))}-{max(values('vram_slots'))}  "
              f"resident(GiB) {statistics.median(values('resident_gib')):.2f}  "
              f"file tier(GB) {statistics.median(values('expert_source_gb')):.2f}  "
              f"disk(GB) {statistics.median(values('system_disk_gb')):.2f}  "
              f"min free(GiB) {min(values('free_gib')):.2f}  peak RSS(GiB) {max(values('rss_gib')):.2f}  "
              f"peak VRAM(MiB) {max(values('vram_mib')):.0f}  peak GPU(C) {max(values('gpu_c')):.0f}  "
              f"SM(MHz) {statistics.median(values('clock_mhz')):.0f}")


def export(rows, dest):
    fields = [key for key in rows[0] if key not in ("arguments", "control")]
    with dest.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="One directory per engine and repetition")
    parser.add_argument("--csv", type=Path, help="Write individual requests to a new CSV file")
    args = parser.parse_args()
    records = [row for folder in args.folders for row in load(folder)]
    summarize(records)
    if args.csv:
        export(records, args.csv)
