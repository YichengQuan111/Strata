"""Start this project's isolated SC117 Qwen4-35B-A3B-abliterated UD-Q4_K_M Strata API."""

import argparse
import json
import os
import sys
from paths import (
    CONTROL,
    COMPONENTS,
    ENGINE,
    VISION_EXE,
    MODEL_DIR,
    STATE,
    LOGS,
    CONFIG,
    PORT,
    LIBS,
    RELEASE,
)

SHARD1 = MODEL_DIR / "Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf"
TRUNK = MODEL_DIR / "trunk40-UD-Q4_K_M.gguf"
PLE = MODEL_DIR / "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf"
PACK = MODEL_DIR / "pack"
PROFILE = RELEASE / "data" / "qwen4_strp_ranks.bin"
MTP = MODEL_DIR / "mtp-rt-blk40"
MMPROJ = MODEL_DIR / "mmproj-BF16.gguf"
TOKENIZER = PACK / "tokenizer"

CONTEXT = "524288"
OUTPUT = 131072
KV_RESIDENT = "32768"
SPEC = "4"
MODEL_NAME = "qwen4-35b-a3b-abliterated-ud-q4_k_m"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare", action="store_true", help="Prepare and validate the run config"
    )
    options = parser.parse_args()

    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    os.environ["STRATA_HOME"] = str(STATE)
    os.environ["STRATA_DATA_DIR"] = str(STATE)
    os.environ["STRATA_COMPONENTS_DIR"] = str(COMPONENTS)
    os.environ["STRATA_RAM_KEEP_GIB"] = "0"
    os.environ["STRATA_RESIDENT_HEADROOM_GIB"] = "2"
    sys.path.insert(0, str(CONTROL))

    from serve import server
    from strata_control import qwen4_family

    for binary in (ENGINE, VISION_EXE):
        if not binary.is_file():
            raise SystemExit(f"Engine binary missing: {binary}")

    if not qwen4_family.load_calibrated_profile(path=PROFILE):
        raise SystemExit(f"Missing or invalid expert ranking: {PROFILE}")
    for name, size in (
        ("dense.bin", 67713024),
        ("experts.bin", 553648128),
        ("dense.txt", None),
        ("experts.txt", None),
    ):
        file = MTP / name
        if not file.is_file() or (size and file.stat().st_size != size):
            raise SystemExit(f"Incomplete Q5_K MTP runtime: {file}")

    config = {
        "exe": str(ENGINE),
        "args": [
            "--pack",
            str(PACK),
            "--native",
            str(TRUNK),
            "--native-dense-gguf",
            str(TRUNK),
            "--ple-gguf",
            str(PLE),
            "--ple-io",
            "direct",
            "--expert-profile",
            str(PROFILE),
            "--expert-cache",
            "auto",
            "--prefill",
            "auto",
            "--vram-reserve-mib",
            "1024",
            "--kv",
            "int8",
            "--kv-resident",
            KV_RESIDENT,
            "--resident-experts",
            "--ram-keep-gib",
            "0",
            # Keep active prompt checkpoints. Avoid parking idle chats in scarce RAM.
            "--conversation-cache-mib",
            "0",
            "--prompt-cache",
            "3",
            "--adapt-async",
            "1",
            "--adapt-every",
            "1",
            "--adapt-swaps",
            "96",
            "--vision",
            "--mtp",
            str(MTP),
            "--spec",
            SPEC,
            "--spec-min-p",
            "0.5",
            "--max-context",
            CONTEXT,
            "--gpu",
            "0",
        ],
        "cwd": str(STATE),
        "tokenizer": str(TOKENIZER),
        "model_name": MODEL_NAME,
        "arch": qwen4_family.ARCH,
        "backend": "cuda",
        "lib_dirs": LIBS,
        "vision": {
            "exe": str(VISION_EXE),
            "mmproj": str(MMPROJ),
            "model": str(TRUNK),
            "gpu": False,
            "max_tokens": 300,
        },
        "env": {
            "STRATA_RAM_KEEP_GIB": "0",
            "STRATA_RESIDENT_HEADROOM_GIB": "2",
            "STRATA_ADAPT_LAG": "0",
            "STRATA_ADAPT_NOWAIT": "0",
        },
        "parallel": 1,
        "mtp": True,
        "qwen4_mtp_mode": "on",
        "qwen4_mtp_spec": int(SPEC),
        "drafting": "mtp",
        "fit_max_tokens": False,
        "reasoning_effort": "off",
        "host": "127.0.0.1",
        "port": PORT,
        "log": str(LOGS / "engine.log"),
    }

    actual = server.engine_args(config, str(ENGINE), announce=False)
    for flag, expected in (
        ("--pack", str(PACK)),
        ("--native", str(TRUNK)),
        ("--native-dense-gguf", str(TRUNK)),
        ("--ple-gguf", str(PLE)),
        ("--ple-io", "direct"),
        ("--max-context", CONTEXT),
        ("--kv", "int8"),
        ("--kv-resident", KV_RESIDENT),
        ("--mtp", str(MTP)),
        ("--spec", SPEC),
        ("--spec-min-p", "0.5"),
        ("--adapt-async", "1"),
        ("--prefill", "auto"),
        ("--ram-keep-gib", "0"),
    ):
        if flag not in actual or actual[actual.index(flag) + 1] != expected:
            raise SystemExit(f"Control did not preserve {flag}={expected}: {actual}")
    if "--vision" not in actual:
        raise SystemExit(f"Control dropped --vision: {actual}")
    for forbidden in ("--loop-adapter", "--draft"):
        if forbidden in actual:
            raise SystemExit(f"Unexpected {forbidden} in args: {actual}")

    config_path = CONFIG
    # Strata's shared settings supply the API default and /v1/models output limit.
    shared = config_path.with_suffix(".shared-settings.json")
    defaults = json.loads(shared.read_text("utf-8")) if shared.exists() else {}
    if defaults.get("max_tokens") != OUTPUT:
        defaults["max_tokens"] = OUTPUT
        shared.write_text(json.dumps(defaults, indent=2) + "\n", encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if options.prepare:
        print(f"Config validated: {config_path}", flush=True)
        print("Engine args: " + " ".join(actual), flush=True)

    for path in (
        SHARD1,
        TRUNK,
        PLE,
        PROFILE,
        MMPROJ,
        PACK / "native_experts.txt",
        TOKENIZER / "vocab.json",
    ):
        if not path.is_file():
            raise SystemExit(f"Required model/pack file missing: {path}")

    if options.prepare:
        return 0

    sys.argv = [
        str(CONTROL / "serve" / "server.py"),
        "--engine",
        "strata",
        "--config",
        str(config_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--parallel",
        "1",
    ]
    return server.main()


if __name__ == "__main__":
    sys.exit(main())
