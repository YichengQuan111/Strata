"""Rebuild the original layer 40 sidecar only if absent."""

import sys
import subprocess
from paths import MODEL_DIR, RELEASE

out = MODEL_DIR / "mtp-rt-blk40"
if out.exists():
    raise SystemExit(f"Refusing to overwrite {out}")
shard = MODEL_DIR / "Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf"
subprocess.run(
    [
        sys.executable,
        str(RELEASE / "tools/qwen4_mtp_rt.py"),
        "--gguf",
        str(shard),
        "--out",
        str(out),
        "--experts",
        "native",
    ],
    check=True,
)
