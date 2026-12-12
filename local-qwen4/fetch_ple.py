from pathlib import Path
import json
import time
import subprocess
import hashlib
import concurrent.futures
import threading
import shutil
from paths import ROOT as root

d = json.loads((root / "downloads/sc117-ud-gguf.json").read_text())
p = "UD-Q8_K_XL/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf"
url = f"https://huggingface.co/{d['id']}/resolve/{d['sha']}/{p}"
out = root / "models/ud-q4_k_m" / Path(p).name
size = 21760487616
digest = "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"
tmp = out.with_suffix(".gguf.partial")
idx = tmp.with_suffix(".ranges")
step = 32 * 1024**2
lock = threading.Lock()


def fetch(i):
    end = min(i + step, size) - 1
    for j in range(10):
        r = subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "150",
                "--max-filesize",
                str(step),
                "--range",
                f"{i}-{end}",
                "-w",
                "%{http_code}",
                url,
            ],
            capture_output=True,
        )
        if (
            r.returncode == 0
            and r.stdout[-3:] == b"206"
            and len(r.stdout) == end - i + 4
        ):
            with lock:
                f.seek(i)
                f.write(memoryview(r.stdout)[:-3])
                f.flush()
                progress.write(str(i) + "\n")
                progress.flush()
            return end - i + 1
        print("retry", i, r.returncode, r.stderr[:100], flush=True)
        time.sleep(j + 1)
    raise RuntimeError(i)


if not out.exists():
    done = (
        set(map(int, idx.read_text().split()))
        if tmp.exists() and idx.exists()
        else set()
    )
    if not tmp.exists() and shutil.disk_usage(root).free < size + 2**30:
        raise RuntimeError("Disk space")
    start = time.monotonic()
    n = 0
    with (
        tmp.open("r+b" if tmp.exists() else "w+b") as f,
        idx.open("a") as progress,
        concurrent.futures.ThreadPoolExecutor(6) as pool,
    ):
        f.truncate(size)
        jobs = [pool.submit(fetch, i) for i in range(0, size, step) if i not in done]
        for k, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            n += job.result()
            if k % 5 == 0 or k == len(jobs) or k == 1:
                speed = n / (time.monotonic() - start)
                print(
                    time.strftime("%H:%M:%S"),
                    k,
                    len(jobs),
                    round(speed / 1e6, 2),
                    "MB/s",
                    round((len(jobs) - k) * step / speed),
                    "s left",
                    flush=True,
                )
print("Checking SHA256", flush=True)
with (out if out.exists() else tmp).open("rb") as src:
    if hashlib.file_digest(src, "sha256").hexdigest() != digest:
        raise ValueError("Bad digest")
if not out.exists():
    tmp.rename(out)
idx.unlink(missing_ok=True)
print("Verified", out, flush=True)
