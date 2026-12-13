"""Optional measurements for bench.py. Raw observations stay beside each run log."""

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import psutil

from paths import CONTROL, ENGINE, MODEL_DIR


class Recorder:
    def __init__(self, server, log, cfg):
        engines = [
            p for p in psutil.Process(server.pid).children(recursive=True)
            if p.name().lower() == "strata.exe"
        ]
        if len(engines) != 1:
            raise RuntimeError("Expected exactly one engine under the benchmark server")
        self.proc = engines[0]
        cmd = self.proc.cmdline()
        startup = log.read_text("utf-8", errors="replace").rsplit("engine started:", 1)
        if (Path(self.proc.exe()).resolve() != ENGINE or len(startup) != 2
                or not startup[1].lstrip().lower().startswith(str(ENGINE).lower() + " ")
                or cmd[1:] != ["--serve", *cfg["args"]]
                or str(MODEL_DIR) not in startup[1]):
            raise RuntimeError(f"Unexpected engine, model directory or command line: {cmd}")
        self.dest = log.with_suffix(".measure.jsonl")
        self.write(dict(engine=self.proc.exe(), arguments=cmd[1:], pid=self.proc.pid,
                        sha256=hashlib.sha256(ENGINE.read_bytes()).hexdigest(),
                        control=str(CONTROL), model_dir=str(MODEL_DIR)))
        self.samples = []
        self.smi = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--loop-ms=500", "--format=csv,noheader,nounits",
             "--query-gpu=memory.used,temperature.gpu,clocks.sm,utilization.gpu,power.draw"],
            stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def write(self, record):
        with self.dest.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")

    def sample(self):
        for line in self.smi.stdout:
            try:
                gpu = [float(v) for v in line.split(",")]
                rss = self.proc.memory_info().rss
            except (ValueError, psutil.Error):
                continue
            self.samples.append([time.monotonic(), psutil.virtual_memory().available,
                                 rss, *gpu])

    def begin(self):
        self.io_start = self.proc.io_counters().read_bytes
        self.disk_start = psutil.disk_io_counters().read_bytes

    def finish(self, start, response, record):
        now = time.monotonic()
        usage = response["usage"]
        if (record["prompt_tokens"] != usage["prompt_tokens"]
                or record["output_tokens"] != usage["completion_tokens"]
                or record["reused"] or usage["prompt_tokens_details"]["cached_tokens"]):
            raise RuntimeError(f"Unmatched counters or prompt reuse: {record}, {usage}")
        self.write(dict(request=record, usage=usage,
                        finish=response["choices"][0]["finish_reason"],
                        read_bytes=self.proc.io_counters().read_bytes - self.io_start,
                        system_disk_bytes=psutil.disk_io_counters().read_bytes - self.disk_start,
                        samples=[s for s in self.samples if start <= s[0] <= now]))

    def close(self):
        self.smi.terminate()
        self.smi.wait(timeout=5)
        self.thread.join(timeout=5)
        self.smi.stdout.close()
