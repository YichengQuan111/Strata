"""Verify SC117 Qwen4-35B-A3B-abliterated UD-Q4_K_M deployment on 127.0.0.1:8084."""

import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

import psutil

from paths import ROOT, PORT, LOGS, CONTROL

BASE_URL = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ENGINE_LOG = LOGS / "engine.log"
ACCEPTANCE_LOG = LOGS / "acceptance.log"
REPORT_JSON = LOGS / "acceptance-report.json"


def request_json(path: str, payload=None, timeout: float = 30.0):
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data,
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=timeout) as reply:
        return json.load(reply)


def request_text(path: str, timeout: float = 15.0) -> tuple[int, str, str]:
    req = urllib.request.Request(f"{BASE_URL}{path}")
    with OPENER.open(req, timeout=timeout) as reply:
        ctype = reply.headers.get("Content-Type", "")
        body = reply.read().decode("utf-8", errors="replace")
        return reply.status, ctype, body


def chat(model: str, content, timeout: float, max_tokens: int = 64):
    return request_json(
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "reasoning_effort": "off",
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )


def answer_text(reply: dict) -> str:
    return (reply["choices"][0]["message"]["content"] or "").strip()


def find_strata_proc() -> psutil.Process | None:
    for p in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
        args = p.info.get("cmdline") or []
        if (
            "--serve" in args
            and "--native" in args
            and str(ROOT / "models" / "ud-q4_k_m" / "trunk40-UD-Q4_K_M.gguf") in args
        ):
            return p
    return None


def sample_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


class ResourceMonitor:
    def __init__(self, strata_pid: int | None):
        self.strata_pid = strata_pid
        self.stop_event = threading.Event()
        self.peak_sys_ram_bytes = 0
        self.peak_strata_rss_bytes = 0
        self.peak_strata_vms_bytes = 0
        self.peak_vram_mib = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        vm = psutil.virtual_memory()
        if vm.used > self.peak_sys_ram_bytes:
            self.peak_sys_ram_bytes = vm.used
        if self.strata_pid is not None:
            try:
                mi = psutil.Process(self.strata_pid).memory_info()
                if mi.rss > self.peak_strata_rss_bytes:
                    self.peak_strata_rss_bytes = mi.rss
                if mi.vms > self.peak_strata_vms_bytes:
                    self.peak_strata_vms_bytes = mi.vms
            except psutil.Error:
                pass
        vram = sample_vram_mib()
        if vram is not None and vram > self.peak_vram_mib:
            self.peak_vram_mib = vram

    def _run(self):
        while not self.stop_event.is_set():
            self._sample()
            self.stop_event.wait(0.5)

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=3)
        self._sample()


def load_pack_tokenizer(tok_dir: Path):
    sys.path.insert(0, str(CONTROL))
    from tools.strata_tokenizer import Tokenizer

    vocab = json.loads((tok_dir / "vocab.json").read_text("utf-8"))
    tokens = [None] * len(vocab)
    for tok, idx in vocab.items():
        tokens[idx] = tok
    merges = [
        line
        for line in (tok_dir / "merges.txt").read_text("utf-8").splitlines()
        if line
    ]
    types = json.loads((tok_dir / "token_type.json").read_text("utf-8"))
    meta = json.loads((tok_dir / "tokenizer.json").read_text("utf-8"))
    return Tokenizer(
        tokens,
        merges,
        types,
        pre=meta.get("pre", "qwen4"),
        special_ids=meta.get("special_ids"),
    )


def verify() -> int:
    lines: list[str] = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    # 1. Wait for API & verify local chat UI
    deadline = time.monotonic() + 60
    models = []
    while True:
        try:
            models = request_json("/v1/models")["data"]
            if models:
                break
        except Exception:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("Strata UD-Q4_K_M did not respond on 127.0.0.1:8084")
        time.sleep(2)

    model = models[0]
    model_id = model["id"]
    health = request_json("/health")
    metrics = request_json("/metrics")
    ui_status, ui_ctype, ui_html = request_text("/")
    if (
        ui_status != 200
        or "html" not in ui_ctype.lower()
        or "<html" not in ui_html.lower()
    ):
        raise RuntimeError(
            f"Chat UI check failed: status={ui_status}, ctype={ui_ctype}"
        )
    log(
        f"Chat UI check passed: GET {BASE_URL}/ -> HTTP {ui_status} ({ui_ctype}, {len(ui_html)} chars)"
    )
    log(f"Health: {json.dumps(health, ensure_ascii=False)}")
    log(f"Model metadata: {json.dumps(model, ensure_ascii=False)}")

    if (
        model.get("context_length") != 524288
        or model.get("limit", {}).get("output") != 131072
    ):
        raise RuntimeError(
            f"Expected 512K context and 128K output, got {model.get('limit')}"
        )
    for key, value in {"kv": "int8", "kv_resident": 32768, "drafting": "mtp"}.items():
        if metrics["engine"].get(key) != value:
            raise RuntimeError(
                f"Expected {key}={value}, got {metrics['engine'].get(key)}"
            )
    if "image" not in model.get("architecture", {}).get("input_modalities", []):
        raise RuntimeError("API did not advertise image input")

    # 2. Verify engine.log startup config & expert placement
    engine_log = ENGINE_LOG.read_text("utf-8", errors="replace")
    startup = engine_log.rsplit("engine started:", 1)[-1]
    required_snippets = [
        "trunk40-UD-Q4_K_M.gguf",
        "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf",
        "--ple-io direct",
        "--kv int8",
        "--max-context 524288",
        "--vision",
        "--spec 4",
        "--mtp ",
        "strata mtp: draft layer loaded (native Q5_K/Q5_K)",
        "adaptive tier asynchronous (--adapt-async 1)",
        "KV streaming: 32768 of 524288",
    ]
    for snip in required_snippets:
        if snip not in startup:
            raise RuntimeError(f"Missing expected engine startup arg/file: {snip}")
    for forbidden in ("--loop-adapter", "--draft "):
        if forbidden in startup:
            raise RuntimeError(
                f"Forbidden drafting/loop flag found in startup: {forbidden}"
            )
    if "on the CPU" not in engine_log:
        raise RuntimeError(
            "strata-vision did not report CPU vision encoding in engine.log"
        )

    vram_match = re.search(r"expert cache (\d+) slots, ([0-9.]+) GiB of VRAM", startup)
    ram_match = re.search(
        r"resident RAM mode: ([0-9.]+) GiB of experts in RAM",
        startup,
    )
    lend_match = re.search(
        r"(\d+) of the prompt path's (\d+) lendable slots keep their experts in RAM too",
        startup,
    )
    if not vram_match or not ram_match:
        raise RuntimeError("Failed to parse expert placement from engine.log")
    vram_experts = int(vram_match.group(1))
    # With 5.16 GiB pinned for Q8 KV the expert complement may spill to disk.
    budget = re.search(r"RAM budget [0-9.]+ GiB: (\d+) of the", startup)
    ram_experts = int(budget.group(1)) if budget else 10240 - vram_experts
    disk_experts = 10240 - vram_experts - ram_experts
    if (
        metrics["engine"].get("experts") != 10240
        or metrics["engine"].get("expert_slots") != vram_experts
    ):
        raise RuntimeError(f"Metrics expert count mismatch: {metrics['engine']}")
    log(
        f"Placement passed: {vram_experts} experts in VRAM ({vram_match.group(2)} GiB), "
        f"{ram_experts} in RAM, {disk_experts} file-backed at startup, PLE direct"
    )

    strata_proc = find_strata_proc()
    if strata_proc is None:
        raise RuntimeError("strata.exe process not found")
    io_before = strata_proc.io_counters()

    with ResourceMonitor(strata_proc.pid) as mon:
        # 3. Chinese Q&A
        t0 = time.monotonic()
        r_zh1 = chat(model_id, "21乘以4等于多少？只回答数字。", 180, max_tokens=131072)
        t_zh1 = time.monotonic() - t0
        ans_zh1 = answer_text(r_zh1)
        if "84" not in ans_zh1:
            raise RuntimeError(f"Chinese math check failed: {ans_zh1!r}")
        log(f"Chinese math passed ({t_zh1:.2f}s, usage={r_zh1['usage']}): {ans_zh1}")

        t0 = time.monotonic()
        r_zh2 = chat(
            model_id,
            "请用一两句中文简述什么是混合专家（MoE）模型。",
            180,
            max_tokens=128,
        )
        t_zh2 = time.monotonic() - t0
        ans_zh2 = answer_text(r_zh2)
        if len(ans_zh2) < 10:
            raise RuntimeError(f"Chinese QA returned too short answer: {ans_zh2!r}")
        log(f"Chinese QA passed ({t_zh2:.2f}s, usage={r_zh2['usage']}): {ans_zh2}")

        # 4. Vision Q&A
        png = (ROOT / "downloads" / "vision-smoke.png").read_bytes()
        image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        t0 = time.monotonic()
        r_vis = chat(
            model_id,
            [
                {"type": "text", "text": "图中占满画面的颜色是什么？只回答颜色。"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
            180,
            max_tokens=32,
        )
        t_vis = time.monotonic() - t0
        ans_vis = answer_text(r_vis)
        if "红" not in ans_vis and "red" not in ans_vis.lower():
            raise RuntimeError(f"Vision check failed: {ans_vis!r}")
        log(f"Vision passed ({t_vis:.2f}s, usage={r_vis['usage']}): {ans_vis}")

        # 5. ~129,000-token long-context retrieval
        tok = load_pack_tokenizer(ROOT / "models" / "ud-q4_k_m" / "pack" / "tokenizer")
        prefix = "The access code is STRATA-59317. Retain this code for the question at the end.\n"
        record = "A public archive stores observations on mountains, rivers, seasons and birds.\n"
        suffix = (
            "\nWhat is the access code in the first sentence? Reply with the code only."
        )
        per_rec = len(tok.encode(record))
        count = (129200 - len(tok.encode(prefix)) - len(tok.encode(suffix))) // per_rec
        prompt = prefix + record * count + suffix
        local_toks = len(tok.encode(prompt))
        if not 128000 <= local_toks <= 130500:
            raise RuntimeError(f"Unexpected local token count: {local_toks}")
        log(f"Sending long-context request (~{local_toks} local text tokens)...")

        io_long_before = strata_proc.io_counters()
        t0 = time.monotonic()
        r_long = chat(model_id, prompt, 1800, max_tokens=48)
        t_long = time.monotonic() - t0
        io_long_after = strata_proc.io_counters()
        ans_long = answer_text(r_long)
        usage_long = r_long["usage"]
        if usage_long["prompt_tokens"] < 126000:
            raise RuntimeError(f"Long prompt truncated: {usage_long}")
        if "STRATA-59317" not in ans_long:
            raise RuntimeError(
                f"Long context retrieval failed: usage={usage_long}, ans={ans_long!r}"
            )

        long_read_bytes = io_long_after.read_bytes - io_long_before.read_bytes
        long_read_ops = io_long_after.read_count - io_long_before.read_count
        log(
            f"Long context passed: prompt_tokens={usage_long['prompt_tokens']}, "
            f"completion_tokens={usage_long['completion_tokens']}, elapsed={t_long:.2f}s, "
            f"answer={ans_long!r}, strata_read_ops={long_read_ops}, "
            f"strata_read_bytes={long_read_bytes} ({long_read_bytes / (1024**2):.2f} MiB)"
        )

    io_after = strata_proc.io_counters()
    total_read_bytes = io_after.read_bytes - io_before.read_bytes
    total_read_ops = io_after.read_count - io_before.read_count
    metrics_after = request_json("/metrics")

    # Capture the engine's per-request reports including file reads and KV hit rates.
    engine_log_after = ENGINE_LOG.read_text("utf-8", errors="replace")
    new_engine_lines = engine_log_after[len(engine_log) :].strip()
    if new_engine_lines:
        log("New engine.log lines during tests:\n" + new_engine_lines)

    summary = {
        "model": model_id,
        "api": f"{BASE_URL}/v1",
        "chat_ui": f"{BASE_URL}/",
        "context_length": model["context_length"],
        "output_limit": model["limit"]["output"],
        "drafting": metrics["engine"]["drafting"],
        "kv": "int8",
        "kv_resident": metrics["engine"].get("kv_resident"),
        "ple_io": "direct",
        "vram_experts": vram_experts,
        "ram_experts": ram_experts,
        "total_experts": 10240,
        "file_experts": disk_experts,
        "ram_expert_gib": float(ram_match.group(1)),
        "lendable_slots_in_ram": f"{lend_match.group(1)}/{lend_match.group(2)}"
        if lend_match
        else None,
        "zh_math": {
            "elapsed_s": round(t_zh1, 2),
            "usage": r_zh1["usage"],
            "answer": ans_zh1,
        },
        "zh_qa": {
            "elapsed_s": round(t_zh2, 2),
            "usage": r_zh2["usage"],
            "answer": ans_zh2,
        },
        "vision": {
            "elapsed_s": round(t_vis, 2),
            "usage": r_vis["usage"],
            "answer": ans_vis,
        },
        "long_context": {
            "elapsed_s": round(t_long, 2),
            "usage": usage_long,
            "answer": ans_long,
            "strata_read_ops": long_read_ops,
            "strata_read_bytes": long_read_bytes,
        },
        "total_test_io": {"read_ops": total_read_ops, "read_bytes": total_read_bytes},
        "peaks": {
            "system_ram_used_gib": round(mon.peak_sys_ram_bytes / (1024**3), 2),
            "strata_rss_gib": round(mon.peak_strata_rss_bytes / (1024**3), 2),
            "strata_vms_gib": round(mon.peak_strata_vms_bytes / (1024**3), 2),
            "gpu_vram_used_mib": mon.peak_vram_mib,
        },
        "totals_after": metrics_after.get("totals"),
    }
    log(
        f"Peak resources: system RAM used {summary['peaks']['system_ram_used_gib']} GiB, "
        f"strata RSS {summary['peaks']['strata_rss_gib']} GiB, "
        f"GPU VRAM used {summary['peaks']['gpu_vram_used_mib']} MiB"
    )
    log(
        f"Total strata.exe process I/O across all tests: {total_read_ops} read ops, "
        f"{total_read_bytes} bytes ({total_read_bytes / (1024**2):.2f} MiB)"
    )

    ACCEPTANCE_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
