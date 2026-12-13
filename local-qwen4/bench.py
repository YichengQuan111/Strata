"""Local isolated Strata benchmark. With the main service stopped run
run.cmd bench.py --compare
to compare the 512K baseline to the selected MTP settings on port 18084.
"""

import sys
import json
import urllib.request
import urllib.error
import time
import subprocess
import os
import socket
import re
import random
from paths import COMPONENTS, CONFIG, CONTROL, HERE, LOGS, MODEL_DIR, RELEASE, STATE
import psutil

work = LOGS / "tuning"
model = MODEL_DIR
port = 18084
url = f"http://127.0.0.1:{port}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(path, body=None, timeout=600):
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        print(e.read()[:800])
        raise


def benchprompt(n=245):
    gen = random.Random(741)
    rows = [
        f"{i} {gen.choice(['cloud', 'edge', 'host', 'gpu', 'disk', 'proxy', 'node', 'client'])} latency={gen.randrange(900)}ms load={gen.randrange(100)}% requests={gen.randrange(1000)} status={gen.choice([200, 403, 429, 500, 502])}"
        for i in range(n)
    ]
    return (
        "下面是监控记录。\n"
        + "\n".join(rows)
        + "\n写一篇不少于800字的中文性能诊断报告，解释高延迟的可能原因及排查顺序。"
    )


def run(tag, opts):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("Invalid test name")
    if any((p.info["name"] or "").lower() == "strata.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("Stop the current Strata instance before benchmarking.")
    work.mkdir(exist_ok=True, parents=True)
    subprocess.run([sys.executable, str(HERE / "launch.py"), "--prepare"], check=True)
    cfg = json.loads(CONFIG.read_text("utf-8"))
    a = cfg["args"]
    tuned = opts.pop("tuned", False)
    if not tuned:
        for key in (
            "--mtp",
            "--spec-min-p",
            "--adapt-async",
            "--adapt-swaps",
            "--adapt-every",
            "--prompt-cache",
        ):
            idx = a.index(key)
            del a[idx : idx + 2]
        cfg.update(mtp=False, drafting="off", qwen4_mtp_mode="off")
        cfg.pop("qwen4_mtp_spec")
        for key in ("STRATA_ADAPT_LAG", "STRATA_ADAPT_NOWAIT"):
            cfg["env"].pop(key)

    def put(k, v):
        if k in a:
            idx = a.index(k)
            a[idx : idx + 2] = [] if v is None else [k, str(v)]
        elif v is not None:
            a.extend([k, str(v)])

    ctx = opts.get("ctx", 524288)
    put("--max-context", ctx)
    if not tuned:
        put("--expert-profile", model / "expert-profile-40x256.bin")
        put("--conversation-cache-mib", 512)
        put("--spec", 2)
    put("--ple-io", opts.get("io", "direct"))
    put("--prefill", opts.get("pp", "auto" if tuned else "4096"))
    put("--vram-reserve-mib", opts.get("reserve", 1024 if tuned else 960))
    put("--kv-resident", opts.get("kv", 32768 if tuned else 16384))
    if opts.get("nores"):
        a.remove("--resident-experts")
        a.append("--mmap-experts")
    if opts.get("novision"):
        a.remove("--vision")
        cfg.pop("vision")
    if opts.get("spec"):
        cfg.update(
            mtp=True, drafting="mtp", qwen4_mtp_mode="on", qwen4_mtp_spec=opts["spec"]
        )
        put("--mtp", model / opts.get("mtp", "mtp-rt-blk40"))
        put("--spec", opts["spec"])
        put("--spec-min-p", opts.get("minp", 0.5))
    if opts.get("profile"):
        put("--expert-profile", RELEASE / "data" / opts["profile"])
    cfg["env"].update(opts.get("env", {}))
    for k, v in opts.get("flags", {}).items():
        put("--" + k, v)
    a.extend(opts.get("args", []))
    log = work / (tag + ".log")
    if log.exists():
        raise FileExistsError(log)
    cfg.update(port=port, log=str(log), fit_max_tokens=False)
    conf = work / (tag + ".json")
    conf.write_text(json.dumps(cfg, indent=2))
    (work / (tag + ".shared-settings.json")).write_text('{"max_tokens":131072}')
    control = CONTROL
    env = dict(
        os.environ,
        **cfg["env"],
        STRATA_HOME=str(work),
        STRATA_DATA_DIR=str(work),
        STRATA_COMPONENTS_DIR=str(COMPONENTS),
        PYTHONPATH=str(control),
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
    print(tag, opts, flush=True)
    with (work / (tag + ".out")).open("wb") as out:
        p = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "serve.server",
                "--engine",
                "strata",
                "--config",
                str(conf),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--parallel",
                "1",
            ],
            cwd=STATE,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    recorder = None
    try:
        for i in range(150):
            if p.poll() is not None:
                raise RuntimeError(
                    (work / (tag + ".out")).read_text(errors="replace")[-1200:]
                )
            try:
                meta = api("/v1/models", timeout=2)["data"][0]
                if meta.get("context_length") == ctx:
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError(tag)
        print(meta.get("limit"), flush=True)
        print(
            "RAM free", round(psutil.virtual_memory().available / 2**30, 2), flush=True
        )
        if os.getenv("Q4_BENCH_RECORD") == "1":
            from bench_record import Recorder

            recorder = Recorder(p, log, cfg)
        tasks = [
            ("只回答数字，17+25等于多少？", 131072),
            (benchprompt(opts.get("rows", 245)), opts.get("n", 96)),
            (
                "请用中文详细解释数据库索引的原理，举几个复杂的例子，字数1000字。",
                opts.get("n", 96),
            ),
        ]
        if opts.get("extra"):
            tasks.append(
                (
                    "Write a Python library for parsing CSV files from scratch with tests and detailed explanations.",
                    192,
                )
            )
        for prompt, n in tasks[: opts.get("count", 4)]:
            if recorder:
                recorder.begin()
            start = time.monotonic()
            response = api(
                "/v1/chat/completions",
                dict(
                    model=cfg["model_name"],
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    max_tokens=n,
                    reasoning_effort="off",
                ),
                timeout=opts.get("timeout", 450),
            )
            if recorder:
                recorder.finish(start, response, api("/metrics")["requests"][0])
            print(
                round(time.monotonic() - start, 2),
                response["usage"]["prompt_tokens"],
                response["choices"][0]["message"]["content"][:45],
                flush=True,
            )
            time.sleep(0.25)
            print(
                [
                    line
                    for line in log.read_text(errors="replace").splitlines()
                    if " tokens = " in line
                ][-1:],
                flush=True,
            )
    finally:
        # The Windows job can still be releasing CUDA allocations after Control exits.
        children = []
        if p.poll() is None:
            try:
                children = psutil.Process(p.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                pass
            p.terminate()
            p.wait(10)
        if recorder:
            recorder.close()
        _, alive = psutil.wait_procs(children, timeout=45)
        if alive:
            raise TimeoutError(f"Benchmark children still running: {alive}")
        time.sleep(2)


if __name__ == "__main__":
    if sys.argv[1:] in (["--compare"], ["--tuned"], ["--smoke"], ["--sustained"]):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if sys.argv[1] == "--sustained":
            # The exact same warm-up and first prompt as --tuned, with a longer natural answer.
            run(stamp + "_1270_sustained_mtp", dict(tuned=True, rows=1270, n=1024, count=2))
            sys.exit(0)
        if sys.argv[1] == "--smoke":
            run(stamp + "_smoke", dict(tuned=True, rows=20, n=32))
            sys.exit(0)
        for rows in (1270, 3750):
            common = dict(rows=rows, n=256, extra=True)
            if sys.argv[1] == "--compare":
                run(f"{stamp}_{rows}_base", common.copy())
            run(f"{stamp}_{rows}_mtp", dict(**common, tuned=True))
        sys.exit(0)
    if len(sys.argv) < 2:
        raise SystemExit("Use --tuned, --sustained, --compare, --smoke or NAME=JSON")
    for case in sys.argv[1:]:
        tag, _, params = case.partition("=")
        run(tag, json.loads(params or "{}"))
