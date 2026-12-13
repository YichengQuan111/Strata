"""End-to-end local capacity check. The alternating output measures length only, not decode performance."""

from paths import PORT, LOGS
import sys
import urllib.request as u
import json
import time

op = u.build_opener(u.ProxyHandler({}))


def api(path, data=None, timeout=240):
    req = u.Request(
        f"http://127.0.0.1:{PORT}" + path,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with op.open(req, timeout=timeout) as response:
            return json.load(response)
    except u.HTTPError as ex:
        print(ex.read()[:600])
        raise


def chat(text, n=256, **kw):
    return api(
        "/v1/chat/completions",
        dict(
            model=model["id"],
            messages=[dict(role="user", content=text)],
            temperature=0,
            max_tokens=n,
            reasoning_effort="off",
            **kw,
        ),
        timeout=14400,
    )


pattern = (
    "Continue this alternating sequence of capital letters, keeping one space before every letter. Never stop: "
    + " A B" * 32
)
budget = 524288 - 8
output = 131072
dest = LOGS
report = {}


def count(q):
    return api(
        "/v1/messages/count_tokens",
        dict(
            model=model["id"],
            messages=[dict(role="user", content=q)],
            max_tokens=output,
            thinking=dict(type="disabled"),
        ),
    )["input_tokens"]


def prompt(total, end):
    prefix = "Remember this unique archive key: ORBIT-73519. Report this exact key when requested.\n"
    item = "The survey describes rainfall, seasons, mountain paths, forests and migratory birds.\n"
    batch = "".join(f"Record {i:04d}. " + item for i in range(1000))
    n = count(batch * 2) - count(batch)
    content = prefix + batch * (total // n)
    rest = total - count(content + "\n" + end)
    if rest < 0:
        content = content[: -len(batch)]
        rest += n
    content += item * max(0, rest // (count(item * 3) - count(item * 2)) - 2)
    gap = total - count(content + "\n" + end)
    if gap < 0:
        raise RuntimeError(gap)
    req = content + " x" * gap + "\n" + end
    actual = count(req)
    if actual != total:
        gap += total - actual
        req = content + " x" * gap + "\n" + end
        actual = count(req)
    if actual != total:
        raise RuntimeError((total, actual))
    return req


def test(name, n, cap, controlled):
    q = prompt(
        n,
        pattern
        if controlled
        else "What is the unique archive key from the very first sentence? Answer with the key alone.",
    )
    print(time.ctime(), name, n, cap, flush=True)
    start = time.monotonic()
    r = chat(q, cap, **({"logit_bias": {"357": 80, "417": 80}} if controlled else {}))
    c = r["choices"][0]
    text = c["message"]["content"] or ""
    ok = r["usage"]["prompt_tokens"] == n and (
        (r["usage"]["completion_tokens"] == cap and c["finish_reason"] == "length")
        if controlled
        else "ORBIT-73519" in text
    )
    report[name] = dict(
        elapsed_s=round(time.monotonic() - start, 2),
        usage=r["usage"],
        finish=c["finish_reason"],
        sample=text[:80],
        passed=ok,
    )
    print(report[name], flush=True)
    (dest / (name + ".json")).write_text(json.dumps(report[name], indent=2))
    if not ok:
        raise RuntimeError(name)


if __name__ == "__main__":
    if not sys.argv[1:] or set(sys.argv[1:]) - {"recall", "output", "full", "decode"}:
        raise SystemExit("Usage: run.cmd capacity.py [recall] [output] [full] [decode]")
    model = api("/v1/models")["data"][0]
    if (
        model["limit"] != {"context": 524288, "output": 131072}
        or api("/metrics")["engine"]["kv"] != "int8"
    ):
        raise RuntimeError("expected 512K/128K/int8")
    if "recall" in sys.argv:
        test("recall384", budget - output, output, False)
    if "output" in sys.argv:
        test("emit128", budget - output, output, True)
    if "full" in sys.argv:
        test("recall512", budget - 48, 48, False)
    if "decode" in sys.argv:
        question = (
            "Write a detailed report on how to index these records for fast retrieval. "
            "Discuss schema design, search, data validation, and scaling. Give examples in at least 1000 words."
        )
        n = 512
        r = chat(prompt(budget - n, question), n)
        actual = r["usage"]
        sample = r["choices"][0]["message"]["content"][:200]
        print(actual, sample)
        (dest / "decode512.json").write_text(
            json.dumps(dict(usage=actual, sample=sample), indent=2)
        )
        if actual["prompt_tokens"] != budget - n or actual["completion_tokens"] != n:
            raise RuntimeError("short decode test")
