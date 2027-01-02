#!/usr/bin/env python3
"""Preview or send ONE public task to a local V5 server. No engine or GPU management."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import sys
import time

import suite

MODES = ("stock", "narrow", "narrow-usm", "audit")
ID = "deepseek-1214-shuangxi-v5-"
LIMIT = 1_048_576
GUARDS = ("detected", "penalised", "thinking_closed", "stopped", "tool_repeats",
          "tool_blocked", "kept_going", "collapsed", "storms")
COUNTERS = {
    "maya:requests_total": "requests", "maya:engine_alive": "alive",
    "llamacpp:requests_processing": "processing", "llamacpp:requests_deferred": "waiting",
    **{f"maya:loop_guard_{k}_total": k for k in GUARDS},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(name, mode, task):
    require(mode in MODES and name in suite.NAMES, "unknown configuration")
    return dict(model=ID + mode, stream=True, stream_options={"include_usage": True},
                reasoning_effort="max", messages=[{"role": "user", "content": task["prompt"]}],
                temperature=1.0 if name == "phone-demo" else 0.0, seed=task["seed"],
                return_progress=True, sse_ping_interval=1, reasoning_format="auto",
                chat_template_kwargs={"enable_thinking": True}, reasoning_control=True,
                timings_per_token=True)


def identity(catalog, expected):
    matches = [m for m in catalog["data"] if m["id"] == expected]
    require(len(matches) == 1, "Expected model missing. Check --v5-mode, placement and port.")
    model = matches[0]
    require(model["status"]["value"] == "loaded", "Expected engine is not ready")
    require(model["meta"]["n_ctx"] == LIMIT and model.get("context_length", LIMIT) == LIMIT,
            "Unexpected context limit")


def parse_stream(lines, model, start, now=time.perf_counter):
    """Time the first nonempty delta, visible body and [DONE]. Discard reasoning text."""
    first = body = end = finish = usage = timings = None
    reason_chars = length = 0
    parts = []
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            end = now()
            break
        packet = json.loads(data)
        require("error" not in packet and packet.get("model", model) == model,
                "Stream error or changed model")
        if packet.get("usage"):
            usage = packet["usage"]
        if packet.get("timings"):
            timings = packet["timings"]
        choices = packet.get("choices") or []
        require(len(choices) <= 1, "Expected one sequence")
        for c in choices:
            d = c.get("delta") or {}
            require(not d.get("tool_calls"), "Unexpected tool call")
            text = d.get("content") or ""
            reason = d.get("reasoning_content") or d.get("reasoning") or ""
            require(isinstance(text, str) and isinstance(reason, str), "Invalid text chunk")
            if text or reason:
                require(finish is None, "Text after finish")
                if first is None:
                    first = now()
                reason_chars += len(reason)
                if text:
                    if body is None:
                        body = now()
                    length += len(text)
                    require(length <= 500_000, "Body too large for this probe")
                    parts.append(text)
            if c.get("finish_reason") is not None:
                require(finish is None and c["finish_reason"] in ("stop", "length", "cancel"),
                        "Unexpected finish reason")
                finish = c["finish_reason"]
    require(end is not None and finish and first is not None and start <= first < end
            and usage is not None, "Incomplete stream, missing counts or missing [DONE]")
    prompt = usage["prompt_tokens"]
    count = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    require(all(type(x) is int for x in (prompt, count, cached))
            and 0 <= cached <= prompt <= LIMIT and count > 0
            and usage["total_tokens"] == prompt + count, "Invalid usage")
    engine_tps = (timings or {}).get("predicted_per_second")
    require(engine_tps is None or (type(engine_tps) in (int, float)
            and math.isfinite(engine_tps) and engine_tps >= 0), "Invalid engine rate")
    text = "".join(parts)
    flags = []
    if finish != "stop":
        flags.append("incomplete")
    if not reason_chars:
        flags.append("no_reasoning_delta")
    if not text.strip():
        flags.append("no_body")
    if cached:
        flags.append("warm_prefix")
    return dict(input_tokens=prompt, cached_tokens=cached, output_tokens=count,
                reasoning_chars=reason_chars, body_chars=len(text), stop=finish,
                first_s=round(first - start, 6), body_s=round(body - start, 6) if body is not None else None,
                wall_s=round(end - start, 6), decode_ms=round(1000 * (end - first), 6),
                stream_tps=round((count - 1) / (end - first), 6) if count > 1 else None,
                engine_tps=engine_tps, flags=flags, intervention_check="unknown"), text


def comparable(payload):
    """Change only the requested engine identifier, retaining the entire workload."""
    obj = {k: v for k, v in payload.items() if k != "model"}
    canonical = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def counts(data):
    """Allowlist only the status and loop guard counters in the pinned Maya version."""
    values = {}
    for raw in data.splitlines():
        line = raw.split()
        if not line or line[0] not in COUNTERS:
            continue
        key = COUNTERS[line[0]]
        require(len(line) == 2 and key not in values and line[1].isascii() and line[1].isdecimal(),
                "Unexpected guard metric")
        values[key] = int(line[1])
    require(values.keys() == set(COUNTERS.values()), "Missing Maya counters")
    return values


def snapshot(port, headers):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        client.request("GET", "/metrics/prometheus", headers=headers)
        response = client.getresponse()
        require(response.status == 200, f"Metrics HTTP {response.status}")
        raw = response.read(256 * 1024 + 1)
        require(len(raw) <= 256 * 1024, "Oversized metrics response")
        return counts(raw.decode("utf-8"))
    finally:
        client.close()


def idle(sample):
    return sample["alive"] == 1 and not sample["processing"] and not sample["waiting"]


def classify(before, after):
    if after is None or not idle(before) or not idle(after) or after["requests"] != before["requests"] + 1:
        return "unknown", None
    diff = {k: after[k] - before[k] for k in GUARDS}
    if min(diff.values()) < 0 or diff["detected"] != sum(diff[k] for k in ("penalised", "thinking_closed", "stopped")):
        return "unknown", None
    return ("intervened" if any(diff.values()) else "no_event"), diff


def annotate(record, before, after, diagnostic=False):
    outcome, events = classify(before, after)
    record.update(intervention_check=outcome, guard_delta=events)
    if outcome != "no_event":
        record["flags"].append("guard_" + outcome)
    if diagnostic or record["flags"]:
        record["stream_tps"] = record["engine_tps"] = None


def run_one(port, name, task, payload, credential=None):
    require(1024 <= port <= 65535, "Expected a loopback port in 1024..65535")
    headers = {"Content-Type": "application/json"}
    if credential:
        headers["Authorization"] = "Bearer " + credential
    # Direct loopback HTTP. No inherited proxy, redirects or retries.
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        client.request("GET", "/v1/models", headers=headers)
        catalog = client.getresponse()
        require(catalog.status == 200, f"Model lookup HTTP {catalog.status}")
        identity(json.loads(catalog.read(1_000_000)), payload["model"])
    finally:
        client.close()
    before = snapshot(port, headers)
    require(idle(before), "Use an idle, isolated V5 process. Nothing sent for inference.")
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=1500)
    try:
        data = json.dumps(payload, ensure_ascii=False).encode()
        start = time.perf_counter()
        client.request("POST", "/v1/chat/completions", data, headers)
        response = client.getresponse()
        require(response.status == 200, f"Completion HTTP {response.status}")
        record, text = parse_stream(response, payload["model"], start)
    finally:
        client.close()
    # A stream may finish just before the server finalizes its accounting. Never retry generation.
    after = None
    try:
        for _ in range(6):
            after = snapshot(port, headers)
            if idle(after) and after["requests"] > before["requests"]:
                break
            time.sleep(0.10)
    except (OSError, ValueError, http.client.HTTPException):
        after = None
    annotate(record, before, after, payload["model"] == ID + "audit")
    rules = "unscored" if record["stop"] != "stop" else suite.grade(name, task, text)
    return dict(schema=1, task=name, model=payload["model"], seed=payload["seed"],
                temperature=payload["temperature"], effort=payload["reasoning_effort"],
                request_sha256=hashlib.sha256(data).hexdigest(), workload_sha256=comparable(payload),
                body_sha256=hashlib.sha256(text.encode()).hexdigest(), rules=rules, **record), text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=suite.NAMES)
    p.add_argument("--mode", choices=MODES, default="narrow")
    p.add_argument("--data", type=Path, help="pinned dataset directory for external tasks")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--send", action="store_true", help="allow a loopback request. Otherwise preview only")
    p.add_argument("--out", type=Path, help="new metrics JSON file. Never contains the answer")
    p.add_argument("--show-answer", action="store_true", help="print the visible response as a JSON string")
    p.add_argument("--auth", action="store_true", help="send the first MAYA_API_KEY to this loopback server")
    args = p.parse_args()
    task = suite.workload(args.task, args.data)
    payload = request(args.task, args.mode, task)
    if not args.send:
        require(not args.out and not args.auth and not args.show_answer, "These options require --send")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if args.out:
        require(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),
                "Choose a new --out file under an existing directory")
    key = None
    if args.auth:
        key = os.environ.get("MAYA_API_KEY", "").split(",")[0].strip()
        require(key, "MAYA_API_KEY is empty")
    result, text = run_one(args.port, args.task, task, payload, key)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    print(rendered)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(rendered + "\n")
    if args.show_answer:
        print(json.dumps(text, ensure_ascii=False))
    if result["flags"] or result["rules"] in ("fail", "unscored"):
        raise SystemExit(2)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as exc:
        raise SystemExit(f"Probe failed: {exc}") from None
