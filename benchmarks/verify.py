#!/usr/bin/env python3
"""Audit the published data on any machine. No service, model or network access."""
import argparse
import csv
import hashlib
from math import isfinite
from pathlib import Path
import re
from statistics import median

import report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = "logic predict format cs statistics tool boundary ledger memo".split()
REPEATS = "phone unix edit phone edit unix phone".split()
PAIRS = {"natural": ["stock", "narrow"], "controlled": ["stock", "narrow"],
         "dispatch": ["v5-record", "v5-replay", "b2-audit", "b2-replay"]}


def need(test, label):
    if not test:
        raise ValueError(label)


def check_files(root=ROOT):
    """Fail on moved, edited or missing published files. Extra local files are OK."""
    seen = set()
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_./-]+)", line)
        need(m is not None, "invalid SHA256SUMS entry")
        digest, name = m.groups()
        path = root / name
        need(name not in seen and path.resolve().is_relative_to(root.resolve())
             and not path.is_symlink() and path.is_file(), "unsafe or missing entry: " + name)
        need(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "checksum mismatch: " + name)
        seen.add(name)
    need({"benchmarks/v5.csv", "benchmarks/pairs.csv", "benchmarks/timings.csv",
          "benchmarks/long-answer.csv", "benchmarks/projections.csv", "benchmarks/transfers.csv",
          "benchmarks/dispatch.csv", "benchmarks/explore.html", "docs/shuangxi.svg",
          "sources.json", "patches/v5.patch", "benchmarks/verify.py"} <= seen, "incomplete SHA256SUMS")
    return len(seen)


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def timing(row):
    label = row.get("row") or row["mode"]
    start, body, end = (float(row[k]) for k in ("first_s", "body_s", "wall_s"))
    count = int(row["output_tokens"])
    need(0 < start <= body <= end and start < end and isfinite(end), label + " timing")
    need(float(row["temperature"]) == (1.0 if row["seed"] == "19174" else 0.0), label + " temperature")
    need(0 < int(row["reasoning_tokens"]) < count and int(row["body_chars"]) > 0
         and int(row["input_tokens"]) > 0 and int(row["seed"]) > 0, label + " counts")
    return count - 1, end - start


def natural(data):
    need([r["task"] for r in data] == PANEL + REPEATS, "unexpected suite or order")
    result = []
    for idx, r in enumerate(data):
        name = f"P{idx+1:02}" if idx < 9 else f"R{idx-8:02}"
        n, span = timing(r)
        load = float(r["load_s"])
        need(name == r["row"] and int(r["cached_tokens"]) == 0 and 0 < load and isfinite(load),
             name + " session")
        grade = r["check"]
        need(grade in ("pass", "review", "partial", "intervened"), name + " grade")
        if int(r["interventions"]):
            need(grade == "intervened" and not r["decode_ms"] and not r["backend_ms"]
                 and int(r["interventions"]) > 0, name + " invalid intervention")
            result.append(dict(r, tps=None, delta_ms=None))
            continue
        ms = float(r["decode_ms"])
        delta = abs(ms - float(r["backend_ms"]))
        need(grade != "intervened" and ms > 0 and float(r["backend_ms"]) > 0
             and abs(span * 1000 - ms) <= 1.001 and isfinite(delta), name + " clocks")
        result.append(dict(r, tps=n * 1000 / ms, delta_ms=delta))
    return result


def numeric(projections, transfers):
    formats = [("gate", k) for k in (11, 16, 17, 18, 22)] + [("down", 39)]
    missing = {(rank, op, fmt, width) for rank in range(2) for op, fmt in formats for width in range(1, 7)}
    for r in projections:
        key = int(r["card"]), r["operation"], int(r["ggml_type"]), int(r["positions"])
        need(key in missing and int(r["checked_calls"]) > 0 and int(r["checked_values"]) > 0
             and int(r["mismatches"]) == 0, "missing, duplicate or failed projection")
        missing.remove(key)
    need(not missing and [r["task"] for r in transfers] == ["clock", "edit"] * 2, "missing audit data")
    for i, r in enumerate(transfers, 1):
        calls = int(r["calls"])
        need(i == int(r["turn"]) and 0 < calls == int(r["checks"]) and 0 < int(r["rows"]) <= 6 * calls
             and int(r["rows"]) * 5120 == int(r["checked_values"]), "invalid transfer counts")
    return (len(projections), sum(int(r["checked_values"]) for r in projections),
            sum(int(r["checks"]) for r in transfers), sum(int(r["checked_values"]) for r in transfers))


def paired(data):
    need([(r["series"], r["mode"]) for r in data] ==
         [(key, mode) for key, modes in PAIRS.items() for mode in modes], "pair order")
    result = {}
    for name in PAIRS:
        subset = [r for r in data if r["series"] == name]
        keys = ["seed", "input_tokens", "temperature"]
        if name != "natural":
            keys += ["output_tokens", "reasoning_tokens", "body_chars"]
        for key in keys:
            need(len({r[key] for r in subset}) == 1, name + " mismatched " + key)
        for r in subset:
            n, span = timing(r)
            rate = n / span
            need(abs(rate - float(r["reported_tps"])) <= 0.000501, r["mode"] + " rate")
            if name == "dispatch":
                need(0 <= float(r["store_wait_ms"]) < 1000 * float(r["wall_s"]), "invalid wait")
            if name != "dispatch":
                need(0 <= int(r["dspark_accepted"]) <= int(r["dspark_offered"])
                     and int(r["policy_marks"]) == (12517 if name == "controlled" else 0)
                     and int(r["stream_match"]) == int(name == "controlled"), name + " diagnostics")
            label = ("live-" if name == "natural" else "") + r["mode"]
            result[label] = dict(r, tps=rate)
    return result


def dispatch(data):
    need([(r["mode"], int(r["layer"])) for r in data] ==
         [(mode, layer) for mode in ("b2-audit", "b2-replay") for layer in (0, 1)], "dispatch cases")
    for i, r in enumerate(data):
        n = int(r["dispatched"])
        need(0 < n <= int(r["eligible"]) and int(r["checked"]) == (n if i < 2 else 0)
             and n == int(data[i % 2]["dispatched"]), "dispatch coverage")
        times = [int(r[k]) for k in ("prepare_ns", "cpu_ns", "tail_ns")]
        need(min(times) >= 0 and sum(times) <= int(r["wall_ns"]), "dispatch timers")
    return sum(int(r["checked"]) for r in data)


def audit():
    runs = natural(rows("v5.csv"))
    modes = paired(rows("long-answer.csv") + rows("pairs.csv"))
    dispatch(rows("dispatch.csv"))
    counters = numeric(rows("projections.csv"), rows("transfers.csv"))
    old = {key: report.summarize(values) for key, values in report.collect().items()}
    need(set(old) == {"parallel-32k", "layered-32k", "baseline-zh", "parallel-zh", "layered-1m"},
         "missing earlier series")
    return runs, modes, old, counters


def describe(runs, modes, old, counters, details=False):
    if details:
        print("row task        out   think   first     body      wall     tok/s  check")
        for r in runs:
            rate = f"{r['tps']:.3f}" if r["tps"] is not None else "-"
            print(f"{r['row']} {r['task']:<10} {r['output_tokens']:>5} {r['reasoning_tokens']:>6} "
                  f"{r['first_s']:>7} {r['body_s']:>8} {r['wall_s']:>9}  {rate:>8}  {r['check']}")
    print("Historical V5, one stream. Decode counts reasoning. No new inference.")
    print(f"  {len(runs)} launches, load median {median(float(r['load_s']) for r in runs):.3f} s, "
          f"largest clock difference {max(r['delta_ms'] or 0 for r in runs):.3f} ms")
    p = runs[:9]
    passed = [r for r in p if r["check"] == "pass"]
    print(f"  Pilot: {len(passed)}/{len(p)} passed defined checks, "
          f"{sum(r['tps'] >= 20 for r in passed)}/{len(passed)} of those at >=20 tok/s")
    for r in p:
        if r["check"] != "pass":
            print(f"    {r['row']} {r['task']}: {r['check']}, {r['interventions']} interventions")
    for label in ("repeats", "phone", "unix", "edit"):
        values = [r["tps"] for r in runs[9:] if r["tps"] is not None
                  and (label == "repeats" or r["task"] == label)]
        print(f"  {label:<8} n={len(values)}  median {median(values):.3f}  "
              f"range {min(values):.3f}..{max(values):.3f} tok/s")
    for x, y in [("live-stock", "live-narrow"), ("stock", "narrow"), ("v5-record", "b2-replay")]:
        a, b = modes[x], modes[y]
        print(f"  {x} -> {y}: {a['tps']:.3f} -> {b['tps']:.3f} tok/s "
              f"({b['tps']/a['tps']-1:+.2%}), wall {float(b['wall_s'])-float(a['wall_s']):+.3f} s")
    print("  Separate numerical audit: %d bins, %d projection values, %d transfers, %d transfer values" % counters)
    waits = [float(modes[key]["store_wait_ms"]) for key in PAIRS["dispatch"]]
    print("  B2 series expert-store wait (ms):", *waits)
    if details:
        for row in rows("dispatch.csv")[2:]:
            parts = [int(row[key]) / int(row["dispatched"]) / 1000
                     for key in ("prepare_ns", "cpu_ns", "tail_ns", "wall_ns")]
            print(f"  B2 layer {row['layer']} mean prepare / CPU / tail / wall (us):",
                  " / ".join(f"{v:.1f}" for v in parts))
    print("Earlier profiles, separate workloads")
    for key, entry in old.items():
        print(f"  {key:<14} {entry['decode']:.3f} tok/s  {entry['elapsed']:.3f} s  {entry['grade']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details", action="store_true", help="print V5 data row by row")
    args = p.parse_args()
    print("Verified SHA-256 for", check_files(), "published files.")
    describe(*audit(), details=args.details)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as error:
        raise SystemExit(f"Verification failed: {error}") from None
