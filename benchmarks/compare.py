#!/usr/bin/env python3
"""Describe stock/narrow pairs in the order probed. No engine, network or winner selection."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

import probe
import suite

A, B = (probe.ID + x for x in ("stock", "narrow"))
require = probe.require


def read(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 65536,
            "Expected a small metrics file")
    return json.loads(path.read_bytes(), object_pairs_hook=suite.unique)


def validate(r):
    require(type(r) is dict and r["schema"] == 1 and r["model"] in (A, B), "Expected V5 stock or narrow")
    require(r["effort"] == "max" and r["task"] in suite.NAMES, "Unexpected effort or task")
    require(r["stop"] == "stop" and r["intervention_check"] == "no_event" and r["flags"] == []
            and r["guard_delta"] == dict.fromkeys(probe.GUARDS, 0)
            and r["cached_tokens"] == 0, "Incomplete or flagged sample. Preserve it separately.")
    require(r["rules"] in {"pass", "review", "fail"}, "Missing rule check")
    require(all(type(r[k]) is int and r[k] > 0 for k in
                ("input_tokens", "output_tokens", "body_chars", "reasoning_chars", "seed")), "Invalid counts")
    require(all(re.fullmatch(r"[0-9a-f]{64}", r[k]) for k in
                ("request_sha256", "body_sha256", "workload_sha256")), "Invalid digest")
    require(all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] > 0 for k in
                ("first_s", "body_s", "wall_s", "stream_tps", "decode_ms")), "Invalid timer")
    span = r["wall_s"] - r["first_s"]
    require(0 < r["first_s"] <= r["body_s"] <= r["wall_s"] and span > 0
            and abs(1000 * span - r["decode_ms"]) <= 0.00101 and
            math.isclose(1000 * (r["output_tokens"] - 1) / r["decode_ms"], r["stream_tps"],
                         rel_tol=0.00001, abs_tol=0.000001), "Inconsistent timer or speed")


def pairs(records):
    require(len(records) >= 2 and not len(records) % 2, "Provide paired files, in collection order")
    for row in records:
        validate(row)
    for key in ("task", "input_tokens", "workload_sha256", "seed", "temperature"):
        require(len({r[key] for r in records}) == 1, "Different " + key)
    result = []
    for i in range(0, len(records), 2):
        left, right = records[i:i + 2]
        require(left["model"] != right["model"], f"Pair {1+i//2} needs one run of each mode")
        a, b = (left, right) if left["model"] == A else (right, left)
        result.append(dict(order="AB" if left is a else "BA", rules=a["rules"] + "/" + b["rules"],
                           rate=b["stream_tps"] / a["stream_tps"] - 1,
                           wall=b["wall_s"] - a["wall_s"], body=b["body_s"] - a["body_s"],
                           out=b["output_tokens"] - a["output_tokens"],
                           think=b["reasoning_chars"] - a["reasoning_chars"],
                           chars=b["body_chars"] - a["body_chars"], same=b["body_sha256"] == a["body_sha256"]))
    return result


def describe(records):
    results = pairs(records)
    print("A=stock B=narrow. All changes are B relative to A. Positive seconds mean a longer wait.")
    print("Task", records[0]["task"], "| rules A/B | rate | body s | wall s | tokens | think chars | body chars | same body")
    for i, p in enumerate(results, 1):
        print(f"{i:2} {p['order']}  {p['rules']:>13}  {p['rate']:+.2%}  {p['body']:+.3f}  {p['wall']:+.3f}"
              f"  {p['out']:+d}  {p['think']:+d}  {p['chars']:+d}  {p['same']}")
    for label in ("AB", "BA", "all"):
        subset = [r for r in results if r["order"] == label or label == "all"]
        if subset:
            print(f"Median {label}, n={len(subset)}: {median(r['rate'] for r in subset):+.2%} decode, "
                  f"{median(r['wall'] for r in subset):+.3f} s wall")
    print("Natural runs only. No guard event counted. Review both answers and server diagnostics.")
    if len(results) < 2 or len({r["order"] for r in results}) == 1:
        print("Order effects unchecked. Collect the opposite order too.")
    if any(r["rules"] == "fail" for r in records):
        print("At least one rule failed. Retain the result and investigate.")
        return 2
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path, help="one task, chronological pairs AB and/or BA")
    args = p.parse_args()
    require(len({p.resolve() for p in args.files}) == len(args.files), "Duplicate input path")
    return describe([read(p) for p in args.files])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Cannot compare: {exc}") from None
