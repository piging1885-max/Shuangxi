#!/usr/bin/env python3
"""Recompute the published single-stream rates. No model or network needed."""
import csv
from decimal import Decimal
from pathlib import Path


def summarize(rows):
    elapsed = Decimal(0)
    generation = Decimal(0)
    tokens = passed = graded = 0
    if not rows:
        raise ValueError("empty series")
    for i, r in enumerate(rows, start=1):
        n, reused, count = map(int, (r["input_tokens"], r["reused_tokens"], r["output_tokens"]))
        first, wall = map(Decimal, (r["first_s"], r["wall_s"]))
        if (int(r["turn"]) != i or not 0 <= reused <= n or count < 1 or
                not first.is_finite() or not wall.is_finite() or not 0 <= first < wall):
            raise ValueError(f"invalid timing or count on turn {i}")
        if r["body_s"] and not first <= Decimal(r["body_s"]) <= wall:
            raise ValueError("body time outside response")
        if r["check"] not in {"pass", "fail", "ungraded"}:
            raise ValueError("unknown grade")
        passed += r["check"] == "pass"
        graded += r["check"] != "ungraded"
        tokens += count
        elapsed += wall
        generation += wall - first
    return {
        "out": tokens, "elapsed": elapsed, "generation": generation,
        "decode": (tokens - len(rows)) / generation, "overall": tokens / elapsed,
        "grade": f"{passed}/{graded}" if graded else "ungraded",
    }


def collect():
    groups = {}
    with Path(__file__).with_name("timings.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups.setdefault(row["series"], []).append(row)
    return groups


if __name__ == "__main__":
    print("series         output    wall_s  decode_s    tok/s  incl. wait   check")
    for label, rows in collect().items():
        v = summarize(rows)
        print(f"{label:<14} {v['out']:>6} {v['elapsed']:>9.3f} {v['generation']:>9.3f} "
              f"{v['decode']:>8.3f} {v['overall']:>11.3f}   {v['grade']}")
