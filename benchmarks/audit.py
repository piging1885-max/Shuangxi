#!/usr/bin/env python3
"""Read only cumulative numeric counters from a single V5 audit-mode process."""
import argparse
from pathlib import Path
import re


def summary(lines):
    seen = {}
    bus = None
    expected = {(rank, code, width) for rank in range(2) for code in (11, 16, 17, 18, 22, 39)
                for width in range(1, 7)}
    for line in lines:
        if not line.startswith(("SXGE ", "SXMX ", "SXBUS ")):
            continue
        if not re.fullmatch(r"SX(?:GE|MX|BUS)( [0-9]{1,20}){4,8}\n?", line):
            raise ValueError("Unexpected diagnostic line")
        op, *fields = line.split()
        mode, *row = map(int, fields)
        if mode != 1:
            raise ValueError("Expected audit mode")
        if op == "SXBUS":
            calls, tested, counts = row
            if (calls < 1 or calls != tested or counts > 6 * calls
                    or bus and (calls < bus[0] or counts < bus[1])):
                raise ValueError("Incomplete or reset transfer check")
            bus = (calls, counts)
            continue
        rank, code, width, calls, tests, values, bad = row
        key = (rank, code, width)
        if (key not in expected or (code == 39) != (op == "SXMX")
                or not 0 < calls == tests or bad or not values):
            raise ValueError("Unexpected shape, incomplete comparison or numerical mismatch")
        before = seen.get(key, (0, 0))
        if calls < before[0] or values < before[1]:
            raise ValueError("Projection counters reset")
        seen[key] = calls, values
    if not seen or not bus or not bus[1] or {k[0] for k in seen} != {0, 1}:
        raise ValueError("No complete two-card audit evidence yet")
    return {"bins": len(seen), "values": sum(n for _, n in seen.values()),
            "transfers": bus[0], "transfer_values": 5120 * bus[1], "missing": sorted(expected - seen.keys())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    a = p.parse_args()
    try:
        if a.log.is_symlink() or not a.log.is_file() or a.log.stat().st_size > 5 * 1024**2:
            raise ValueError("Expected one short audit log")
        with a.log.open(encoding="utf-8", errors="replace") as f:
            info = summary(f)
        print(f"Projection bins {info['bins']}/72. Compared {info['values']:,} values.")
        print(f"Transfers {info['transfers']:,}. Checked {info['transfer_values']:,} values.")
        print("No mismatches reported in observed counters. Check the request also finished successfully.")
        if info["missing"]:
            print("Partial coverage. Unseen (card, type, positions):", info["missing"])
            raise SystemExit(2)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Audit unavailable: {exc}") from None
