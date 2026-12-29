"""Mix a Maya prior with three independent task histograms. Standard library only."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys


ROW = struct.Struct("<384I")
LAYERS = 40


def load(path):
    if not path.is_file() or path.stat().st_size not in (LAYERS * ROW.size, 43 * ROW.size):
        raise ValueError(f"{path.name}: expected 40 or 43 rows of 384 little-endian counts")
    with path.open("rb") as file:
        return list(ROW.iter_unpack(file.read(LAYERS * ROW.size)))


def proportions(row):
    total = sum(row)
    if total == 0:
        raise ValueError("missing routing observations for a layer")
    return [value / total for value in row]


def blend(prior, plan, code, dialog):
    """Scale each layer separately so that long tasks do not outweigh short ones."""
    result = bytearray()
    for rows in zip(prior, plan, code, dialog, strict=True):
        columns = zip(*map(proportions, rows), strict=True)
        result.extend(ROW.pack(*(round(10_000_000 * (0.5 * p + 0.5 * sum((a, b, c)) / 3))
                                 for p, a, b, c in columns)))
    if len(result) != LAYERS * ROW.size:
        raise ValueError("incomplete trunk")
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    for task in ("plan", "code", "dialog"):
        parser.add_argument(task, type=Path, help="counts for this task alone, not cumulative")
    parser.add_argument("--out", required=True, type=Path, help="a new file, never overwritten")
    args = parser.parse_args()
    result = blend(*map(load, (args.prior, args.plan, args.code, args.dialog)))
    with args.out.open("xb") as out:
        out.write(result)
    print(hashlib.sha256(result).hexdigest(), args.out.name)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, struct.error) as error:
        sys.exit(f"calibrate: {error}")
