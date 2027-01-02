#!/usr/bin/env python3
"""Check the report offline, optionally reconstruct all profiles without weights or a GPU."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import median
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import build
import verify


def inputs(source, download):
    manifest = json.loads(build.read(ROOT / "sources.json"))
    expected = ("CMakeLists.txt", "tools/intel_src_pass.py", *build.GPU, build.MAIN, build.CPU)
    build.require(manifest["upstream"] == build.PIN and set(manifest["pristine"]) == set(expected),
                  "Unexpected upstream revision or input set")
    for name in expected:
        sha = manifest["pristine"][name]
        path = source / name
        if download:
            url = f"https://raw.githubusercontent.com/mw00/MayaEngine/{build.PIN}/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(4 * 1024 * 1024)
            build.require(build.digest(data) == sha, "Upstream content mismatch: " + name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        build.trusted_source(path, sha)
    build.trusted_source(source / "tools/intel_src_pass.py",
                         "0f3d914ba012ecc787549a64239839448deb082f88202ba51079b4f83203a141")


def reconstruct(local=None):
    """Re-run the pinned Intel source transformation with fresh, disposable inputs."""
    with tempfile.TemporaryDirectory(prefix="shuangxi-check-") as scratch:
        tmp = Path(scratch).resolve()
        src = tmp / "maya" if local is None else local.resolve(strict=True)
        inputs(src, local is None)
        output = tmp / "converted"
        subprocess.run([sys.executable, "-IB", "-X", "utf8", str(src / "tools/intel_src_pass.py"),
                        "--root", str(src), "--out", str(output / "intel_src"), *build.GPU],
                       cwd=tmp, check=True)
        for profile in build.PROFILES:
            subprocess.run([sys.executable, "-IB", str(ROOT / "build.py"), "--source", str(src),
                            "--build", str(output), "--profile", profile, "--verify"],
                           cwd=tmp, check=True)
    print("All source bundles verified. No compilation or inference was performed.")


def dashboard(destination, evidence):
    """Create a portable, offline view, using only verified repository data."""
    path = destination.expanduser()
    build.require(path.suffix.lower() == ".html" and not path.is_symlink(),
                  "Choose an HTML file, not a symlink")
    runs, modes, _, counters = evidence
    repeats = [r['tps'] for r in runs if r['row'].startswith("R") and r["tps"] is not None]
    data = dict(runs=runs, modes=modes, counters=counters, median=median(repeats))
    page = build.read(ROOT / "benchmarks" / "explore.html")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    for marker, replacement in [("<!--PANORAMA-->", build.read(ROOT / "docs" / "shuangxi.svg")),
                                ("/*REPORT*/null", encoded)]:
        build.require(page.count(marker) == 1, "Unexpected report template")
        page = page.replace(marker, replacement)
    raw = page.encode("utf-8")
    if path.is_file() and path.stat().st_size == len(raw) and path.read_bytes() == raw:
        print("Report already matches:", path)
        return
    with path.open("xb") as f:
        f.write(raw)
    print("Open locally in a browser:", path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details", action="store_true", help="print each recorded V5 trial")
    p.add_argument("--html", type=Path, help="write a standalone, offline HTML report to a new file")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--source", type=Path, help="use a local, pinned MayaEngine source tree")
    g.add_argument("--fetch-sources", action="store_true",
                   help="fetch seven pinned files from GitHub and run the verified upstream Intel converter")
    args = p.parse_args()
    print("Verified SHA-256 for", verify.check_files(), "published files.")
    evidence = verify.audit()
    verify.describe(*evidence, details=args.details)
    if args.fetch_sources or args.source is not None:
        sys.stdout.flush()
        reconstruct(args.source)
    if args.html is not None:
        dashboard(args.html, evidence)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, csv.Error, TypeError, ArithmeticError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Reproduction failed: {exc}") from None
