#!/usr/bin/env python3
"""Rebuild Shuangxi from an independent, trusted Maya SYCL build tree.

Use a fresh output directory. No model, service or network is required.
All profiles share a base. Any source drift is a hard error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PIN = "a47693dba72018486d0ead05cc4243b8ca73ea85"
GPU = ("src/ds4/ds4_model.cu", "src/ds4/ds4_kernels.cu", "src/ds4/ds4_gguf.cu")
CPU = "src/kernels/cpu/iq_avx2.cpp"
MAIN = "src/ds4/ds4_main.cpp"
V5_HEADER = "critical_path.hpp"
FILES = GPU + (CPU,)
HEADERS = ("ws_ds41_lora.hpp", "ws_index_multi.hpp", "ws_index_xmx.hpp")
PROFILES = ("parallel", "layered", "v5")
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n")


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trusted_source(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path.read_bytes()) == expected,
            f"expected pinned Maya source: {path.name}")


def read(path):
    require(path.is_file() and not path.is_symlink(), f"missing or linked file: {path.name}")
    data = path.read_bytes()
    require(b"\r" not in data, f"{path.name} requires LF line endings")
    return data.decode("utf-8")


def apply_patch(files, delta):
    """Strict forward patcher for these UTF-8 unified diffs. No offsets or fuzz."""
    lines = delta.splitlines(keepends=True)
    i, seen = 0, set()
    result = files.copy()
    while i < len(lines):
        name = lines[i][6:].rstrip("\n")
        require(name in FILES + (MAIN,) and name in files and name not in seen and i + 1 < len(lines)
                and lines[i] == f"--- a/{name}\n" and lines[i+1] == f"+++ b/{name}\n",
                "invalid, unknown or repeated file in patch")
        seen.add(name)
        before = files[name].splitlines(keepends=True)
        i += 2
        pos, output, hunks = 0, [], 0
        while i < len(lines) and not lines[i].startswith("--- a/"):
            m = HUNK.fullmatch(lines[i])
            require(m, f"invalid hunk for {name}")
            start, count, dest, size = (int(v or "1") for v in m.groups())
            left = start - int(count > 0)
            require(pos <= left <= len(before), "overlapping or misplaced hunk")
            output.extend(before[pos:left])
            pos, out = left, len(output)
            require(out == dest - int(size > 0), "misplaced output")
            i += 1
            while pos - left < count or len(output) - out < size:
                require(i < len(lines) and lines[i][0] in " +-", "truncated patch")
                marker, body = lines[i][0], lines[i][1:]
                if marker != "+":
                    require(pos < len(before) and before[pos] == body, f"context mismatch: {name}")
                    pos += 1
                if marker != "-":
                    output.append(body)
                i += 1
            require(pos - left == count and len(output) - out == size, "wrong hunk size")
            hunks += 1
        require(hunks, "empty patch section")
        result[name] = "".join(output + before[pos:])
    require(seen, "empty patch")
    return result


def fingerprint(files):
    """Keep the exact historical byte convention, ignoring local directory names."""
    pairs = sorted((Path(name).name, digest(text.encode())) for name, text in files.items())
    require(len(pairs) == len(set(n for n, _ in pairs)), "ambiguous bundle names")
    return digest(repr(pairs).encode("ascii"))


def checked_sources(originals, profile):
    manifest = json.loads(read(ROOT / "sources.json"))
    require(profile in PROFILES and manifest["upstream"] == PIN, "unknown profile or revision")
    v5 = profile == "v5"
    require(set(originals) == set(FILES) | ({MAIN} if v5 else set())
            and set(manifest["files"]) == set(FILES), "unexpected source list")
    require(set(manifest["includes"]) == set(HEADERS), "unexpected header list")
    headers = {n: read(ROOT / "include" / n) for n in HEADERS}
    for n, h in headers.items():
        require(digest(h.encode()) == manifest["includes"][n], f"header differs: {n}")
    sources = {n: read(originals[n]) for n in FILES}
    stages = ("input", "common", "parallel", "v5") if v5 else ("input", "common", profile)
    for stage in stages:
        if stage == "v5":
            extra = manifest["v5"]
            sources[MAIN] = read(originals[MAIN])
            headers[V5_HEADER] = read(ROOT / "include" / V5_HEADER)
            require(digest(sources[MAIN].encode()) == extra["main_input"], "unexpected Maya main")
            require(digest(headers[V5_HEADER].encode()) == extra[V5_HEADER], "v5 header differs")
        if stage != "input":
            sources = apply_patch(sources, read(ROOT / "patches" / (stage + ".patch")))
        for n, text in sources.items():
            expected = extra["main_result"] if n == MAIN else manifest["files"][n][stage]
            require(digest(text.encode()) == expected,
                    f"{n} differs at {stage}. Check the pinned Maya commit and Intel source pass.")
    if v5:
        bundle = {**sources, **headers}
        require(fingerprint({n: t for n, t in bundle.items() if n != MAIN}) == extra["core"]
                and fingerprint(bundle) == extra["bundle"], "v5 bundle differs")
    return sources, headers


def unique(values, desc):
    require(len(values) == 1, f"expected one {desc}, got {len(values)}")
    return values[0]


def plan(commands, originals, output):
    """Reuse only icpx invocations of Maya's Ninja target. Do not run a shell."""
    link = unique([v for v in commands if " -o maya-ds4 " in v], "link command")
    args = shlex.split(link)
    require(args[:2] == [":", "&&"] and args[-2:] == ["&&", ":"], "unexpected link rule")
    driver = args[2]
    require(Path(driver).name in ("icpx", "icpx-cc"), "expected an Intel icpx build")
    args = [x for x in args[2:-2] if not x.startswith("-Wl,--dependency-file=")]
    require(not set(args) & {"&&", "||", ";", "|", ">", "<"}, "unsupported link commands")
    jobs = []
    for name in FILES + ((MAIN,) if MAIN in originals else ()):
        source, filename = originals[name], Path(name).name
        candidates = [shlex.split(line) for line in commands if line.endswith(filename)
                      and " -c " in line and (name != CPU or "maya_kernels_cpu.dir" in line)]
        cmd = unique([v for v in candidates if Path(v[-1]) == source], filename)
        require(cmd[0] == driver and cmd[-2] == "-c" and cmd.count("-o") == 1
                and "-MD" in cmd and cmd.index("-MD") < cmd.index("-o"), "unexpected compile rule")
        obj = cmd[cmd.index("-o")+1]
        require(obj.endswith("/" + filename + ".o"), "unexpected compiler output")
        dest = str(output / (filename + ".o"))
        cc = cmd[:cmd.index("-MD")] + ["-iquote", str(source.parent), "-iquote", str(output)]
        require("-o" not in cc and "-c" not in cc, "unexpected output flag")
        jobs.append((cc, str(output / filename), dest))
        if name == CPU:
            require(args.count("libmaya_kernels_cpu.a") == 1, "missing CPU library")
            args.insert(args.index("libmaya_kernels_cpu.a"), dest)
        else:
            require(args.count(obj) == 1, "missing SYCL object")
            args[args.index(obj)] = dest
    require(args.count("-o") == 1 and args[args.index("-o")+1] == "maya-ds4", "unexpected link output")
    args[args.index("-o")+1] = str(output / "shuangxi-ds4")
    args[1:1] = ["--offload-compress", "--offload-compression-level=5"]
    return jobs, args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="clean pinned Maya source")
    ap.add_argument("--build", type=Path, required=True, help="configured Maya Intel Ninja build")
    ap.add_argument("--profile", choices=PROFILES, required=True)
    ap.add_argument("--out", type=Path, help="new directory, required unless using --verify")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="verify sources in memory, no compiler")
    mode.add_argument("--prepare", action="store_true", help="emit sources without compiling")
    mode.add_argument("--syntax", action="store_true", help="run icpx syntax checks without linking")
    a = ap.parse_args()
    build = a.build.resolve(strict=True)
    src = a.source.resolve(strict=True)
    trusted_source(src / "CMakeLists.txt", "62698e10fb57bed166423c7aeeef3009bea6d6d85000949fe0ede486371377fb")
    trusted_source(src / "tools/intel_src_pass.py", "0f3d914ba012ecc787549a64239839448deb082f88202ba51079b4f83203a141")
    orig = {n: build / "intel_src" / n for n in GPU}
    orig[CPU] = src / CPU
    if a.profile == "v5":
        orig[MAIN] = src / MAIN
    sources, headers = checked_sources(orig, a.profile)
    print(f"{a.profile} verified {len(sources)} source files and {len(headers)} headers", flush=True)
    print("Bundle SHA-256:", fingerprint({**sources, **headers}), flush=True)
    if a.verify:
        return
    require(a.out is not None and not a.out.is_symlink(), "choose a fresh --out directory")
    out = a.out.resolve()
    require(not out.exists() and src not in out.parents and build not in out.parents and ROOT not in out.parents,
            "choose a new output outside Shuangxi and the Maya source and build trees")
    if not a.prepare:
        shim = build / "libmaya-onemkl.so"
        if not a.syntax:
            require(shim.is_file() and not shim.is_symlink(), "build Maya with oneMKL first")
        lines = subprocess.check_output(["ninja", "-t", "commands", "maya-ds4"], cwd=build, text=True)
        jobs, linker = plan(lines.splitlines(), orig, out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, body in {**headers, **sources}.items():
        with (out / Path(name).name).open("xb") as stream:
            stream.write(body.encode("utf-8"))
    if a.prepare:
        return
    for cc, path, dest in jobs:
        print("Checking" if a.syntax else "Compiling", Path(path).name, flush=True)
        flags = ["-fsyntax-only"] if a.syntax else ["-o", dest, "-c"]
        subprocess.run(cc + flags + [path], cwd=build, check=True)
    if not a.syntax:
        subprocess.run(linker, cwd=build, check=True)
        shutil.copyfile(shim, out / shim.name)
        (out / "shuangxi.profile").write_text(a.profile + "\n", encoding="ascii")
        print("Built", out / "shuangxi-ds4")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Shuangxi: {error}")
