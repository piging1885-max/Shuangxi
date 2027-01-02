#!/usr/bin/env python3
"""Validate a DeepSeek 1214 IQ3 pack, or explicitly start a loopback Maya server."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from build import PROFILES, ROOT, read, require, trusted_source

TRUNK = tuple(f"DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-{i:05d}-of-00007.gguf" for i in range(1, 8))
TABLES = tuple(f"DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-{i:05d}-of-00005.gguf" for i in (4, 5))
DRAFT = ("dspark-xs2.json", "dspark-xs2.bin")
PACK_SHA = "70e3bcd16d174c9ac5a6991fec353ac84ad4566e88ba22e3f8259ec390fdb1a9"
SERVER_SHA = "47c6108eca0c4c7f8f8a912e1c8f9a18a9c730fc0b1bdb9b8d0cc4b71c85aa53"
MAYA_PROFILE_SHA = "44fb8ea94ba449b1eb2218e867453ff432613ac7fa285ba7087bd683296c97e2"
BALANCED_SHA = "0f6d08ece174338ea62d4c8a937349e5f24ddf8493d9137439bdb5e87332d74c"
LOOPBACK = "127.0.0.1"


def expert_options(ap):
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--expert-preset", choices=("balanced", "maya"),
                       help="Shuangxi benchmark counts (default: balanced) or original Maya counts")
    group.add_argument("--expert-profile", type=Path, help="custom read-only 40 x 384 uint32 counts")


def select_experts(src, preset=None, custom=None):
    """Select startup counts independently of the parallel/layered engine build."""
    if custom is not None:
        require(preset is None, "select a preset or a custom file")
        path = custom.resolve(strict=True)
        name = "custom"
        expected = None
    elif preset == "maya":
        path, name, expected = src / "data/expert-profile-ds4.bin", "maya", MAYA_PROFILE_SHA
    else:
        require(preset in (None, "balanced"), "unknown expert preset")
        path, name, expected = ROOT / "profiles/balanced.bin", "balanced", BALANCED_SHA
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == 40 * 384 * 4,
            f"{name}: expected 40 x 384 uint32 counts")
    if expected:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                f"{name}: expert profile checksum mismatch")
    return path, name


def normalize(text):
    """Only remove the two leading singleton axes of the 42 known matrices."""
    widths = {"attn.wo_b": 8192, "ffn.shared_experts.w2": 2304}
    expected = {f"layers.{i}.{role}.weight": (width, 8 <= i <= 28)
                for i in range(40) for role, width in widths.items()}
    seen, result = set(), []
    for line in text.splitlines(keepends=True):
        row = line.split()
        if len(row) >= 2 and row[0] == "t" and row[1] in expected:
            key = row[1]
            width, extra = expected[key]
            shape = (1, 1, 5120, width) if extra else (5120, width)
            require(key not in seen and len(row) == 6 + len(shape) and row[2] == "Q8_0"
                    and tuple(map(int, row[6:])) == shape and int(row[5]) == 5120 * width // 32 * 34,
                    f"unexpected IQ3 tensor layout: {key}")
            seen.add(key)
            if extra:
                line = " ".join(row[:6] + row[8:]) + "\n"
        result.append(line)
    require(seen == expected.keys(), "incomplete IQ3 matrix index")
    return "".join(result)


def check_layout(text):
    tensors = [line.split() for line in text.splitlines() if line.startswith("t ")]
    require(len(tensors) == 48529 and any(row[1].startswith("mtp.0.") for row in tensors),
            "expected 1214 IQ3 including the DSpark drafter")
    tables = [row for row in tensors if row[1].endswith(".engram.embed.weight")]
    for layer, rows in ((1, 384006168), (14, 384016682)):
        require(len(tables) == 2 and any(row[1] == f"layers.{layer}.engram.embed.weight"
                and row[2] == "Q6_K" and row[6:] == [str(rows), "256"]
                and int(row[5]) == rows * 210 for row in tables), "unexpected Engram layout")


def verify_weights(model, drafter, tables, full):
    manifest = json.loads(read(ROOT / "weights.json"))
    require(set(manifest) == set(TRUNK + TABLES + DRAFT), "incomplete weight manifest")
    paths = [model / name for name in TRUNK[:6]] + [drafter / name for name in DRAFT]
    paths.extend([tables / name for name in TABLES] if tables else [model / TRUNK[6]])
    for path in paths:
        info = manifest[path.name]
        require(path.is_file() and path.stat().st_size == info["bytes"], f"missing or wrong size: {path.name}")
        if full or path.name == DRAFT[0]:
            print("Checking", path.name, flush=True)
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(block)
            require(h.hexdigest() == info["sha256"], f"checksum mismatch: {path.name}")


def pack_args(src, pack, model, drafter, tables):
    cmd = [sys.executable, "-B", "-s", str(src / "tools/ds4/pack_gguf.py"),
           "--model", str(model), "--out", str(pack), "--shards"]
    if tables:
        cmd.extend([*TRUNK[:6], "--without", TRUNK[6], "--engram", str(tables)])
    else:
        cmd.extend(TRUNK)
    # An empty, private path prevents auto-discovery of an unrelated vision tower.
    return cmd + ["--drafter", str(drafter / DRAFT[0]), "--vision", str(pack.parent / "text-only")]


V5_MODES = ("stock", "narrow", "narrow-usm", "audit")


def model_id(profile, mode=None, placement="balanced"):
    """Expose the V5 work policy in /v1/models, keeping both earlier API IDs."""
    name = f"deepseek-1214-shuangxi-{profile}"
    if profile == "v5":
        name += "-" + (mode or "narrow")
        if placement != "balanced":
            name += "-" + placement
    return name


def recipe(profile, pack, placement, v5_mode=None):
    require(profile in PROFILES, "unrecognized build profile")
    require(v5_mode is None or (profile == "v5" and v5_mode in V5_MODES),
            "--v5-mode requires a v5 engine and a known mode")
    parallel = profile in ("parallel", "v5")
    env = dict(
        ONEAPI_DEVICE_SELECTOR="level_zero:gpu", ZES_ENABLE_SYSMAN="1",
        SYCL_UR_USE_LEVEL_ZERO_V2="0", MAYA_SYCL_MULTI_DEVICE="1", MAYA_SYCL_GEMM="mkl",
        MAYA_DS4_WATCHDOG_S="2400", MAYA_DS4_LATE_MB="1024", MAYA_SERVER_LOG="0",
        MAYA_DS4_HC_FUSE="2", MAYA_DS4_ROUTE_FUSE="2", MAYA_DS4_KV_ONE="1",
        MAYA_DS4_FIN_FOLD="1", MAYA_DS4_DECODE_TRIM="6", MAYA_DS4_DRAFT_COST="1",
        SHUANGXI_Q8_PATH="222222", WS_IQ3_Q3_1T="1", WS_1214_Q8_EXACT="1", WS_1214_EXPERT_TILE="0",
        DS4_STORE_GROW_GB="14", DS4_STORE_FLOOR_GB="10", DS4_STORE_ROOM_GB="21",
        DS4_STORE_SPARE="0", DS4_BORROW="1",
    )
    args = ["--pack", str(pack), "--tp", "2" if parallel else "1", "--threads", "on",
            "--gpus", "0,1", "--max-context", "131072" if profile == "parallel" else "1048576",
            "--prefill-chunk", "16384", "--reserve-mib", "2304", "--expert-profile", str(placement),
            "--profile-readonly", "--cpu-threads", "0", "--dspark", "on", "--suffix-draft", "3",
            "--mmap-experts", "on", "--ssd-cache", "156", "--ssd-policy", "lru",
            "--dspark-conf", "0.32", "--vision", "off"]
    if parallel:
        env.update(
            MAYA_DS4_TP_GGUF_UNEVEN="1", MAYA_DS4_TP_CHECK="1", MAYA_DS4_TP_ERROR="1",
            DS4_LANE_CHECK="1", DS4_AR_P2P="0", DS4_AR_POST="1", DS4_AR_F16="0",
            DS4_AR_Q8="0", DS4_AR_DMA="0", DS4_AR_FUSE_HC="0", DS4_AR2="0",
            DS4_AR2_DECODE="0", DS4_XFER_TIMEOUT_S="45", DS4_FLOW_TP="1",
            DS4_TP_BORROW="1", DS4_FLOW_DOWN_PART="1", DS4_MK_SPLIT="0",
            DS4_LAST_WINDOW="1", DS4_RECENT="0", DS4_CACHE_DECAY="0.50",
            DS4_CACHE_BONUS="3", DS4_CACHE_MARGIN="1.40", DS4_CACHE_INFLIGHT="4",
            DS4_CACHE_THREADS="2", WS_SX_ROTATE="1", WS_SX_POST="1",
            DS4_MOE_LATE_PART="1", DS4_LATE_POST="1",
        )
    else:
        env.update(DS4_SPLIT="10,30", WS_1214_XMX_INDEX="3", WS_IQ3_T1="1")
        args.append("--repeatable")
    if profile == "v5":
        # The historical 21.65 pair used stock/stock and narrow/narrow on ONE build.
        # The later repeat series also exported the host import flag.
        policy = {"stock": "stock", "audit": "check"}.get(v5_mode, "narrow")
        env.update(SX_PATH="0", SX_GATE_WORK=policy, SX_MX_WORK=policy,
                   DS4_RHELPER_SKIP_OUT=str(pack.parent / "sx-slots"))
        if v5_mode == "narrow-usm":
            env["SYCL_USM_HOSTPTR_IMPORT"] = "1"
    return args, env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="pinned Maya checkout")
    ap.add_argument("--engine", type=Path, required=True, help="Shuangxi build output directory")
    ap.add_argument("--model", type=Path, required=True, help="directory of Huihui IQ3 shards")
    ap.add_argument("--drafter", type=Path, required=True, help="directory of DSpark JSON and BIN")
    ap.add_argument("--split-engram", type=Path, help="optional separate directory of the two XS tables")
    ap.add_argument("--v5-mode", choices=V5_MODES,
                    help="v5 only. stock, narrow (default), narrow-usm or numerical audit")
    expert_options(ap)
    ap.add_argument("--hash-weights", action="store_true", help="stream every selected file through SHA-256")
    ap.add_argument("--serve", action="store_true", help="start the local server after pack validation")
    ap.add_argument("--port", type=int, default=8095, help="loopback port for --serve")
    a = ap.parse_args()
    require(sys.platform.startswith("linux") and os.geteuid() != 0, "run as a non-root Linux user")
    require(1024 <= a.port <= 65535, "port must be in 1024..65535")
    src, engine, model, drafter = (p.resolve(strict=True) for p in (a.source, a.engine, a.model, a.drafter))
    tables = a.split_engram.resolve(strict=True) if a.split_engram else None
    if tables:
        require({p.name for p in tables.glob("*.gguf")} == set(TABLES),
                "put just the two XS table GGUFs in --split-engram")
    profile = read(engine / "shuangxi.profile").strip()
    require(profile in PROFILES, "invalid profile")
    require(a.v5_mode is None or profile == "v5", "--v5-mode requires a v5 engine")
    exe = engine / "shuangxi-ds4"
    require(exe.is_file() and os.access(exe, os.X_OK) and (engine / "libmaya-onemkl.so").is_file(),
            "incomplete engine directory")
    trusted_source(src / "tools/ds4/pack_gguf.py", PACK_SHA)
    trusted_source(src / "serve/server.py", SERVER_SHA)
    placement, choice = select_experts(src, a.expert_preset, a.expert_profile)
    print(f"Engine: {profile} | Expert placement: {choice} (read-only)", flush=True)
    if profile == "v5":
        print("V5 mode:", a.v5_mode or "narrow", flush=True)
    os.umask(0o077)
    verify_weights(model, drafter, tables, a.hash_weights)
    with tempfile.TemporaryDirectory(prefix="shuangxi-") as directory:
        work = Path(directory).resolve()
        pack = work / "pack"
        args, settings = recipe(profile, pack, placement, a.v5_mode)
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LD_LIBRARY_PATH", "MKLROOT", "TBBROOT",
               "OCL_ICD_VENDORS", "XDG_RUNTIME_DIR", "MAYA_API_KEY") if k in os.environ}
        env.update(settings)
        env.update(HOME=str(work), TMPDIR=str(work), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUTF8="1", HF_HUB_OFFLINE="1", PYTHONPATH=os.pathsep.join((str(src), str(src / "tools"))),
                   SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(work / "cache"), XDG_CACHE_HOME=str(work / "cache"))
        subprocess.run(pack_args(src, pack, model, drafter, tables), cwd=work, env=env, check=True)
        index = pack / "tensors.txt"
        text = read(index)
        check_layout(text)
        index.write_text(normalize(text), encoding="utf-8")
        subprocess.run([str(exe), "--pack", str(pack), "--expert-profile", str(placement), "--pack-info"],
                       cwd=work, env=env, check=True)
        if not a.serve:
            print("Pack check complete. No inference was requested.")
            return
        cfg = dict(exe=str(exe), args=args, cwd=str(work), tokenizer=str(pack / "tokenizer"),
                   backend="intel", gpu=[0, 1], model_name=model_id(profile, a.v5_mode, choice),
                   host=LOOPBACK, port=a.port)
        if a.v5_mode == "audit":
            cfg["log"] = str(work / "audit.log")
            print("Diagnostic mode. After a completed request, before shutdown, inspect with", flush=True)
            print("python3 -B benchmarks/audit.py", cfg["log"], flush=True)
        config = work / "config.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        print(f"Starting {cfg['model_name']} on loopback port {a.port}. Wait for Maya to report ready.", flush=True)
        subprocess.run([sys.executable, "-B", "-s", "-m", "serve.server", "--engine", "maya",
                        "--config", str(config), "--host", LOOPBACK, "--port", str(a.port)],
                       cwd=work, env=env, check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Shuangxi: {error}")
    except KeyboardInterrupt:
        sys.exit(130)
