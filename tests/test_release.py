"""Offline checks. No upstream checkout, GPU, network or weights needed."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import build
import report
import run


class PatchTests(unittest.TestCase):
    source = build.GPU[0]
    original = {source: "alpha\nbeta\n"}
    delta = f"--- a/{source}\n+++ b/{source}\n@@ -1,2 +1,2 @@\n alpha\n-beta\n+gamma\n"

    def test_forward_only(self):
        patched = build.apply_patch(self.original, self.delta)
        self.assertEqual(patched[self.source], "alpha\ngamma\n")
        self.assertEqual(self.original[self.source], "alpha\nbeta\n")
        with self.assertRaises(ValueError):
            build.apply_patch(patched, self.delta)

    def test_reject_bad_diff(self):
        for bad in [self.delta.replace(self.source, "../other"), self.delta * 2,
                    self.delta.replace("+1,2", "+2,2"), self.delta[:-7],
                    self.delta.replace(" alpha", " omega"), self.delta.replace("-beta", "-bad")]:
            with self.subTest(diff=bad), self.assertRaises(ValueError):
                build.apply_patch(self.original, bad)

    def test_manifest_and_headers(self):
        manifest = json.loads(build.read(ROOT / "sources.json"))
        self.assertEqual(manifest["upstream"], build.PIN)
        self.assertEqual(set(manifest["files"]), set(build.FILES))
        for name in build.HEADERS:
            self.assertEqual(build.digest((ROOT / "include" / name).read_bytes()), manifest["includes"][name])
        for stages in manifest["files"].values():
            self.assertEqual(set(stages), {"input", "common", *build.PROFILES})
            for digest in stages.values():
                self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_compilation_plan(self):
        originals = {n: Path("upstream") / n for n in build.FILES}
        jobs, objects = [], []
        for name, path in originals.items():
            target = "maya_kernels_cpu.dir" if name == build.CPU else "ds4_sycl_kern.dir"
            obj = "CMakeFiles/" + target + "/" + name + ".o"
            if name != build.CPU:
                objects.append(obj)
            jobs.append(f"icpx -O3 -MD -MT {obj} -MF deps -o {obj} -c {path.as_posix()}")
        link = ": && icpx " + " ".join(objects) + " -o maya-ds4 libmaya_kernels_cpu.a && :"
        out = Path("output")
        compiles, argv = build.plan(jobs + [link], originals, out)
        self.assertEqual(len(compiles), 4)
        self.assertEqual(argv[argv.index("-o")+1], str(out / "shuangxi-ds4"))
        self.assertEqual(argv[argv.index("libmaya_kernels_cpu.a")-1], str(out / "iq_avx2.cpp.o"))
        for cc, src, obj in compiles:
            self.assertNotIn("-MD", cc)
            self.assertEqual(Path(src).parent, out)
            self.assertEqual(argv.count(obj), 1)
        for bad in (jobs[1:] + [link], jobs + [link, link], jobs + [link.replace("icpx", "other")]):
            with self.assertRaises(ValueError):
                build.plan(bad, originals, out)


def example_index():
    lines = ["file 0 model.gguf\n", "t other F32 0 32 4 1\n"]
    for layer in range(40):
        for role, n in (("attn.wo_b", 8192), ("ffn.shared_experts.w2", 2304)):
            prefix = "1 1 " if 8 <= layer <= 28 else ""
            lines.append(f"t layers.{layer}.{role}.weight Q8_0 1 4096 {5120*n//32*34} {prefix}5120 {n}\n")
    return lines


class ModelTests(unittest.TestCase):
    def test_only_42_changes(self):
        original = example_index()
        new = run.normalize("".join(original)).splitlines(keepends=True)
        self.assertEqual(len(original), len(new))
        self.assertEqual(sum(x != y for x, y in zip(original, new)), 42)
        self.assertEqual(new, [line.replace(" 1 1 5120 ", " 5120 ") for line in original])

    def test_wrong_shape_size_type_missing_duplicate(self):
        lines = example_index()
        data = "".join(lines)
        for bad in (data.replace("1 1 5120", "2 1 5120", 1), data.replace("44564480", "8", 1),
                    data.replace("Q8_0", "Q4_0", 1), "".join(lines[:-1]), data + lines[-1]):
            with self.assertRaises(ValueError):
                run.normalize(bad)

    def test_shard_sets(self):
        manifest = json.loads(build.read(ROOT / "weights.json"))
        self.assertEqual(set(manifest), set(run.TRUNK + run.TABLES + run.DRAFT))
        for info in manifest.values():
            self.assertGreater(info["bytes"], 0)
            self.assertRegex(info["sha256"], "^[0-9a-f]{64}$")
        paths = [Path(n) for n in ("maya", "pack", "trunk", "draft")]
        regular = run.pack_args(*paths, None)
        split = run.pack_args(*paths, Path("tables"))
        self.assertEqual(regular[regular.index("--shards")+1:regular.index("--drafter")], list(run.TRUNK))
        self.assertNotIn("--without", regular)
        self.assertEqual(split[split.index("--shards")+1:split.index("--without")], list(run.TRUNK[:6]))
        self.assertEqual(split[split.index("--without")+1], run.TRUNK[-1])
        self.assertEqual(split[split.index("--engram")+1], "tables")

    def test_two_distinct_profiles(self):
        for name, (tp, ctx) in {"parallel": ("2", "131072"), "layered": ("1", "1048576")}.items():
            args, env = run.recipe(name, Path("pack"), Path("usage.bin"))
            for flag, expected in (("--tp", tp), ("--max-context", ctx), ("--dspark", "on"),
                                   ("--prefill-chunk", "16384"), ("--gpus", "0,1")):
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag)+1], expected)
            self.assertIn("--profile-readonly", args)
            self.assertEqual("--repeatable" in args, name == "layered")
            self.assertEqual(env.get("DS4_SPLIT"), "10,30" if name == "layered" else None)
            self.assertEqual(env.get("DS4_TP_BORROW"), "1" if name == "parallel" else None)
        with self.assertRaises(ValueError):
            run.recipe("unknown", None, None)


class TimingTests(unittest.TestCase):
    def test_published_rates(self):
        groups = report.collect()
        expected = {
            "parallel-32k": (4, "20.220", "6.125", "4/4"),
            "layered-32k": (4, "14.725", "5.425", "4/4"),
            "parallel-zh": (1, "16.993", "16.799", "ungraded"),
            "baseline-zh": (1, "11.049", "10.880", "ungraded"),
            "layered-1m": (5, "13.414", "3.222", "4/5"),
        }
        self.assertEqual(set(groups), set(expected))
        for name, rows in groups.items():
            v = report.summarize(rows)
            self.assertEqual((len(rows), f"{v['decode']:.3f}", f"{v['overall']:.3f}", v["grade"]), expected[name])

    def test_invalid_turn_or_time(self):
        row = report.collect()["parallel-32k"][0]
        for change in ({"turn": "3"}, {"first_s": row["wall_s"]}, {"output_tokens": "0"}):
            with self.assertRaises(ValueError):
                report.summarize([{**row, **change}])


if __name__ == "__main__":
    unittest.main()
