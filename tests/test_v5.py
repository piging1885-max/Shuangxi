"""Public V5 checks. No network, model, upstream checkout or toolchain."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import build
import run
import suite
import probe
import verify


class Engine(unittest.TestCase):
    def test_identity(self):
        v = json.loads((ROOT / "sources.json").read_bytes())["v5"]
        self.assertEqual(build.digest((ROOT / "include" / build.V5_HEADER).read_bytes()),
                         v[build.V5_HEADER])
        self.assertEqual(v["bundle"], "84d68d3d412ae07718c043a41425f672c7190f56dc83d34d4c1886d41520d1b6")
        self.assertEqual(build.fingerprint({"a/x": "a", "b/y": "b"}),
                         build.fingerprint({"y": "b", "x": "a"}))
        with self.assertRaises(ValueError):
            build.fingerprint({"a/x": "", "b/x": ""})
        with self.assertRaises(ValueError):
            build.apply_patch({}, build.read(ROOT / "patches/v5.patch"))

    def test_one_build_two_policies(self):
        opts = ("v5", Path("work/pack"), Path("counts.bin"))
        a, env = run.recipe(*opts)
        b, stock = run.recipe(*opts, "stock")
        self.assertEqual(a, b)
        self.assertEqual((a, env), run.recipe(*opts, "narrow"))
        self.assertEqual({key for key in stock.keys() | env.keys() if stock.get(key) != env.get(key)},
                         {"SX_GATE_WORK", "SX_MX_WORK"})
        self.assertEqual(env["SX_GATE_WORK"], "narrow")
        self.assertEqual(stock["SX_MX_WORK"], "stock")
        for flag, value in (("--tp", "2"), ("--max-context", "1048576"), ("--dspark-conf", "0.32"),
                            ("--prefill-chunk", "16384"), ("--suffix-draft", "3"), ("--ssd-cache", "156")):
            self.assertEqual(a[a.index(flag) + 1], value)
        self.assertEqual(env["SX_PATH"], "0")
        self.assertFalse({"SX_COST_PAIR", "WS_SX_SYNC", "SX_B2_AUDIT"} & env.keys())
        self.assertEqual(run.recipe(*opts, "narrow-usm"), (a, dict(env, SYCL_USM_HOSTPTR_IMPORT="1")))
        with self.assertRaises(ValueError):
            run.recipe("parallel", opts[1], opts[2], "stock")
        self.assertEqual(run.model_id("parallel"), "deepseek-1214-shuangxi-parallel")
        self.assertEqual(run.model_id("v5"), probe.ID + "narrow")
        self.assertNotEqual(run.model_id("v5", "stock"), run.model_id("v5", "stock", "maya"))

    def test_completeness_and_negative_results(self):
        data, modes, old, counts = verify.audit()
        self.assertEqual(counts, (72, 3614098432, 32682, 412963840))
        self.assertAlmostEqual(modes["live-narrow"]["tps"], 21.485, places=3)
        self.assertEqual(len(data), 16)
        self.assertIsNone(data[2]["tps"])
        self.assertEqual(int(data[2]["interventions"]), 3)
        self.assertEqual(data[8]["check"], "partial")
        self.assertEqual(sum(r["check"] == "pass" and r["tps"] >= 20 for r in data[:9]), 1)
        self.assertEqual(sum(20 <= r["tps"] < 22 for r in data[9:]), 7)
        self.assertAlmostEqual(modes["narrow"]["tps"], 21.650, places=3)
        self.assertLess(modes["b2-replay"]["tps"], modes["v5-record"]["tps"])
        self.assertEqual(old["layered-1m"]["grade"], "4/5")

    def test_bad_evidence(self):
        data = verify.rows("v5.csv")
        for idx, key, value in [(2, "decode_ms", "150"), (0, "body_s", "nan"),
                                (1, "cached_tokens", "1"), (4, "reasoning_tokens", "900"),
                                (3, "backend_ms", "inf"), (0, "temperature", "4")]:
            item = copy.deepcopy(data)
            item[idx][key] = value
            with self.assertRaises(ValueError):
                verify.natural(item)
        pair = verify.rows("long-answer.csv") + verify.rows("pairs.csv")
        with self.assertRaises(ValueError):
            verify.paired(pair[:-1])
        pair[2]["output_tokens"] = "7239"
        with self.assertRaises(ValueError):
            verify.paired(pair)
        bad = verify.rows("projections.csv")
        bad[-1]["mismatches"] = "1"
        with self.assertRaises(ValueError):
            verify.numeric(bad, verify.rows("transfers.csv"))


class Questions(unittest.TestCase):
    def test_json(self):
        t = json.dumps(suite.TARGETS["ledger"])
        self.assertEqual(suite.grade("ledger", {}, t), "pass")
        for text in (t.replace("31", "31.0"), t.replace("0,", "0.1,"),
                     t.replace("{", '{"A17":31,'), json.dumps(dict(reversed(list(suite.TARGETS["ledger"].items()))))):
            self.assertEqual(suite.grade("ledger", {}, text), "fail")
        self.assertEqual(suite.grade("tool", {}, json.dumps(suite.TARGETS["tool"])), "pass")
        self.assertEqual(suite.grade("memo", {}, "A detailed answer"), "review")
        self.assertEqual(suite.grade("phone-demo", {}, ""), "unscored")

    def test_small_language(self):
        good = "return not paused and 0 <= n < LIMIT"
        self.assertEqual(suite.grade("boundary", {}, good), "pass")
        for value in ("0 <= n <= LIMIT", "bool(n)", "extra", "print(2)", "n < 12"):
            self.assertEqual(suite.grade("boundary", {}, "return not paused and " + value), "fail")
        obj = {"policy.py": "def expired(now, deadline): return now >= deadline",
               "jobs.py": "def accept(now, deadline): return not expired(now, deadline)",
               "display.py": "def label(now, deadline): return 'expired' if expired(now, deadline) else 'ready'"}
        self.assertEqual(suite.grade("edit", {}, json.dumps(obj)), "pass")
        obj["jobs.py"] = "def accept(now, deadline): return now < deadline"
        self.assertEqual(suite.grade("edit", {}, json.dumps(obj)), "fail")

    def test_public_rules(self):
        self.assertEqual(suite.grade("format", {}, " *one*" * 10), "pass")
        self.assertEqual(suite.grade("format", {}, " **one**" * 10), "fail")
        self.assertEqual(suite.grade("cs", {"target": "C"}, "Concise\n答案：C"), "pass")
        self.assertEqual(suite.grade("predict", {"target": "ab"}, "'ab'"), "pass")
        with tempfile.TemporaryDirectory() as t:
            where = Path(t)
            (where / "computer_science.csv").write_bytes(b"untrusted")
            with self.assertRaises(ValueError):
                suite.workload("cs", where)
            with self.assertRaises(ValueError):
                suite.fetch(where)


def event(**kw):
    return b"data: " + json.dumps(kw).encode() + b"\n"


def sample():
    return [
        b": ping\n", event(choices=[dict(delta={"role": "assistant", "content": ""})]),
        event(choices=[dict(delta={"reasoning_content": "ignored"})]),
        event(choices=[dict(delta={"content": "{}"})]),
        event(choices=[dict(delta={}, finish_reason="stop")],
              usage=dict(prompt_tokens=12, completion_tokens=21, total_tokens=33,
                         prompt_tokens_details=dict(cached_tokens=0)),
              timings={"predicted_per_second": 9.9}),
        b"data: [DONE]\n",
    ]


class LocalAPI(unittest.TestCase):
    def test_stream_measurement(self):
        data, reply = probe.parse_stream(sample(), "model", 0, iter([1, 2, 3]).__next__)
        self.assertEqual((data["first_s"], data["body_s"], data["wall_s"]), (1, 2, 3))
        self.assertEqual((reply, data["stream_tps"], data["engine_tps"]), ("{}", 10, 9.9))
        self.assertEqual(data["intervention_check"], "unknown")
        self.assertNotIn("ignored", json.dumps(data))
        with self.assertRaises(ValueError):
            probe.parse_stream(sample()[:-1], "model", 0)
        with self.assertRaises(ValueError):
            probe.parse_stream([event(model="other")] + sample(), "model", 0)
        with self.assertRaises(ValueError):
            probe.parse_stream(sample()[:-2] + sample()[-1:], "model", 0)

    def test_model_preflight(self):
        item = dict(id=probe.ID + "narrow", status=dict(value="loaded"), meta=dict(n_ctx=1048576))
        probe.identity({"data": [item]}, item["id"])
        for bad in (dict(id="different"), dict(meta={"n_ctx": 131072}), dict(status={"value": "unloaded"})):
            with self.assertRaises(ValueError):
                probe.identity({"data": [dict(item, **bad)]}, item["id"])

    def test_preview_and_file_safety(self):
        with patch.object(probe.http.client, "HTTPConnection") as conn, \
                patch("sys.argv", ["probe", "ledger"]), patch("builtins.print"):
            probe.main()
            conn.assert_not_called()
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "one.json"
            path.write_bytes(b"keep")
            with patch.object(probe, "run_one") as fake, \
                    patch("sys.argv", ["probe", "edit", "--send", "--out", str(path)]), \
                    self.assertRaises(ValueError):
                probe.main()
            fake.assert_not_called()
            self.assertEqual(path.read_bytes(), b"keep")

    def test_max(self):
        for key in suite.FIXTURES:
            req = probe.request(key, "stock", suite.workload(key))
            self.assertEqual(req["reasoning_effort"], "max")
            self.assertEqual(len(req["messages"]), 1)
            self.assertNotIn("max_tokens", req)
            self.assertEqual(req["temperature"], 1.0 if key == "phone-demo" else 0.0)
            self.assertEqual(req["model"], run.model_id("v5", "stock"))
