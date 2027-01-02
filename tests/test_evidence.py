"""Check the offline report, numerical diagnostics and the public HTTP client."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import audit
import compare
import probe
import reproduce
import run
import suite
import verify


class Evidence(unittest.TestCase):
    def test_dispatch(self):
        rows = verify.rows("dispatch.csv")
        self.assertEqual(verify.dispatch(rows), 1599)
        for key in ("layer", "dispatched", "checked", "wall_ns"):
            with self.assertRaises(ValueError):
                verify.dispatch([dict(rows[0], **{key: "9"})] + rows[1:])

    def test_compare_order_and_matching(self):
        a = probe.request("edit", "stock", suite.workload("edit"))
        b = probe.request("edit", "narrow", suite.workload("edit"))
        self.assertEqual(probe.comparable(a), probe.comparable(b))
        self.assertNotEqual(probe.comparable(a), probe.comparable(dict(a, temperature=0.4)))
        left = dict(schema=1, model=a["model"], task="edit", effort="max", input_tokens=12, seed=19612,
                    temperature=0.0, output_tokens=21, first_s=1.0, body_s=2.2, wall_s=3.0, stream_tps=10,
                    decode_ms=2000, rules="pass", flags=[], stop="stop", intervention_check="no_event",
                    guard_delta=dict.fromkeys(probe.GUARDS, 0),
                    workload_sha256=probe.comparable(a), request_sha256="1"*64, body_sha256="2"*64,
                    reasoning_chars=38, body_chars=16, cached_tokens=0)
        right = dict(left, model=b["model"], wall_s=2.6, decode_ms=1600, stream_tps=12.5)
        pairs = compare.pairs([left, right, right, left])
        self.assertEqual([p["order"] for p in pairs], ["AB", "BA"])
        self.assertEqual([p["rate"] for p in pairs], [0.25, 0.25])
        self.assertAlmostEqual(pairs[1]["wall"], -0.4)
        for change in (dict(model=left["model"]), dict(flags=["incomplete"]), dict(stream_tps=28),
                       dict(workload_sha256="9"*64), dict(input_tokens=63), dict(wall_s=float("nan")),
                       dict(cached_tokens=1), dict(body_s=None)):
            with self.assertRaises(ValueError):
                compare.pairs([left, dict(right, **change)])

    def test_portable_view(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            path = base / "report.html"
            data = verify.audit()
            reproduce.dashboard(path, data)
            page = path.read_text(encoding="utf-8")
            self.assertIn("<svg ", page)
            self.assertIn("default-src 'none'", page)
            self.assertNotIn("/*REPORT*/null", page)
            self.assertNotIn("<script src=", page)
            model = json.loads(page.split("const data=", 1)[1].split(";\n", 1)[0])
            self.assertEqual(model["runs"], data[0])
            self.assertAlmostEqual(model["median"], 21.433, places=3)
            reproduce.dashboard(path, data)
            path.write_bytes(b"leave me")
            with self.assertRaises(FileExistsError):
                reproduce.dashboard(path, data)
            self.assertEqual(path.read_bytes(), b"leave me")
            with self.assertRaises(ValueError):
                reproduce.dashboard(base / "not_html.py", data)

    @staticmethod
    def events():
        lines = ["unrelated diagnostic\n"]
        for row in verify.rows("projections.csv"):
            name = "SXGE" if row["operation"] == "gate" else "SXMX"
            lines.append((name + " 1 {card} {ggml_type} {positions} {checked_calls} "
                          "{checked_calls} {checked_values} 0\n").format(**row))
        calls = positions = 0
        for row in verify.rows("transfers.csv"):
            calls += int(row["calls"])
            positions += int(row["rows"])
            lines.append(f"SXBUS 1 {calls} {calls} {positions}\n")
        return lines

    def test_audit_observed(self):
        opts = run.recipe("v5", Path("pack"), Path("balanced.bin"), "audit")[1]
        self.assertEqual((opts["SX_GATE_WORK"], opts["SX_MX_WORK"]), ("check", "check"))
        events = self.events()
        actual = audit.summary(events + events[1:73])
        self.assertEqual(actual["missing"], [])
        self.assertEqual([actual[k] for k in ("bins", "values", "transfers", "transfer_values")],
                         list(verify.audit()[-1]))
        self.assertEqual(audit.summary(events[2:])["missing"], [(0, 39, 1)])

    def test_audit_rejects(self):
        events = self.events()
        for line in ["SXMX 1 0 39 1 9420 9420 175969280 1", "SXMX 1 0 39 1 1 1 10 0",
                     "SXMX 2 0 39 1 1 1 10 0", "SXGE invalid", "SXBUS 1 9 1 12", events[-2]]:
            with self.subTest(extra=line), self.assertRaises(ValueError):
                audit.summary([*events, line])
        with self.assertRaises(ValueError):
            audit.summary(events[:-4])


class Wire(unittest.TestCase):
    """Serve a synthetic stream on an ephemeral loopback port. No model or external calls."""
    def test_successful_stop_does_not_hide_interventions(self):
        before = dict.fromkeys(probe.COUNTERS.values(), 0)
        before.update(alive=1, requests=8)
        after = dict(before, requests=9, penalised=2, thinking_closed=1, detected=3)
        record = dict(flags=[], stop="stop", stream_tps=60, engine_tps=59)
        probe.annotate(record, before, after)
        self.assertIsNone(record["stream_tps"])
        self.assertIsNone(record["engine_tps"])
        self.assertEqual(record["flags"], ["guard_intervened"])
        self.assertEqual(record["guard_delta"]["detected"], 3)
        for other in [None, dict(after, requests=10), dict(after, waiting=1), dict(after, detected=2)]:
            self.assertEqual(probe.classify(before, other), ("unknown", None))
        with self.assertRaises(ValueError):
            probe.counts("maya:requests_total 1\n")

    def test_request_and_redaction(self):
        task = suite.workload("ledger")
        for mode in ("audit", "narrow"):
            payload = probe.request("ledger", mode, task)
            received = []
            answer = json.dumps(suite.TARGETS["ledger"])

            class Endpoint(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    received.append(self.path)
                    if self.path == "/metrics/prometheus":
                        values = dict.fromkeys(probe.COUNTERS.values(), 0)
                        values.update(requests=int("/v1/chat/completions" in received), alive=1)
                        self.send_response(200)
                        self.end_headers()
                        for name, field in probe.COUNTERS.items():
                            self.wfile.write(f"# TYPE {name} counter\n{name} {values[field]}\n".encode())
                        return
                    model = dict(id=payload["model"], status={"value": "loaded"},
                                 meta={"n_ctx": probe.LIMIT}, context_length=probe.LIMIT)
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"data": [model]}).encode())

                def do_POST(self):
                    received.extend([self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for delta in ({"reasoning_content": "unpublished"}, {"content": answer}):
                        packet = dict(model=payload["model"], choices=[{"delta": delta}])
                        self.wfile.write(b"data: " + json.dumps(packet).encode() + b"\n\n")
                    packet = dict(choices=[dict(delta={}, finish_reason="stop")],
                                  usage=dict(prompt_tokens=30, completion_tokens=16, total_tokens=46,
                                             prompt_tokens_details=dict(cached_tokens=0)),
                                  timings=dict(predicted_per_second=9.9))
                    self.wfile.write(b"data: " + json.dumps(packet).encode() + b"\n\ndata: [DONE]\n\n")

            with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
                worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
                worker.start()
                try:
                    result, visible = probe.run_one(server.server_port, "ledger", task, payload)
                finally:
                    server.shutdown()
                    worker.join(timeout=3)
            self.assertEqual(received, ["/v1/models", "/metrics/prometheus", "/v1/chat/completions",
                                        payload, "/metrics/prometheus"])
            self.assertEqual(result["intervention_check"], "no_event")
            self.assertEqual(result["flags"], [])
            self.assertEqual(result["rules"], "pass")
            self.assertEqual(visible, answer)
            self.assertNotIn("unpublished", json.dumps(result))
            self.assertNotIn("A17", json.dumps(result))
            self.assertEqual(result["stream_tps"] is None, mode == "audit")
            self.assertEqual(result["engine_tps"] is None, mode == "audit")
