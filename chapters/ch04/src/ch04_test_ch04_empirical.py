"""Offline tests for the empirical track: statistics, manifests, adapters against a
local stub server, the runner and the Chapter 4 renderer. No model is called."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pytest  # noqa: E402
import real_model_rot as R  # noqa: E402
import standin as S  # noqa: E402
from contextlab.empirical import (OpenAICompatibleChat, ReplayAdapter, holm, load_manifest,  # noqa: E402
                                  mcnemar_exact, n_for_halfwidth, n_two_proportions, newcombe_diff,
                                  run_trials, wilson)
from contextlab.empirical.runner import summarise  # noqa: E402
from contextlab.errors import ContextOverflow  # noqa: E402

MANIFEST = HERE / "manifests" / "rot_sweep.example.json"


def test_wilson_and_sample_sizes():
    lo, hi = wilson(6, 100)
    assert round(lo, 4) == 0.0278 and round(hi, 4) == 0.1248
    assert wilson(0, 20)[0] == 0.0 and round(wilson(0, 20)[1], 4) == 0.1611
    assert n_for_halfwidth(0.10, 0.03) == 385
    assert n_two_proportions(0.06, 0.11) == 488
    d, lo, hi = newcombe_diff(6, 100, 11, 100)
    assert round(d, 2) == 0.05 and lo < 0 < hi           # 100 items cannot separate 6% from 11%


def test_mcnemar_and_holm():
    assert mcnemar_exact(0, 0) == 1.0
    assert round(mcnemar_exact(2, 12), 4) == 0.0129
    assert holm([0.01, 0.04, 0.03]) == [True, False, False]
    assert holm([0.001, 0.01, 0.02]) == [True, True, True]


def test_manifest_hash_and_alias_refusal(tmp_path):
    m = load_manifest(MANIFEST)
    assert m.calls(100) == 100 * 7 * 2 * 3 and len(m.sha256()) == 64
    raw = json.loads(MANIFEST.read_text()); raw["models"][0]["model"] = "some-model-latest"
    p = tmp_path / "m.json"; p.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="pin"):
        load_manifest(p)


def test_dataset_hash_matches_manifest():
    assert R.dataset_sha256(S.DETS_ALL[:100]) == load_manifest(MANIFEST).dataset_sha256


def test_renderer_places_evidence_and_padding():
    d = S.DETS_ALL[0]
    _, after = R.build(d, {"padding": "neutral", "target": 2000, "position": "after"})
    _, before = R.build(d, {"padding": "neutral", "target": 2000, "position": "before"})
    gold = f"[{d.gold_span_id}]"
    assert gold in after and gold in before and after.index(gold) < before.index(gold)
    assert R.build(d, {"padding": "neutral", "target": 2000})[1] == after      # deterministic
    assert not R.score(d, f"[{d.gold_span_id}]") and R.score(d, "NONE")


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if "OVERFLOW" in body["messages"][1]["content"]:
            msg = b'{"error":{"message":"This model\'s maximum context length is 8192 tokens"}}'
            self.send_response(400); self.end_headers(); self.wfile.write(msg); return
        out = {"id": "cmpl-1", "model": body["model"], "choices": [{"message": {"content": "[X]"}}],
               "usage": {"prompt_tokens": 1234, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 1024}}}
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())
    def log_message(self, *a):
        pass


@pytest.fixture()
def stub():
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_adapter_reads_usage_and_typed_overflow(stub):
    ad = OpenAICompatibleChat(stub, "pinned-model-2026-11-01")
    c = ad.complete("sys", "hello")
    assert (c.text, c.prompt_tokens, c.completion_tokens, c.cached_prompt_tokens) == ("[X]", 1234, 3, 1024)
    with pytest.raises(ContextOverflow):
        ad.complete("sys", "OVERFLOW")


def test_runner_keeps_every_attempt_in_the_denominator(tmp_path):
    m = load_manifest(MANIFEST)
    dets = S.DETS_ALL[:2]
    recs = {}
    for ci in range(len(m.conditions)):
        for d in dets:
            for t in range(m.trials):
                if ci == 3 and t == 0:
                    recs[(d.determination_id, ci, t)] = {"overflow": True, "attempted_tokens": 40000}
                else:
                    recs[(d.determination_id, ci, t)] = {"text": f"[{d.gold_span_id}]" if ci != 4 else "NONE",
                                                         "prompt_tokens": 100, "completion_tokens": 5}
    adapters = {t.name: ReplayAdapter(recs) for t in m.models}
    path = run_trials(m, dets, R.build, R.score, adapters, tmp_path)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(rows) == m.calls(len(dets))
    summary = {(s["model"], json.dumps(s["condition"], sort_keys=True)): s for s in summarise(path)}
    c3 = summary[("local-vllm", json.dumps(m.conditions[3], sort_keys=True))]
    c4 = summary[("local-vllm", json.dumps(m.conditions[4], sort_keys=True))]
    assert c3["attempts"] == 6 and c3["overflow"] == 2 and round(c3["wrong_rate"], 4) == round(2 / 6, 4)
    assert c4["wrong_rate"] == 1.0 and c4["mean_prompt_tokens"] == 100


def test_plan_only_makes_no_calls(capsys):
    assert R.main([str(MANIFEST), "--items", "100"]) is None
    assert "plan only" in capsys.readouterr().out
