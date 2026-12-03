"""C070R009 instrument repairs found by the first executed pilot: optional temperature,
per-target request options (e.g. thinking disabled), provider stop reasons, hidden
reasoning-token accounting and the "truncated" outcome. Offline; no model is called."""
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
from contextlab.empirical import load_manifest, run_trials  # noqa: E402
from contextlab.empirical.adapters import AnthropicMessages, Completion, make_adapter  # noqa: E402
from contextlab.empirical.runner import summarise  # noqa: E402

SEEN = []


class _AnthropicStub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append(body)
        if "thinking" in body and body["thinking"].get("type") == "disabled":
            content, stop, think = [{"type": "text", "text": "[X]"}], "end_turn", 0
        else:
            content, stop, think = [{"type": "thinking", "thinking": ""}], "max_tokens", body["max_tokens"]
        out = {"id": "msg_1", "model": body["model"], "content": content, "stop_reason": stop,
               "usage": {"input_tokens": 700, "output_tokens": body["max_tokens"] if think else 3,
                         "cache_read_input_tokens": 0, "output_tokens_details": {"thinking_tokens": think}}}
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *a):
        pass


@pytest.fixture()
def stub():
    srv = HTTPServer(("127.0.0.1", 0), _AnthropicStub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_temperature_omitted_and_options_passed(stub):
    SEEN.clear()
    ad = AnthropicMessages(stub, "pinned-model", options={"thinking": {"type": "disabled"}})
    c = ad.complete("sys", "user", max_tokens=48, temperature=None)
    assert "temperature" not in SEEN[-1] and SEEN[-1]["thinking"] == {"type": "disabled"}
    assert (c.text, c.stop_reason, c.reasoning_tokens) == ("[X]", "end_turn", 0)


def test_hidden_reasoning_spends_the_budget(stub):
    c = AnthropicMessages(stub, "pinned-model").complete("sys", "user", max_tokens=48, temperature=None)
    assert c.text == "" and c.stop_reason == "max_tokens" and c.reasoning_tokens == 48


class _Fixed:
    def __init__(self, text, stop):
        self.text, self.stop = text, stop

    def complete(self, *a, **k):
        return Completion(self.text, 700, 48, 0, 0.1, "m", "id", self.stop, 48 if not self.text else 0)


def _manifest(tmp_path, n=2):
    raw = json.loads((HERE / "manifests" / "rot-haiku55-subset.json").read_text())
    raw["dataset_sha256"] = R.dataset_sha256(S.DETS_ALL[:n]); raw["extra"]["items"] = n
    raw["conditions"] = raw["conditions"][:1]
    p = tmp_path / "m.json"; p.write_text(json.dumps(raw))
    return load_manifest(p)


def test_truncated_is_kept_scored_wrong_and_reported(tmp_path):
    m = _manifest(tmp_path)
    path = run_trials(m, S.DETS_ALL[:2], R.build, R.score, {m.models[0].name: _Fixed("", "max_tokens")}, tmp_path)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert {r["outcome"] for r in rows} == {"truncated"} and all(r["wrong"] for r in rows)
    s = summarise(path)[0]
    assert s["truncated"] == 2 and s["wrong"] == 2 and s["scored"] == 2 and s["wrong_rate"] == 1.0


def test_answered_rows_are_completed(tmp_path):
    m = _manifest(tmp_path)
    d = S.DETS_ALL[0]
    path = run_trials(m, [d], R.build, R.score, {m.models[0].name: _Fixed(f"[{d.gold_span_id}]", "end_turn")}, tmp_path)
    r = json.loads(path.read_text().splitlines()[0])
    assert r["outcome"] == "completed" and r["wrong"] is False and r["stop_reason"] == "end_turn"


def test_executed_manifests_pin_options_and_prices():
    for name in ("rot-haiku55-subset.json", "rot-haiku55-repeat.json"):
        m = load_manifest(HERE / "manifests" / name)
        t = m.models[0]
        assert m.temperature is None and t.request_options == {"thinking": {"type": "disabled"}}
        assert t.price_in_per_mtok == 0.10 and t.price_out_per_mtok == 0.50
        assert R.dataset_sha256(S.DETS_ALL[: m.extra["items"]]) == m.dataset_sha256
        assert make_adapter(t).options == {"thinking": {"type": "disabled"}}


def test_v2_rendering_makes_the_gold_decidable():
    d = S.DETS_ALL[1]                                       # form clause, gold = grant
    sysm, user = R.build(d, {"padding": "neutral", "target": 0}, "v2")
    assert "Precedence:" in sysm and f"Cause of loss: {R.cause_of_loss(d)}." in user
    excl = R.excluded_cause(d.rival_span_id)
    assert f"caused by {excl}." in user and R.cause_of_loss(d) != excl
    assert R.build(d, {"padding": "neutral", "target": 0}) == R.render_text(d, [S.BY_ID[x] for x in d.evidence])
    assert [x.determination_id for x in S.DETS_ALL if not R.decidable(x)] == \
        ["DET-0085", "DET-0089", "DET-0142", "DET-0178", "DET-0195"]


def test_classify_separates_failure_kinds():
    d = S.DETS_ALL[1]
    assert R.classify(d, f"[{d.gold_span_id}]", False) == "right"
    assert R.classify(d, f"[{d.rival_span_id}]", True) == "rival"
    assert R.classify(d, "NONE", True) == "none"
    assert R.classify(d, "The packet contains two provisions", True) == "format"
    other = next(s for s in S.CORPUS if s.kind == "form" and s.family != d.family)
    assert R.classify(d, f"[{other.span_id}]", True) == "inapplicable"


def test_v2_manifests_match_their_datasets():
    for name in ("rot-haiku55-v2-baseline.json", "rot-haiku55-v2-think.json"):
        m = load_manifest(HERE / "manifests" / name)
        dets, render = R.select(m)
        assert render == "v2" and len(dets) == 30 and R.dataset_sha256(dets, render) == m.dataset_sha256


def test_committed_runs_reproduce_the_measured_summary():
    import analyse_runs as A
    runs = {p.name.rsplit("-", 1)[0]: p for p in (HERE / "runs").iterdir() if (p / "calls.jsonl").exists()}
    sub = A.analyse(runs["ch04-rot-haiku55-subset"])
    rates = {c["condition"]: (c["wrong"], c["n"], c["format_fail"]) for c in sub["conditions"]}
    assert rates["neutral 0 after"] == (19, 30, 12) and rates["neutral 8,000 before"] == (28, 30, 26)
    la = next(c for c in sub["conditions"] if c["condition"] == "lookalike 8,000 after")
    assert la["classes"]["inapplicable"] == 7
    think = A.analyse(runs["ch04-rot-haiku55-v2-think"])
    assert (think["conditions"][0]["wrong"], think["conditions"][0]["format_fail"]) == (2, 0)
    assert think["usage"]["reasoning_tokens"] == 7732
