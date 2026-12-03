"""C070R009: cached-prefix requests and the committed Chapter 5 cache run. Offline."""
import glob
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pytest  # noqa: E402
import real_model_cache as C  # noqa: E402
from contextlab.empirical import load_manifest  # noqa: E402
from contextlab.empirical.adapters import AnthropicMessages, OpenAICompatibleChat  # noqa: E402

SEEN = []


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append(body)
        blocks = body["messages"][0]["content"]
        cached = isinstance(blocks, list) and "cache_control" in blocks[0]
        warm = cached and len(SEEN) > 1
        usage = {"input_tokens": 20, "output_tokens": 3,
                 "cache_creation_input_tokens": 0 if warm or not cached else 1000,
                 "cache_read_input_tokens": 1000 if warm else 0}
        if not cached:
            usage["input_tokens"] = 1020
        out = {"id": "m", "model": body["model"], "content": [{"type": "text", "text": "ok"}],
               "stop_reason": "end_turn", "usage": usage}
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *a):
        pass


@pytest.fixture()
def stub():
    SEEN.clear()
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_prefix_block_is_marked_and_tokens_partition(stub):
    ad = AnthropicMessages(stub, "pinned")
    w = ad.complete("s", "claim", temperature=None, prefix="corpus", cache_prefix=True)
    r = ad.complete("s", "claim", temperature=None, prefix="corpus", cache_prefix=True)
    assert SEEN[0]["messages"][0]["content"][0] == {"type": "text", "text": "corpus",
                                                     "cache_control": {"type": "ephemeral"}}
    assert (w.cache_write_tokens, w.cached_prompt_tokens, w.prompt_tokens) == (1000, 0, 1020)
    assert (r.cache_write_tokens, r.cached_prompt_tokens, r.prompt_tokens) == (0, 1000, 1020)


def test_uncached_prefix_is_not_marked(stub):
    AnthropicMessages(stub, "pinned").complete("s", "claim", temperature=None, prefix="corpus")
    assert "cache_control" not in SEEN[0]["messages"][0]["content"][0]


def test_openai_compatible_prepends_prefix(monkeypatch):
    import contextlab.empirical.adapters as A
    sent = {}

    def fake(url, body, headers, timeout):
        sent.update(body)
        return {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1}}, 0.01
    monkeypatch.setattr(A, "_post", fake)
    OpenAICompatibleChat("http://127.0.0.1:9", "m").complete("s", "claim", prefix="corpus ")
    assert sent["messages"][-1]["content"] == "corpus claim"


def test_manifest_matches_dataset_and_prices():
    m = load_manifest(HERE / "manifests" / "cache-haiku55.json")
    rows = C.prompts("stuff all", 4)
    assert C.dataset_sha256(rows) == m.dataset_sha256
    assert all(p.startswith("## Instructions") and s.startswith(C.SPLIT) for _, p, s in rows)
    assert len({p for _, p, _ in rows}) == 1          # one shared prefix: the cacheable corpus


def test_committed_run_shows_write_then_reads():
    (path,) = glob.glob(str(HERE / "runs" / "ch05-cache-haiku55-*" / "calls.jsonl"))
    r = [json.loads(x) for x in open(path)]
    assert [x["outcome"] for x in r] == ["completed"] * 4
    assert r[0]["cache_write_tokens"] > 0 and r[0]["cache_read_tokens"] == 0
    assert all(x["cache_read_tokens"] == r[0]["cache_write_tokens"] for x in r[1:3])
    assert r[3]["cache_read_tokens"] == 0 and r[3]["cache_write_tokens"] == 0
    assert r[1]["cost_usd_list"] < 0.15 * r[3]["cost_usd_list"]
