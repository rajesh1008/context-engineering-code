"""Model adapters for the empirical track.

OpenAICompatibleChat speaks the /v1/chat/completions protocol served by hosted
providers and by local servers such as vLLM, SGLang, llama.cpp and Ollama.
AnthropicMessages speaks the /v1/messages protocol. Both use only urllib and
report provider-returned usage; neither estimates tokens. ReplayAdapter serves
recorded completions so that analysis code can be tested without a model.

Overflow is raised as contextlab.errors.ContextOverflow only when the provider
says so or the declared window is exceeded by the provider's own count; any
other HTTP failure is raised as AdapterError and recorded, never scored.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from contextlab.errors import ContextOverflow


class AdapterError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_prompt_tokens: int | None
    latency_s: float
    model_reported: str
    response_id: str = ""
    stop_reason: str = ""                 # provider's stop/finish reason, verbatim
    cache_write_tokens: int | None = None # prompt tokens written to the provider's cache, if reported
    reasoning_tokens: int | None = None   # hidden reasoning/thinking tokens, if reported


_OVERFLOW_MARKERS = ("context length", "context_length", "maximum context", "too many tokens",
                     "prompt is too long", "exceeds the context window")


def _post(url: str, body: dict, headers: dict, timeout: float) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **headers})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        if e.code in (400, 413) and any(m in detail.lower() for m in _OVERFLOW_MARKERS):
            raise ContextOverflow(-1, -1, body.get("model", "")) from e
        raise AdapterError(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise AdapterError(str(e)) from e
    return data, time.perf_counter() - t0


class OpenAICompatibleChat:
    def __init__(self, base_url: str, model: str, api_key_env: str = "", timeout: float = 120.0,
                 options: dict | None = None):
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.api_key_env, self.options = api_key_env, dict(options or {})

    def _headers(self) -> dict:
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        return {"authorization": f"Bearer {key}"} if key else {}

    def complete(self, system: str, user: str, max_tokens: int = 64, temperature: float | None = 0.0,
                 seed: int | None = None, prefix: str | None = None, cache_prefix: bool = False) -> Completion:
        # OpenAI-compatible servers cache shared prefixes automatically where they cache at all
        # (vLLM and SGLang prefix caching, hosted automatic caching); the prefix is prepended.
        if prefix is not None:
            user = prefix + user
        body = {"model": self.model, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        body.update(self.options)
        data, dt = _post(f"{self.base_url}/chat/completions", body, self._headers(), self.timeout)
        u = data.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        choice = data["choices"][0]
        return Completion(text=choice["message"].get("content") or "",
                          prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                          cached_prompt_tokens=cached, latency_s=dt,
                          model_reported=data.get("model", ""), response_id=data.get("id", ""),
                          stop_reason=choice.get("finish_reason") or "",
                          reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"))


class AnthropicMessages:
    def __init__(self, base_url: str, model: str, api_key_env: str = "ANTHROPIC_API_KEY",
                 timeout: float = 120.0, version: str = "2023-06-01", options: dict | None = None):
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.api_key_env, self.version, self.options = api_key_env, version, dict(options or {})

    def complete(self, system: str, user: str, max_tokens: int = 64, temperature: float | None = 0.0,
                 seed: int | None = None, prefix: str | None = None, cache_prefix: bool = False) -> Completion:
        """prefix, if given, is sent as the first user content block, marked for the provider's
        prompt cache when cache_prefix is True; user follows it as a second block."""
        content: str | list = user
        if prefix is not None:
            block = {"type": "text", "text": prefix}
            if cache_prefix:
                block["cache_control"] = {"type": "ephemeral"}
            content = [block, {"type": "text", "text": user}]
        body = {"model": self.model, "max_tokens": max_tokens,
                "system": system, "messages": [{"role": "user", "content": content}]}
        if temperature is not None:          # some current models reject sampling parameters
            body["temperature"] = temperature
        body.update(self.options)            # e.g. {"thinking": {"type": "disabled"}}, recorded in the manifest
        headers = {"x-api-key": os.environ.get(self.api_key_env, ""), "anthropic-version": self.version}
        data, dt = _post(f"{self.base_url}/messages", body, headers, self.timeout)
        u = data.get("usage") or {}
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        prompt = None if u.get("input_tokens") is None else (
            u["input_tokens"] + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0))
        return Completion(text=text, prompt_tokens=prompt, completion_tokens=u.get("output_tokens"),
                          cached_prompt_tokens=u.get("cache_read_input_tokens"), latency_s=dt,
                          model_reported=data.get("model", ""), response_id=data.get("id", ""),
                          stop_reason=data.get("stop_reason") or "",
                          reasoning_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens"),
                          cache_write_tokens=u.get("cache_creation_input_tokens"))


class ReplayAdapter:
    """Serve recorded completions keyed by (item, condition, trial). For tests and re-analysis."""
    def __init__(self, records: dict, model: str = "replay"):
        self.records, self.model = records, model

    def complete_keyed(self, key: tuple) -> Completion:
        r = self.records[key]
        if r.get("overflow"):
            raise ContextOverflow(r.get("attempted_tokens", -1), r.get("window", -1), self.model)
        return Completion(r["text"], r.get("prompt_tokens"), r.get("completion_tokens"),
                          r.get("cached_prompt_tokens"), r.get("latency_s", 0.0), self.model)


def make_adapter(target) -> object:
    if target.adapter == "openai-compatible":
        return OpenAICompatibleChat(target.base_url, target.model, target.api_key_env,
                                    options=target.request_options)
    if target.adapter == "anthropic":
        return AnthropicMessages(target.base_url or "https://api.anthropic.com/v1", target.model,
                                 target.api_key_env or "ANTHROPIC_API_KEY", options=target.request_options)
    raise ValueError(f"unknown adapter {target.adapter!r}")
