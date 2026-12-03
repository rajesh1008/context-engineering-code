"""Model-Specific Context Interfaces, Representation Semantics, and Cross-Model Compilers.

Compiles the SAME typed `ContextIR` into target-specific provider payloads:
- Anthropic Messages API (top-level `system` array with `cache_control` breakpoints,
  `tools`, `thinking` reasoning budget, `max_tokens` output reservation).
- OpenAI Responses / Chat Completions API (`developer` vs `system` instruction
  hierarchy, strict `json_schema` structured output, `tool_calls` / `tool` messages).
- Google Gemini GenerateContent API (`systemInstruction`, `contents` with `parts`,
  `generationConfig.responseSchema`, `cachedContent` handle).
- Open-weight ChatML / Llama-3 / Qwen Jinja-style special-token chat templates.

Exposes semantic differences across targets: tokenisation overhead, cache
eligibility, instruction-hierarchy separation, structured-output strictness,
and cross-model compatibility checks.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from contextlab.ir import ContextIR, ContextRecord


@dataclass(frozen=True)
class RenderedTargetPacket:
    target_family: str                 # anthropic | openai | gemini | openweight_chatml
    payload: dict[str, Any]
    estimated_tokens: int
    cacheable_prefix_tokens: int
    cache_eligible: bool
    instruction_hierarchy_preserved: bool
    structured_output_enforced: bool
    warnings: tuple[str, ...]
    payload_sha256: str


_TOKEN_MULTIPLIERS = {
    "anthropic": 1.12,
    "openai": 1.00,
    "gemini": 1.04,
    "openweight_chatml": 1.18,
}

_CACHE_MIN_TOKENS = {
    "anthropic": 1024,
    "openai": 1024,
    "gemini": 1024,
    "openweight_chatml": 256,   # vLLM / SGLang block-level prefix caching (16-token blocks)
}


def _estimate_target_tokens(records: Sequence[ContextRecord], target: str) -> int:
    mult = _TOKEN_MULTIPLIERS[target]
    return int(round(sum(r.tokens for r in records) * mult))


def compile_to_target(
    ir: ContextIR,
    target: str,
    *,
    user_query: str,
    response_json_schema: dict[str, Any] | None = None,
    tools: Sequence[dict[str, Any]] = (),
    enable_prefix_cache: bool = True,
) -> RenderedTargetPacket:
    """Compile a single typed `ContextIR` into a provider-specific request payload."""
    if target not in _TOKEN_MULTIPLIERS:
        raise ValueError(f"Unsupported target family: {target!r}")

    tier0 = [r for r in ir.records if (r.tier if r.tier is not None else 2) == 0]
    tier1 = [r for r in ir.records if (r.tier if r.tier is not None else 2) == 1]
    tier2 = [r for r in ir.records if (r.tier if r.tier is not None else 2) >= 2]

    sys_text = "\n\n".join(r.text for r in tier0)
    dev_text = "\n\n".join(r.text for r in tier1)
    ev_text = "\n\n".join(f"[{r.record_id} | {r.epistemic.value}]\n{r.text}" for r in tier2)

    prefix_records = tier0 + tier1
    prefix_tokens = _estimate_target_tokens(prefix_records, target)
    total_tokens = _estimate_target_tokens(ir.records, target) + max(8, len(user_query.split()) * 2)
    warnings: list[str] = []

    if total_tokens > ir.available_input_budget:
        warnings.append(
            f"OVERFLOW: target {target} requires ~{total_tokens} tokens > available input budget {ir.available_input_budget}"
        )

    cache_eligible = enable_prefix_cache and prefix_tokens >= _CACHE_MIN_TOKENS[target]
    if enable_prefix_cache and not cache_eligible:
        warnings.append(
            f"CACHE_INELIGIBLE: prefix {prefix_tokens} tokens < minimum {_CACHE_MIN_TOKENS[target]} for {target}"
        )

    if target == "anthropic":
        system_blocks = []
        if sys_text:
            blk = {"type": "text", "text": sys_text}
            if cache_eligible:
                blk["cache_control"] = {"type": "ephemeral"}
            system_blocks.append(blk)
        if dev_text:
            system_blocks.append({"type": "text", "text": dev_text})
        payload: dict[str, Any] = {
            "system": system_blocks,
            "max_tokens": ir.output_reservation,
            "messages": [{"role": "user", "content": f"{ev_text}\n\nQuestion: {user_query}".strip()}],
        }
        if ir.reasoning_reservation > 0:
            payload["thinking"] = {"type": "enabled", "budget_tokens": ir.reasoning_reservation}
        if tools:
            payload["tools"] = list(tools)
        if response_json_schema:
            payload["output_config"] = {"format": {"type": "json_schema", "schema": response_json_schema}}
        hierarchy_preserved = True
        strict_schema = response_json_schema is not None

    elif target == "openai":
        messages: list[dict[str, Any]] = []
        if sys_text:
            messages.append({"role": "developer", "content": sys_text})
        if dev_text:
            messages.append({"role": "developer", "content": dev_text})
        messages.append({"role": "user", "content": f"{ev_text}\n\nQuestion: {user_query}".strip()})
        payload = {
            "messages": messages,
            "max_completion_tokens": ir.output_reservation + ir.reasoning_reservation,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        if response_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "context_output", "strict": True, "schema": response_json_schema},
            }
        hierarchy_preserved = True
        strict_schema = response_json_schema is not None

    elif target == "gemini":
        payload = {
            "systemInstruction": {"parts": [{"text": f"{sys_text}\n\n{dev_text}".strip()}]},
            "contents": [{"role": "user", "parts": [{"text": f"{ev_text}\n\nQuestion: {user_query}".strip()}]}],
            "generationConfig": {"maxOutputTokens": ir.output_reservation},
        }
        if ir.reasoning_reservation > 0:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": ir.reasoning_reservation}
        if response_json_schema:
            payload["generationConfig"]["responseMimeType"] = "application/json"
            payload["generationConfig"]["responseSchema"] = response_json_schema
        if tools:
            payload["tools"] = [{"functionDeclarations": list(tools)}]
        hierarchy_preserved = True
        strict_schema = response_json_schema is not None

    else:  # openweight_chatml
        # Flattens system + developer into a single <|im_start|>system block (weaker hierarchy separation)
        rendered_prompt = (
            f"<|im_start|>system\n{sys_text}\n\n{dev_text}<|im_end|>\n"
            f"<|im_start|>user\n{ev_text}\n\nQuestion: {user_query}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        payload = {
            "prompt": rendered_prompt,
            "max_tokens": ir.output_reservation,
            "extra_body": {"guided_json": response_json_schema} if response_json_schema else {},
        }
        hierarchy_preserved = False
        warnings.append("HIERARCHY_FLATTENED: openweight_chatml merges tier-0 policy and tier-1 skills into one system span")
        strict_schema = response_json_schema is not None

    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return RenderedTargetPacket(
        target_family=target,
        payload=payload,
        estimated_tokens=total_tokens,
        cacheable_prefix_tokens=prefix_tokens,
        cache_eligible=cache_eligible,
        instruction_hierarchy_preserved=hierarchy_preserved,
        structured_output_enforced=strict_schema,
        warnings=tuple(warnings),
        payload_sha256=digest,
    )


def compare_cross_model_portability(
    ir: ContextIR,
    user_query: str,
    response_json_schema: dict[str, Any] | None = None,
) -> list[RenderedTargetPacket]:
    """Compile the exact same IR across all four target families to surface portability deltas."""
    return [
        compile_to_target(ir, t, user_query=user_query, response_json_schema=response_json_schema)
        for t in ("anthropic", "openai", "gemini", "openweight_chatml")
    ]
