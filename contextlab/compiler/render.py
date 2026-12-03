"""Rendering for targets. "instructions-md" reproduces Instructions.render() byte for byte,
so a compiled program's fingerprint is comparable with every fingerprint in Chapters 6-8.
"system-prompt" is the tier-0 span plus loaded skills and examples as one system text."""
from __future__ import annotations

import hashlib

from .ir import Program


def _instructions_md(p: Program, topic: str | None = None) -> str:
    parts = [f"# instructions {p.version}"] + [n.text for n in p.by_kind("base")]
    parts += [f"rule {n.attr('name')}: {n.text}" for n in p.by_kind("rule")]
    parts += [f"## skill {n.attr('name')} ({', '.join(n.topics)})\n{n.text}" for n in p.by_kind("skill")]
    parts += [f"## example\n{n.text}" for n in p.by_kind("example")]
    return "\n".join(parts)


def _system_prompt(p: Program, topic: str | None = None) -> str:
    rules = p.by_kind("rule")
    head = [n.text for n in p.by_kind("base")]
    if rules:
        head += ["Rules:"] + [f"{i}. {n.text}" for i, n in enumerate(rules, 1)]
    skills = [n for n in p.by_kind("skill") if topic is None or topic in n.topics]
    return "\n".join(head + [n.text for n in skills] + [n.text for n in p.by_kind("example")])


TARGETS = {"instructions-md": _instructions_md, "system-prompt": _system_prompt}


def render(p: Program, target: str = "instructions-md", topic: str | None = None) -> str:
    return TARGETS[target](p, topic)


def fingerprint(p: Program) -> str:
    """As Instructions.fingerprint(): sha256 of the instructions-md body, version line excluded."""
    body = render(p, "instructions-md").split("\n", 1)[1]
    return hashlib.sha256(body.encode()).hexdigest()[:12]
