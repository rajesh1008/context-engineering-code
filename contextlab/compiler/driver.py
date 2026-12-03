"""The driver: lower, check, lint, resolve, render; and a build manifest that records
the input and output fingerprints, the passes in order and every diagnostic."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .ir import CompileError, Program
from .lower import lower_instructions
from .passes import check_types, lint_examples, resolve_precedence
from .render import fingerprint, render


@dataclass(frozen=True)
class Compiled:
    program: Program
    text: str
    fingerprint: str
    manifest: dict

    def manifest_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()


def compile_instructions(ins, fallback=None, corpus=None, target: str = "instructions-md",
                         strict: bool = True) -> Compiled:
    """strict: any error diagnostic (type, example lint) blocks the build with CompileError."""
    src = lower_instructions(ins)
    p = check_types(src)
    if corpus is not None:
        p = lint_examples(p, corpus)
    p = resolve_precedence(p, lower_instructions(fallback) if fallback is not None else None)
    if strict and p.errors():
        raise CompileError(p.errors())
    text = render(p, target)
    fp = fingerprint(p)
    manifest = {"source_version": ins.version, "source_fingerprint": fingerprint(src),
                "output_version": p.version, "output_fingerprint": fp, "target": target,
                "passes": list(p.passes),
                "fallback": None if fallback is None else {"version": fallback.version,
                                                           "fingerprint": fingerprint(lower_instructions(fallback))},
                "nodes": [[n.node_id, n.fingerprint()] for n in p.nodes],
                "diagnostics": [[d.code, d.severity, d.node, d.message] for d in p.diagnostics]}
    return Compiled(p, text, fp, manifest)
