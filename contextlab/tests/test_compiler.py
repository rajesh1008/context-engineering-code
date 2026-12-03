"""contextlab.compiler: lowering is lossless, passes are deterministic, refusals are explicit."""
import pytest

from contextlab import instructions as I
from contextlab.compiler import (CompileError, Node, check_types, compile_instructions, lower_instructions,
                                 render, resolve_precedence)
from contextlab.compiler.render import fingerprint

ALL = I.HISTORY_7 + (I.V23B, I.V30_WATER, I.V31_WATER, I.V22_NO_A)


@pytest.mark.parametrize("ins", ALL, ids=lambda i: i.version)
def test_lowering_round_trips_render_and_fingerprint(ins):
    p = lower_instructions(ins)
    assert render(p, "instructions-md") == ins.render()
    assert fingerprint(p) == ins.fingerprint()


@pytest.mark.parametrize("ins", ALL, ids=lambda i: i.version)
def test_system_prompt_target_matches_system_text_plus_skills(ins):
    p = lower_instructions(ins)
    want = "\n".join([ins.system_text()] + [s.text for s in ins.skills] + [e.text for e in ins.examples])
    assert render(p, "system-prompt") == want


def test_type_errors_are_diagnosed():
    p = lower_instructions(I.V22)
    bad = p.with_(nodes=p.nodes + (Node("skill:roof", "skill", 0, "x"), Node("e", "evidence", 2, " ")))
    codes = sorted(d.code for d in check_types(bad).diagnostics)
    assert codes == ["E-DUP", "E-EMPTY", "E-TIER"]


def test_cross_tier_clash_falls_back_and_names_the_owner_action():
    c = compile_instructions(I.V30, fallback=I.V22)
    assert c.fingerprint == I.V22.fingerprint() and c.program.version == "v3.0+resolved"
    (d,) = c.program.diagnostics
    assert d.code == "W-WITHHELD" and "owner must rewrite it" in d.message


def test_without_fallback_the_skill_is_withheld():
    p = resolve_precedence(lower_instructions(I.V30))
    assert p.get("skill:roof") is None and len(p.by_kind("skill")) == len(I.V30.skills) - 1


def test_same_tier_clash_is_refused():
    a = I.Skill("a", ("t1", "t2"), "steer to the form", prefers="form")
    b = I.Skill("b", ("t2",), "steer to the bulletin", prefers="bulletin")
    with pytest.raises(CompileError) as e:
        compile_instructions(I.V22.bump("x", skills=(a, b)))
    assert [d.code for d in e.value.diagnostics] == ["E-SAME-TIER"]


def test_manifest_is_deterministic_and_records_passes():
    a, b = compile_instructions(I.V30, fallback=I.V22), compile_instructions(I.V30, fallback=I.V22)
    assert a.manifest == b.manifest and a.manifest_sha256() == b.manifest_sha256()
    assert a.manifest["passes"] == ["lower", "check_types", "resolve_precedence"]
    assert a.manifest["source_fingerprint"] == I.V30.fingerprint()


def test_node_fingerprint_ignores_provenance():
    n = Node("rule:x", "rule", 0, "text", source="a")
    assert n.fingerprint() == Node("rule:x", "rule", 0, "text", source="b").fingerprint()
