"""Chapter 8, part I: decision lineage over a constructed production history."""
from dataclasses import replace

import pytest

from lab import R09, R10, R11_BOOK
from lineage import EXC, build_log, claim
from contextlab.compiler import CompileError
from contextlab.compiler.lineage import impact, rule_fingerprint, what_if

LOG = build_log()


def test_log_and_chain():
    assert len(LOG.records) == 500
    assert sum(r.rule_fp == rule_fingerprint(R09.rule_for("deer_swerve")) for r in LOG.records) == 21
    assert LOG.verify() is None
    changed = [a.rule_id for a, b in zip(R09.rules, R10.rules) if rule_fingerprint(a) != rule_fingerprint(b)]
    assert changed == ["R11"]


def test_reopen_list():
    imp = impact(LOG, R09.rule_for("deer_swerve"), R10.rule_for("deer_swerve"), claim)
    assert len(imp) == 21
    assert sorted(i.record.determination_id for i in imp if i.changed) == ["DET-0030", "DET-0252", "DET-0326", "DET-0393"]
    assert sorted(i.record.determination_id for i in imp if i.reopen) == ["DET-0030", "DET-0252"]
    exc = next(i for i in imp if i.record.determination_id == "DET-0326")
    assert exc.record.exception_id == EXC.exception_id and not exc.followed


def test_what_if_matches_the_gate_review():
    ex = what_if(LOG, "R6", R11_BOOK.rule_for("roof_matching"), claim)
    assert sorted(r.determination_id for r, _ in ex) == ["DET-0074", "DET-0156", "DET-0172", "DET-0194", "DET-0307"]


def test_exceptions_refused_and_flagged():
    from copy import deepcopy
    log = deepcopy(LOG)
    with pytest.raises(CompileError, match="E-EXCEPTION-UNAPPROVED|no approver"):
        log.add_exception(replace(EXC, exception_id="X", approved_by="", approved_at=None))
    with pytest.raises(CompileError):
        log.record(replace(LOG.records[0], decision_id="D", exception_id="NOPE"))
    late = next(r for r in LOG.records if r.determination_id == "DET-0415")
    log.record(replace(late, decision_id="D2", exception_id=EXC.exception_id))
    assert [d.code for d in log.diagnostics] == ["W-EXCEPTION-EXPIRED", "W-EXCEPTION-SCOPE"]


def test_tamper_detected():
    from copy import deepcopy
    log = deepcopy(LOG)
    k = next(i for i, r in enumerate(log.records) if r.determination_id == "DET-0030")
    log.records[k] = replace(log.records[k], cited="WI-OCI-2024-11")
    assert log.verify() == k
