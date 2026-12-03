"""contextlab.compiler.lineage on a two-rule toy, independent of any chapter's fixtures."""
from datetime import date, datetime

import pytest

from contextlab.compiler import CompileError
from contextlab.compiler.lineage import (DecisionRecord, LineageLog, PolicyException, impact,
                                         lower_rulebook, rule_fingerprint)
from contextlab.rulebook import Row, Rule, Rulebook


class Claim:
    def __init__(self, state, loss):
        self.state, self.loss, self.topic = state, loss, "t"

    def carries(self, e):
        return False


OLD = Rule("R1", "t", "Form always.", (), "FORM")
NEW = Rule("R1", "t", "Bulletin in XX from 2025.", (Row("BUL", state="XX", on_or_after=date(2025, 1, 1)),), "FORM")
CLAIMS = {"C1": Claim("XX", date(2025, 6, 1)), "C2": Claim("YY", date(2025, 6, 1)), "C3": Claim("XX", date(2025, 7, 1))}


def rec(i, cited, exc=None):
    return DecisionRecord(f"D{i}", f"C{i}", datetime(2025, 8, i), f"p{i}", (("rulebook:R1", rule_fingerprint(OLD)),),
                          "R1", rule_fingerprint(OLD), "FORM", cited, "adj", exc)


def test_lower_rulebook_nodes_carry_rule_fingerprints():
    nodes = lower_rulebook(Rulebook("b1", (OLD,)))
    assert nodes[0].node_id == "rulebook:R1" and nodes[0].kind == "rule" and nodes[0].tier == 0
    assert nodes[0].attr("rule_fp") == rule_fingerprint(OLD) != rule_fingerprint(NEW)


def test_impact_reopens_only_followed_changed_decisions():
    log = LineageLog()
    log.add_exception(PolicyException("E1", "R1", "BUL", ("C3",), "r", "owner", datetime(2025, 7, 1), None))
    log.record(rec(1, "FORM"))
    log.record(rec(2, "FORM"))
    log.record(rec(3, "BUL", "E1"))
    imp = {i.record.determination_id: i for i in impact(log, OLD, NEW, CLAIMS.__getitem__)}
    assert (imp["C1"].changed, imp["C1"].reopen) == (True, True)
    assert (imp["C2"].changed, imp["C2"].reopen) == (False, False)
    assert (imp["C3"].changed, imp["C3"].reopen) == (True, False)
    assert log.verify() is None


def test_unapproved_exception_refused():
    with pytest.raises(CompileError):
        LineageLog().add_exception(PolicyException("E", "R1", "BUL", (), "r", "", None, None))
