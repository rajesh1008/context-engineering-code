"""Guarded Chapter 4 repairs (Listings 4.3, 4.6 and 4.7).
Run: python -m pytest ch04 -q"""
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pytest  # noqa: E402
import instruction_drift as D  # noqa: E402
from contextlab.diagnostics import RotPoint, knee, measure_rot, rot_curve  # noqa: E402
from contextlab.errors import ContextOverflow  # noqa: E402


class FakePipe:
    """window: refuse prompts over it; boom: raise an unrelated ValueError."""
    def __init__(self, window=100, boom=False, pad_fn=None):
        self.window, self.boom, self.pad_fn = window, boom, pad_fn
    def with_config(self, pad_fn):
        return FakePipe(self.window, self.boom, pad_fn)
    def run(self, d):
        if self.boom:
            raise ValueError("bad span id")
        tokens = 10 + sum(self.pad_fn(d))
        if tokens > self.window:
            raise ContextOverflow(tokens, self.window, "fake")
        return NS(answer=NS(cited_span_id=d.gold if tokens < 50 else "x"), det=NS(gold_span_id=d.gold),
                  rendered=NS(tokens=tokens))

DETS = [NS(gold=f"g{i}") for i in range(4)]
PAD = lambda d, t: [t]


def test_overflow_is_typed_and_measured():
    p0, p1, p2 = measure_rot(FakePipe(), DETS, [0, 60, 200], pad_fn=PAD)
    assert (p0.wrong_rate, p0.overflow_rate, p0.mean_prompt_tokens) == (0.0, 0.0, 10.0)
    assert (p1.wrong_rate, p1.conditional_wrong_rate, p1.overflow_rate) == (1.0, 1.0, 0.0)
    assert (p2.completed, p2.overflowed, p2.mean_prompt_tokens) == (0, 4, 210.0)
    assert p2.conditional_wrong_rate is None and p2.row() == (200, 210.0, 1.0)


def test_unrelated_value_error_propagates():
    with pytest.raises(ValueError, match="bad span id"):
        measure_rot(FakePipe(boom=True), DETS, [0], pad_fn=PAD)
    with pytest.raises(ValueError, match="bad span id"):
        rot_curve(FakePipe(boom=True), DETS, [0], pad_fn=PAD)


def test_empty_set_and_bad_arguments_refused():
    with pytest.raises(ValueError, match="empty"):
        measure_rot(FakePipe(), [], [0], pad_fn=PAD)
    with pytest.raises(ValueError, match="exactly one"):
        measure_rot(FakePipe(), DETS, [0])


def test_legacy_rows_keep_published_convention():
    rows = rot_curve(FakePipe(), DETS, [0, 200], pad_fn=PAD)
    assert rows == [(0, 10.0, 0.0), (200, 200.0, 1.0)]      # target, as first printed


def test_overflow_is_still_a_value_error_for_old_callers():
    assert issubclass(ContextOverflow, ValueError)
    e = ContextOverflow(71_497, 64_000, "sim-small")
    assert e.attempted_tokens == 71_497 and "64,000" in str(e)


def test_knee_guards():
    assert knee([]) is None
    assert knee([(0, 10.0, 0.04), (8, 20.0, 0.10)]) == 0
    with pytest.raises(ValueError):
        knee([(8, 20.0, 0.1), (0, 10.0, 0.1)])
    with pytest.raises(ValueError):
        knee([(0, float("nan"), 0.1)])
    with pytest.raises(ValueError):
        knee([(0, 1.0, 0.1)], tolerance=2)
    pts = measure_rot(FakePipe(), DETS, [0, 30, 60], pad_fn=PAD)
    assert knee([p.row() for p in pts]) == 30


def test_drift_successor_ordering_and_missing_successor():
    reg = {("HO-3", "2020-01"): (date(2020, 1, 1), date(2022, 1, 1)),
           ("HO-3", "2024-06"): (date(2024, 6, 1), None),
           ("HO-3", "2022-01"): (date(2022, 1, 2), date(2024, 5, 31)),
           ("HO 04 95", "2019-01"): (date(2019, 1, 1), date(2023, 1, 1)),
           ("HO 04 99", "2027-01"): (date(2027, 1, 1), None)}
    out = D.instruction_drift("HO-3 (2020-01) HO 04 95 (2019-01) HO 04 99 (2027-01) HO 04 90 (2024-06)", reg, set())
    assert out[0] == "HO-3 (2020-01): superseded by HO-3 (2022-01) on 2022-01-02 -> STALE"
    assert out[1] == "HO 04 95 (2019-01): ended 2023-01-01, no registered successor -> STALE"
    assert out[2].endswith("NOT YET IN FORCE")
    assert out[3].endswith("BROKEN")


def test_drift_published_output_unchanged():
    assert D.instruction_drift(D.SKILL) == [
        "HO-3 (2022-01): superseded by HO-3 (2024-06) on 2024-06-01 -> STALE",
        "HO 04 95 (2024-06): in force -> ok",
        "`fetch_form_v1`: no such tool -> BROKEN"]
