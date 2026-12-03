"""Chapter 6 gate statistics: paired counts agree with the gate's rates, the exact tests and
thresholds are as printed, and the committed output is current."""
import contextlib
import io

import gate_stats as G
from contextlab.empirical.stats import mcnemar_exact


def test_thresholds_in_claims():
    assert G.smallest_blocked(200, 1.0) == 3
    assert G.smallest_blocked(66, 2.0) == 2
    assert G.smallest_significant() == 6
    assert abs(mcnemar_exact(6, 0) - 0.03125) < 1e-12


def test_v23_paired_counts_match_gate_csv():
    from contextlab.instructions import V22, V23
    from standin import CORPUS
    r = G.paired(V22, V23, "sim-large", CORPUS.eval)
    assert (r["base"], r["cand"], len(r["newly_wrong"]), len(r["newly_right"])) == (7, 13, 6, 0)
    h = G.paired(V22, V23, "sim-large", CORPUS.hard())
    assert (h["n"], h["base"], h["cand"]) == (66, 0, 8)


def test_committed_output_current():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        G.main()
    assert (G.HERE / "gate_stats.txt").read_text() == buf.getvalue()
