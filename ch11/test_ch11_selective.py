"""Chapter 11, Section 11.5: calibration and risk-coverage for the confidence signals."""
from selective import signals
from contextlab.docgate import auroc
from contextlab.empirical.selective import aurc, brier, ece, isotonic, risk_at, risk_coverage

SIG = signals()


def test_reproduces_section_4_auroc():
    got = {k: round(auroc([r[1] for r in v], [r[2] for r in v]), 3) for k, v in SIG.items()}
    assert got == {"vision verbalised": 0.661, "vision_ocr first-token": 0.912, "composite gate score": 0.988}
    assert [len(v) for v in SIG.values()] == [1058, 1058, 1064]


def test_ranking_and_calibration_disagree():
    v, c = SIG["vision verbalised"], SIG["composite gate score"]
    # the composite ranks far better but is the worse-calibrated number
    assert aurc([r[1] for r in c], [r[2] for r in c]) < aurc([r[1] for r in v], [r[2] for r in v])
    assert ece([r[1] for r in c], [r[2] for r in c]) > ece([r[1] for r in v], [r[2] for r in v])


def test_isotonic_on_held_out_documents():
    rows = SIG["composite gate score"]
    fit = [r for r in rows if int(r[0].split("-")[1]) % 2]
    test = [r for r in rows if not int(r[0].split("-")[1]) % 2]
    f = isotonic([r[1] for r in fit], [r[2] for r in fit])
    s, c = [r[1] for r in test], [r[2] for r in test]
    assert ece([f(x) for x in s], c) < 0.02 < ece(s, c)
    assert brier([f(x) for x in s], c) < brier(s, c)


def test_selective_primitives():
    s, c = [0.9, 0.8, 0.8, 0.3], [True, True, False, False]
    assert risk_coverage(s, c) == [(0.25, 0.0, 0.9), (0.75, 1 / 3, 0.8), (1.0, 0.5, 0.3)]
    assert abs(aurc(s, c) - (0.5 * (1 / 3) + 0.25 * 0.5)) < 1e-12
    assert risk_at(s, c, 0.5)[0] == 0.75
    f = isotonic([0.1, 0.2, 0.3, 0.4], [1, 0, 1, 1])
    assert [f(x) for x in (0.1, 0.2, 0.3, 0.4)] == [0.5, 0.5, 1.0, 1.0]
