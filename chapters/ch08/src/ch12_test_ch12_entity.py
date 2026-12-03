import importlib.util
from pathlib import Path

HERE = Path(__file__).parent


def _run():
    spec = importlib.util.spec_from_file_location("entity_lab", HERE / "entity_lab.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.main()


def test_lab_reproduces_its_output():
    text = _run()
    assert text == (HERE / "out" / "entity.txt").read_text()


def test_lab_headline_numbers():
    t = _run()
    assert "pair completeness 0.982" in t
    assert "match        817 pairs, truly the same business  817 (100.0%)" in t
    assert "69 if a one-digit phone difference counts as disagreement; 22 with the partial level" in t
    assert "exact name         recall 0.350" in t and "resolved after review recall 0.981  precision 1.000" in t
    assert "refused: merge needs an approver" in t
