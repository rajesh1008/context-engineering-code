"""Production v2.2 answers all 15 roof probes on every seed; v3.2 misses one on one seed
on the small model, so its 14.9 mean is one probe short of production, not equal to it."""
import contextlib
import io

import production_seeds as P


def test_committed_output_current_and_values():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.main()
    text = (P.HERE / "production_seeds.txt").read_text()
    assert text == buf.getvalue()
    assert "v2.2 sim-small  correct of 15: [15, 15, 15, 15, 15, 15, 15, 15, 15, 15]  mean 15.0" in text
    assert "v3.2 sim-small  correct of 15: [15, 15, 15, 14, 15, 15, 15, 15, 15, 15]  mean 14.9" in text
