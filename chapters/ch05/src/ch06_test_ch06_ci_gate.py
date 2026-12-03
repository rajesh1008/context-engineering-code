"""The CI release gate: exit codes per stage, the report, and the workflow that runs it."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

from ci_gate import main, run_gate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WF = ROOT / ".github" / "workflows" / "context-gate.yml"


def test_exit_codes_per_stage():
    assert main(["--candidate", "v2.2"]) == 0
    assert main(["--candidate", "v2.3b"]) == 0
    assert main(["--candidate", "v2.3"]) == 1      # behaviour: blocked on all four comparisons
    assert main(["--candidate", "v2.1"]) == 2      # compile: example lint, though thresholds would pass it


def test_v21_passes_thresholds_but_not_the_compiler():
    rep = run_gate("v2.1")
    assert rep["verdict"] == "compile"
    assert rep["stages"][1]["diagnostics"][0][0] == "E-EXAMPLE-CITES"
    # Chapter 6's threshold gate alone lets v2.1 through: 2 newly wrong on 200 is +1.0 point
    from ci_gate import compare, VERSIONS
    from standin import CORPUS
    r = compare(VERSIONS["v2.2"], VERSIONS["v2.1"], "sim-large", CORPUS.eval)
    assert (len(r["newly_wrong"]), r["cand_wrong"] - r["base_wrong"]) == (2, 2)


def test_lock_drift(tmp_path):
    lock = json.loads((HERE / "release.lock.json").read_text())
    lock["instructions"]["fingerprint"] = "000000000000"
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(lock))
    assert main(["--candidate", "v2.3b", "--lock", str(p)]) == 3
    rep = run_gate("v2.3b", lock_path=p)
    assert rep["stages"][0]["message"].startswith("E-BASELINE-DRIFT")


def test_report_and_summary(tmp_path):
    rpt, summ = tmp_path / "r.json", tmp_path / "s.md"
    assert main(["--candidate", "v2.3", "--report", str(rpt), "--summary", str(summ)]) == 1
    rep = json.loads(rpt.read_text())
    assert [c["blocks"] for c in rep["comparisons"]] == [True] * 4
    assert all(c["holm_rejects_no_change"] for c in rep["comparisons"])
    assert "**BLOCK**" in summ.read_text()


def test_workflow_runs_these_scripts_without_secrets():
    wf = yaml.safe_load(WF.read_text())
    assert wf["permissions"] == {"contents": "read"}
    text = WF.read_text()
    assert "secrets." not in text and "ANTHROPIC" not in text
    runs = [s["run"] for job in wf["jobs"].values() for s in job["steps"] if "run" in s]
    assert any("ch06/ci_gate.py" in r for r in runs) and any("ch08/ci_rulebook.py" in r for r in runs)
    for r in runs:
        for tok in r.split():
            if tok.endswith(".py"):
                assert (ROOT / tok).exists(), tok
    assert wf["jobs"]["gate"]["needs"] == "tests"


def test_rulebook_step_exit_codes():
    cmd = [sys.executable, str(ROOT / "ch08" / "ci_rulebook.py"), "--candidate"]
    assert subprocess.run(cmd + ["r1.0"], capture_output=True).returncode == 0
    assert subprocess.run(cmd + ["r1.1"], capture_output=True).returncode == 1
