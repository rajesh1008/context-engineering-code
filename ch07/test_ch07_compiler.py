"""Chapter 7 compiler demo: the compiler reproduces resolve() and blocks what it could not."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pytest  # noqa: E402
import compile_demo  # noqa: E402
from explore import resolve  # noqa: E402
from standin import CORPUS  # noqa: E402
from contextlab import instructions as I  # noqa: E402
from contextlab.compiler import CompileError, compile_instructions  # noqa: E402


@pytest.mark.parametrize("ins", [I.V30, I.V30_WATER, I.V31, I.V31_WATER, I.V32, I.V22])
def test_compiler_agrees_with_listing_7_11(ins):
    fixed, _ = resolve(ins)
    c = compile_instructions(ins, fallback=I.V22, corpus=CORPUS)
    assert c.fingerprint == fixed.fingerprint() and c.program.version == fixed.version


def test_example_lint_blocks_v21():
    with pytest.raises(CompileError) as e:
        compile_instructions(I.V21, fallback=I.V22, corpus=CORPUS)
    assert [d.code for d in e.value.diagnostics] == ["E-EXAMPLE-CITES"]


def test_committed_output_reproduces():
    lines = []
    compile_demo.main(lines.append)
    assert (HERE / "compile_output.txt").read_text() == "\n".join(lines) + "\n"
