"""Executable runner for Chapter 21: Tool Context, MCP and Secure Action Execution."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIRS = ['ch25', 'ch26']
ENTERPRISE_FILES = ['contextlab/protocols.py', 'contextlab/actions.py', 'contextlab/security.py']


def main() -> int:
    print("Chapter 21: Tool Context, MCP and Secure Action Execution")
    print("Part: Part V")
    print("Enterprise artefacts:", ", ".join(ENTERPRISE_FILES))
    targets = [str(ROOT / d) for d in LEGACY_DIRS if (ROOT / d).exists()]
    if not targets:
        targets = [str(ROOT / "contextlab/tests/test_enterprise_platform.py")]
    print("Running pytest on:", ", ".join(Path(t).relative_to(ROOT).as_posix() for t in targets))
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *targets], cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
