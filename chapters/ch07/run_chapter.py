"""Executable runner for Chapter 07: Document Intelligence, Chunking and Multimodal Ingestion."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIRS = ['ch10', 'ch11']
ENTERPRISE_FILES = ['contextlab/knowledge_quality.py']


def main() -> int:
    print("Chapter 07: Document Intelligence, Chunking and Multimodal Ingestion")
    print("Part: Part II")
    print("Enterprise artefacts:", ", ".join(ENTERPRISE_FILES))
    targets = [str(ROOT / d) for d in LEGACY_DIRS if (ROOT / d).exists()]
    if not targets:
        targets = [str(ROOT / "contextlab/tests/test_enterprise_platform.py")]
    print("Running pytest on:", ", ".join(Path(t).relative_to(ROOT).as_posix() for t in targets))
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *targets], cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
