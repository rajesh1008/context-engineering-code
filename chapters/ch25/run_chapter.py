"""Executable runner for Chapter 25: Enterprise Context Platform Architecture and Operations."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIRS = ['ch45', 'ch46']
ENTERPRISE_FILES = ['contextlab/service.py', 'deploy/Dockerfile', 'deploy/docker-compose.yml', 'deploy/migrations/001_initial_context_schema.sql', 'deploy/terraform/main.tf', 'deploy/k8s/deployment.yaml']


def main() -> int:
    print("Chapter 25: Enterprise Context Platform Architecture and Operations")
    print("Part: Part V")
    print("Enterprise artefacts:", ", ".join(ENTERPRISE_FILES))
    targets = [str(ROOT / d) for d in LEGACY_DIRS if (ROOT / d).exists()]
    if not targets:
        targets = [str(ROOT / "contextlab/tests/test_enterprise_platform.py")]
    print("Running pytest on:", ", ".join(Path(t).relative_to(ROOT).as_posix() for t in targets))
    return subprocess.call([sys.executable, "-m", "pytest", "-q", *targets], cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
