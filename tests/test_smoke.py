"""Smoke test: import package and run --quick pipeline."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_import_package():
    import particle_detector  # noqa: F401
    import particle  # noqa: F401


def test_quick_pipeline():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "particle_detector.py"), "--quick", "--skip-prep"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
