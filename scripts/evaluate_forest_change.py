"""CLI wrapper to run the Phase 3 Task 4 held-out Forest-Change benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow invoking as `python scripts/evaluate_forest_change.py` from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluation import main

if __name__ == "__main__":
    raise SystemExit(main())
