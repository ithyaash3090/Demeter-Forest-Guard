"""Run the frozen v1 protocol or use the opt-in v2 lock and test commands."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow invoking as `python scripts/evaluate_forest_change.py` from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluation import main

if __name__ == "__main__":
    if sys.argv[1:2] == ["v2"]:
        from ml.benchmark_v2 import main as benchmark_v2

        raise SystemExit(benchmark_v2(sys.argv[2:]))
    raise SystemExit(main())
