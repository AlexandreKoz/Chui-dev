"""Import paths of the frozen Call 1 prototype (read-only, never modified).

Hashes of the imported files: results/frozen_baseline_sha256.txt."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "fable_adaptive_vp"))
for _p in (os.path.join(FROZEN, "src"), os.path.join(FROZEN, "vendor", "fable_breakthrough", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
