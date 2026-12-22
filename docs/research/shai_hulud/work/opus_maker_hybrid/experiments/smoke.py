"""Single smoke command: the full test suite, then a 64^2-node hybrid run end to end with the frozen causal policy,
checked against the lean N-body run on the same sample lattice (no reference file needed)."""
import os
import subprocess
import sys
import time

import numpy as np

import common  # noqa: F401  (path set-up)
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.nbody import LeanNBody
from maker.policy import frozen_causal

if __name__ == "__main__":
    q = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(common.ROOT, "tests")], cwd=common.ROOT)
    if q.returncode:
        sys.exit(q.returncode)
    t0 = time.time()
    for icn in ("stress", "local"):
        ic, ng, n = make_ic(icn), 64, 256
        h = Hybrid(ic, n // 4, ng, 4, policy=frozen_causal(ng, n), validate="full")
        s, nb = Hybrid(ic, n // 4, ng, 4), LeanNBody(ic, n, ng)
        for _ in range(300):
            h.step(0.01), s.step(0.01), nb.step(0.01)
        nb.sync()
        Z = nb.z.reshape(n, n, 4)
        e = [float(np.sqrt(((r.lattice() - Z)[..., :2] ** 2).sum(-1).mean())) for r in (h, s)]
        ev = [r for r in h.journal if r["status"] == "committed"]
        ok = (h.owner_map() == 1).all() and sum(h.ledger()) == n * n and e[0] < 0.2 * e[1] and len(ev) > 2
        print(f"{icn}: t = 3, released {h.released_fraction():.2f} in {len(ev)} events; rms distance to N-body: hybrid {e[0]:.1e}, "
              f"never-released sheet {e[1]:.1e}; ledger {h.ledger()}; {'OK' if ok else 'FAILED'}")
        if not ok:
            sys.exit(1)
    print(f"smoke OK ({time.time() - t0:.0f} s after tests)")
