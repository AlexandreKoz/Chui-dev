"""Scale of the comparison: discretization errors common to all arms, from the references alone (offline).
  pm      rms label displacement between references on PM g and PM 2g; density difference after averaging both to PM g/2 cells
  dt      same between dt = 0.01 and 0.005 (PM 128)
  ref     2048^2 against 4096^2 reference on PM 256 (upper bound of the error of the 2048 one)
-> results/error_scale.json"""
import os

import numpy as np

import common


def ref(ic, ng, n, tail=""):
    return np.load(os.path.join(common.DATA, f"ref_{ic}_ng{ng}_n{n}{tail}.npz"))


def coarse(r, m):
    f = r.shape[0] // m
    return r.reshape(m, f, m, f).mean(axis=(1, 3))


rows = []
for ic in ("stress", "local"):
    R = {128: ref(ic, 128, 2048), 256: ref(ic, 256, 4096), 512: ref(ic, 512, 4096)}
    D, C = ref(ic, 128, 2048, "_dt0.005"), ref(ic, 256, 2048)
    for t in ("1.0", "2.0", "2.5", "3.0"):
        dx = lambda a, b, o=4: float(np.sqrt((((a[f"z_{t}_{o}"] - b[f"z_{t}_{o}"])[..., :2]) ** 2).sum(-1).mean()))
        row = dict(ic=ic, t=float(t), dt_x=dx(R[128], D), ref_2048_vs_4096_x=dx(C, R[256]))
        for g in (128, 256):
            a, b = coarse(R[g][f"rho_{t}"], g // 2), coarse(R[2 * g][f"rho_{t}"], g // 2)
            row[f"pm{g}_x"] = dx(R[g], R[2 * g])
            row[f"pm{g}_rho_half_res"] = float(np.linalg.norm(a - b) / np.linalg.norm(b - 1))
            row[f"pm{g}_rho_full"] = float(np.linalg.norm(R[g][f"rho_{t}"] - coarse(R[2 * g][f"rho_{t}"], g)) / np.linalg.norm(coarse(R[2 * g][f"rho_{t}"], g) - 1))
        rows.append(row)
        print({k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in row.items()})
common.save("error_scale.json", dict(meta=common.metadata(), rows=rows))
