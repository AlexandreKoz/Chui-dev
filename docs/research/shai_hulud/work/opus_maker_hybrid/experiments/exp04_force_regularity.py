"""POST HOC (planned after the held-out failure): is the grid-scale ripple of the PM force the obstruction?

part ripple: one evaluation of the PM acceleration at the exact initial positions; the carrier interpolates
             nodal accelerations; defect against the acceleration gathered at every sample, against n / ng.
part swap:   an intervention.  Force A: PM 128.  Force B: PM 256 whose Green function carries the Gaussian
             that equalizes the PCS^2 window of the 128 grid: the same force resolution, a gather whose ripple is
             ~ 2^3 to 2^4 smaller.  Same sample lattice (512), same nodes (128), same absolute tolerance,
             own N = 1024 reference for each force.

usage: exp04_force_regularity.py ripple | criterion | swap IC [A|B]"""
import sys

import numpy as np

import common
from maker import kernels as K
from maker.hybrid import Hybrid
from maker.ics import make_ic
from maker.nbody import LeanNBody, lattice_state
from maker.policy import frozen_causal, tile_points
from maker.sheet_level import NODE_OFFS, SheetLevel, eval_matrix


def accel_at(f, ic, s, I, J, offs):
    q = np.stack(np.broadcast_arrays(((I[:, None] * 8 + offs) * s.h)[:, :, None], ((J[:, None] * 8 + offs) * s.h)[:, None, :]), -1)
    x = ic(q)[0]
    a = np.empty((x.size // 2, 2))
    K.gather_points(f.phi_pad, x.reshape(-1, 2).copy(), a)
    return np.moveaxis(a.reshape(x.shape), -1, 1).copy()


def ripple():
    out = dict(meta=common.metadata(), rows=[])
    for icn in ("stress", "local"):
        ic = make_ic(icn)
        for ng in (64, 128, 256):
            f = K.Field(ng)
            z = lattice_state(ic, 1024, 0.5)
            f.begin()
            K.deposit_particles(f.rho_pad, z, 1 / len(z))
            f.finish()
            row = dict(ic=icn, ng=ng, defect_rms={})
            for r in (0.5, 1, 2, 4):
                s = SheetLevel.from_ic(ic, int(ng * r), 4)
                D = accel_at(f, ic, s, s.tI, s.tJ, NODE_OFFS)
                M = eval_matrix(s.us)
                v = np.empty((s.n_active, 2, s.nq, s.nq))
                tile_points(D, s.nbr, s.taps, M, M, v)
                a = accel_at(f, ic, s, s.aI, s.aJ, s.us)
                row["defect_rms"][str(r)] = float(np.sqrt(((v - a) ** 2).sum(1).mean()))
                row["accel_rms"] = float(np.sqrt((a ** 2).sum(1).mean()))
            out["rows"].append(row)
            print(icn, ng, "a rms %.1e" % row["accel_rms"], {k: "%.1e" % v for k, v in row["defect_rms"].items()}, flush=True)
    common.save("force_ripple.json", out)


def criterion():
    """A-priori number  Q = (rms ripple defect of the sheet) / (rms quadrature error of the N-body force), both for one force
    evaluation on the linear-theory state x = q + e^t grad chi at t = 1 (IC formula only; no run, no reference)."""
    out = dict(meta=common.metadata(), rows=[])
    for icn in ("stress", "local", "web"):
        ic = make_ic(icn)
        zel = lambda q, g=np.exp(1.0): (q + g * (ic(q)[0] - q), None)
        for ng in (128, 256, 512):
            n = 4 * ng
            fs = []
            for m in (n, 2 * n):
                f = K.Field(ng)
                f.begin()
                for a in range(0, m, 64):
                    q = np.stack(np.meshgrid((np.arange(a, a + 64) + 0.5) / m, (np.arange(m) + 0.5) / m, indexing="ij"), -1).reshape(-1, 2)
                    K.deposit_particles(f.rho_pad, np.concatenate([zel(q)[0], np.zeros_like(q)], 1), 1 / m ** 2)
                f.finish()
                fs.append(f)
            rng = np.random.default_rng(1)
            q = rng.uniform(size=(200000, 2))
            x = zel(q)[0]
            a, b = np.empty_like(x), np.empty_like(x)
            K.gather_points(fs[0].phi_pad, x, a)
            K.gather_points(fs[1].phi_pad, x, b)
            quad = float(np.sqrt(((a - b) ** 2).sum(1).mean()))
            s = SheetLevel(ng, 4)
            s._index(np.ones((s.nb, s.nb), dtype=bool))
            f = fs[0]
            D = accel_at(f, zel, s, s.tI, s.tJ, NODE_OFFS)
            M = eval_matrix(s.us)
            tot = 0.0
            for c in range(0, s.n_active, 512):
                sl = slice(c, c + 512)
                nt = len(s.aI[sl])
                v = np.empty((nt, 2, s.nq, s.nq))
                tile_points(D, s.nbr[sl], s.taps, M, M, v)
                tot += float(((v - accel_at(f, zel, s, s.aI[sl], s.aJ[sl], s.us)) ** 2).sum())
            eta = float(np.sqrt(tot / n ** 2))
            out["rows"].append(dict(ic=icn, ng=ng, ripple=eta, quadrature=quad, Q=eta / quad))
            print(icn, ng, "ripple %.2e quadrature %.2e Q %.2f" % (eta, quad, eta / quad), flush=True)
    common.save("ripple_criterion.json", out)


def smooth(r, ng_ref):
    """Multiply the Green function so that the total deposit+gather window matches PCS on the ng_ref grid
    to leading order: sinc^8(k D / 2) = exp(-k^2 D^2 / 3 + ...)."""
    ng = r.f.ng
    k = 2 * np.pi * np.fft.fftfreq(ng, 1 / ng)
    kr = 2 * np.pi * np.fft.rfftfreq(ng, 1 / ng)
    r.f.green *= np.exp(-(k[:, None] ** 2 + kr[None] ** 2) * (1 / ng_ref ** 2 - 1 / ng ** 2) / 3)
    r.solve_field()
    return r


def swap(icn, only=None):
    ic = make_ic(icn)
    fn = f"force_swap_{icn}.json"
    for name, ng, tf in (("A_pm128", 128, 1.0), ("B_pm256_window128", 256, 0.125)):
        if only and not name.startswith(only):
            continue
        arms = dict(ref=lambda: LeanNBody(ic, 1024, ng), nbody=lambda: LeanNBody(ic, 512, ng), sheet=lambda: Hybrid(ic, 128, ng, 4))
        for q in (1, 16, 64, 256):
            arms[f"causal_tol/{q}"] = lambda q=q: Hybrid(ic, 128, ng, 4, policy=frozen_causal(ng, 512, tol_factor=tf / q))
        res, R = {}, {}
        for a, make in arms.items():
            r = make()
            if ng != 128:
                smooth(r, 128)
            acc = 0.0
            for k in range(1, 301):
                r.step(0.01)
                acc += getattr(r, "released_fraction", lambda: 1.0)() / 300
                if k % 100:
                    continue
                r.sync()
                if a == "ref":
                    # sample label (i + 1/2)/512 = (2 i + 1)/1024 lies midway between two reference labels
                    R[k] = midpoint(r.z.reshape(1024, 1024, 4)), r.f.rho.copy()
                    continue
                L = r.lattice() if hasattr(r, "lattice") else r.z.reshape(512, 512, 4)
                e = L - R[k][0]
                res.setdefault(a, {})[str(k / 100)] = dict(
                    x_rms=float(np.sqrt((e[..., :2] ** 2).sum(-1).mean())), p_rms=float(np.sqrt((e[..., 2:] ** 2).sum(-1).mean())),
                    rho_rel_l2=float(np.linalg.norm(r.f.rho - R[k][1]) / np.linalg.norm(R[k][1] - 1)))
            if a != "ref":
                res[a]["released_final"], res[a]["released_time_mean"] = getattr(r, "released_fraction", lambda: 1.0)(), acc
                print(icn, name, a, "x_rms t=1,2,3:", " ".join("%.2e" % res[a][t]["x_rms"] for t in ("1.0", "2.0", "3.0")),
                      "released %.2f mean %.2f" % (res[a]["released_final"], acc), flush=True)
        out = common.load(fn, dict(ic=icn, forces={}))
        out["meta"] = common.metadata()
        out["forces"][name] = res
        common.save(fn, out)


def midpoint(R):
    c = np.array([3, -25, 150, 150, -25, 3]) / 256.0
    n = R.shape[0]
    q = (np.arange(n) + 0.5) / n
    D = R.copy()
    D[..., 0] -= q[:, None]
    D[..., 1] -= q[None, :]
    for ax in (0, 1):
        D = sum(w * np.roll(D, 2 - m, ax) for m, w in enumerate(c))
        D = D[::2] if ax == 0 else D[:, ::2]
    q = (np.arange(n // 2) + 0.5) / (n // 2)
    D[..., 0] += q[:, None]
    D[..., 1] += q[None, :]
    return D


if __name__ == "__main__":
    dict(ripple=ripple, criterion=criterion, swap=swap)[sys.argv[1]](*sys.argv[2:4])
