"""Phase C: rank-2 tangent packets against same-lattice particles and against coarser particles.

part field  IC=stress; the PM field of a real run at t = 2 is FROZEN (prescribed, nonlinear).  Samples and their packets
            move in it for 1 time unit: defect growth, its order in the packet size, and the certificate
              w_p += kappa (Lambda w_x + R),  w_x += dt w_p,   R = max-corner nonlinearity of the packet's own force
part self   shared gravity, PM 128, N_s = 512: everything compressed to k x k packets at t_r and evolved to t = 3; also
            certificate-driven splitting back into atoms; scored against the 2048^2 reference.
part time   wall time and memory of the same arms (run alone)."""
import sys
import time

import numpy as np

import common
from maker import kernels as K
from maker import packets as Q
from maker.bounds import hessian_hull
from maker.ics import make_ic
from maker.nbody import LeanNBody

DT = 0.01


def blocks(z, n, k):
    return z.reshape(n // k, k, n // k, k, 4).swapaxes(1, 2).reshape(-1, k, k, 4)


def unblock(b, n, k):
    return b.reshape(n // k, n // k, k, k, 4).swapaxes(1, 2).reshape(n * n, 4)


def field_part():
    ic, ng, n = make_ic("stress"), 128, 512
    out = dict(meta=common.metadata(), rows=[])
    for t0 in (1.0, 2.0):
        nb = LeanNBody(ic, n, ng)
        for _ in range(round(t0 / DT)):
            nb.step(DT)
        nb.sync()
        phi, lam = nb.f.phi_pad.copy(), hessian_hull(nb.f.phi)
        for k in (2, 4, 8):
            z = nb.z.copy()
            c, F, wx, wp = Q.compress(blocks(z, n, k))
            r = Q.PacketRun.__new__(Q.PacketRun)
            r.c, r.F, r.k, r.f = c, F, k, nb.f
            rms = lambda v: float(np.sqrt((v ** 2).mean()))
            bx, bp = rms(wx), rms(wp)
            hist = [dict(t=0.0, wx=bx, wp=bp, bound_x=bx)]
            for s in range(1, 101):
                R = rms(r.nonlinearity())
                kap = 0.5 * DT if s == 1 else DT
                Q.kick_packets(phi, c, F, kap), Q.drift_packets(c, F, DT)
                K.kick_particles(phi, z, kap)
                z[:, :2] += DT * z[:, 2:]
                bp += kap * (lam * bx + R)
                bx += DT * bp
                if s % 20 == 0:
                    d = unblock(Q.expand(c, F, k), n, k) - z
                    hist.append(dict(t=s * DT, wx=float(np.sqrt((d[:, :2] ** 2).sum(1).mean())), wp=float(np.sqrt((d[:, 2:] ** 2).sum(1).mean())),
                                     bound_x=bx, nonlinearity=R))
            out["rows"].append(dict(t0=t0, k=k, Lambda=lam, history=hist))
            print("frozen field from t0 = %.1f k %d:" % (t0, k), " ".join("t %.1f %.1e (bound %.1e)" % (h["t"], h["wx"], h["bound_x"]) for h in hist), flush=True)
    common.save("packets_field.json", out)


class Splitting(Q.PacketRun):
    """Packets that return to their k^2 atoms when  w0 + accumulated nonlinearity over the look-ahead exceeds tol (box units).
    Causal: w is integrated online from the packet's own release residual and corner nonlinearity."""

    def arm(self, wx, wp, tol, tau=0.2, every=5):
        self.wx, self.wp, self.tol, self.tau, self.every = wx, wp, tol, tau, every
        return self

    def step(self, dt):
        super().step(dt)
        if self.step_count % self.every == 0 and len(self.c):
            self.sync()
            R = self.nonlinearity()
            h = self.every * dt
            self.wx = self.wx + h * self.wp + 0.5 * h * h * R
            self.wp = self.wp + h * R
            bad = self.wx + self.tau * self.wp + 0.5 * self.tau ** 2 * R > self.tol
            if bad.any():
                self.z = np.concatenate([self.z, Q.expand(self.c[bad], self.F[bad], self.k).reshape(-1, 4)])
                g = ~bad
                self.c, self.F, self.wx, self.wp = self.c[g].copy(), self.F[g].copy(), self.wx[g], self.wp[g]


def arms(ic, ng, n):
    """name -> (t_r, k, tol or None)"""
    A = {}
    for tr in (0.0, 1.0, 2.0):
        for k in (2, 4, 8):
            A[f"packets k{k} from t={tr}"] = (tr, k, None)
    for tol in (1e-4, 1e-5):
        A[f"packets k4 from t=0 split tol {tol:g}"] = (0.0, 4, tol)
    return A


def make(nb, k, tol, t):
    c, F, wx, wp = Q.compress(blocks(nb.z, nb.n, k))
    r = Splitting(nb.f.ng, c, F, k, nb.mass, t=t)
    return r.arm(wx, wp, np.inf if tol is None else tol, every=5 if tol else 10 ** 9)


def self_part(icn):
    from score import Reference, moments
    from shadapt.diagnostics import compare_fields
    from shadapt.kernels import PMGrid
    ic, ng, n = make_ic(icn), 128, 512
    ref, pm = Reference(icn, ng), PMGrid(ng)
    truth = LeanNBody(ic, n, ng)
    for _ in range(300):
        truth.step(DT)
    truth.sync()
    out = dict(meta=common.metadata(), ic=icn, ng=ng, n_side=n, reference=ref.name, arms={})

    def record(name, r, z):
        e = compare_fields(pm, r.f.rho, ref.z["rho_3.0"])
        d = dict(rho_rel_l2=e["rho_rel_l2"], force_rel_l2=e["force_rel_l2"], pk=e["pk_rel_max_to_quarter_nyq"], state_bytes=r.state_bytes(), E=r.integrals()["E"])
        if z is not None:
            d["x_rms_vs_same_lattice_nbody"] = float(np.sqrt(((z - truth.z)[:, :2] ** 2).sum(1).mean()))
        if hasattr(r, "c"):
            d.update(packets=len(r.c), atoms=len(r.z))
        out["arms"][name] = d
        print(icn, f"{name:40s}", {a: ("%.2e" % b if isinstance(b, float) else b) for a, b in d.items()}, flush=True)

    record("nbody N=512", truth, truth.z)
    for m in (128, 256):
        r = LeanNBody(ic, m, ng)
        for _ in range(300):
            r.step(DT)
        r.sync()
        record(f"nbody N={m}", r, None)
    for name, (tr, k, tol) in arms(ic, ng, n).items():
        nb = LeanNBody(ic, n, ng)
        for _ in range(round(tr / DT)):
            nb.step(DT)
        nb.sync()
        r = make(nb, k, tol, tr)
        for _ in range(300 - round(tr / DT)):
            r.step(DT)
        r.sync()
        record(name, r, unblock(Q.expand(r.c, r.F, k), n, k) if len(r.z) == 0 else None)
    common.save(f"packets_self_{icn}.json", out)


def time_part():
    ic, ng = make_ic("stress"), 128
    rows = {}
    for rep in range(3):
        for name, f in {**{f"nbody N={m}": (lambda m=m: LeanNBody(ic, m, ng)) for m in (128, 256, 512)},
                        **{f"packets k{k} from t=0": (lambda k=k: make(LeanNBody(ic, 512, ng), k, None, 0.0)) for k in (2, 4, 8)}}.items():
            r = f()
            r.step(DT)
            t0 = time.perf_counter()
            for _ in range(100):
                r.step(DT)
            rows.setdefault(name, dict(ms_per_step=[], state_bytes=r.state_bytes()))["ms_per_step"].append((time.perf_counter() - t0) * 10)
    for a, b in rows.items():
        print(a, [round(v, 2) for v in b["ms_per_step"]], b["state_bytes"])
    common.save("packets_time.json", dict(meta=common.metadata(), ng=ng, n_side=512, rows=rows))


if __name__ == "__main__":
    dict(field=field_part, self=lambda: self_part(sys.argv[2]), time=time_part)[sys.argv[1]]()
