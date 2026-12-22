"""The lead anomaly as an intervention.  Does the error that new samples inherit from the carrier at the
event cause the later trajectory error?

A never-released sheet runs to t_r together with massless tracers that started on the exact sample (or
child-node) labels at t = 0 and moved in the run's OWN field: they are what the new samples would be without
interpolation.  At t_r everything is released (or refined to level 1) in four variants:
  inherit      the carrier values (what any online method can do);
  fix_p        momenta replaced by the tracers';      fix_x   positions replaced;      fix_xp   both.
All variants share the same past field.  Offline diagnosis only: the correction is not available online cheaply.

usage: exp03_inherited_error.py IC  -> results/inherited_error_<ic>.json   (PM 128, N_s = 512, n = 128)"""
import sys

import numpy as np

import common
from arm import build
from maker import kernels as K
from maker.nbody import lattice_state
from score import Reference, label_subset

NG, N, DT = 128, 128, 0.01
TR = (0.5, 1.0, 1.5, 1.75, 2.0, 2.25, 2.5)


def clone(h):
    import copy
    g = copy.copy(h)
    g.levels = [s.rebuilt(s.active) for s in h.levels]
    g.swarms, g.journal = [], []
    g.cpu, g.work = dict(h.cpu), dict(h.work)
    g.f = K.Field(NG)
    g.f.phi_pad[:], g.f.rho[:] = h.f.phi_pad, h.f.rho
    return g


def tiles_of(lat, m):
    n = lat.shape[0] // m
    return lat.reshape(n, m, n, m, 4).swapaxes(1, 2)


def main(icn):
    ref = Reference(icn, NG)
    out = dict(meta=common.metadata(), ic=icn, ng=NG, n=N, sub=4, events=[])
    h = build(dict(ic=icn, ng=NG, kind="hybrid", n=N, sub=4, max_level=1))
    from maker.ics import make_ic
    ic = make_ic(icn)
    zs = lattice_state(ic, 512, 0.5)                             # tracers at the sample labels
    zn = lattice_state(ic, 256, 0.0)                             # tracers at the child nodes
    for k in range(1, 251):
        phi, kap = h.f.phi_pad.copy(), DT if h._lag else 0.5 * DT
        h.step(DT)
        for z in (zs, zn):
            K.kick_particles(phi, z, kap)
            z[:, :2] += DT * z[:, 2:]
        t = round(k * DT, 10)
        if t not in TR:
            continue
        h.sync()
        for z in (zs, zn):
            K.kick_particles(h.f.phi_pad, z, 0.5 * DT)
        true = tiles_of(zs.reshape(512, 512, 4), 32).reshape(16, 16, -1, 4)
        for kind in ("release", "refine"):
            ev = dict(t=t, kind=kind)
            for var in ("inherit", "fix_x", "fix_p", "fix_xp"):
                g = clone(h)
                g.levels[1] = h.levels[1]
                everything = np.argwhere(h.levels[0].active)
                if kind == "release":
                    g.release(everything)
                    w = g.swarms[0]
                    z = w.z.reshape(256, -1, 4)
                    tr = true[w.I, w.J]
                    e = z - tr
                    if var == "inherit":
                        ex, ep = np.linalg.norm(e[..., :2], axis=-1), np.linalg.norm(e[..., 2:], axis=-1)
                        ev.update(inherited_x_rms=float(np.sqrt((ex ** 2).mean())), inherited_p_rms=float(np.sqrt((ep ** 2).mean())))
                        tile_e = (np.sqrt((ex ** 2).mean(1)), np.sqrt((ep ** 2).mean(1)))
                        ij = (w.I.copy(), w.J.copy())
                    for name, sl in (("fix_x", slice(0, 2)), ("fix_p", slice(2, 4))):
                        if var in (name, "fix_xp"):
                            z[..., sl] = tr[..., sl]
                else:
                    g.refine(everything)
                    s = g.levels[1]
                    I, J = (s.tI[:, None] * 8 + np.arange(8)) % 256, (s.tJ[:, None] * 8 + np.arange(8)) % 256
                    tr = np.moveaxis(zn.reshape(256, 256, 4)[I[:, :, None], J[:, None, :]], -1, 1).copy()
                    tr[:, 0] -= (I * s.h)[:, :, None]
                    tr[:, 1] -= (J * s.h)[:, None, :]
                    if var == "inherit":
                        e = s.D - tr
                        ev.update(inherited_x_rms=float(np.sqrt((e[:, :2] ** 2).sum(1).mean())), inherited_p_rms=float(np.sqrt((e[:, 2:] ** 2).sum(1).mean())))
                    for name, sl in (("fix_x", slice(0, 2)), ("fix_p", slice(2, 4))):
                        if var in (name, "fix_xp"):
                            s.D[:, sl] = tr[:, sl]
                g.solve_field()
                while g.step_count < 300:
                    g.step(DT)
                sub = label_subset(g)
                r = ref.score(3.0, sub, g.f.rho)
                ev[var] = {q: r[q] for q in ("x_rms", "p_rms", "rho_rel_l2", "force_rel_l2")}
                if kind == "release":
                    err = np.linalg.norm((sub[1] - ref.z[f"z_3.0_{sub[0]}"])[..., :2], axis=-1)
                    te = np.sqrt((err.reshape(16, 16, 16, 16) ** 2).mean(axis=(1, 3)))[ij]
                    ev[var]["tile_x_rms"] = te
            if kind == "release":
                # does the inherited error of a tile predict the final error of the same tile?
                a, b = np.log(ev["inherit"].pop("tile_x_rms")), np.log(ev["fix_xp"].pop("tile_x_rms"))
                ev["fix_x"].pop("tile_x_rms"), ev["fix_p"].pop("tile_x_rms")
                ev["tile_corr"] = dict(final_vs_inherited_p=float(np.corrcoef(a, np.log(tile_e[1]))[0, 1]),
                                       final_vs_inherited_x=float(np.corrcoef(a, np.log(tile_e[0]))[0, 1]),
                                       corrected_final_vs_inherited_p=float(np.corrcoef(b, np.log(tile_e[1]))[0, 1]))
            out["events"].append(ev)
            print(icn, t, kind, "inherited x %.1e p %.1e | x(3):" % (ev["inherited_x_rms"], ev["inherited_p_rms"]),
                  " ".join(f"{v} {ev[v]['x_rms']:.2e}" for v in ("inherit", "fix_x", "fix_p", "fix_xp")), ev.get("tile_corr", ""), flush=True)
    common.save(f"inherited_error_{icn}.json", out)


if __name__ == "__main__":
    main(sys.argv[1])
