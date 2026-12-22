"""Self-gravitating hybrid: retained phase sheet (one or two node levels) plus released Dirac atoms.

One PM field; one synchronized KDK clock; every label sample of the uniform midpoint lattice
(n0 sub0)^2 has exactly one owner, a sheet tile or a particle block.  Transfers are one-way
transactions: build a provisional state, validate it, commit by reference swap; any failure leaves
the state untouched."""
from __future__ import annotations

import json
import time

import numpy as np

from . import kernels as K
from .sheet_level import B, NODE_OFFS, SENT_CELLS, SheetLevel, dilate, eval_matrix


class TransferError(RuntimeError):
    """A proposed transfer violated its contract; nothing was committed."""


class Swarm:
    """Particles released by one event: z[ntile * nq^2, 4]; tile ids give the label lineage."""
    __slots__ = ("z", "I", "J", "level", "nq", "event")

    def __init__(self, z, I, J, level, nq, event):
        self.z, self.I, self.J, self.level, self.nq, self.event = z, I, J, level, nq, event


class Hybrid:
    def __init__(self, ic, n, ng, sub, policy=None, max_level=0, byte_budget=None, validate="local", sent=SENT_CELLS):
        self.f = K.Field(ng)
        self.n_side = n * sub                                   # samples per dimension of the label lattice
        self.mass = 1.0 / float(self.n_side) ** 2               # mass of every sample and particle
        self.levels = [SheetLevel.from_ic(ic, n, sub, sent)] if ic is not None else []
        for l in range(1, max_level + 1):
            if sub % (1 << l):
                raise ValueError("sub must be divisible by 2^max_level (common sample lattice)")
            self.levels.append(SheetLevel(n << l, sub >> l, sent))
        self.swarms = []
        self.policy = policy
        self.byte_budget, self.validate = byte_budget, validate
        self.t, self.step_count = 0.0, 0
        self._lag, self._dt = False, 0.0
        self.journal = []
        self.cpu = dict(nodes=0.0, sheet_deposit=0.0, particles=0.0, field=0.0, policy=0.0, transfer=0.0)
        self.work = dict(node_steps=0, ghost_steps=0, sentinel_steps=0, sheet_samples=0, particle_steps=0)
        self.fail_at = None                                     # failure injection for tests
        if ic is not None:
            self.solve_field()

    # -- field and time integration ---------------------------------------------------------------
    def _deposit_all(self, rho, levels=None, swarms=None):
        for s in (self.levels if levels is None else levels):
            if s.n_active:
                s.deposit(rho, self.mass)
        for w in (self.swarms if swarms is None else swarms):
            K.deposit_particles(rho, w.z, self.mass)

    def solve_field(self):
        self.f.begin()
        self._deposit_all(self.f.rho_pad)
        self.f.finish()

    def step(self, dt):
        if self._lag and self._dt != dt:
            self.sync()
        kappa = dt if self._lag else 0.5 * dt
        phi, rho = self.f.phi_pad, self.f.rho_pad
        c0 = time.perf_counter()
        self.f.begin()
        for s in self.levels:
            if s.n_live:
                s.push(phi, kappa, dt)
        c1 = time.perf_counter()
        for s in self.levels:
            if s.n_active:
                s.deposit(rho, self.mass)
        c2 = time.perf_counter()
        for w in self.swarms:
            K.push_particles(phi, rho, w.z, kappa, dt, self.mass)
        c3 = time.perf_counter()
        self.f.finish()
        c4 = time.perf_counter()
        self.cpu["nodes"] += c1 - c0
        self.cpu["sheet_deposit"] += c2 - c1
        self.cpu["particles"] += c3 - c2
        self.cpu["field"] += c4 - c3
        self._lag, self._dt = True, dt
        self.t += dt
        self.step_count += 1
        for s in self.levels:
            a, g, e = s.nodes()
            self.work["node_steps"] += a
            self.work["ghost_steps"] += g
            self.work["sentinel_steps"] += e
            self.work["sheet_samples"] += s.n_active * s.nq ** 2
        self.work["particle_steps"] += self.n_particles()
        if self.policy is not None and self.policy.due(self):
            c0 = time.perf_counter()
            tr = self.cpu["transfer"]
            self.sync()
            self.policy.act(self)
            self.cpu["policy"] += time.perf_counter() - c0 - (self.cpu["transfer"] - tr)

    def sync(self):
        """Apply the pending half kick to every component; momenta are at time t afterwards."""
        if self._lag:
            k = 0.5 * self._dt
            for s in self.levels:
                if s.n_live:
                    s.push(self.f.phi_pad, k, 0.0)
            for w in self.swarms:
                K.kick_particles(self.f.phi_pad, w.z, k)
            self._lag = False

    # -- ownership --------------------------------------------------------------------------------
    def n_particles(self):
        return sum(len(w.z) for w in self.swarms)

    def released_fraction(self):
        return self.n_particles() * self.mass

    def ledger(self, levels=None, swarms=None):
        """Exact integer ledger: number of label samples owned by the sheet and by particles."""
        s = sum(v.n_active * v.nq ** 2 for v in (self.levels if levels is None else levels))
        return s, sum(len(w.z) for w in (self.swarms if swarms is None else swarms))

    def owner_map(self, levels=None, swarms=None):
        """Owner count of every finest-level tile slot (test/validation helper): must be 1 everywhere."""
        lv = self.levels if levels is None else levels
        top = len(lv) - 1
        nb = lv[0].nb << top
        cnt = np.zeros((nb, nb), dtype=np.int32)

        def add(l, I, J):
            s = 1 << (top - l)
            for a in range(s):
                for b in range(s):
                    np.add.at(cnt, (I * s + a, J * s + b), 1)
        for l, s in enumerate(lv):
            add(l, s.aI, s.aJ)
        for w in (self.swarms if swarms is None else swarms):
            add(w.level, w.I, w.J)
        return cnt

    # -- transactions -----------------------------------------------------------------------------
    def _hook(self, stage):
        if self.fail_at == stage:
            raise TransferError(f"injected failure at stage '{stage}'")

    def _split_request(self, tiles, level):
        """Unique, sorted, sheet-owned tiles of the request and the number of rejected entries."""
        s = self.levels[level]
        req = np.zeros((s.nb, s.nb), dtype=bool)
        tiles = np.asarray(tiles, dtype=np.int64).reshape(-1, 2)
        if tiles.size and (tiles.min() < 0 or tiles.max() >= s.nb):
            raise ValueError("tile index out of range")
        req[tiles[:, 0], tiles[:, 1]] = True
        ok = req & s.active
        return ok, len(tiles) - int(ok.sum())

    def release(self, tiles, reason="manual", level=0, info=None):
        """Same-lattice sheet-to-Dirac release of whole tiles.  Returns the journal record."""
        t0 = time.perf_counter()
        self.sync()
        s = self.levels[level]
        ok, rejected = self._split_request(tiles, level)
        nrel = int(ok.sum())
        rec = dict(id=len(self.journal), kind="release", level=level, step=self.step_count, t=self.t, reason=reason, tiles=nrel,
                   rejected=rejected, samples=nrel * s.nq ** 2, status="noop", **(info or {}))
        if nrel:
            need = nrel * s.nq ** 2 * 32                        # new particle bytes
            scratch = s.D.nbytes + s.E.nbytes                   # simultaneous old/new nodal arrays
            rec.update(bytes_new=need, bytes_scratch=scratch)
            if self.byte_budget is not None and self.state_bytes() + need + scratch > self.byte_budget:
                rec["status"] = "denied_budget"
            else:
                sel = np.nonzero(ok[s.aI, s.aJ])[0]
                z = s.sample(sel).reshape(-1, 4)
                self._hook("sampled")
                new = Swarm(z, s.aI[sel].astype(np.int32), s.aJ[sel].astype(np.int32), level, s.nq, rec["id"])
                lv = list(self.levels)
                lv[level] = s.rebuilt(s.active & ~ok)
                sw = self.swarms + [new]
                self._validate(rec, lv, sw, s, sel, z)
                self._hook("validated")
                self.levels, self.swarms = lv, sw               # commit: two reference assignments
                rec["status"] = "committed"
        self.cpu["transfer"] += time.perf_counter() - t0
        self.journal.append(rec)
        return rec

    def refine(self, tiles, reason="manual", level=0, info=None):
        """Replace sheet tiles of `level` by their four children on level + 1 (same sample lattice).
        Inadmissible tiles (the parent carrier is not available on the child ring) are returned."""
        t0 = time.perf_counter()
        self.sync()
        s, c = self.levels[level], self.levels[level + 1]
        ok, rejected = self._split_request(tiles, level)
        # A child slot that must become live is read from the parent carrier, so its parent tile must be
        # active; slots that are already live need nothing.  Drop requests until this holds.
        asked = ok.copy()
        while ok.any():
            act = c.active | np.repeat(np.repeat(ok, 2, 0), 2, 1)
            miss = dilate(act) & (c.slot < 0) & ~np.repeat(np.repeat(s.active, 2, 0), 2, 1)
            if not miss.any():
                break
            ok &= ~dilate(miss).reshape(s.nb, 2, s.nb, 2).any(axis=(1, 3))
        bad = asked & ~ok
        nref = int(ok.sum())
        rec = dict(id=len(self.journal), kind="refine", level=level, step=self.step_count, t=self.t, reason=reason, tiles=nref,
                   rejected=rejected, inadmissible=int(bad.sum()), status="noop", **(info or {}))
        if nref:
            act = c.active | np.repeat(np.repeat(ok, 2, 0), 2, 1)
            live = dilate(act)
            nI, nJ = (v.astype(np.int64) for v in np.nonzero(live & (c.slot < 0)))
            aI, aJ = (v.astype(np.int64) for v in np.nonzero(act & ~c.active))
            Dn = self._child_data(s, c, nI, nJ, NODE_OFFS)
            En = self._child_data(s, c, aI, aJ, c.sent)
            # nodes that coincide with parent nodes take the parent's exact characteristic
            par = s.slot[nI // 2, nJ // 2]
            for r in range(0, 8, 2):
                for q in range(0, 8, 2):
                    Dn[:, :, r, q] = s.D[par, :, (nI % 2) * 4 + r // 2, (nJ % 2) * 4 + q // 2]
            pos = np.full((c.nb, c.nb), -1, dtype=np.int64)
            uI, uJ = (v.astype(np.int64) for v in np.nonzero((live & (c.slot < 0)) | (act & ~c.active)))
            pos[uI, uJ] = np.arange(len(uI))
            D = np.zeros((len(uI), 4, B, B))
            E = np.zeros((len(uI), 4, 2, 2))
            D[pos[nI, nJ]] = Dn
            E[pos[aI, aJ]] = En
            self._hook("sampled")
            lv = list(self.levels)
            lv[level] = s.rebuilt(s.active & ~ok)
            lv[level + 1] = c.rebuilt(act, (uI, uJ, D, E))
            self._validate(rec, lv, self.swarms, s, np.nonzero(ok[s.aI, s.aJ])[0], None)
            self._hook("validated")
            self.levels = lv
            rec["status"] = "committed"
        self.cpu["transfer"] += time.perf_counter() - t0
        self.journal.append(rec)
        return rec, np.argwhere(bad)

    @staticmethod
    def _child_data(s, c, I, J, offs):
        """Parent carrier at child labels ((I 8 + offs) h_c): arrays (nt, 4, m, m) of (d, p)."""
        m = len(offs)
        out = np.empty((len(I), 4, m, m))
        apos = np.full((s.nb, s.nb), -1, dtype=np.int64)
        apos[s.aI, s.aJ] = np.arange(s.n_active)
        for a in (0, 1):
            for b in (0, 1):
                k = np.nonzero((I % 2 == a) & (J % 2 == b))[0]
                if len(k) == 0:
                    continue
                q = apos[I[k] // 2, J[k] // 2]
                if (q < 0).any():
                    raise TransferError("parent carrier unavailable on the child ring")
                ur = a * 4.0 + 0.5 * offs                       # child offsets in parent cell units
                uc = b * 4.0 + 0.5 * offs
                Wr, Wc = eval_matrix(ur), eval_matrix(uc)
                C = np.empty((len(k), 4, 13, 13))
                _coefficients(s.D, s.nbr[q], s.taps, C)
                out[k] = np.einsum("ri,qkij,cj->qkrc", Wr, C, Wc, optimize=True)
        return out

    def _validate(self, rec, levels, swarms, s, sel, z):
        """Contract of a transfer: exact ledger, finiteness, unchanged deposit, momentum, kinetic energy."""
        total = self.n_side ** 2
        a, b = self.ledger(levels, swarms)
        if a + b != total:
            raise TransferError(f"mass ledger broken: {a} + {b} != {total}")
        rec["ledger"] = [a, b]
        f = self.f
        if z is not None:
            if not np.isfinite(z).all():
                raise TransferError("non-finite released state")
            # before: the sheet deposit of exactly these tiles;  after: the particle deposit
            r0, r1 = np.zeros_like(f.rho_pad), np.zeros_like(f.rho_pad)
            s.deposit(r0, self.mass, sel)
            K.deposit_particles(r1, z, self.mass)
            rec["deposit_residual"] = float(np.abs(r1 - r0).max() * f.ng ** 2)
            if rec["deposit_residual"] > 1e-9 * max(1.0, float(r0.max()) * f.ng ** 2):
                raise TransferError("released deposit differs from the sheet deposit")
        if self.validate == "full":
            before = f.rho.copy()
            i0 = self.integrals()
            r1 = np.zeros_like(f.rho_pad)
            self._deposit_all(r1, levels, swarms)
            after = np.empty_like(before)
            K.fold_density(r1, after)
            keep = self.levels, self.swarms
            try:
                self.levels, self.swarms = levels, swarms
                i1 = self.integrals()
                cnt = self.owner_map()
            finally:
                self.levels, self.swarms = keep
            if not (cnt == 1).all():
                raise TransferError("label ownership is not a partition")
            rec.update(rho_residual=float(np.abs(after - before).max()), dPx=i1["Px"] - i0["Px"], dPy=i1["Py"] - i0["Py"], dK=i1["K"] - i0["K"])

    # -- diagnostics ------------------------------------------------------------------------------
    def label_state(self):
        """Yield (I0, J0, nq, state[nt, nq^2, 4]) of all owners: I0, J0 = first sample index of the tile."""
        self.sync()
        for s in self.levels:
            c = max(1, 2 ** 15 // s.nq ** 2)                    # at most 1 MiB of samples at a time
            for a in range(0, s.n_active, c):
                sel = np.arange(a, min(a + c, s.n_active))
                yield s.aI[sel] * s.nq, s.aJ[sel] * s.nq, s.nq, s.sample(sel)
        for w in self.swarms:
            yield w.I.astype(np.int64) * w.nq, w.J.astype(np.int64) * w.nq, w.nq, w.z.reshape(len(w.I), w.nq ** 2, 4)

    def lattice(self):
        """Dense (N, N, 4) state on the label lattice (diagnostic; allocates)."""
        N = self.n_side
        out = np.full((N, N, 4), np.nan)
        for I0, J0, nq, st in self.label_state():
            r = np.arange(nq)
            out[I0[:, None, None] + r[None, :, None], J0[:, None, None] + r[None, None, :]] = st.reshape(len(I0), nq, nq, 4)
        return out

    def integrals(self):
        self.sync()
        P = np.zeros(2)
        Kin, m = 0.0, 0
        for _, _, _, st in self.label_state():
            p = st[..., 2:4]
            P += p.sum(axis=(0, 1))
            Kin += float(np.einsum("ijk,ijk->", p, p))
            m += p.shape[0] * p.shape[1]
        U = self.f.potential_energy()
        Kin *= 0.5 * self.mass
        return dict(t=self.t, mass=self.mass * m, grid_mass=float(self.f.rho.mean()), Px=float(self.mass * P[0]), Py=float(self.mass * P[1]),
                    K=Kin, U=U, E=Kin + U)

    def state_bytes(self):
        return sum(s.nbytes() for s in self.levels) + sum(w.z.nbytes + w.I.nbytes + w.J.nbytes for w in self.swarms)

    def counts(self):
        a = np.array([s.nodes() for s in self.levels]).sum(axis=0) if self.levels else np.zeros(3, int)
        return dict(active_nodes=int(a[0]), ghost_nodes=int(a[1]), sentinels=int(a[2]), particles=self.n_particles(),
                    sheet_samples=self.ledger()[0], state_bytes=self.state_bytes())

    # -- checkpoint / restart ---------------------------------------------------------------------
    def save(self, path):
        arr = dict(phi=self.f.phi_pad, rho=self.f.rho)
        for l, s in enumerate(self.levels):
            arr[f"D{l}"], arr[f"E{l}"], arr[f"active{l}"] = s.D, s.E, s.active
        for i, w in enumerate(self.swarms):
            arr[f"z{i}"], arr[f"I{i}"], arr[f"J{i}"] = w.z, w.I, w.J
        meta = dict(schema="maker_hybrid_checkpoint_v1", ng=self.f.ng, n_side=self.n_side, t=self.t, step=self.step_count, lag=self._lag, dt=self._dt,
                    levels=[[s.n, s.sub, s.sent.tolist()] for s in self.levels], swarms=[[w.level, w.nq, w.event] for w in self.swarms], journal=self.journal,
                    work=self.work, cpu=self.cpu, byte_budget=self.byte_budget, validate=self.validate, solves=self.f.n_solves,
                    policy=self.policy.state() if self.policy is not None else None)
        np.savez(path, meta=json.dumps(meta), **arr)

    @classmethod
    def load(cls, path, policy=None):
        with np.load(path, allow_pickle=False) as zf:
            m = json.loads(str(zf["meta"]))
            if m["schema"] != "maker_hybrid_checkpoint_v1":
                raise ValueError("unknown checkpoint schema")
            n, sub, sent = m["levels"][0]
            run = cls(None, n, m["ng"], sub, policy=policy, byte_budget=m["byte_budget"], validate=m["validate"])
            run.levels = []
            for l, (nl, sl, sent) in enumerate(m["levels"]):
                s = SheetLevel(nl, sl, sent)
                s._index(zf[f"active{l}"].copy())
                s.D, s.E = zf[f"D{l}"].copy(), zf[f"E{l}"].copy()
                run.levels.append(s)
            run.swarms = [Swarm(zf[f"z{i}"].copy(), zf[f"I{i}"].copy(), zf[f"J{i}"].copy(), *w) for i, w in enumerate(m["swarms"])]
            run.f.phi_pad[:] = zf["phi"]
            run.f.rho[:] = zf["rho"]
        run.n_side, run.t, run.step_count, run._lag, run._dt = m["n_side"], m["t"], m["step"], m["lag"], m["dt"]
        run.journal, run.work, run.cpu, run.f.n_solves = m["journal"], m["work"], m["cpu"], m["solves"]
        if policy is not None and m["policy"] is not None:
            policy.restore(m["policy"])
        return run


def _coefficients(D, nbr, taps, C):
    win, tmp, one = np.empty((23, 23)), np.empty((13, 23)), np.empty((13, 13))
    for q in range(len(nbr)):
        for comp in range(D.shape[1]):
            K.tile_coefficients(D, nbr[q], taps, comp, win, tmp, one)
            C[q, comp] = one
