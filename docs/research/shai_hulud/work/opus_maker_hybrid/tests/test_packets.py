"""Rank-2 tangent packets: moments, exactness for affine forces, invariants, certificate, positivity."""
import numpy as np

from maker import kernels as K
from maker import packets as Q


def blocks(k=4, M=50, seed=0, curv=0.0):
    rng = np.random.default_rng(seed)
    c, F = rng.uniform(0.2, 0.8, (M, 4)), rng.normal(0, 0.02, (M, 4, 2))
    z = Q.expand(c, F, k)
    return z + curv * rng.normal(size=z.shape)


def test_moments_and_certificate():
    k = 4
    z = blocks(k, curv=1e-3)
    c, F, wx, wp = Q.compress(z)
    s, r = z.reshape(50, -1, 4), Q.expand(c, F, k).reshape(50, -1, 4)
    u = Q.offsets(k)
    assert np.abs(s.mean(1) - r.mean(1)).max() < 1e-15                                     # mass and mean
    assert np.abs(np.einsum("mqi,qj->mij", s - r, u)).max() < 1e-14                       # label-first moment
    cov = lambda v: np.einsum("mqi,mqj->mij", v - v.mean(1, keepdims=True), v - v.mean(1, keepdims=True)) / k ** 2
    lost = cov(s) - cov(r)                                                                # = covariance of the residual: PSD
    assert np.linalg.eigvalsh(lost).min() > -1e-18
    assert np.allclose(np.trace(lost, axis1=1, axis2=2), wx ** 2 + wp ** 2)
    assert (np.linalg.matrix_rank(cov(r), tol=1e-12) <= 2).all()
    # kinetic energy: total = centre + internal (kept) + lost, exactly
    ke = lambda v: 0.5 * (v[..., 2:] ** 2).sum(-1).mean(1)
    assert np.allclose(ke(s) - ke(r), 0.5 * wp ** 2, atol=1e-16)
    # Lipschitz observables: |E g(s) - E g(r)| <= Lip(g) omega
    g = lambda v: np.sin(3 * v[..., 0] + 2 * v[..., 3]).mean(1)
    assert (np.abs(g(s) - g(r)) <= np.sqrt(13) * np.sqrt(wx ** 2 + wp ** 2) + 1e-16).all()


def test_exact_for_affine_sheet_states():
    z = blocks()
    c, F, wx, wp = Q.compress(z)
    assert max(wx.max(), wp.max()) < 1e-15 and np.abs(Q.expand(c, F, 4) - z).max() < 1e-15


def quadratic_potential(ng, A):
    """phi on the padded grid whose PCS gather is exactly affine near the box centre: V = x^T A x / 2 + const."""
    g = (np.arange(ng) / ng) - 0.5
    f = K.Field(ng)
    phi = 0.5 * (A[0, 0] * g[:, None] ** 2 + 2 * A[0, 1] * g[:, None] * g[None] + A[1, 1] * g[None] ** 2)
    K.pad_field(phi, f.phi_pad)
    return f


def test_affine_hamiltonian_exact_in_discrete_time():
    """Harmonic + shear tide: packet atoms = independently pushed particles, step by step, for the KDK map; F^T J F conserved."""
    A = np.array([[4.0, 1.5], [1.5, -0.7]])
    f = quadratic_potential(64, A)
    c, F, _, _ = Q.compress(blocks() * [0.2, 0.2, 0.05, 0.05] + [0.4, 0.4, 0, 0])
    z = Q.expand(c, F, 4).reshape(-1, 4).copy()
    J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]])
    w0 = np.einsum("mia,ij,mjb->mab", F, J, F)[:, 0, 1]
    for n in range(40):
        kap = 0.005 if n == 0 else 0.01
        Q.kick_packets(f.phi_pad, c, F, kap)
        Q.drift_packets(c, F, 0.01)
        K.kick_particles(f.phi_pad, z, kap)
        z[:, :2] += 0.01 * z[:, 2:]
    assert np.abs(z[:, :2] - 0.5).max() < 0.4                                             # inside the quadratic region
    assert np.abs(Q.expand(c, F, 4).reshape(-1, 4) - z).max() < 1e-12
    Q.kick_packets(f.phi_pad, c, F, 0.005)
    w1 = np.einsum("mia,ij,mjb->mab", F, J, F)[:, 0, 1]
    assert np.abs(w1 - w0).max() < 1e-15


def test_deposit_equals_atoms_and_hessian_is_the_derivative():
    rng = np.random.default_rng(1)
    ng = 32
    c, F, _, _ = Q.compress(blocks(3))
    r1, r2 = np.zeros((ng + 3, ng + 3)), np.zeros((ng + 3, ng + 3))
    Q.deposit_packets(r1, c, F, 3, 1.0)
    K.deposit_particles(r2, Q.expand(c, F, 3).reshape(-1, 4), 1.0)
    assert np.abs(r1 - r2).max() < 1e-12 and r1.min() >= 0.0
    f = K.Field(ng)
    f.rho[:] = 1 + rng.normal(size=(ng, ng))
    f.solve()
    e = 1e-6
    F = np.zeros((len(c), 4, 2))
    F[:, 0, 0] = F[:, 1, 1] = 1.0
    c0 = c.copy()
    Q.kick_packets(f.phi_pad, c0, F, 1.0)
    for s in (0, 1):
        d = np.zeros(4)
        d[s] = e
        ap, am = np.empty((len(c), 2)), np.empty((len(c), 2))
        K.gather_points(f.phi_pad, c + d, ap)
        K.gather_points(f.phi_pad, c - d, am)
        assert np.abs((ap - am) / (2 * e) - F[:, 2:, s]).max() < 1e-5 * max(1.0, np.abs(F[:, 2:]).max())


def test_packet_run_with_k1_is_nbody():
    from maker.ics import make_ic
    from maker.nbody import LeanNBody
    nb = LeanNBody(make_ic("stress"), 64, 32)
    r = Q.PacketRun(32, nb.z.copy(), np.zeros((64 ** 2, 4, 2)), 1, nb.mass)
    for _ in range(30):
        nb.step(0.02), r.step(0.02)
    nb.sync(), r.sync()
    assert np.abs(nb.z - r.c).max() < 1e-13
