"""The inequalities of Theorem 3 checked on the actual deposit / solve / gather kernels."""
import numpy as np
import pytest

from maker import kernels as K
from maker.bounds import KERNEL_LIP, hessian_hull, mixed_density


def field(z, ng):
    f = K.Field(ng)
    f.begin()
    K.deposit_particles(f.rho_pad, z, 1.0 / len(z))
    f.finish()
    return f


def acc(f, z):
    a = np.empty((len(z), 2))
    K.gather_points(f.phi_pad, z, a)
    return a


def mmax(z, ng):
    r, s = np.zeros((ng, ng)), np.zeros((ng, ng))
    mixed_density(z, r, s)
    assert abs(r.sum() - len(z)) < 1e-9 and abs(s.sum() - len(z)) < 1e-9        # both kernels are partitions of unity
    return max(r.max(), s.max()) * ng ** 2 / len(z)


@pytest.mark.parametrize("seed,clump,eps", [(0, 0.3, 1e-3), (1, 0.05, 1e-3), (2, 0.02, 1e-5), (3, 0.3, 3e-2)])
def test_force_operator_is_lipschitz_in_label_l2(seed, clump, eps):
    """||a[mu] o X - a[nu] o Y|| <= (Lambda[mu] + Mbar) ||X - Y||, Mbar over the segment (sampled) with the
    kernel Lipschitz correction for the points between the samples."""
    rng = np.random.default_rng(seed)
    ng, n = 32, 6000
    X = np.concatenate([rng.normal(0.5, clump, (n // 2, 2)), rng.uniform(0, 1, (n // 2, 2))])
    Y = X + eps * rng.normal(size=X.shape) * np.sin(7 * X[:, ::-1])
    d = np.sqrt(((X - Y) ** 2).sum(1).mean())
    fx, fy = field(X, ng), field(Y, ng)
    lhs = np.sqrt(((acc(fx, X) - acc(fy, Y)) ** 2).sum(1).mean())
    th = np.linspace(0, 1, 21)
    M = max(mmax(Y + t * (X - Y), ng) for t in th) + KERNEL_LIP * ng ** 3 * d * 0.5 / 20
    lam = hessian_hull(fx.phi)
    assert lhs <= (lam + M) * d
    # the two halves separately
    self_consistent = np.sqrt(((acc(fx, Y) - acc(fy, Y)) ** 2).sum(1).mean())
    tidal = np.sqrt(((acc(fx, X) - acc(fx, Y)) ** 2).sum(1).mean())
    assert self_consistent <= M * d and tidal <= lam * d


def test_force_ripple_symbol():
    """Lemma 5: gathering one Fourier mode of the potential returns that mode plus aliases K_m = 2 pi m ng with
    relative acceleration amplitude |k / (k + K_m)|^3."""
    ng, m = 32, 3
    k = 2 * np.pi * m
    f = K.Field(ng)
    K.pad_field(np.repeat(np.cos(k * np.arange(ng) / ng)[:, None], ng, 1), f.phi_pad)
    n = 16 * ng
    x = np.stack([np.arange(n) / n, np.full(n, 0.3)], 1)
    A = np.fft.fft(acc(f, x)[:, 0]) / n
    main = abs(A[m])
    for j in (-2, -1, 1, 2):
        K_ = 2 * np.pi * j * ng
        assert abs(abs(A[(m + j * ng) % n]) / main / abs(k / (k + K_)) ** 3 - 1) < 0.02   # (sampling aliases of the FFT itself)


def test_chamber_polynomial():
    """Proposition 9: inside a chamber (no particle changes its PM cell) the self-consistent acceleration is a polynomial
    of degree <= 11 along any straight line of configurations."""
    rng = np.random.default_rng(5)
    ng, n = 8, 12
    cell = rng.integers(0, ng, (n, 2))
    A, B = (cell + rng.uniform(0.02, 0.98, (n, 2)) for _ in range(2))
    s = 0.5 - 0.5 * np.cos(np.pi * (np.arange(25) + 0.5) / 25)            # Chebyshev points on [0, 1]
    a = []
    for t in s:
        z = np.zeros((n, 4))
        z[:, :2] = (A + t * (B - A)) / ng
        a.append(acc(field(z, ng), z).ravel())
    a = np.array(a)

    def misfit(deg):
        V = np.polynomial.chebyshev.chebvander(2 * s - 1, deg)
        return np.abs(V @ np.linalg.lstsq(V, a, rcond=None)[0] - a).max() / np.abs(a).max()
    assert misfit(11) < 1e-13 < 1e-11 < misfit(10)
