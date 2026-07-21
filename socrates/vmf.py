"""von Mises-Fisher mixtures on the unit hypersphere S^{d-1}.

Used as the fast teacher's task distribution over BFM-Zero's latent sphere
(radius sqrt(d); we work with unit vectors internally and rescale at the API
boundary).

Formulas (Banerjee, Dhillon, Ghosh, Sra, JMLR 2005; Wood 1994 for sampling):
    density      f(x; mu, kappa) = C_d(kappa) exp(kappa mu^T x)
    kappa MLE    kappa_hat ≈ rbar (d - rbar^2) / (1 - rbar^2),
                 rbar = ||sum_i w_i x_i|| / sum_i w_i
    EM           soft assignments with log C_d(kappa) via log-space Bessel

Numerical notes for d=256: work entirely in log space; I_nu(kappa) overflows
float64 well below useful kappa, so log C_d uses scipy.special.ive
(exponentially scaled Bessel): log I_nu(k) = log(ive(nu, k)) + k.
"""

from __future__ import annotations

import dataclasses
import math
import typing as tp

import numpy as np

try:  # scipy is in the BFM-Zero venv (dependency of several packages)
    from scipy import special as _sp
except ImportError:  # pragma: no cover
    _sp = None


def _log_bessel_iv(nu: float, kappa: np.ndarray) -> np.ndarray:
    """log I_nu(kappa), stable for large kappa via exponentially scaled ive."""
    kappa = np.asarray(kappa, dtype=np.float64)
    with np.errstate(divide="ignore"):
        out = np.log(_sp.ive(nu, kappa)) + kappa
    # ive underflows to 0 for kappa << nu; fall back to the small-kappa series
    # log I_nu(k) ≈ nu*log(k/2) - lgamma(nu+1)
    small = ~np.isfinite(out)
    if np.any(small):
        k = np.maximum(kappa[small], 1e-300)
        out[small] = nu * np.log(k / 2.0) - _sp.gammaln(nu + 1.0)
    return out


def log_vmf_normalizer(d: int, kappa: np.ndarray) -> np.ndarray:
    """log C_d(kappa) with C_d(k) = k^{d/2-1} / ((2pi)^{d/2} I_{d/2-1}(k)).

    kappa -> 0 limit: uniform density on S^{d-1}, log C_d(0) = -log area(S^{d-1}).
    """
    nu = d / 2.0 - 1.0
    kappa = np.asarray(kappa, dtype=np.float64)
    out = np.empty_like(kappa)
    zero = kappa < 1e-8
    if np.any(zero):
        log_area = math.log(2.0) + (d / 2.0) * math.log(math.pi) - _sp.gammaln(d / 2.0)
        out[zero] = -log_area
    nz = ~zero
    if np.any(nz):
        k = kappa[nz]
        out[nz] = nu * np.log(k) - (d / 2.0) * math.log(2.0 * math.pi) - _log_bessel_iv(nu, k)
    return out


def kappa_mle(rbar: np.ndarray, d: int, kappa_max: float = 1e4) -> np.ndarray:
    """Banerjee et al. (2005) approximation of the vMF concentration MLE."""
    rbar = np.clip(np.asarray(rbar, dtype=np.float64), 0.0, 1.0 - 1e-10)
    kappa = rbar * (d - rbar**2) / (1.0 - rbar**2)
    return np.clip(kappa, 0.0, kappa_max)


def sample_vmf(mu: np.ndarray, kappa: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Wood (1994) rejection sampler for vMF on S^{d-1}. Returns [n, d] unit vecs."""
    d = mu.shape[0]
    if kappa < 1e-8:
        x = rng.standard_normal((n, d))
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    # radial component w in [-1, 1] with density ∝ (1-w^2)^{(d-3)/2} exp(kappa w)
    # cancellation-free form of Wood's b (equiv to (-2k+sqrt(4k^2+(d-1)^2))/(d-1))
    b = (d - 1.0) / (2.0 * kappa + math.sqrt(4.0 * kappa**2 + (d - 1.0) ** 2))
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + (d - 1.0) * math.log(1.0 - x0**2)
    ws = np.empty(n)
    filled = 0
    while filled < n:
        m = n - filled
        zeta = rng.beta((d - 1.0) / 2.0, (d - 1.0) / 2.0, size=m)
        w = (1.0 - (1.0 + b) * zeta) / (1.0 - (1.0 - b) * zeta)
        u = rng.uniform(size=m)
        accept = kappa * w + (d - 1.0) * np.log(1.0 - x0 * w) - c >= np.log(u)
        k = int(accept.sum())
        ws[filled : filled + k] = w[accept]
        filled += k
    # tangent direction uniform in the orthogonal complement of mu
    v = rng.standard_normal((n, d))
    v = v - np.outer(v @ mu, mu)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    x = ws[:, None] * mu[None, :] + np.sqrt(np.maximum(1.0 - ws**2, 0.0))[:, None] * v
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@dataclasses.dataclass
class VMFMixture:
    """Weighted-EM-fit mixture of vMF distributions on S^{d-1}.

    The teacher refits this to recent rollout z's weighted by frontier score,
    then samples training prompts from it (mixed with a uniform floor).
    """

    d: int
    n_components: int
    kappa_max: float = 500.0  # cap: keeps components from collapsing to points
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.weights = np.full(self.n_components, 1.0 / self.n_components)
        mus = self.rng.standard_normal((self.n_components, self.d))
        self.mus = mus / np.linalg.norm(mus, axis=1, keepdims=True)
        self.kappas = np.full(self.n_components, 1.0)

    # ---------- density ----------
    def log_prob(self, x: np.ndarray) -> np.ndarray:
        """[n] mixture log density of unit vectors x [n, d]."""
        comp = self._component_log_prob(x)  # [n, K]
        return _sp.logsumexp(comp + np.log(self.weights)[None, :], axis=1)

    def _component_log_prob(self, x: np.ndarray) -> np.ndarray:
        logC = log_vmf_normalizer(self.d, self.kappas)  # [K]
        return logC[None, :] + (x @ self.mus.T) * self.kappas[None, :]

    # ---------- fitting ----------
    def fit(
        self,
        x: np.ndarray,
        sample_weight: np.ndarray | None = None,
        n_iter: int = 25,
        min_weight: float = 1e-3,
        tol: float = 1e-5,
    ) -> "VMFMixture":
        """Weighted EM (Banerjee et al. 2005, soft-moVMF) on unit vectors x [n, d].

        sample_weight: nonnegative per-point weights (frontier scores). Points
        with zero weight are dropped. Components whose responsibility mass falls
        below min_weight are re-seeded at the highest-weight points.
        """
        x = np.asarray(x, dtype=np.float64)
        w = np.ones(len(x)) if sample_weight is None else np.asarray(sample_weight, np.float64)
        keep = w > 0
        x, w = x[keep], w[keep]
        if len(x) < self.n_components:
            raise ValueError(f"need >= {self.n_components} weighted points, got {len(x)}")
        w = w / w.sum()

        # k-means++-style init on the weighted points for stability
        idx = self.rng.choice(len(x), size=self.n_components, replace=False, p=w)
        self.mus = x[idx].copy()
        self.kappas = np.full(self.n_components, 10.0)
        self.weights = np.full(self.n_components, 1.0 / self.n_components)

        prev_ll = -np.inf
        for _ in range(n_iter):
            # E-step
            log_r = self._component_log_prob(x) + np.log(self.weights)[None, :]
            ll = float((w * _sp.logsumexp(log_r, axis=1)).sum())
            r = np.exp(log_r - _sp.logsumexp(log_r, axis=1, keepdims=True))  # [n, K]
            rw = r * w[:, None]  # weighted responsibilities
            # M-step
            mass = rw.sum(axis=0)  # [K]
            dead = mass < min_weight * mass.sum()
            for k in np.where(dead)[0]:  # re-seed dead components
                j = self.rng.choice(len(x), p=w)
                self.mus[k] = x[j]
                self.kappas[k] = 10.0
                rw[:, k] = w * 1e-3
            mass = rw.sum(axis=0)
            self.weights = mass / mass.sum()
            s = rw.T @ x  # [K, d] weighted resultant vectors
            norms = np.linalg.norm(s, axis=1)
            self.mus = s / np.maximum(norms, 1e-12)[:, None]
            rbar = norms / np.maximum(mass, 1e-12)
            self.kappas = kappa_mle(rbar, self.d, self.kappa_max)
            if abs(ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
                break
            prev_ll = ll
        return self

    # ---------- sampling ----------
    def sample(self, n: int) -> np.ndarray:
        """[n, d] unit vectors from the mixture."""
        counts = self.rng.multinomial(n, self.weights)
        out = np.concatenate(
            [
                sample_vmf(self.mus[k], float(self.kappas[k]), int(c), self.rng)
                for k, c in enumerate(counts)
                if c > 0
            ]
        )
        return out[self.rng.permutation(len(out))]
