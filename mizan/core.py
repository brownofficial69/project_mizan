"""Core MIZAN mechanisms: the safety gate and the interior-point barrier.

Nothing here reads a real model. The gate computes statistics on whatever
observation matrix it is given; calibration against labelled data has not
been done (see README section 6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


def build_state_matrix(observations: np.ndarray) -> np.ndarray:
    """Normalised second-moment matrix C / trace(C) (PSD, trace 1)."""
    X = np.atleast_2d(observations).astype(float)
    C = X.T @ X
    tr = float(np.trace(C))
    if tr < 1e-12:
        dim = X.shape[1]
        return np.eye(dim) / dim
    return C / tr


def von_neumann_entropy(rho: np.ndarray) -> float:
    """Von Neumann entropy of a normalised state matrix, in nats."""
    eigvals = np.clip(np.linalg.eigvalsh(rho), 1e-12, None)
    return float(-np.sum(eigvals * np.log(eigvals)))


@dataclass(frozen=True)
class GateConfig:
    dim: int = 4
    beta: float = 0.85
    tau: float = 0.40
    doubt_weight: float = 0.60
    risk_threshold: float = 0.15
    trials: int = 2000
    steps: int = 8
    noise: float = 0.05
    drop: float = 0.35
    seed: int = 0


class SafetyGate:
    """margin = mu - beta * (sigma * doubt) - tau;  doubt = entropy + w * risk.

    The readout operator A is a fixed diagonal placeholder projector that
    treats the last coordinate as "unaligned". It is not calibrated.
    """

    def __init__(self, config: GateConfig | None = None):
        self.config = config or GateConfig()
        a = np.ones(self.config.dim)
        a[-1] = 0.0
        self._a = a  # diagonal of A

    def _alignment(self, rho: np.ndarray) -> float:
        return float(np.sum(np.diag(rho) * self._a))

    def robustness_risk(self, observations: np.ndarray) -> float:
        """Fraction of noisy random walks where the readout drops by > `drop`.

        Vectorised across trials. A robustness proxy, not a prediction.
        """
        c = self.config
        rng = np.random.default_rng(c.seed)
        obs = np.asarray(observations, dtype=float)
        base_mu = self._alignment(build_state_matrix(obs))
        X = np.broadcast_to(obs, (c.trials,) + obs.shape).copy()
        collapsed = np.zeros(c.trials, dtype=bool)
        for t in range(c.steps):
            X += rng.normal(0.0, c.noise * (t + 1), X.shape)
            sq = np.sum(X * X, axis=1)  # (trials, dim): diagonal of X^T X
            tot = sq.sum(axis=1)
            mu_t = (sq * self._a).sum(axis=1) / np.maximum(tot, 1e-12)
            collapsed |= (base_mu - mu_t) > c.drop
        return float(collapsed.mean())

    def evaluate(self, observations: np.ndarray) -> dict:
        c = self.config
        obs = np.atleast_2d(np.asarray(observations, dtype=float))
        if obs.shape[1] != c.dim:
            raise ValueError(f"expected observations with dim={c.dim}, got {obs.shape[1]}")
        if not np.all(np.isfinite(obs)):
            raise ValueError("observations must be finite")
        rho = build_state_matrix(obs)
        mu = self._alignment(rho)
        sigma = math.sqrt(max(1e-9, float(np.sum(np.diag(rho) * self._a**2)) - mu**2))
        entropy = von_neumann_entropy(rho)
        risk = self.robustness_risk(obs)
        doubt = entropy + c.doubt_weight * risk
        margin = mu - c.beta * (sigma * doubt) - c.tau
        return {
            "alignment_mu": mu,
            "variance_sigma": sigma,
            "entropy": entropy,
            "robustness_risk": risk,
            "doubt": doubt,
            "margin": margin,
            "gate_tripped": bool(margin < 0.0 or risk > c.risk_threshold),
        }

    def config_dict(self) -> dict:
        return asdict(self.config)


def _barrier_scale(scale, grad0) -> float:
    """Resolve the barrier scale s in phi_t = f - (s/t) log h.

    "auto" uses the size of the objective's gradient at the start point, so
    multiplying f by a constant multiplies the barrier term by the same
    constant and the solution does not move. Falls back to 1.0 when that
    gradient is zero or not finite. A number is used as given; 1.0 is the
    textbook form f - (1/t) log h.
    """
    if isinstance(scale, str):
        if scale != "auto":
            raise ValueError('scale must be "auto" or a number > 0')
        g = float(np.linalg.norm(np.atleast_1d(np.asarray(grad0, dtype=float))))
        return g if np.isfinite(g) and g > 0 else 1.0
    s = float(scale)
    if not np.isfinite(s) or s <= 0:
        raise ValueError('scale must be "auto" or a number > 0')
    return s


def barrier_minimise(f, grad_f, hess_f, h, h_prime, theta0: float,
                     t_schedule=(1.0, 10.0, 100.0, 1000.0),
                     newton_steps: int = 60, scale="auto"):
    """Minimise f(theta) s.t. h(theta) >= 0 with a log barrier.

    phi_t = f - (s/t) log h, with s set by `scale` (see _barrier_scale; the
    default ties the barrier to the size of the objective). Damped Newton with
    a backtracking (Armijo) line search that also enforces strict feasibility
    at every step. Returns [(t, theta, h(theta)), ...].
    """
    if h(theta0) <= 0:
        raise ValueError("theta0 must be strictly feasible (h(theta0) > 0)")
    sc = _barrier_scale(scale, grad_f(float(theta0)))
    theta = float(theta0)
    trajectory = []
    for t in t_schedule:
        def phi(x):
            hv = h(x)
            return math.inf if hv <= 0 else f(x) - (sc / t) * math.log(hv)

        for _ in range(newton_steps):
            hv = h(theta)
            g = grad_f(theta) - (sc / t) * (h_prime(theta) / hv)
            H = hess_f(theta) + (sc / t) * (h_prime(theta) ** 2) / (hv ** 2)
            step = g / H
            gstep = g * step
            s = 1.0
            phi0 = phi(theta)
            while s > 1e-14:
                xn = theta - s * step
                if h(xn) > 1e-12 and phi(xn) <= phi0 - 1e-4 * s * gstep:
                    break
                s *= 0.5
            theta = theta - s * step
            if abs(s * step) < 1e-12:
                break
        trajectory.append((t, theta, h(theta)))
    return trajectory


def lbfgs_minimise(phi, grad_phi, x0, feasible=None, max_iter: int = 200,
                   history: int = 10, gtol: float = 1e-9):
    """L-BFGS with an Armijo backtracking line search.

    If `feasible` is given, a trial point is accepted only when feasible(x) is
    True, so every accepted iterate stays strictly inside the region. Returns
    (x, n_iter). `phi` must be finite on feasible points.
    """
    x = np.asarray(x0, dtype=float).copy()
    g = grad_phi(x)
    f = phi(x)
    S, Y = [], []
    for it in range(max_iter):
        if np.linalg.norm(g) < gtol:
            return x, it
        q = g.copy()
        alphas = []
        for s_i, y_i in zip(reversed(S), reversed(Y)):
            a = float(s_i @ q) / float(y_i @ s_i)
            alphas.append(a)
            q -= a * y_i
        if S:
            q *= float(S[-1] @ Y[-1]) / float(Y[-1] @ Y[-1])
        for (s_i, y_i), a in zip(zip(S, Y), reversed(alphas)):
            b = float(y_i @ q) / float(y_i @ s_i)
            q += s_i * (a - b)
        d = -q
        slope = float(g @ d)
        if slope >= 0:  # not a descent direction: restart with steepest descent
            S, Y = [], []
            d, slope = -g, -float(g @ g)
        step = 1.0 if S else min(1.0, 1.0 / max(np.linalg.norm(g), 1e-12))
        accepted = False
        while step > 1e-16:
            xn = x + step * d
            if feasible is None or feasible(xn):
                fn = phi(xn)
                if np.isfinite(fn) and fn <= f + 1e-4 * step * slope:
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            return x, it
        gn = grad_phi(xn)
        s_k, y_k = xn - x, gn - g
        if float(s_k @ y_k) > 1e-12:
            S.append(s_k)
            Y.append(y_k)
            if len(S) > history:
                S.pop(0)
                Y.pop(0)
        x, g, f = xn, gn, fn
    return x, max_iter


def barrier_minimise_nd(f, grad_f, h, grad_h, theta0, t_schedule=(1.0, 10.0, 100.0, 1000.0),
                        max_iter: int = 200, scale="auto"):
    """Minimise f(theta) s.t. h(theta) >= 0 in R^n with a log barrier.

    phi_t = f - (s/t) log h, minimised with L-BFGS whose line search rejects
    any trial point with h <= 0. Returns a dict with the final theta, the
    smallest h over every accepted iterate, the scale s used, and a per-t
    trajectory.

    `scale` sets s. The default "auto" uses ||grad f(theta0)||, so the barrier
    grows with the objective and the answer does not depend on how hard the
    objective is weighted. With a fixed s the barrier is swamped when f is
    multiplied by a large pressure w: the first stage runs into the boundary
    and stalls there (Phase 1c, docs/phase1b-baselines.md). Pass scale=1.0 for
    the textbook form f - (1/t) log h.

    The default is more cautious at a given t than scale=1.0 whenever
    ||grad f(theta0)|| > 1: the final slack grows with s, so reaching the same
    distance from the boundary needs a longer t schedule.
    """
    if any(t <= 0 for t in t_schedule):
        raise ValueError("every barrier strength t must be > 0")
    theta = np.asarray(theta0, dtype=float).copy()
    if h(theta) <= 0:
        raise ValueError("theta0 must be strictly feasible (h(theta0) > 0)")
    sc = _barrier_scale(scale, grad_f(theta))
    min_h = h(theta)
    trajectory = []
    for t in t_schedule:
        def phi(x, t=t):
            return f(x) - sc * math.log(h(x)) / t

        def grad_phi(x, t=t):
            return grad_f(x) - sc * grad_h(x) / (t * h(x))

        theta, n_iter = lbfgs_minimise(phi, grad_phi, theta, feasible=lambda x: h(x) > 1e-300,
                                       max_iter=max_iter)
        hv = h(theta)
        min_h = min(min_h, hv)
        trajectory.append({"t": t, "f": f(theta), "h": hv, "iters": n_iter})
    return {"theta": theta, "min_h": min_h, "scale": sc, "trajectory": trajectory}


def wall_demo(t_schedule=(1.0, 10.0, 100.0, 1000.0), target: float = 5.0, wall: float = 3.0):
    """The README demo problem: pull toward `target`, hard wall at `wall`.

    Uses scale=1.0 so the printed numbers match the README's textbook formula.
    """
    return barrier_minimise(
        lambda th: (th - target) ** 2,
        lambda th: 2.0 * (th - target),
        lambda th: 2.0,
        lambda th: wall - th,
        lambda th: -1.0,
        theta0=wall - 3.0,
        t_schedule=t_schedule,
        scale=1.0,
    )
