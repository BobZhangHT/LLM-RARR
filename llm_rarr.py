"""Two-arm continuous outcomes. Supply an intercept and locked baseline features.
Only verification reads the benchmark data. All random draws use caller-owned Generators.
"""

import argparse
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import stdtr
from scipy.stats import t

METHODS = ("CR", "RARR", "LLM-RARR")
# Preserve the previous random-stream identifiers for all three methods.
STREAMS = dict(zip(METHODS, (710, 711, 713)))
SCENARIOS = ("aligned", "weak", "shifted", "H0")
FIELDS = "scenario method rep tau est se std_est regret nia tries".split()


class PosteriorState(NamedTuple):
    """Arm means (p,), inverse precisions (p,p), penalized sum Q and degrees of freedom."""

    b: list
    V: list
    Q: float
    nu: int


class BatchAssignment(NamedTuple):
    """Freeze predictions and marginal probabilities before revealing any outcomes."""

    W: np.ndarray
    q: np.ndarray
    predictions: tuple
    n_proposals: int
    active_size: int
    is_adaptive: bool


class Estimate(NamedTuple):
    tau: float
    se: float
    ci: tuple
    p_value: float


def standardize_forecasts(f0, f1, mean0=None, sd0=None, mean1=None, sd1=None):
    """Return (g0,g1), (mean0,sd0,mean1,sd1). Learn population SDs on a
    reference sample, then pass *constants for each prospective batch.
    """
    # Match the column-major reduction order of the archived pandas score matrix.
    raw = np.asfortranarray(np.column_stack((f0, f1)), dtype=float)
    if raw.shape[1] != 2 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected two finite forecast vectors")
    center, scale = raw.mean(0), raw.std(0)
    mu = np.array([center[0] if mean0 is None else mean0, center[1] if mean1 is None else mean1])
    sd = np.array([scale[0] if sd0 is None else sd0, scale[1] if sd1 is None else sd1])
    if not np.isfinite([mu, sd]).all() or np.any(sd <= 0):
        raise ValueError("Use finite constants and positive SDs")
    g = (raw - mu) / sd
    return (g[:, 0], g[:, 1]), (mu[0], sd[0], mu[1], sd[1])


def calibration(Z, w, y, prior_scale=1.0):
    """Common unknown variance, flat intercepts, N(0, sigma² prior_scale²) standardized slopes."""
    if len(y) <= 4 or not (np.any(w == 1) and np.any(w == 0)):
        raise ValueError("Balanced initialization required.")
    # Section 2.1. Prior precision vanishes for the intercept in each arm.
    penalty = np.eye(Z.shape[1]) / prior_scale**2
    penalty[0, 0] = 0.0
    b, V, rss = [], [], 0.0
    for d in (0, 1):
        x, u = Z[w == d], y[w == d]
        V.append(np.linalg.inv(penalty + x.T @ x))
        b.append(V[d] @ (x.T @ u))
        # Complete the square, pooling residual and prior contributions across arms.
        rss += np.sum((u - x @ b[d]) ** 2) + b[d] @ penalty @ b[d]
    return PosteriorState(b, V, rss, len(y) - 2)


def target_probabilities(Znew, posterior):
    """Posterior superiority probability transformed to a target in [1/3, 2/3]."""
    b, V, rss, nu = posterior
    if rss <= 0:
        raise ValueError("Degenerate responses.")
    var = rss / nu * np.sum((Znew @ (V[1] + V[0])) * Znew, axis=1)
    tscore = (Znew @ (b[1] - b[0])) / np.sqrt(var)
    # Eq. 1 uses posterior contrast uncertainty, excluding future observation noise.
    pi = stdtr(nu, tscore)
    return pi, (1 + pi) / 3


def sign_symmetric_reject(q, Znew, posterior, rng):
    """Fix the active set once. Accept the FIRST e with e'H e <= tr(H)."""
    _, V, _, _ = posterior
    if not np.all(np.isfinite(q) & (q > 0) & (q < 1)):
        raise ValueError("Invalid target probabilities.")
    # Outside S, choose the favored arm. A fair sign inside S restores q.
    active = rng.random(len(q)) < 2 * np.minimum(q, 1 - q)
    w = (q > 0.5).astype(int)
    A = Znew[active] / q[active, None]
    B = Znew[active] / (1 - q[active, None])
    H = A @ V[1] @ A.T + B @ V[0] @ B.T
    if not np.isfinite(H).all():
        raise ValueError("Nonfinite balance matrix.")
    # Each e_i squared equals one. Removing the diagonal subtracts tr(H).
    np.fill_diagonal(H, 0.0)
    tries = 0
    while True:
        tries += 1
        e = 2 * rng.integers(2, size=len(A)) - 1
        if e @ H @ e <= 0:
            w[active] = (1 + e) // 2
            return w, tries, int(active.sum())


@lru_cache(maxsize=4)
def _patterns(n):
    """Lexicographic support keeps the random index mapping fixed across trials."""
    if not 1 <= n <= 14:
        raise ValueError("Exact comparator supports up to 14 patients per batch")
    return np.array(list(product([0, 1], repeat=n)), dtype=float)


@lru_cache(maxsize=4)
def _balanced(n):
    rows = _patterns(n)
    return rows[rows.sum(1) == n // 2]


def balanced_randomization(n, rng):
    """Uniform balanced W of even length n. Large stress batches use permutations."""
    if n < 2 or n % 2:
        raise ValueError("Balanced initialization requires a positive even size")
    if n > 14:
        return (rng.permutation(n) < n // 2).astype(int)
    rows = _balanced(n)
    return rows[rng.integers(len(rows))].astype(int)


def complete_randomization(n, rng):
    """CR comparator with a fresh balanced allocation per batch."""
    return balanced_randomization(n, rng)


class LLMRARRDesign:
    """Pass the state returned by fit explicitly. None selects balanced initialization."""

    def __init__(self, prior_scale: float = 1.0):
        if not np.isfinite(prior_scale) or prior_scale <= 0:
            raise ValueError("Prior SD must be positive and finite")
        self.prior_scale = prior_scale

    @staticmethod
    def _matrix(Z):
        Z = np.asarray(Z, float)
        if Z.ndim != 2 or not Z.shape[1] or not np.isfinite(Z).all() or not (Z[:, 0] == 1).all():
            raise ValueError("Expected a finite design matrix with a leading intercept")
        return Z

    def fit(self, Z_hist, W_hist, Y_hist):
        """Section 2.1. Refit from m completed rows (m,p), assignments and outcomes (m,)."""
        Z = self._matrix(Z_hist)
        w, y = np.asarray(W_hist), np.asarray(Y_hist, float)
        if (
            w.shape != y.shape
            or y.shape != (len(Z),)
            or not np.isin(w, [0, 1]).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid assignment or outcome history")
        if len(y) <= 4 or np.unique(w).size < 2:
            return None
        state = calibration(Z, w, y, self.prior_scale)
        return state if state.Q > 0 else None

    def predict(self, Z_cur, state=None):
        """Return two length-n vectors of pre-assignment fitted arm means."""
        Z = self._matrix(Z_cur)
        if state is None:
            return np.zeros(len(Z)), np.zeros(len(Z))
        return tuple((Z @ np.array(state.b).T).T)

    def target_probabilities(self, Z_cur, state=None):
        """Section 2.2. Return (pi,q), using neutral values until the gate opens."""
        Z = self._matrix(Z_cur)
        if state is None:
            return np.full(len(Z), 0.5), np.full(len(Z), 0.5)
        return target_probabilities(Z, state)

    def assign_batch(self, Z_cur, rng, state=None):
        """Steps 2–4. Draw one subset, then redraw only its fair signs."""
        Z = self._matrix(Z_cur)
        pred = self.predict(Z, state)
        _, q = self.target_probabilities(Z, state)
        if state is None:
            return BatchAssignment(balanced_randomization(len(Z), rng), q, pred, 0, 0, False)
        w, count, size = sign_symmetric_reject(q, Z, state, rng)
        return BatchAssignment(w, q, pred, count, size, True)

    def aipw_scores(self, W, Y, q, predictions):
        """Section 2.5. Add the observed arm residual weighted by its actual marginal."""
        w, y, q = np.asarray(W), np.asarray(Y, float), np.asarray(q, float)
        a, b = map(np.asarray, predictions)
        if w.ndim != 1 or any(x.shape != w.shape for x in (y, q, a, b)) or not np.isin(w, [0, 1]).all():
            raise ValueError("Expected aligned vectors and binary assignments")
        if not np.isfinite([y, q, a, b]).all() or not ((q > 0) & (q < 1)).all():
            raise ValueError("Invalid outcomes, predictions or probabilities")
        w = w.astype(int)
        return b - a + (2 * w - 1) * (y - np.where(w, b, a)) / np.where(w, q, 1 - q)

    def estimate(self, batch_scores, alpha=0.05):
        """K equal batches (K,n) or K means. SE squared is unbiased under the
        manuscript assumptions. The t interval and two-sided test are nominal.
        """
        x = np.asarray(batch_scores, float)
        if (
            x.ndim not in (1, 2)
            or len(x) < 2
            or not x.size
            or not np.isfinite(x).all()
            or not 0 < alpha < 1
        ):
            raise ValueError("Need at least two finite batches and 0 < alpha < 1")
        k = len(x)
        tau = x.mean()
        se = x.reshape(k, -1).mean(1).std(ddof=1) / np.sqrt(k)
        width = t.ppf(1 - alpha / 2, k - 1) * se
        p = 2 * t.sf(abs(tau) / se, k - 1) if se else float(tau == 0)
        return Estimate(tau, se, (tau - width, tau + width), p)

    def standardized_estimate(self, Z_all, W_all, Y_all):
        """Average the terminal ridge contrast over all enrolled rows, without weights."""
        Z = self._matrix(Z_all)
        b = calibration(Z, np.asarray(W_all), np.asarray(Y_all, float), self.prior_scale).b
        return np.mean(Z @ (b[1] - b[0]))


def rarr_candidate_probabilities(X_all, hist_idx, W_hist, Y_hist, cur_idx, rng, power=0.5):
    """Map a two-column X and historical indices to n candidate probabilities via 128 draws per arm."""
    X, ids, w, y, current = map(np.asarray, (X_all, hist_idx, W_hist, Y_hist, cur_idx))
    if power == 0:
        return np.full(len(current), 0.5)
    out = []
    for arm in (0, 1):
        Z, yy = X[ids[w == arm]], y[w == arm]
        precision = Z.T @ Z + np.diag([0.01, 2.0])
        V = np.linalg.inv(precision)
        beta = V @ (Z.T @ yy)
        alpha = 2.0 + len(yy) / 2
        rate = 5.0 + 0.5 * (yy @ yy - beta @ precision @ beta)
        # Draw variance first, then the conditional regression coefficients.
        sig2 = rate / rng.gamma(alpha, 1.0, size=128)
        draws = beta + np.sqrt(sig2[:, None]) * (
            rng.standard_normal((128, len(beta))) @ np.linalg.cholesky(V).T
        )
        out.append(draws @ X[current].T)
    # Half-count correction before power tempering and clipping.
    p = ((out[1] > out[0]).sum(0) + 0.5) / 129
    return np.clip(p**power / (p**power + (1 - p) ** power), 0.1, 0.9)


def rarr_select_batch(cand_probs, hist_idx, W_hist, cur_idx, strata, rng, budget=48):
    """Enumerate 2**n allocations. Return sampled W, selected p1 and selected p0."""
    q, ids, w, current, severity = map(np.asarray, (cand_probs, hist_idx, W_hist, cur_idx, strata))
    B = budget
    n = len(current)
    ARR = _patterns(n)
    # Score ties share mass in proportion to their original Bernoulli probabilities.
    nt = w.sum() + ARR.sum(1)
    nc = len(ids) + n - nt
    total = severity[ids].sum() + severity[current].sum()
    st = (w * severity[ids]).sum() + ARR @ severity[current]
    score = np.round((st / nt - (total - st) / nc) ** 2, 13)
    base = np.exp(ARR @ np.log(q) + (1 - ARR) @ np.log1p(-q))
    base /= base.sum()
    order = np.argsort(score, kind="stable")
    sortedbase = base[order]
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    sizes = np.diff(np.r_[starts, len(ARR)])
    group = np.add.reduceat(sortedbase, starts)
    surv = np.cumsum(group[::-1])[::-1]
    ratio = np.divide(group, surv, out=np.zeros_like(group), where=surv > 0)
    # P(min score = t) = P(score >= t)^B - P(score > t)^B.
    with np.errstate(divide="ignore", invalid="ignore"):
        mass = surv**B * (-np.expm1(B * np.log1p(-np.minimum(ratio, 1.0))))
    sel = np.repeat(mass / group, sizes) * sortedbase
    sel /= sel.sum()
    # Sum both arms separately to preserve very small control probabilities.
    p1 = sel @ ARR[order]
    draw = ARR[order[rng.choice(len(ARR), p=sel)]]
    return draw, p1, sel @ (1 - ARR[order])


def verify():
    """Enumerate every active set and accepted sign vector for the six-row example."""
    import run_studies as d

    rng = np.random.default_rng(20261219)
    for p in np.linspace(0, 1, 101):
        q = (1 + p) / 3
        ref = minimize_scalar(
            lambda u: -((1 + p) * np.log(u) + (2 - p) * np.log1p(-u)),
            bounds=(0.001, 0.999),
            method="bounded",
            options=dict(xatol=1e-11),
        )
        assert abs(ref.x - q) < 1e-7
    print("RA optimum verified at 101 values")
    ids, pot = d.patients(81000)
    F = d.G.copy()
    w = d.warm(81000).astype(int)
    y = (pot + d.TRUTH["aligned"][ids])[np.arange(d.n), w]
    post = calibration(F[ids[: d.n]], w, y)
    Z = F[ids[d.n : d.n + 6]]
    _, q = target_probabilities(Z, post)
    V = post[1]
    W1 = Z / q[:, None]
    W0 = Z / (1 - q[:, None])
    H = W1 @ V[1] @ W1.T + W0 @ V[0] @ W0.T
    r = 2 * np.minimum(q, 1 - q)
    mass = risk = tries = 0.0
    act_ind = act_rr = offset_e = 0.0
    means = np.zeros(len(q))
    # Weight each mask by its exact probability and average over accepted signs.
    for bits in product([False, True], repeat=len(q)):
        m = np.array(bits)
        prob = np.prod(np.where(m, r, 1 - r))
        S = np.array(list(product([-1, 1], repeat=int(m.sum()))))
        M = H[np.ix_(m, m)].copy()
        scores = ((S @ M) * S).sum(1)
        act_ind += prob * np.trace(M)
        offset = np.where(m, 0.5, q > 0.5) - q
        offset_e += prob * (offset @ H @ offset)
        np.fill_diagonal(M, 0.0)
        accept = ((S @ M) * S).sum(1) <= 0
        assert accept.mean() > 0.03 and np.array_equal(accept, accept[::-1])
        act_rr += prob * scores[accept].mean()
        w0 = np.tile((q > 0.5).astype(float), (accept.sum(), 1))
        w0[:, m] = (1 + S[accept]) / 2
        means += prob * w0.mean(0)
        mass += prob
        risk += prob * np.mean((((w0 - q) @ H) * (w0 - q)).sum(1))
        tries += prob / accept.mean()
    ind = H.diagonal() @ (q * (1 - q))
    assert np.max(abs(means - q)) < 1e-12 and risk <= ind and abs(mass - 1) < 1e-12
    # Appendix risk identity includes irreducible noise and the entire offset.
    noise = float(np.sum(1.0 / (q * (1.0 - q))))
    c = post[2] / (post[3] - 2)
    full_risk_ind = c * (ind + noise)
    full_risk_rr = c * (risk + noise)
    np.testing.assert_allclose(
        [act_ind, act_rr, offset_e, 0.25 * act_ind + offset_e, 0.25 * act_rr + offset_e],
        [H.diagonal() @ r, 4 * (risk - offset_e), H.diagonal() @ (r * (1 - r)) / 4, ind, risk],
        rtol=0, atol=1e-12,
    )
    assert abs((full_risk_ind - full_risk_rr) - 0.25 * c * (act_ind - act_rr)) < 1e-11
    print(
        f"act_ind = {act_ind:.4f}, act_rr = {act_rr:.4f}, offset_e = {offset_e:.4f}, "
        f"noise = {noise:.4f}, full_risk_ind = {full_risk_ind:.4f}, full_risk_rr = {full_risk_rr:.4f}"
    )
    before, after = post.Q / (post.nu - 2) * (noise + np.array([ind, risk]))
    print(f"Max marginal error {max(abs(means - q)):.2e}, quadratic form {ind:.4f} -> {risk:.4f}")
    print(
        f"Full conditional posterior risk {before:.4f} -> {after:.4f} ({1 - after / before:.2%} reduction), expected proposals {tries:.4f}"
    )
    np.testing.assert_allclose(
        [ind, risk, before, after, tries],
        [23.5035, 12.4111, 195.3460, 150.3441, 1.7438],
        atol=0.00005,
        rtol=0,
    )
    draws = np.stack([sign_symmetric_reject(q, Z, post, rng)[0] for _ in range(20000)])
    assert abs(draws.mean(0) - q).max() < 0.018
    print("Empirical marginal error", abs(draws.mean(0) - q).max())

    proposal_rng = np.random.default_rng(202701)
    counts = np.array([sign_symmetric_reject(q, Z, post, proposal_rng)[1] for _ in range(20000)])
    mcse = counts.std(ddof=1) / np.sqrt(counts.size)
    print(
        f"Mean proposals (seed 202701, {counts.size} draws): {counts.mean():.4f} "
        f"(MCSE {mcse:.4f}), exact {tries:.4f}"
    )
    assert abs(counts.mean() - tries) < 5 * mcse

    for sc in SCENARIOS:
        example = [d.one(d.CFG["first_rep"], sc, name) for name in METHODS]
        assert len({r[3] for r in example}) == 1
        assert all(np.isfinite(r[3:9]).all() for r in example)
    print("All three designs returned finite estimates in four scenarios.")

    # Replay the shared initialization and subsequent stream through the public API.
    design = LLMRARRDesign()
    (g0, g1), constants = standardize_forecasts(*d.raw.T)
    np.testing.assert_array_equal(np.column_stack([g0, g1]), F[:, 2:])
    locked, _ = standardize_forecasts(*d.raw[:1].T, *constants)
    np.testing.assert_array_equal(np.column_stack(locked), F[:1, 2:])
    assert design.fit(F[:6], np.zeros(6), np.arange(6)) is None
    assert design.fit(F[:6], np.arange(6) % 2, np.zeros(6)) is None
    w = np.empty(d.N, int)
    y = np.empty(d.N)
    scores = []
    rng = np.random.default_rng([d.CFG["seed"], 81000, 713])
    for j in range(0, d.N, d.n):
        sl = slice(j, j + d.n)
        state = design.fit(F[ids[:j]], w[:j], y[:j])
        stream = rng if j else np.random.default_rng([d.CFG["seed"], 81000, 999])
        batch = design.assign_batch(F[ids[sl]], stream, state)
        assert batch.is_adaptive == bool(j)
        w[sl] = batch.W
        y[sl] = (pot[sl] + d.TRUTH["aligned"][ids[sl]])[np.arange(d.n), batch.W]
        scores.append(design.aipw_scores(batch.W, y[sl], batch.q, batch.predictions))
    est = design.estimate(scores)
    std = design.standardized_estimate(F[ids], w, y)
    np.testing.assert_allclose(
        [est.tau, est.se, std], d.one(81000, "aligned", "LLM-RARR")[4:7], rtol=0, atol=1e-12
    )
    assert est.ci[0] <= est.tau <= est.ci[1] and 0 <= est.p_value <= 1
    print("LLMRARRDesign sequential API passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        verify()
    else:
        parser.print_help()
