"""Offline paired simulations. Quick runs leave the three publication archives intact."""

import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing import freeze_support

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from scipy.stats import t

from llm_rarr import (
    _patterns,
    FIELDS,
    METHODS,
    SCENARIOS,
    STREAMS,
    balanced_randomization,
    calibration,
    rarr_candidate_probabilities,
    rarr_select_batch,
    sign_symmetric_reject,
    target_probabilities,
    verify,
)

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
RESULTS = ROOT / "results"
PRIMARY = RESULTS / "primary"
APP = RESULTS / "application"
DIAG = RESULTS / "diagnostics"
R = CFG["replications"]
FIRST = CFG["first_rep"]
LLM = METHODS[-1]
for field in (
    "sample_size",
    "batch_size",
    "replications",
    "first_rep",
    "seed",
    "workers",
    "rarr_budget",
):
    if type(CFG[field]) is not int or CFG[field] < (0 if field in ("first_rep", "seed") else 1):
        raise ValueError(f"Invalid {field} in config.json")
N, n = CFG["sample_size"], CFG["batch_size"]
if not 6 <= n <= 14 or n % 2:
    raise ValueError("Use even batch_size from 6 through 14. Exact RARR uses 2**batch_size rows.")
if N % n or N < 2 * n:
    raise ValueError(
        "sample_size must be a multiple of batch_size and include at least two batches."
    )
K = N // n
if not (0 <= CFG["rarr_power"] <= 1):
    raise ValueError("rarr_power must be in [0,1].")
scenarios = CFG["scenarios"]
if (
    not isinstance(scenarios, list)
    or not scenarios
    or len(set(scenarios)) != len(scenarios)
    or not set(scenarios) <= set(SCENARIOS)
):
    raise ValueError(f"Select unique scenarios from {SCENARIOS}.")
LABEL = dict(aligned="Aligned", shifted="Reversed", weak="No text signal", H0="Null")
ACTG = "actg175"


def signature():
    # Ignore machine settings and line endings. Changes to the scientific code,
    # inputs or design parameters change the run signature.
    exclude = {"scenarios", "workers", "first_rep", "replications"}
    params = {k: v for k, v in CFG.items() if k not in exclude}

    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode())
    for path in [ROOT / "llm_rarr.py", ROOT / "run_studies.py", *sorted(INPUTS.glob("*"))]:
        digest.update(path.read_text(encoding="utf-8-sig").encode())
    return digest.hexdigest()


# The primary and neutral coaching trials share patients and both potential outcomes.
profiles = pd.read_csv(INPUTS / "profiles.csv")
scores = pd.read_csv(INPUTS / "gpt_scores.csv")
if set(profiles.id) != set(scores.id):
    raise ValueError("The IDs of the profile and score tables must match.")
profiles = profiles.merge(scores, on="id", validate="one_to_one")
s = profiles.severity.to_numpy()
raw = profiles[["gpt_m0", "gpt_m1"]].to_numpy(dtype=float)
if not np.isfinite(raw).all() or (raw.std(0) == 0).any():
    raise ValueError("Scores must be finite and nonconstant for each arm.")
X = np.column_stack([np.ones(len(s)), s - 0.5])
G = np.column_stack([X, (raw - raw.mean(0)) / raw.std(0)])
G[:, 1] *= 2
SIGMA = np.array([2.5, 2.8])


def build_truth():
    """Construct four (profiles, 2) mean surfaces. Reverse both text terms in shifted."""
    c = json.loads((INPUTS / "dgp_coefficients.json").read_text(encoding="utf-8-sig"))
    p, cx, e, h = (
        2 * profiles[x].to_numpy() - 1 for x in ("preference", "schedule", "executive", "support")
    )
    base = c["intercept"] + c["severity"] * s
    prog = -c["preference"] * p + c["schedule"] * cx - c["executive"] * e + c["support"] * h
    mod = (
        c["delta_preference"] * p
        + c["delta_schedule"] * cx
        + c["delta_executive"] * e
        - c["delta_support"] * h
        + c["delta_interact"] * cx * e
    )
    delta = c["delta0"]
    return {
        "aligned": np.column_stack([base + prog, base + prog + delta + mod]),
        "weak": np.column_stack([base, base + delta]),
        "shifted": np.column_stack([base - prog, base - prog + delta - mod]),
        "H0": np.column_stack([base + prog, base + prog]),
    }


TRUTH = build_truth()


def patients(rep):
    """Return N sampled profile indices and N by 2 errors shared across designs."""
    rng = np.random.default_rng([CFG["seed"], rep])
    return rng.integers(len(s), size=N), rng.normal(size=(N, 2)) * SIGMA


def warm(rep):
    """Use stream 999 for the common balanced first batch."""
    rng = np.random.default_rng([CFG["seed"], rep, 999])
    return balanced_randomization(n, rng)


def one(rep, sc, name):
    """Primary row in FIELDS order. All methods see the same realized first batch."""
    pop = (CFG["seed"], TRUTH[sc], SIGMA, s, X, G)
    return trial(pop, sc, rep, name, n, None)[0]


def block(tasks):
    """Expand each scenario and replicate pair into all three design rows."""
    return [one(rep, sc, method) for sc, rep in tasks for method in METHODS]


def primary_summary(df, out):
    """Compute operating characteristics and pointwise MC intervals on matched trials."""
    if set(df.method) != set(METHODS) or df.duplicated(["scenario", "method", "rep"]).any():
        raise ValueError("Invalid paired design.")
    if not np.isfinite(df.iloc[:, 2:-1].values).all():
        raise ValueError("A trial contains nonfinite results.")
    rows, contrasts = [], []
    crit = t.ppf(0.975, K - 1)
    for sc, part in df.groupby("scenario", sort=False):
        groups = {m: part[part.method == m].set_index("rep").sort_index() for m in METHODS}
        proposed = groups["LLM-RARR"]
        for m, g in groups.items():
            if not g.index.equals(proposed.index):
                raise ValueError("Incomplete replicate pairing.")
            err = g.est - g.tau
            std_err = g.std_est - g.tau
            coverage = abs(err) <= crit * g.se
            reject = abs(g.est) > crit * g.se
            rows.append(
                dict(
                    scenario=sc,
                    method=m,
                    R=len(g),
                    bias=err.mean(),
                    rmse_aipw=np.sqrt((err**2).mean()),
                    rmse_standardized=np.sqrt((std_err**2).mean()),
                    coverage=coverage.mean(),
                    rejection=reject.mean(),
                    regret=g.regret.mean(),
                    nia=g.nia.mean(),
                    tries=g.tries.mean(),
                    max_abs_err=abs(err).max(),
                    rejection_mcse=reject.sem(),
                    regret_mcse=g.regret.sem(),
                )
            )
            if m == "LLM-RARR":
                continue
            for metric, delta in {
                "mse_aipw": (proposed.est - proposed.tau) ** 2 - err**2,
                "mse_standardized": (proposed.std_est - proposed.tau) ** 2 - std_err**2,
                "regret": proposed.regret - g.regret,
                "nia": proposed.nia - g.nia,
            }.items():
                avg, se = delta.mean(), delta.sem()
                contrasts.append([sc, m, metric, avg, se, avg - 1.96 * se, avg + 1.96 * se])
    pd.DataFrame(
        contrasts, columns="scenario reference metric difference mcse lo hi".split()
    ).to_csv(out / "paired.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(
        summary[["scenario", "method", "R", "rmse_aipw", "rmse_standardized", "regret", "coverage"]]
        .round(4)
        .to_string(index=False)
    )


def atomic_csv(path, df):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(path)


def primary(out, workers):
    """Map deterministic blocks in replicate-major order, preserving paired contrasts."""
    requested = [(sc, i) for i in range(FIRST, FIRST + R) for sc in CFG["scenarios"]]
    jobs = [requested[i : i + 20] for i in range(0, len(requested), 20)]
    sig = signature()
    if workers == 1:
        rows = [row for job in jobs for row in block(job)]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            rows = [row for chunk in pool.map(block, jobs) for row in chunk]
    if sig != signature():
        raise RuntimeError("Inputs changed during simulation")
    df = pd.DataFrame(rows, columns=FIELDS)
    out.mkdir(parents=True, exist_ok=True)
    atomic_csv(out / "replications.csv", df)
    primary_summary(df, out)
    meta = dict(
        signature=sig,
        config={**CFG, "replications": R, "workers": workers},
        reference_rows=0,
        versions=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
        ),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))


# Frozen score files supply all forecasts, including those labelled live in the paper.
def forecasts(frame, key, file):
    """Join by participant ID and return raw and standardized two-column scores."""
    scores = pd.read_csv(INPUTS / file)
    if set(frame[key]) != set(scores[key]):
        raise ValueError(file)
    raw = (
        frame[[key]]
        .merge(scores, on=key, validate="one_to_one")[["llm_m0", "llm_m1"]]
        .to_numpy(float)
    )
    if not np.isfinite(raw).all() or (raw.std(0) == 0).any():
        raise ValueError(file)
    return raw, (raw - raw.mean(0)) / raw.std(0)


def plasmode():
    """Fit arm-specific ridge surfaces to ACTG data and predict means for 48 vignettes."""
    data = pd.read_csv(INPUTS / "actg175.csv").query("trt in [0,1]").copy()
    vig = pd.read_csv(INPUTS / "actg175_vignettes.csv")
    if (
        data.groupby("trt").size().to_dict() != {0: 532, 1: 522}
        or vig.pidnum.nunique() != 48
        or len(vig) != 48
    ):
        raise ValueError("Unexpected ACTG population")
    raw, scores = forecasts(vig, "vid", "actg175_llm_scores.csv")
    raw /= 100
    continuous = ["cd40", "cd80", "age", "wtkg", "karnof", "log_preanti"]
    for frame in (data, vig):
        frame["log_preanti"] = np.log1p(frame.preanti)
    center, scale = data[continuous].mean(), data[continuous].std(ddof=0)

    def features(frame):
        z = (frame[continuous] - center) / scale
        return np.column_stack(
            [
                np.ones(len(frame)),
                z.iloc[:, :5],
                frame.symptom,
                frame.str2,
                z.log_preanti,
                frame.hemo,
                frame.drugs,
                frame.gender,
                z.cd40 * frame.str2,
                z.cd40 * frame.symptom,
                z.cd40 * z.karnof,
                z.cd40 * z.cd80,
            ]
        )

    X, new = features(data), features(vig)
    penalty = np.diag([0.0] + [0.01] * (X.shape[1] - 1))
    mu, sigma = np.empty((48, 2)), np.empty(2)
    meta = dict(
        unit="100 CD4 cells/mm^3",
        seed=771234,
        first_rep=91000,
        R=R,
        ridge=0.01,
        center=center.to_dict(),
        scale=scale.to_dict(),
        predictors="intercept cd40_z cd80_z age_z wtkg_z karnof_z symptom str2 log_preanti_z hemo drugs gender cd40_z:str2 cd40_z:symptom cd40_z:karnof_z cd40_z:cd80_z".split(),
    )
    # Estimate week-20 CD4 in hundreds of cells per cubic millimeter.
    for arm in (0, 1):
        mask = data.trt == arm
        x, y = X[mask], data.loc[mask, "cd420"].to_numpy() / 100
        gram = x.T @ x
        beta = np.linalg.solve(gram + penalty, x.T @ y)
        # tr((I-H)'(I-H)) for the ridge smoother H.
        h = np.linalg.solve(gram + penalty, gram)
        df = len(y) - 2 * np.trace(h) + np.trace(h @ h)
        sigma[arm] = np.linalg.norm(y - x @ beta) / np.sqrt(df)
        mu[:, arm] = new @ beta
        meta.update(
            {
                f"n{arm}": len(y),
                f"beta{arm}": beta.tolist(),
                f"df{arm}": df,
                f"sigma{arm}": sigma[arm],
                f"r{arm}": np.corrcoef(raw[:, arm], mu[:, arm])[0, 1],
            }
        )
    delta = mu[:, 1] - mu[:, 0]
    median = np.median(vig.cd40)
    meta.update(
        tau_actg=delta.mean(),
        cate_min=delta.min(),
        cate_max=delta.max(),
        favor1=(delta > 0).mean(),
        favor0=(delta < 0).mean(),
        median_cd40_cells=float(median),
        r_delta=np.corrcoef(raw[:, 1] - raw[:, 0], delta)[0, 1],
        vid=vig.vid.tolist(),
        mu_actg=mu.tolist(),
    )
    s = (vig.cd40.to_numpy() >= median).astype(float)
    X = np.column_stack([np.ones(48), s - 0.5])
    G = np.column_stack([np.ones(48), 2 * s - 1, scores])
    return (771234, mu, sigma, s, X, G), meta, raw


def populations():
    """Build the coaching, ACTG and discrepancy replay populations from locked inputs."""
    _, scores = forecasts(profiles, "id", "live_llm_scores.csv")
    live_G = np.column_stack([G[:, :2], scores])
    pop = {sc: (543291, TRUTH[sc], SIGMA, s, X, live_G) for sc in LABEL}
    pop[ACTG], meta, raw = plasmode()
    pop["legacy"] = (543291, TRUTH["aligned"], SIGMA, s, X, G)
    return pop, meta, raw


def diagnostic(q, g, post, rng, w, tries, batch):
    """Replay the active mask and return batch, size, accepted quadratic/trace and draws."""
    active = rng.random(n) < 2 * np.minimum(q, 1 - q)
    V = post[1]
    a, b = g[active] / q[active, None], g[active] / (1 - q[active, None])
    H = a @ V[1] @ a.T + b @ V[0] @ b.T
    e = 2 * w[active] - 1
    trace = np.trace(H)
    ratio = e @ H @ e / trace if trace > 0 else np.nan
    if trace > 0 and not -1e-10 <= ratio <= 1 + 1e-10:
        raise ArithmeticError("Trace screen failed")
    return batch, active.sum(), ratio, tries


def trial(
    pop,
    sc,
    rep,
    name,
    n,
    cd_alloc,
    detail=False,
    replay_log=None,
    trajectory=False,
    sensitivity=False,
):
    """Run one trial. Return a summary row, tail probabilities and optional batch losses.
    G adjusts the outcome for every method. Z may differ only for allocation ablations.
    """
    seed, mu, sigma, s, X, G = pop
    sample = np.random.default_rng([seed, rep])
    ids = sample.integers(len(s), size=N)
    pot = mu[ids] + sample.normal(size=(N, 2)) * sigma
    if sc == "trend":
        pot += (0.2 * (np.arange(N) // n))[:, None]
    rng = np.random.default_rng(
        [
            seed,
            rep,
            STREAMS["RARR"] if sensitivity and name != LLM else STREAMS.get(name, STREAMS[LLM]),
        ]
    )
    Z = {"no_llm": G[:, :2], "actg_cont_cd4": cd_alloc}.get(name, G)
    w, y, psi = np.empty(N, int), np.empty(N), np.empty(N)
    w[:n] = balanced_randomization(n, np.random.default_rng([seed, rep, 999]))
    counts, tail, quad = [], [], []
    for j in range(0, N, n):
        sl = slice(j, j + n)
        hist, cur = ids[:j], ids[sl]
        wh, yh = w[:j], y[:j]
        q = p0 = np.full(n, 0.5)
        if not j:
            pred = np.zeros((n, 2))
        else:
            post = calibration(G[hist], wh, yh)
            pred = G[cur] @ np.array(post[0]).T
            if name == "CR":
                w[sl] = balanced_randomization(n, rng)
            elif name == "RARR" or (sensitivity and name in CONFIG):
                lower, budget = CONFIG[name] if sensitivity else (0.1, CFG["rarr_budget"])
                if name == "rarr_matched_info":
                    cand = matched_candidate(G, hist, wh, yh, cur, rng)
                    w[sl], q, p0 = matched_select(
                        np.clip(cand, lower, 2 / 3), hist, wh, cur, rng, budget
                    )
                else:
                    cand = rarr_candidate_probabilities(
                        X, hist, wh, yh, cur, rng, CFG["rarr_power"]
                    )
                    if lower > 0.1:
                        cand = np.clip(cand, lower, 2 / 3)
                    w[sl], q, p0 = rarr_select_batch(cand, hist, wh, cur, s, rng, budget)
            else:
                g = Z[cur]
                if Z is not G:
                    post = calibration(Z[hist], wh, yh)
                _, q = target_probabilities(g, post)
                p0 = 1 - q
                if name.endswith("no_step3"):
                    active = rng.random(n) < 2 * np.minimum(q, p0)
                    w[sl] = q > 0.5
                    w[sl][active] = rng.integers(2, size=active.sum())
                    counts.append(1)
                else:
                    # Clone the stream before drawing S so logging consumes no trial draws.
                    if replay_log is not None:
                        replay = deepcopy(rng)
                    w[sl], nt, _ = sign_symmetric_reject(q, g, post, rng)
                    if replay_log is not None:
                        replay_log.append(diagnostic(q, g, post, replay, w[sl], nt, j // n + 1))
                    counts.append(nt)
                if detail:
                    # Full-batch quadratic via two low-dimensional products.
                    u, v = ((w[sl] - q) / q) @ g, ((w[sl] - q) / p0) @ g
                    quad.append(u @ post[1][1] @ u + v @ post[1][0] @ v)
        if trajectory or (j and (name == "RARR" or sensitivity)):
            tail.append(np.minimum(q, p0))
        # Reveal only assigned outcomes. Use separately summed probabilities for RARR.
        z = w[sl]
        y[sl] = pot[np.arange(j, j + n), z]
        den = np.where(z, q, p0)
        if den.min() <= 0:
            raise ArithmeticError("Invalid selected probability")
        psi[sl] = pred[:, 1] - pred[:, 0] + (2 * z - 1) * (y[sl] - pred[np.arange(n), z]) / den
    tau = np.diff(mu, axis=1).mean()
    if sc == "het_H0":
        assert abs(tau) < 1e-14
        tau = 0.0
    # Within-batch scores are dependent. Estimate variability across batch means.
    batches = psi.reshape(-1, n).mean(1)
    se = batches.std(ddof=1) / np.sqrt(len(batches))
    b = calibration(G[ids], w, y)[0]
    std = np.mean(G[ids] @ (b[1] - b[0]))
    # Regret uses conditional means, so noise never changes which arm is better.
    loss = mu[ids].max(1) - mu[ids, w]
    row = (
        sc,
        name,
        rep,
        tau,
        psi.mean(),
        se,
        std,
        loss.mean(),
        (loss > 0).sum(),
        np.mean(counts) if counts else None,
    )
    if trajectory:
        return trajectory_values(loss, np.concatenate(tail), psi, tau, name)
    extra = [*(batches[1:5] - tau) ** 2, *quad] if detail else None
    return row, tail, extra


def app_block(bounds):
    """Keep the discrepancy replay at 400 trials even in short simulation runs."""
    pop, start, stop, total = bounds
    rows, diag = [], []
    for i in range(start, stop):
        if i < total:
            for sc in (*LABEL, ACTG):
                rep = (91000 if sc == ACTG else 81000) + i
                for name in METHODS:
                    rows.append(trial(pop[sc], sc, rep, name, n, None)[0])
        if i < 400:
            trial(pop["legacy"], "legacy", 81000 + i, LLM, n, None, replay_log=diag)
    return rows, diag


def diagnostics(records, count):
    """Average quadratic ratios over eligible active sets and count positive traces."""
    df = pd.DataFrame(records, columns=["batch", "active", "ratio", "tries"])
    rows = []
    for k, g in [*df.groupby("batch"), ("overall", df)]:
        if len(g) != (count * (K - 1) if k == "overall" else count):
            raise ValueError("Incomplete diagnostics")
        eligible = g.ratio[g.active >= 2].dropna()
        rows.append(
            dict(
                batch=k,
                batches=len(g),
                mean_active=g.active.mean(),
                eligible=len(eligible),
                mean_ratio=eligible.mean(),
                unscreened=1.0,
                reduction_pct=100 * (1 - eligible.mean()),
                positive_trace=g.ratio.count(),
                mean_ratio_all_positive=g.ratio.mean(),
                mean_tries=g.tries.mean(),
            )
        )
    return pd.DataFrame(rows)


def app_summary(df, prefix):
    """Summarize paired errors and welfare outcomes for one application population."""
    first = 91000 if prefix == ACTG else 81000
    if (
        df.duplicated(["scenario", "method", "rep"]).any()
        or not np.isfinite(df[FIELDS[2:-1]]).all().all()
    ):
        raise ValueError("Invalid trials")
    rows, pairs = [], []
    crit = t.ppf(0.975, K - 1)
    for sc, part in df.groupby("scenario", sort=False):
        metrics = {}
        for name in METHODS:
            g = part[part.method == name].set_index("rep").sort_index()
            if not g.index.equals(pd.RangeIndex(first, first + R)):
                raise ValueError("Incomplete pairs")
            e, u = g.est - g.tau, g.std_est - g.tau
            # Linearized RMS values retain paired covariance for delta-method MCSE.
            rms = np.sqrt(np.mean(g.se**2))
            values = dict(
                bias=e,
                std_bias=u,
                mse_aipw=e**2,
                mse_standardized=u**2,
                modse=rms + (g.se**2 - rms**2) / (2 * rms),
                coverage=(abs(e) <= crit * g.se).astype(float),
                rejection=(abs(g.est) > crit * g.se).astype(float),
                regret=g.regret,
                nia=g.nia,
            )
            metrics[name] = values
            row = dict(scenario=sc, method=name, R=R, tau=g.tau.iloc[0], max_abs_err=abs(e).max())
            for key, v in dict(values, tries=g.tries).items():
                row[key], row[key + "_mcse"] = v.mean(), v.sem()
            row["modse"] = rms
            for key in ("aipw", "standardized"):
                mse = "mse_" + key
                row["r" + mse] = np.sqrt(row[mse])
                row["r" + mse + "_mcse"] = row[mse + "_mcse"] / (2 * row["r" + mse])
            row["empse"] = e.std()
            row["empse_mcse"] = ((e - e.mean()) ** 2).sem() / (2 * e.std())
            # Order-statistic spacing estimate of the quantile standard error.
            for p, key in ((0.5, "med_abs_err"), (0.95, "p95_abs_err")):
                h = np.sqrt(p * (1 - p) / R)
                lo, row[key], hi = abs(e).quantile([max(0, p - h), p, min(1, p + h)])
                row[key + "_mcse"] = (hi - lo) / 2
            rows.append(row)
        for ref in METHODS[:2]:
            for key, v in metrics[ref].items():
                d = metrics["LLM-RARR"][key] - v
                avg, se = d.mean(), d.sem()
                pairs.append([sc, ref, key, avg, se, avg - 1.96 * se, avg + 1.96 * se])
    summary = pd.DataFrame(rows)
    summary["modse_definition"] = "rms"
    paired = pd.DataFrame(pairs, columns="scenario reference metric difference mcse lo hi".split())
    summary.to_csv(APP / f"{prefix}_summary.csv", index=False)
    paired.to_csv(APP / f"{prefix}_paired.csv", index=False)
    return summary, paired


def application(workers):
    """Run the clinical-guidance sensitivity and the ACTG baseline plasmode."""
    APP.mkdir(exist_ok=True, parents=True)
    pop, meta, _ = populations()
    total = max(R, 400)
    jobs = ((pop, i, min(total, i + 25), R) for i in range(0, total, 25))
    rows, diag = [], []
    with ProcessPoolExecutor(workers) as pool:
        for results, records in pool.map(app_block, jobs):
            rows.extend(results)
            diag.extend(records)
    df = pd.DataFrame(rows, columns=FIELDS)
    app_summary(df[df.scenario != ACTG], "live_coaching")
    app_summary(df[df.scenario == ACTG], ACTG)
    (APP / "actg175_metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    atomic_csv(APP / "batch_rr_diagnostics.csv", diagnostics(diag, 400))


# Mechanism ablations, neutral forecasts, post-selection tails and stress regimes.
def correlations(raw, mu):
    """Correlate each arm and the treatment contrast with its true conditional mean."""

    def columns(x):
        return x[:, 0], x[:, 1], x[:, 1] - x[:, 0]

    return {
        key: np.corrcoef(x, y)[0, 1] if y.std() > 1e-12 else None
        for key, x, y in zip(("r0", "r1", "r_delta"), columns(raw), columns(mu))
    }


def setup():
    """Define D1–D5 and calibrate additive forecast noise to contrast correlation 0.50."""
    pop, _, _ = populations()
    cd = pd.read_csv(INPUTS / "actg175_vignettes.csv").cd40.to_numpy()
    cd_alloc = np.column_stack([pop[ACTG][-1][:, :2], (cd - cd.mean()) / cd.std()])
    raw, neutral = forecasts(profiles, "id", "live_llm_scores_neutral.csv")
    ng = np.column_stack([G[:, :2], neutral])
    mu = TRUTH["aligned"]
    mod = mu[:, 1] - mu[:, 0]
    het = np.column_stack([mu[:, 0], mu[:, 0] + (mod - mod.mean())])
    noise = np.random.default_rng(12345).normal(size=G[:, 2:].shape)

    def noisy(scale):
        return G[:, 2:] + scale * noise

    # Hold the noise realization fixed throughout root finding.
    scale = brentq(lambda x: correlations(noisy(x), mu)["r_delta"] - 0.5, 0, 100)
    locked = noisy(scale)
    mg = np.column_stack([G[:, :2], (locked - locked.mean(0)) / locked.std(0)])
    info = {sc: correlations(raw, TRUTH[sc]) for sc in LABEL}
    info["mod_r05"] = dict(correlations(locked, mu), noise_seed=12345, noise_sd=scale)
    jobs = []

    def coaching(surface, g):
        return (543291, surface, SIGMA, s, X, g)

    for sc in LABEL:
        jobs.append(("D1", sc, coaching(TRUTH[sc], G), 10, ("full", "no_step3", "no_llm")))
        jobs.append(("D2", sc, coaching(TRUTH[sc], ng), 10, METHODS))
    jobs.append(("D3", ACTG, pop[ACTG], 10, (*METHODS, "actg_no_step3", "actg_cont_cd4")))
    jobs.append(("D4", ACTG, pop[ACTG], 10, ("RARR",)))
    for k in (5, 10):
        for sc in ("aligned", "H0"):
            jobs.append(("D5", f"K{k}_{sc}", coaching(TRUTH[sc], G), N // k, ("CR", LLM)))
    for sc, surface, g in [("het_H0", het, G), ("mod_r05", mu, mg), ("trend", mu, G)]:
        jobs.append(("D5", sc, coaching(surface, g), 10, ("CR", LLM)))
    return jobs, cd_alloc, info


def initialize(jobs, cd):
    """Install immutable diagnostic job inputs once per worker."""
    global JOBS, CD
    JOBS, CD = jobs, cd


def diagnostic_block(bounds):
    """Return trial rows, smaller arm probabilities and early-batch errors for one block."""
    start, stop = bounds
    rows, tails, early = [], {}, []
    for i in range(start, stop):
        for part, sc, pop, n, names in JOBS:
            rep = (91000 if part == "D4" else FIRST) + i
            for m in names:
                row, tail, extra = trial(pop, sc, rep, m, n, CD, part == "D1" and m != "no_llm")
                rows.append((part, N // n, *row))
                if tail and part != "D3":
                    # Coaching RARR uses only X and outcomes, independent of G.
                    tails.setdefault(sc, []).extend(tail)
                if extra:
                    early.append((sc, m, rep, *extra))
    return rows, {k: np.concatenate(v) for k, v in tails.items()}, early


def simulate(workers):
    """Run diagnostic blocks in seed order and save raw arrays for exact tail quantiles."""
    jobs, cd, info = setup()
    DIAG.mkdir(exist_ok=True, parents=True)
    for part, sc, pop, n, names in jobs:
        if part == "D1":
            row = trial(pop, sc, FIRST, "full", n, cd, True)[0]
            assert (sc, LLM, *row[2:]) == one(FIRST, sc, LLM)
    rows, tails, early = [], {}, []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(jobs, cd)) as pool:
        for i, (data, tail, detail) in enumerate(
            pool.map(diagnostic_block, ((i, min(i + 25, R)) for i in range(0, R, 25))), 1
        ):
            rows.extend(data)
            early.extend(detail)
            for key, v in tail.items():
                tails.setdefault(key, []).append(v)
            if i % 10 == 0:
                print(i * 25, flush=True)
    pd.DataFrame(rows, columns=["part", "K", *FIELDS]).to_csv(
        DIAG / "replications.csv", index=False
    )
    cols = [f"mse{k}" for k in range(2, 6)] + [f"quad{k}" for k in range(2, 21)]
    pd.DataFrame(early, columns=["scenario", "method", "rep", *cols]).to_csv(
        DIAG / "batches.csv", index=False
    )
    np.savez(DIAG / "tails.npz", **{k: np.concatenate(v) for k, v in tails.items()})
    (DIAG / "correlations.json").write_text(json.dumps(info, indent=2, allow_nan=False))


def difference(x):
    """Summarize paired trial differences with a pointwise 95% Monte Carlo interval."""
    avg, se = x.mean(), x.sem()
    return dict(difference=avg, mcse=se, lo=avg - 1.96 * se, hi=avg + 1.96 * se)


def summarize(df):
    """Use each regime’s own K for inference and matched replicates for MC uncertainty."""
    rows, pairs = [], []
    for part, sc, _, n, names in setup()[0]:
        data = df[(df.part == part) & (df.scenario == sc)]
        first = 91000 if part == "D4" else FIRST
        assert len(data) == R * len(names)
        metrics = {}
        for m in names:
            g = data[data.method == m].set_index("rep").sort_index()
            assert g.index.equals(pd.RangeIndex(first, first + R))
            assert (g.K == N // n).all() and g.tau.nunique() == 1
            assert np.isfinite(g[["est", "std_est", "se", "tau", "regret", "nia"]]).all().all()
            e, u = g.est - g.tau, g.std_est - g.tau
            width = t.ppf(0.975, N // n - 1) * g.se
            # Linearized RMS values retain paired covariance for delta-method MCSE.
            rms = np.sqrt(np.mean(g.se**2))
            values = dict(
                bias=e,
                std_bias=u,
                mse_aipw=e**2,
                mse_standardized=u**2,
                modse=rms + (g.se**2 - rms**2) / (2 * rms),
                coverage=(abs(e) <= width).astype(float),
                rejection=(abs(g.est) > width).astype(float),
                regret=g.regret,
                nia=g.nia,
            )
            if m not in METHODS[:2]:
                assert (g.tries >= 1).all()
                values["tries"] = g.tries
            metrics[m] = values
            row = dict(
                part=part,
                scenario=sc,
                method=m,
                R=R,
                K=N // n,
                n=n,
                first_rep=first,
                tau=g.tau.iloc[0],
                max_abs_err=abs(e).max(),
                empse=e.std(),
                empse_mcse=((e - e.mean()) ** 2).sem() / (2 * e.std()),
            )
            # Empirical bootstrap dispersion of the sample maximum, conditional
            # on the observed support. It cannot extrapolate unobserved tails.
            ordered = np.sort(abs(e))
            weights = np.diff((np.arange(R + 1) / R) ** R)
            row["max_abs_err_boot_mcse"] = np.sqrt(weights @ (ordered - weights @ ordered) ** 2)
            for key, v in values.items():
                row[key], row[key + "_mcse"] = v.mean(), v.sem()
            row["modse"] = rms
            for key in ("mse_aipw", "mse_standardized"):
                row["r" + key] = np.sqrt(row[key])
                row["r" + key + "_mcse"] = row[key + "_mcse"] / (2 * row["r" + key])
            for p, key in ((0.5, "med_abs_err"), (0.95, "p95_abs_err")):
                h = np.sqrt(p * (1 - p) / R)
                lo, row[key], hi = abs(e).quantile([max(0, p - h), p, min(1, p + h)])
                row[key + "_mcse"] = (hi - lo) / 2
            rows.append(row)
        focus = "full" if part == "D1" else LLM
        for ref in names:
            if ref != focus and part != "D4":
                for key, v in metrics[ref].items():
                    pairs.append(
                        dict(
                            part=part,
                            scenario=sc,
                            method=focus,
                            reference=ref,
                            metric=key,
                            **difference(metrics[focus][key] - v),
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def batch_summary():
    """Compare screened and unscreened trial losses within each batch and across batches."""
    data = pd.read_csv(DIAG / "batches.csv", float_precision="round_trip")
    rows = []
    for sc in LABEL:
        groups = []
        for name in ("full", "no_step3"):
            g = data[(data.scenario == sc) & (data.method == name)].set_index("rep").sort_index()
            assert g.index.equals(pd.RangeIndex(FIRST, FIRST + R))
            groups.append(g)
        for metric, last in [("mse", 5), ("quad", 20)]:
            cols = [metric + str(i) for i in range(2, last + 1)]
            for col in [*cols, "overall"]:
                x, y = [g[cols].mean(axis=1) if col == "overall" else g[col] for g in groups]
                rows.append(
                    dict(
                        scenario=sc,
                        metric=metric,
                        batch=col.removeprefix(metric),
                        full=x.mean(),
                        full_mcse=x.sem(),
                        no_step3=y.mean(),
                        no_step3_mcse=y.sem(),
                        **difference(x - y),
                    )
                )
    return pd.DataFrame(rows)


def forensics(df, summary):
    """Measure post-selection tail mass and the share of squared error from extreme trials."""

    # Coaching error tails use the primary adjustment, even though assignment
    # probabilities agree with the neutral-score replay.
    old = pd.read_csv(PRIMARY / "replications.csv", float_precision="round_trip")
    old = old[(old.rep >= FIRST) & (old.rep < FIRST + R) & (old.method == "RARR")]
    if len(old) != 4 * R or old.duplicated(["rep", "scenario"]).any():
        old = pd.DataFrame(
            [one(i, sc, "RARR") for i in range(FIRST, FIRST + R) for sc in LABEL], columns=FIELDS
        )
    saved = pd.read_csv(APP / "actg175_summary.csv", float_precision="round_trip")
    if set(saved.R) == {R}:
        expected = saved[saved.method == "RARR"].iloc[0]
        replay = summary[summary.part == "D4"].iloc[0]
        for key in saved.columns[2:]:
            if key == "modse_definition":
                continue
            np.testing.assert_allclose(replay[key], expected[key], rtol=1e-11, atol=1e-13)
    rows = []
    with np.load(DIAG / "tails.npz") as tails:
        for sc in (*LABEL, ACTG):
            actg = sc == ACTG
            source = df[df.part == "D4"] if actg else old
            g = source[(source.method == "RARR") & (source.scenario == sc)].sort_values("rep")
            start = 91000 if actg else FIRST
            np.testing.assert_array_equal(g.rep, np.arange(start, start + R))
            if not actg:
                sim = df[
                    (df.part == "D2") & (df.method == "RARR") & (df.scenario == sc)
                ].sort_values("rep")
                np.testing.assert_array_equal(g[["nia", "regret"]], sim[["nia", "regret"]])
            sq = (g.est - g.tau) ** 2
            q = tails[sc]
            assert q.size == 190 * R and np.all((q >= 0) & (q <= 0.5 + 1e-14))
            row = dict(
                scenario=sc,
                first_rep=start,
                assignments=q.size,
                pct_lt_0p1=100 * np.mean(q < 0.1),
                pct_lt_0p01=100 * np.mean(q < 0.01),
                top1_rep=int(g.loc[sq.idxmax(), "rep"]),
                top1_share=sq.max() / sq.sum(),
                top5_share=sq.nlargest(5).sum() / sq.sum(),
            )
            row.update(
                zip(
                    ["minimum", "p0p01pct", "p0p1pct", "p1pct", "p5pct", "median"],
                    np.quantile(q, [0, 0.0001, 0.001, 0.01, 0.05, 0.5]),
                )
            )
            rows.append(row)
    return pd.DataFrame(rows)


def report():
    """Recompute diagnostic summaries from full-precision checkpoint values."""
    df = pd.read_csv(DIAG / "replications.csv", float_precision="round_trip")
    summary, pairs = summarize(df)
    batches = batch_summary()
    tails = forensics(df, summary)

    for name, table in [
        ("summary", summary),
        ("paired", pairs),
        ("batch_summary", batches),
        ("tails", tails),
    ]:
        table.to_csv(DIAG / f"{name}.csv", index=False)
    metadata = dict(
        signature=signature(),
        R=R,
        first_rep=FIRST,
        actg_forensics_first_rep=91000,
        actg_forensics_source="D4 replay",
        coaching_forensics_source="primary RARR trials",
        tail_probability="minimum of separately computed post-selection arm probabilities",
        early_mse="mean of squared batch AIPW errors for batches 2 through 5",
        quad="full-batch quadratic discrepancy, batches 2 through 20",
        intervals="pointwise normal 95% MC intervals from paired trial differences",
        max_abs_err_boot_mcse="empirical bootstrap SD conditional on observed support only",
        formal_methods=METHODS,
        neutral_file="inputs/live_llm_scores_neutral.csv",
        moderate="standardized exploratory forecasts plus fixed Gaussian noise before restandardization",
        trend="0.2*(k-1) in both arms, k=1,...,20",
    )
    (DIAG / "metadata.json").write_text(json.dumps(metadata, indent=2))


OUT = ROOT / "runs/smmr_checks"
BATCH = np.arange(1, K + 1)
KEY = ["scenario", "method"]
TRAJ_SCENARIOS = ("aligned", "shifted", "weak")
NULLS = {"H0": "Primary", "neutral_H0": "Neutral", "het_H0": "Heterogeneous"}
SC = {"aligned": "Aligned", "weak": "No text signal"}
CRIT = t.ppf(0.975, K - 1)


def initialize_null():
    global null_populations
    jobs, _, _ = setup()
    null_populations = {
        ("neutral_H0" if part == "D2" else sc): pop
        for part, sc, pop, _, _ in jobs
        if (part, sc) in [("D1", "H0"), ("D2", "H0"), ("D5", "het_H0")]
    }


def null_block(bounds):
    return [
        trial(null_populations[sc], sc, rep, method, n, None)[0]
        for rep in range(*bounds)
        for sc in NULLS
        for method in ("CR", LLM)
    ]


# Identifiers below are configurations, all RARR variants share stream 711.
CONFIG = {
    "RARR": (0.1, 48),
    "rarr_corridor": (1 / 3, 48),
    "rarr_B8": (0.1, 8),
    "rarr_corridor_B8": (1 / 3, 8),
    "rarr_matched_info": (1 / 3, 48),
}


def matched_candidate(X, ids, w, y, current, rng):
    """Previous comparator with 128 conjugate posterior draws per arm."""
    power = CFG["rarr_power"]
    if power == 0:
        return np.full(n, 0.5)
    out = []
    for arm in (0, 1):
        Z, yy = X[ids[w == arm]], y[w == arm]
        precision = Z.T @ Z + np.diag([0.01, 2.0, 2.0, 2.0])
        V = np.linalg.inv(precision)
        beta = V @ (Z.T @ yy)
        alpha = 2.0 + len(yy) / 2
        rate = 5.0 + 0.5 * (yy @ yy - beta @ precision @ beta)
        sig2 = rate / rng.gamma(alpha, 1.0, size=128)
        draws = beta + np.sqrt(sig2[:, None]) * (
            rng.standard_normal((128, len(beta))) @ np.linalg.cholesky(V).T
        )
        out.append(draws @ X[current].T)
    p = ((out[1] > out[0]).sum(0) + 0.5) / 129
    return np.clip(p**power / (p**power + (1 - p) ** power), 0.1, 0.9)


def matched_select(q, ids, w, current, rng, B):
    """Best-of-B selection with the pooled multivariate Mahalanobis score."""
    ARR = _patterns(n)
    # Pool only enrolled covariates through this batch. G is standardized.
    hist, batch = G[ids, 1:], G[current, 1:]
    cov = np.cov(np.vstack((hist, batch)), rowvar=False)
    nt = (w.sum() + ARR.sum(1))[:, None]
    total = hist.sum(0) + batch.sum(0)
    st = w @ hist + ARR @ batch
    delta = st / nt - (total - st) / (len(ids) + n - nt)
    score = np.round(((delta @ np.linalg.pinv(cov, hermitian=True)) * delta).sum(1), 13)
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
    p1 = sel @ ARR[order]
    draw = ARR[order[rng.choice(len(ARR), p=sel)]]
    return draw, p1, sel @ (1 - ARR[order])


def sensitivity_block(bounds):
    rows, batches = [], []
    for rep in range(*bounds):
        for sc in SC:
            pop = (CFG["seed"], TRUTH[sc], SIGMA, s, X, G)
            for key in (*CONFIG, LLM):
                log = batches if sc == "aligned" and key == LLM else None
                row, tail, _ = trial(pop, sc, rep, key, n, None, replay_log=log, sensitivity=True)
                prob = np.concatenate(tail)
                rows.append((*row, *(100 * np.mean(prob < x) for x in (0.1, 0.01, 1 / 3))))
    return rows, batches


def smmr(workers, null_reps):
    OUT.mkdir(parents=True, exist_ok=True)

    def blocks(first, count):
        return [(i, min(i + 10, first + count)) for i in range(first, first + count, 10)]

    with ProcessPoolExecutor(workers, initializer=initialize_null) as pool:
        data = [row for group in pool.map(null_block, blocks(84000, null_reps)) for row in group]
    atomic_csv(OUT / "null12k_replications.csv", pd.DataFrame(data, columns=FIELDS))
    smmr_summary(True, null_reps)
    rows, batches = [], []
    with ProcessPoolExecutor(workers) as pool:
        for group, records in pool.map(sensitivity_block, blocks(FIRST, R)):
            rows.extend(group)
            batches.extend(records)
    df = pd.DataFrame(rows, columns=FIELDS + ["pct_lt_0p1", "pct_lt_0p01", "pct_lt_third"])
    atomic_csv(OUT / "rarr_sens_replications.csv", df)
    atomic_csv(OUT / "batch_rr_3000.csv", diagnostics(batches, R))

    smmr_summary(False, R)
    for kind in ("replications", "summary"):
        (OUT / f"rarr_sensitivity_{kind}.csv").write_bytes(
            (OUT / f"rarr_sens_{kind}.csv").read_bytes()
        )


def primary_reference():
    path = PRIMARY / "replications.csv"
    if path.exists():
        ref = pd.read_csv(path, float_precision="round_trip")
        return ref[ref.rep.between(FIRST, FIRST + R - 1)]
    return None


def smmr_summary(null, count):
    stem = "null12k" if null else "rarr_sens"
    df = pd.read_csv(OUT / f"{stem}_replications.csv", float_precision="round_trip")
    scenarios, methods, first = (NULLS, ("CR", LLM), 84000) if null else (SC, (*CONFIG, LLM), FIRST)
    if len(df) != len(scenarios) * len(methods) * count:
        raise ValueError("Unexpected replication count")
    base = None if null else primary_reference()
    rows, pairs = [], []
    for sc in scenarios:
        for m in methods:
            g = df[(df.scenario == sc) & (df.method == m)].set_index("rep").sort_index()
            if not g.index.equals(pd.RangeIndex(first, first + count)):
                raise ValueError((sc, m, "incomplete or duplicate pairs"))
            if not (g.se > 0).all() or not np.isfinite(g[FIELDS[3:-1]]).all().all():
                raise ValueError("Invalid trial")
            e = g.est - g.tau
            reject = (g.est.abs() > CRIT * g.se).astype(float)
            v = dict(
                scenario=sc,
                method=m,
                R=count,
                bias=e.mean(),
                rmse_aipw=np.sqrt((e**2).mean()),
                empse=e.std(ddof=1),
                modse=np.sqrt(np.mean(g.se**2)),
                coverage=(abs(e) <= CRIT * g.se).mean(),
                rejection=reject.mean(),
                rejection_mcse=reject.sem(),
            )
            rows.append(v)
            if null:
                assert (g.tau == 0).all()
                v.update(
                    p95_abs_t=(abs(e) / g.se).quantile(0.95),
                    var_ratio=(g.se**2).mean() / g.est.var(ddof=1),
                )
                if m == "CR":
                    cr = reject
                else:
                    d = difference(100 * (reject - cr))
                    pairs.append(
                        dict(
                            scenario=sc,
                            method=m,
                            reference="CR",
                            metric="rejection",
                            units="pp",
                            R=count,
                            **d,
                        )
                    )
            else:
                if base is not None and m in ("RARR", LLM):
                    ref = (
                        base[(base.scenario == sc) & (base.method == m)]
                        .set_index("rep")
                        .sort_index()
                    )
                    pd.testing.assert_frame_equal(
                        g[ref.columns], ref, check_exact=False, rtol=0, atol=5e-14
                    )
                v.update(
                    p95_abs_err=abs(e).quantile(0.95),
                    max_abs_err=abs(e).max(),
                    rmse_standardized=np.sqrt(((g.std_est - g.tau) ** 2).mean()),
                    regret=g.regret.mean(),
                    nia=g.nia.mean(),
                )
                for k in ("pct_lt_0p1", "pct_lt_0p01", "pct_lt_third"):
                    v[k] = g[k].mean()
    atomic_csv(OUT / f"{stem}_summary.csv", pd.DataFrame(rows))
    if null:
        atomic_csv(OUT / "null12k_paired.csv", pd.DataFrame(pairs))


def trajectory_values(loss, low, scores, tau, name):
    if name == LLM and low.min() < 1 / 3:
        raise ValueError("Target outside the LLM-RARR corridor")
    regret = [loss[:i].mean() for i in BATCH * n]
    estimates = [scores[:i].mean() for i in BATCH * n]
    loss, low = loss.reshape(K, n), low.reshape(K, n)
    return np.array(
        [
            regret,
            100 * (loss == 0).mean(1),
            (loss > 0).sum(1).cumsum(),
            estimates - tau,
            (low < 0.10).sum(1),
            (low < 0.01).sum(1),
            estimates,
        ]
    )


def paired_trajectory(rep):
    return np.array(
        [
            trial((CFG["seed"], TRUTH[sc], SIGMA, s, X, G), sc, rep, m, n, None, trajectory=True)
            for sc in TRAJ_SCENARIOS
            for m in METHODS
        ]
    )


def trajectories(workers):
    for sc in TRAJ_SCENARIOS:
        if np.any(TRUTH[sc][:, 0] == TRUTH[sc][:, 1]):
            raise ValueError(f"Tied potential means in {sc}")
    REPS = range(FIRST, FIRST + R)
    raw = primary_reference()
    if raw is not None:
        raw = raw.set_index(KEY + ["rep"], verify_integrity=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = np.stack(list(pool.map(paired_trajectory, REPS, chunksize=10)))
    if not np.isfinite(results).all():
        raise ValueError("Nonfinite trajectory")
    tables = []
    for i, (sc, m) in enumerate((s, m) for s in TRAJ_SCENARIOS for m in METHODS):
        reg, opt, nia, err, c10, c01, est = results[:, i].transpose(1, 0, 2)
        if raw is not None:
            saved = raw.loc[[(sc, m, r) for r in REPS], ["regret", "nia", "est"]]
            np.testing.assert_allclose(
                np.c_[reg[:, -1], nia[:, -1], est[:, -1]], saved.to_numpy(), atol=1e-10, rtol=0
            )
        med, p95 = np.quantile(abs(err), [0.5, 0.95], axis=0)
        tables.append(
            pd.DataFrame(
                dict(
                    scenario=sc,
                    method=m,
                    batch=BATCH,
                    N=n * BATCH,
                    R=R,
                    cum_regret=reg.mean(0),
                    cum_regret_mcse=reg.std(0, ddof=1) / np.sqrt(R),
                    batch_opt_rate=opt.mean(0),
                    batch_opt_rate_mcse=opt.std(0, ddof=1) / np.sqrt(R),
                    cum_nia=nia.mean(0),
                    cum_aipw_rmse=np.sqrt((err**2).mean(0)),
                    cum_aipw_med_err=med,
                    cum_aipw_p95_err=p95,
                    batch_collapse_010=100 * c10.sum(0) / (R * n),
                    batch_collapse_001=100 * c01.sum(0) / (R * n),
                )
            )
        )
    df = pd.concat(tables, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    atomic_csv(OUT / "batch_trajectories.csv", df)


def main():
    global R, PRIMARY, DIAG, APP, RESULTS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    modes = dict(
        quick="Five fresh primary replications per scenario in results/quick",
        primary="Recompute the paired primary benchmark",
        diagnostics="Run D1 through D5",
        application="Run both applications and the 400-trial screen replay",
        all="Verify, recompute all studies and rebuild manuscript assets",
    )
    for name, description in modes.items():
        mode.add_argument("--" + name, action="store_true", help=description)
    parser.add_argument("--reps", type=int, default=R)
    parser.add_argument("--workers", type=int, default=CFG["workers"])
    mode.add_argument("--study", choices=(*modes, "smmr", "trajectories"))
    parser.add_argument("--null12k-reps", type=int, default=12000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT,
        help="Base for results/, runs/ and paper/generated/",
    )
    args = parser.parse_args()
    if args.study:
        setattr(args, args.study, True)
    root = args.output_dir.resolve()
    RESULTS = root / "results"
    PRIMARY, DIAG, APP = (RESULTS / k for k in ("primary", "diagnostics", "application"))
    OUT = root / "runs/smmr_checks"
    extra = args.study in ("smmr", "trajectories") or args.all
    if extra and (CFG["rarr_power"], CFG["rarr_budget"]) != (0.5, 48):
        parser.error("Published replays require RARR power 0.5 and budget 48")
    R = 5 if args.quick else args.reps
    if (extra or args.application or args.diagnostics) and (N, n, FIRST, CFG["seed"]) != (
        200,
        10,
        81000,
        543291,
    ):
        parser.error(
            "Application and diagnostic replays require the published sample size, batch size and seeds"
        )
    if R < 2 or args.null12k_reps < 2 or args.workers < 1:
        parser.error("Use at least two replications and one worker")
    if args.all:
        verify()
    if args.primary or args.all or args.quick:
        primary(RESULTS / "quick" if args.quick else PRIMARY, args.workers)
    if args.application or args.all:
        application(args.workers)
    if args.diagnostics or args.all:
        simulate(args.workers)
        report()
    if args.all or args.study == "smmr":
        smmr(args.workers, args.null12k_reps)
    if args.all or args.study == "trajectories":
        trajectories(args.workers)
    if args.all:
        from build_paper_assets import main as render

        render(root)


if __name__ == "__main__":
    freeze_support()
    main()
