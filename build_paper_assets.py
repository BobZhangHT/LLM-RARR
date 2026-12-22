"""Render all manuscript tables, macros and figures offline from archived estimates."""

import csv
from io import BytesIO
from itertools import combinations
from unittest.mock import patch
from run_studies import CONFIG, NULLS, SC, LLM, BATCH, K, KEY
import json
from pathlib import Path
from types import MappingProxyType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
PRIMARY = ROOT / "results/primary"
DIAG = ROOT / "results/diagnostics"
APP = ROOT / "results/application"
GEN = ROOT / "paper/generated"
METHODS = ("CR", "RARR", "LLM-RARR")
LABEL = dict(aligned="Aligned", shifted="Reversed", weak="No text signal", H0="Null")
ACTG = "actg175"
LABELS = {"aligned": "Aligned", "shifted": "Reversed", "weak": "No text signal", "H0": "Null"}
TAGS = {"aligned": "Al", "shifted": "Sh", "weak": "Wk", "H0": "Nu"}
DESIGNS = {"CR": "Cr", "RARR": "Ra", "LLM-RARR": "Lm"}
METRICS = ("mse_aipw", "mse_standardized", "regret", "nia")
STYLES = MappingProxyType(
    {
        "CR": ("#4D5C6B", "^"),
        "RARR": ("#C85200", "s"),
        "LLM-RARR": ("#0072B2", "o"),
    }
)
CONTRASTS = (("CR", "#4D5C6B", "^", 0.21), ("RARR", "#C85200", "s", -0.21))
PRINT = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "pdf.fonttype": 42,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.alpha": 0.22,
    "savefig.bbox": None,
}


def interval(d, digits=3, *, space=" "):
    return f"{d.difference:+.{digits}f}{space}[{d.lo:+.{digits}f}, {d.hi:+.{digits}f}]"


def diagnostics(frame, a, R):
    keys = ["scenario", "method"]
    groups = frame.groupby(keys, dropna=False)
    counts = groups.size()
    if (
        set(counts.index) != set(a.index)
        or not counts.eq(R).all()
        or frame["rep"].isna().any()
        or frame.duplicated(keys + ["rep"]).any()
    ):
        raise ValueError(f"Expected {R} unique replications per scenario and method.")
    rows = []
    for (sc, m), g in groups:
        absolute = np.abs(g["est"] - g["tau"])
        emp = g["est"].std(ddof=1)
        cov = a.loc[(sc, m), "coverage"]
        rows.append(
            dict(
                scenario=sc,
                method=m,
                emp_se=emp,
                rmse_mcse=(absolute**2).sem() / (2 * a.loc[(sc, m), "rmse_aipw"]),
                mod_se=np.sqrt((g["se"] ** 2).mean()),
                med_abs_err=np.median(absolute),
                p95_abs_err=np.quantile(absolute, 0.95),
                std_bias=(g["std_est"] - g["tau"]).mean(),
                cov_mcse=np.sqrt(cov * (1 - cov) / R),
                bias_mcse=emp / np.sqrt(R),
                nia_mcse=g["nia"].sem(),
            )
        )
    return pd.DataFrame(rows).set_index(keys)


def tables(target, a, p, diag):
    rows, paired = [], []
    for sc, label in LABELS.items():
        if rows:
            rows.append(r"\addlinespace")
            paired.append(r"\addlinespace")
        for m in METHODS:
            v = a.loc[sc, m]
            d = diag.loc[sc, m]
            cells = [
                label if m == "CR" else "",
                m,
                f"{v.bias:.3f}",
                f"{v.rmse_aipw:.3f}",
                f"{d.p95_abs_err:.2f}",
                f"{v.max_abs_err:.2f}",
                f"{v.rmse_standardized:.3f}",
                f"{100 * v.coverage:.1f}",
                f"{100 * v.rejection:.1f}",
                f"{v.regret:.3f}",
                f"{v.nia:.1f}",
            ]
            rows.append(" & ".join(cells) + r" \\")
        for ref in ("CR", "RARR"):
            cells = [label if ref == "CR" else "", "vs. " + ref]
            for metric in METRICS:
                if sc == "H0" and metric in ("regret", "nia"):
                    cells.append("---")
                else:
                    cells.append(interval(p.loc[sc, ref, metric], 1 if metric == "nia" else 3))
            paired.append(" & ".join(cells) + r" \\")
    for name, lines in [("rows", rows), ("paired_rows", paired)]:
        (target / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def numbers(target, a, p, cfg, diag):
    macros = {
        "Reps": f"{cfg['replications']:,}",
        "SampleN": cfg["sample_size"],
        "BatchN": cfg["batch_size"],
        "BatchK": cfg["sample_size"] // cfg["batch_size"],
        "Budget": cfg["rarr_budget"],
        "Exponent": cfg["rarr_power"],
    }
    for sc, code in TAGS.items():
        suffix = "" if sc == "aligned" else code
        for m, tag in DESIGNS.items():
            v = a.loc[sc, m]
            d = diag.loc[sc, m]
            for name, value in [("MedErr", d.med_abs_err), ("PninetyFiveErr", d.p95_abs_err)]:
                macros[name + tag + code] = f"{value:.2f}"
            for name, value in [("EmpSE", d.emp_se), ("ModSE", d.mod_se), ("StdBias", d.std_bias)]:
                macros[name + tag + code] = f"{value:.3f}"
            macros[tag + suffix + "RMSE"] = f"{v.rmse_aipw:.3f}"
            macros[tag + suffix + "Std"] = f"{v.rmse_standardized:.3f}"
            macros[tag + "Cov" + code] = f"{100 * v.coverage:.1f}" + r"\%"
            if sc == "H0":
                macros[tag + "Null"] = f"{100 * v.rejection:.2f}" + r"\%"
                macros[("" if tag == "Lm" else tag) + "NullSE"] = f"{100 * v.rejection_mcse:.2f}"
            else:
                macros[tag + "Pow" + code] = f"{100 * v.rejection:.1f}" + r"\%"
                macros[tag + "Nia" + code] = f"{v.nia:.1f}"
                macros[tag + ("Weak" if sc == "weak" else suffix + "Loss")] = f"{v.regret:.3f}"
        lm = a.loc[sc, "LLM-RARR"]
        macros["MaxErrLm" + code] = f"{lm.max_abs_err:.2f}"
        macros["MaxError" if not suffix else "MaxErr" + code] = (
            f"{a.loc[sc, 'RARR'].max_abs_err:.2f}"
        )
        tries = {"Al": "Mean", "Sh": "Reverse", "Wk": "Weak", "Nu": "Null"}
        macros["Try" + tries[code]] = f"{lm.tries:.2f}"
        for ref in ("CR", "RARR"):
            prefix = code + DESIGNS[ref]
            for metric, name in [("mse_standardized", "StdCI"), ("regret", "LossCI")]:
                if sc == "H0" and metric == "regret":
                    continue
                key = name if prefix == "AlRa" else prefix + name
                macros[key] = interval(p.loc[sc, ref, metric], space=r"\;")
            macros[prefix + "AipwCI"] = interval(p.loc[sc, ref, "mse_aipw"], space=r"\;")
            if sc != "H0":
                macros[prefix + "NiaCI"] = interval(p.loc[sc, ref, "nia"], 1, space=r"\;")
    alternatives = a.index.get_level_values("scenario") != "H0"
    stable = (slice(None), ["CR", "LLM-RARR"])
    subset = diag.loc[stable, :]
    rmse_mcse = a.loc[stable, "rmse_aipw_mcse"] if "rmse_aipw_mcse" in a else subset.rmse_mcse
    macros.update(
        MaxBiasMCSE=f"{subset.bias_mcse.max():.4f}",
        MaxRmseMCSE=f"{rmse_mcse.max():.4f}",
        MaxModEmpGap=f"{(subset.mod_se - subset.emp_se).abs().max():.3f}",
        MaxStdBias=f"{diag.std_bias.abs().max():.4f}",
        MaxCovMCSE=f"{100 * diag.cov_mcse.max():.2f}",
        MaxPowMCSE=f"{100 * a.loc[alternatives, 'rejection_mcse'].max():.2f}",
        MaxRegretMCSE=f"{a.regret_mcse.max():.4f}",
        MaxNiaMCSE=f"{diag.nia_mcse.max():.2f}",
    )
    tex = "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in macros.items())
    (target / "numbers.tex").write_text(tex, encoding="utf-8")


def save(fig, target, name, handles):
    fig.legend(
        handles=handles, loc="lower center", ncol=len(handles), frameon=False, borderaxespad=0.2
    )
    try:
        fig.savefig(target / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(target / f"{name}.png", dpi=300)
    finally:
        plt.close(fig)


def method_style(m, opened=False):
    color, mark = STYLES[m]
    return dict(
        color=color,
        marker=mark,
        linestyle="None",
        ms=6.5,
        markerfacecolor="white" if opened else color,
        markeredgecolor=color if opened else "white",
        markeredgewidth=1.2 if opened else 0.7,
    )


def scatter_panel(ax, a, informative):
    scenarios = ("aligned", "shifted") if informative else ("weak",)
    ax.set_xlabel("Mean conditional regret (lower is better)")
    ax.set_ylabel("Terminal standardized RMSE\n(lower is better)")
    ax.grid()
    if informative:
        ax.set_title("A  Informative text (Aligned & Reversed)", pad=9)
        ax.set(xlim=(0.945, 1.39), ylim=(0.428, 0.513), xticks=[1, 1.1, 1.2, 1.3])
        lm, cr = (a.loc["aligned", m] for m in ("LLM-RARR", "CR"))
        ahead = all(
            a.loc[sc, "LLM-RARR"][key] < a.loc[sc, "RARR"][key]
            for sc in scenarios
            for key in ("regret", "rmse_standardized")
        )
        comparison = (
            "LLM-RARR has lower regret and RMSE vs RARR"
            if ahead
            else "Lower values favor the design on each axis"
        )
        ax.text(
            0.5,
            0.97,
            f"Aligned vs CR: {lm.regret / cr.regret - 1:.0%} regret, {lm.nia - cr.nia:.1f} NIA\n"
            f"{comparison}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.6,
            color="#164562",
            bbox=dict(fc="#EDF6FB", ec="none", pad=2),
        )
        for y, label, face in [(0.718, "Aligned", "#243442"), (0.64, "Reversed", "white")]:
            ax.plot(0.055, y, "o", ms=4.8, mec="#243442", mfc=face, mew=1, transform=ax.transAxes)
            ax.text(0.09, y, label, transform=ax.transAxes, fontsize=7.6, va="center")
        offsets = {"CR": (-8, 4), "RARR": (10, 2), "LLM-RARR": (8, 1)}
    else:
        ax.set_title("B  No incremental text signal", pad=9)
        ax.set(xlim=(0.285, 0.455), ylim=(0.351, 0.442), xticks=[0.30, 0.35, 0.40, 0.45])
        offsets = {"CR": (-8, -3), "RARR": (9, 2), "LLM-RARR": (-8, -3)}
    for sc in scenarios:
        lm = a.loc[sc, "LLM-RARR"]
        opened = sc == "shifted"
        for m in METHODS:
            v = a.loc[sc, m]
            xy = (v.regret, v.rmse_standardized)
            if m != "LLM-RARR":
                ax.plot(
                    [v.regret, lm.regret],
                    [v.rmse_standardized, lm.rmse_standardized],
                    ":" if opened else "--",
                    color="#B5C0CA" if opened else "#9AA6B2",
                    lw=0.9,
                )
            ax.plot(*xy, **method_style(m, opened), zorder=3 if opened else 4)
            if opened:
                continue
            dx, dy = offsets[m]
            ax.annotate(
                m,
                xy,
                (dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                ha="left" if dx > 0 else "right",
                va="center",
                color="#243442",
                bbox=(
                    dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85)
                    if informative and m == "LLM-RARR"
                    else dict(facecolor="white", edgecolor="none", pad=0.6)
                ),
            )
    if not informative:
        ra, lm = (a.loc["weak", m] for m in ("RARR", "LLM-RARR"))
        ax.text(
            0.96,
            0.96,
            f"Trade-off: RARR lowers regret further,\n"
            f"but AIPW RMSE {ra.rmse_aipw:.2f}, Max {ra.max_abs_err:.1f}, Cov {ra.coverage:.1%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.4,
            color="#933B00",
        )
        ax.text(
            0.78,
            0.20,
            f"LLM-RARR max |Err| {lm.max_abs_err:.2f}\nCov {lm.coverage:.1%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#005C90",
        )
    ax.annotate(
        "Better",
        (0.025, 0.045),
        (0.15 if informative else 0.10, 0.095),
        xycoords="axes fraction",
        fontsize=8.5,
        color="#56616B",
        arrowprops=dict(arrowstyle="->", color="#56616B", lw=0.9),
    )


def tradeoff(target, a, diag):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.75))
    fig.subplots_adjust(left=0.112, right=0.983, bottom=0.175, top=0.918, wspace=0.34, hspace=0.76)
    for ax in axes.flat:
        ax.tick_params(length=3)
        ax.spines[["left", "bottom"]].set_color("#87919A")
    scatter_panel(axes[0, 0], a, True)
    scatter_panel(axes[0, 1], a, False)
    tails, coverage = axes[1]
    for ax in axes[1]:
        ax.set_xticks(range(4), [s.replace("text signal", "text\nsignal") for s in LABELS.values()])
        ax.set_xlim(-0.5, 3.5)
        ax.grid(axis="y")
    tails.set_title("C  Primary AIPW error tails (log scale)", pad=29)
    tails.set_ylabel(r"Absolute AIPW error $|\hat{\tau} - \tau|$" + "\n(↓ lower is better)")
    tails.set_yscale("log")
    ticks = [0.2, 0.5, 1, 2, 5, 20, 100]
    tails.set_yticks(ticks, list(map(str, ticks)))
    tails.minorticks_off()
    tails.set_ylim(0.15, max(120, 1.4 * a.max_abs_err.max()))
    maxima = a.max_abs_err.groupby(level="method").max()
    tails.text(
        0.5,
        1.13,
        f"LLM-RARR max {maxima['LLM-RARR']:.2f}   |   RARR max {maxima['RARR']:.1f}",
        transform=tails.transAxes,
        ha="center",
        fontsize=8,
        bbox=dict(fc="#EEF2F5", ec="none", pad=1),
    )
    tails.text(
        0,
        1.035,
        "Open: Median | Filled: 95th %ile | Cap: Max",
        transform=tails.transAxes,
        fontsize=7.6,
        color="#46515B",
    )
    coverage.set_title("D  AIPW coverage (\u00b11.96 MCSE)", x=0.46, pad=29)
    coverage.set_ylabel("95% CI coverage (%) (→ 95%)")
    coverage.axhline(95, ls="--", color="#56616B", lw=1)
    half = 196 * diag.cov_mcse
    estimates = 100 * a.coverage
    coverage.set_ylim(
        min(90.5, (estimates - half).min() - 0.4), max(96.8, (estimates + half).max() + 0.4)
    )
    if (estimates.xs("RARR", level="method") < 95).all():
        coverage.text(
            0.97,
            0.045,
            "RARR undercovers in all 4 regimes",
            transform=coverage.transAxes,
            ha="right",
            fontsize=8,
            color="#933B00",
        )
    coverage.annotate(
        "Nominal 95%",
        (1, 95),
        xycoords=("axes fraction", "data"),
        xytext=(0, 41),
        textcoords="offset points",
        ha="right",
        color="#56616B",
        fontsize=7.6,
    )
    for i, sc in enumerate(LABELS):
        for m, offset in zip(METHODS, (-0.22, 0, 0.22)):
            x = i + offset
            color, mark = STYLES[m]
            d = diag.loc[sc, m]
            high = a.loc[(sc, m), "max_abs_err"]
            tails.vlines(x, d.med_abs_err, high, color=color, lw=1.4, alpha=0.8)
            tails.plot(x, d.med_abs_err, mark, color=color, ms=4.2, mfc="white")
            tails.plot(x, d.p95_abs_err, mark, color=color, ms=5.8, mec="white", mew=0.6)
            tails.plot(x, high, "_", color=color, ms=6.5, mew=1.5)
            coverage.errorbar(
                x,
                estimates.loc[sc, m],
                yerr=half.loc[sc, m],
                fmt=mark,
                color=color,
                ms=5.5,
                capsize=2.6,
                lw=1.3,
            )
    save(fig, target, "tradeoff", [Line2D([], [], label=m, **method_style(m)) for m in METHODS])


def discrepancy_panel(ax):
    ax.set_title("D  Step-3 within-batch quadratic\ndiscrepancy ratio", pad=8)
    diag_path = OUT / "batch_rr_3000.csv"
    data = pd.read_csv(diag_path)
    overall = data.loc[data.batch == "overall"].iloc[0]
    batches = data.loc[data.batch != "overall"].astype({"batch": int}).sort_values("batch")
    ax.set(
        ylim=(0.35, 1.12),
        xticks=[2, 5, 8, 11, 14, 17, 20],
        xlabel="Adaptive batch k",
        ylabel="Accepted / unscreened ratio (↓)",
    )
    ax.axhline(1, ls="--", color="#56616B", lw=1)
    ax.text(
        11, 1.035, "Unscreened independent draws (1.0)", fontsize=8, ha="center", color="#56616B"
    )
    ax.plot(batches.batch, batches.mean_ratio, "-D", color="#009E73", ms=4.2, lw=1.5)
    ax.fill_between(batches.batch, batches.mean_ratio, 1, color="#009E73", alpha=0.10)
    ax.text(
        11,
        0.79,
        f"{overall.reduction_pct:.1f}% mean discrepancy reduction\n"
        f"(mean |S| = {overall.mean_active:.2f}, mean proposals = {overall.mean_tries:.2f})",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#173C51",
    )


def paired_plot(target, p):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.45))
    fig.subplots_adjust(left=0.136, right=0.978, bottom=0.19, top=0.895, wspace=0.48, hspace=0.82)
    handles = []
    titles = (
        "A  Paired standardized MSE\ndifference",
        "B  Paired mean conditional regret\ndifference",
        "C  Paired inferior-arm assignments\n(NIA) difference",
    )
    for ax, metric, title in zip(axes.flat, METRICS[1:], titles):
        ax.set_title(title, pad=8)
        improvement = dict(mse_standardized="lower MSE", regret="lower regret", nia="fewer NIA")
        ax.set_xlabel(f"← Favors LLM-RARR ({improvement[metric]})")
        ax.axvline(0, linestyle="--", color="#56616B", lw=1)
        for ref, color, mark, offset in CONTRASTS:
            style = dict(
                color=color,
                marker=mark,
                lw=1.5,
                ms=5.5 if ref == "CR" else 5.2,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
            if ax is axes[0, 0]:
                handles.append(Line2D([], [], label="LLM-RARR minus " + ref, **style))
            for y, sc in enumerate(reversed(LABELS)):
                if sc == "H0" and metric != "mse_standardized":
                    ax.plot(0, y + offset, linestyle="none", zorder=4, **style)
                    continue
                d = p.loc[sc, ref, metric]
                ax.errorbar(
                    d.difference,
                    y + offset,
                    xerr=[[d.difference - d.lo], [d.hi - d.difference]],
                    capsize=3,
                    **style,
                )
                if metric in ("regret", "nia"):
                    label = format(d.difference, "+.2f" if metric == "regret" else "+.1f")
                    left = metric == "regret" and sc == "weak" and ref == "CR"
                    ax.annotate(
                        label.replace("-", "−"),
                        (d.lo if left else d.hi, y + offset),
                        (-6 if left else 6, 0),
                        textcoords="offset points",
                        ha="right" if left else "left",
                        va="center",
                        fontsize=7.8,
                        color=color,
                        bbox=dict(fc="white", ec="none", pad=0.2),
                    )
        if metric != "mse_standardized":
            ax.annotate(
                "0 (no inferior arm)",
                (0, 0),
                (7, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=7.6,
                color="#56616B",
                bbox=dict(fc="white", ec="none", pad=0.3),
            )
        if metric == "regret":
            ax.set_xlim(-0.44, 0.38)
            ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
            ax.xaxis.set_major_formatter("{x:.2f}")
        if metric == "nia":
            ax.set_xlim(-28, 28)
        ax.set_yticks(range(4), list(reversed(LABELS.values())))
        ax.set_ylim(-0.48, 3.48)
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x")
    discrepancy_panel(axes[1, 1])
    save(fig, target, "paired", handles)


def sync(source):
    """Require complete primary cells before writing tables, macros and both figures."""
    target = GEN
    target.mkdir(exist_ok=True, parents=True)
    a = pd.read_csv(source / "summary.csv").set_index(["scenario", "method"], verify_integrity=True)
    p = pd.read_csv(source / "paired.csv").set_index(
        ["scenario", "reference", "metric"], verify_integrity=True
    )
    cfg = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["config"]
    if (
        set(a.index) != set(pd.MultiIndex.from_product([list(LABELS), METHODS]))
        or set(a.R) != {cfg["replications"]}
        or set(p.index) != set(pd.MultiIndex.from_product([list(LABELS), ["CR", "RARR"], METRICS]))
    ):
        raise ValueError("Expected complete summary and paired results for all four scenarios.")
    diag = diagnostics(pd.read_csv(source / "replications.csv"), a, cfg["replications"])
    tables(target, a, p, diag)
    numbers(target, a, p, cfg, diag)
    with plt.rc_context(PRINT):
        tradeoff(target, a, diag)
        paired_plot(target, p)


def diagnostic_tables():
    """Export tables and mechanism plots from the saved diagnostic summaries."""

    def read(name):
        with (DIAG / name).open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    pairs = {
        (v["scenario"], v["reference"], v["metric"]): v
        for v in read("paired.csv")
        if v["part"] in ("D1", "D3")
    }
    summary = {
        (v["scenario"], v["method"]): v for v in read("summary.csv") if v["part"] in ("D2", "D5")
    }
    coaching = {"aligned": "Aligned", "shifted": "Reversed", "weak": "No text signal", "H0": "Null"}
    operational = {
        "K5_aligned": r"$K=5, n=40$ (Aligned)",
        "K5_H0": r"$K=5, n=40$ (Null)",
        "K10_aligned": r"$K=10, n=20$ (Aligned)",
        "K10_H0": r"$K=10, n=20$ (Null)",
        "het_H0": "Heterogeneous null",
        "mod_r05": r"Moderate ($\rho_\Delta=0.50$)",
        "trend": "Time trend",
    }

    def interval(sc, ref, metric):
        if sc == "H0" and metric in ("regret", "nia"):
            return "---"
        v = pairs[sc, ref, metric]
        digits = 1 if metric == "nia" else 4 if sc == "actg175" else 3
        diff, lo, hi = (f"{float(v[k]):+.{digits}f}" for k in ("difference", "lo", "hi"))
        return f"{diff} [{lo},{hi}]"

    ab_sim, ab_actg = [], []
    tails = {v["scenario"]: v for v in read("tails.csv")}
    tail_rows = []
    for sc, label in {**coaching, "actg175": "ACTG 175"}.items():
        v = tails[sc]
        mantissa, exponent = f"{float(v['minimum']):.1e}".split("e")
        minimum = r"$%s\times 10^{%d}$" % (mantissa, int(exponent))
        tail_rows.append(
            f"{label} & {float(v['pct_lt_0p1']):.1f} & {float(v['pct_lt_0p01']):.1f} & "
            f"{minimum} & {100 * float(v['top1_share']):.1f} & {100 * float(v['top5_share']):.1f}"
            + r" \\"
        )

        ab = ab_actg if sc == "actg175" else ab_sim
        if ab:
            ab.append(r"\addlinespace")
        refs = [("no_step3", "No screen"), ("no_llm", "Severity")]
        if sc == "actg175":
            refs = [("actg_no_step3", "No screen"), ("actg_cont_cd4", "Cont. CD4")]
        for i, (ref, title) in enumerate(refs):
            cells = [
                interval(sc, ref, m) for m in ("mse_aipw", "mse_standardized", "regret", "nia")
            ]
            ab.append(" & ".join([label if i == 0 else "", title, *cells]) + r" \\")

    ab = [*ab_sim, r"\addlinespace", *ab_actg]
    stress, neutral, stress_only = [], [], []
    panels = [
        (
            "Panel A: Neutral single-patient live forecasts (32 isolated calls)",
            coaching,
            ("CR", "RARR", "LLM-RARR"),
        ),
        (
            r"Panel B: Operational stress checks ($N=200$, LLM-RARR vs.\ CR)",
            operational,
            ("CR", "LLM-RARR"),
        ),
    ]
    for (title, settings, methods), rows in zip(panels, (neutral, stress_only)):
        if stress:
            stress.append(r"\addlinespace")
        stress.append(r"\multicolumn{11}{l}{\textit{" + title + r"}} \\")
        for i, (sc, label) in enumerate(settings.items()):
            if i and settings is coaching:
                rows.append(r"\addlinespace")
            for method in methods:
                v = summary[sc, method]
                cells = [label if method == "CR" else "", method]
                for key, digits in [
                    ("bias", 3),
                    ("rmse_aipw", 3),
                    ("p95_abs_err", 2),
                    ("max_abs_err", 2),
                    ("rmse_standardized", 3),
                    ("coverage", 1),
                    ("rejection", 1),
                    ("regret", 3),
                    ("nia", 1),
                ]:
                    scale = 100 if key in ("coverage", "rejection") else 1
                    cells.append(f"{scale * float(v[key]):.{digits}f}")
                rows.append(" & ".join(cells) + r" \\")
        stress.extend(rows)

    gen = GEN
    gen.mkdir(parents=True, exist_ok=True)
    for name, lines in [
        ("ablation", ab),
        ("stress", stress),
        ("ablation_sim", ab_sim),
        ("stress_only", stress_only),
        ("neutral", neutral),
        ("tails", tail_rows),
    ]:
        (gen / f"diag_{name}_rows.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

    diagnostic_figure(gen)
    zip_plot(gen)


def zip_plot(gen):
    """Morris et al. zip plots, zoomed after ranking all 3,000 intervals."""

    from scipy.stats import t

    source = PRIMARY
    columns = ["scenario", "method", "rep", "est", "tau", "se"]
    primary = pd.read_csv(source / "replications.csv", usecols=columns)
    extra = pd.read_csv(DIAG / "replications.csv", usecols=["part", *columns])
    het = extra.loc[(extra.part == "D5") & (extra.scenario == "het_H0"), columns]
    groups = pd.concat([primary, het]).groupby(["scenario", "method"])
    panels = [
        ("A1", "Aligned", "aligned", "CR"),
        ("A2", "Aligned", "aligned", "RARR"),
        ("A3", "Aligned", "aligned", "LLM-RARR"),
        ("B1", "Null", "H0", "RARR"),
        ("B2", "Null", "H0", "LLM-RARR"),
        ("B3", "Het. null", "het_H0", "LLM-RARR"),
    ]
    expected = len(primary.query("scenario == 'aligned' and method == 'CR'"))
    critical = t.ppf(0.975, 19)
    blue, orange, ink = "#3B7EA1", "#C85200", "#202932"
    nominal = dict(color=ink, lw=0.9, ls=(0, (4, 3)))
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.093, right=0.987, bottom=0.21, top=0.895, wspace=0.105, hspace=0.44)
    for ax, (code, label, scenario, method) in zip(axes.flat, panels):
        g = groups.get_group((scenario, method))
        n = len(g)
        if (
            n != expected
            or g.rep.nunique() != n
            or not (g.se > 0).all()
            or not np.isfinite(g[["est", "tau", "se"]]).all().all()
        ):
            raise ValueError(f"Expected {expected} distinct valid intervals for {code}")
        error = (g.est - g.tau).to_numpy()
        half = critical * g.se.to_numpy()
        score = np.abs(error / g.se.to_numpy())
        order = np.argsort(score, kind="stable")
        centile = 100 * (np.arange(n) + 0.5) / n
        covered = score[order] <= critical
        coverage = covered.mean()
        margin = 1.96 * np.sqrt(coverage * (1 - coverage) / n)
        ax.axhspan(
            100 * (coverage - margin), 100 * (coverage + margin), color=ink, alpha=0.13, lw=0
        )
        for status, color, alpha in [(True, blue, 0.65), (False, orange, 0.88)]:
            mask = (centile >= 80) & (covered == status)
            idx = order[mask]
            ax.hlines(
                centile[mask],
                error[idx] - half[idx],
                error[idx] + half[idx],
                color=color,
                alpha=alpha,
                lw=0.45,
            )
        ax.axvline(0, color=ink, lw=0.7, ls="--", zorder=3)
        ax.axhline(95, **nominal, zorder=3)
        # The right-edge bar identifies the miss region in grayscale.
        ax.plot(
            [1, 1],
            [100 * coverage, 100],
            transform=ax.get_yaxis_transform(),
            color=ink,
            lw=2,
            solid_capstyle="butt",
            clip_on=False,
            zorder=4,
        )
        ax.set(
            xlim=(-3.2, 3.2),
            ylim=(80, 100.5),
            xticks=[-3, -1.5, 0, 1.5, 3],
            yticks=[80, 85, 90, 95, 100],
        )
        ax.xaxis.set_major_formatter("{x:g}")
        ax.tick_params(labelsize=8.5, length=2, pad=3)
        for spine in ax.spines.values():
            spine.set(color="#79838B", linewidth=0.55)
        # Reserve a header for annotations so even clipped intervals remain visible.
        ax.text(
            0,
            1.21,
            f"{code}  {label}: {method}",
            transform=ax.transAxes,
            fontsize=9.5,
            weight="bold",
            color=ink,
            va="bottom",
        )
        badge = f"Cov {coverage:.1%}"
        if method == "RARR":
            badge += f"   max half-width {half.max():.1f}"
        ax.text(0, 1.045, badge, transform=ax.transAxes, fontsize=8, color="#394753", va="bottom")

    fig.supylabel("Fractional centile of |z| (top 20%, target → 95%)", x=0.009, y=0.55, fontsize=9)
    fig.supxlabel("Centered 95% AIPW confidence interval (CI − τ)", y=0.101, fontsize=9)
    handles = [
        Line2D([], [], lw=3, color=blue, alpha=0.65, label="Covers τ"),
        Line2D([], [], lw=3, color=orange, alpha=0.88, label="Misses \u03c4"),
        Line2D(
            [],
            [],
            ls="none",
            marker="|",
            color=ink,
            markeredgewidth=2,
            markersize=9,
            label="Non-covering span",
        ),
        Line2D([], [], **nominal, label="Nominal 95%"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    for ext in ("pdf", "png"):
        fig.savefig(gen / f"zip_coverage.{ext}", dpi=300)
    plt.close(fig)


def diagnostic_figure(gen):

    blue, slate, red = "#0072B2", "#4D5C6B", "#C85200"
    summary = pd.read_csv(DIAG / "summary.csv").set_index(["part", "scenario", "method"])
    pairs = (
        pd.read_csv(DIAG / "paired.csv")
        .query("metric == 'regret'")
        .set_index(["part", "scenario", "reference"], verify_integrity=True)
    )
    batch = pd.read_csv(DIAG / "batch_summary.csv").query("batch == 'overall'")
    tails = pd.read_csv(DIAG / "tails.csv").set_index("scenario")
    regimes = ["aligned", "shifted", "weak", "H0"]
    labels = ["Aligned", "Reversed", "No text signal", "Null"]
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#89949D",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.25))
    fig.subplots_adjust(left=0.13, right=0.973, top=0.86, bottom=0.13, wspace=0.46, hspace=0.82)
    a, b, c, d = axes.flat
    for ax, title in zip(
        axes.flat,
        [
            "A   Step 3 cuts early AIPW MSE",
            "B   Locked forecasts cut regret with signal",
            "C   RARR probability collapse",
            "D   Operational stress checks",
        ],
    ):
        ax.set_title(
            title,
            loc="center" if ax is b else "left",
            fontsize=8.5 if ax is b else 9,
            weight="bold",
            pad=29,
        )
        ax.tick_params(length=2)
        if ax in (a, b):
            ax.axvline(0, color=slate, ls="--", lw=0.9)
            ax.set_ylim(-0.55, 3.55)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)

    def note(ax, msg):
        ax.text(
            0.5,
            1.05,
            msg,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#164562",
            bbox=dict(fc="#EDF6FB", ec="none", pad=2),
        )

    quad = batch.query("metric == 'quad'")
    reduction = -quad.difference / quad.no_step3
    note(
        a,
        f"All four 95% MC intervals below zero\nQuadratic discrepancy down {reduction.min():.0%}–{reduction.max():.0%}",
    )
    a.set(
        xlim=(-0.55, 0.04),
        yticks=range(4),
        yticklabels=labels[::-1],
        xlabel="Early AIPW MSE diff., batches 2–5\n(← lower favors Step 3)",
    )
    mse = batch.query("metric == 'mse'").set_index("scenario")
    for y, sc in enumerate(reversed(regimes)):
        v = mse.loc[sc]
        a.errorbar(
            v.difference,
            y,
            xerr=[[v.difference - v.lo], [v.hi - v.difference]],
            fmt="D",
            color="#009E73",
            capsize=3,
            ms=5,
        )
        a.annotate(
            f"{v.difference:.2f}", (v.hi, y), (5, 0), textcoords="offset points", va="center"
        )

    b.set(
        xlim=(-0.38, 0.14),
        ylim=(-0.55, 2.55),
        yticks=range(3),
        yticklabels=labels[2::-1],
        xlabel="Mean regret diff., Full vs Severity\n(← lower favors LLM forecasts)",
    )
    note(b, "Trade-off: cuts regret with signal\n(+0.017 when text has no signal)")
    for y, sc in enumerate(regimes[2::-1]):
        v = pairs.loc["D1", sc, "no_llm"]
        b.errorbar(
            v.difference,
            y,
            xerr=[[v.difference - v.lo], [v.hi - v.difference]],
            fmt="D",
            color="#009E73",
            ms=5,
            capsize=3,
        )
        b.annotate(
            f"{v.difference:+.3f}",
            (v.hi, y),
            (6, 0),
            textcoords="offset points",
            va="center",
            color="#00664B",
        )

    data = tails.loc[regimes]
    for j, (key, color, threshold) in enumerate(
        [("pct_lt_0p1", "#F4B082", "0.10"), ("pct_lt_0p01", red, "0.01")]
    ):
        bars = c.bar(
            [i + (j - 0.5) * 0.38 for i in range(4)],
            data[key],
            width=0.36,
            color=color,
            label=rf"$\min(q_i,1-q_i)<{threshold}$",
        )
        for bar in bars:
            height = bar.get_height()
            center = bar.get_x() + bar.get_width() / 2
            c.annotate(
                f"{height:.1f}%",
                (center, height),
                (3 if j else 0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
    c.set(ylim=(0, 16), xlim=(-0.6, 3.6), ylabel="RARR collapsed probs (%)\n(↓ lower is better)")
    c.set_xticks(range(4), ["Aligned", "Reversed", "No text", "Null"], fontsize=7.5)
    c.legend(
        loc="upper center",
        frameon=False,
        fontsize=7,
        ncol=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    note(c, "LLM-RARR: 0% below 1/3 (weight ≤ 3; ideal = 0%)")

    # K=20 uses the primary forecasts, as do the two D5 batch-size checks.
    legacy = PRIMARY
    base = pd.read_csv(legacy / "summary.csv").set_index(["scenario", "method"])
    d.axvline(95, color=slate, ls="--", lw=0.9)
    d.set(
        xlim=(92.5, 97.8),
        ylim=(-1.05, 5.55),
        xlabel="AIPW coverage (%)  (→ 95% target)",
        xticks=[93, 94, 95, 96],
        yticks=range(6),
        yticklabels=[
            "Het. null",
            "Time trend",
            r"Mod. $\rho_\Delta = 0.50$",
            "K=20, n=10 (Null)",
            "K=10, n=20 (Null)",
            "K=5, n=40 (Null)",
        ],
    )
    d.text(
        97.1, 1.04, "Proposals (↓)", transform=d.get_xaxis_transform(), ha="center", fontsize=7.5
    )
    for y, sc in enumerate(["het_H0", "trend", "mod_r05", "H0", "K10_H0", "K5_H0"]):
        for method, dy, mark, color in [("CR", 0.18, "^", slate), ("LLM-RARR", -0.18, "o", blue)]:
            if sc == "H0":
                v = base.loc[sc, method]
                se = (v.coverage * (1 - v.coverage) / (v.R - 1)) ** 0.5
            else:
                v = summary.loc["D5", sc, method]
                se = v.coverage_mcse
            d.errorbar(
                100 * v.coverage,
                y + dy,
                xerr=196 * se,
                fmt=mark,
                color=color,
                capsize=1.8,
                ms=4,
                lw=1,
                label=method if y == 0 else None,
            )
        d.text(97.1, y, f"{v.tries:.2f}", ha="center", va="center", color=blue)
        if y == 0:
            d.text(
                100 * v.coverage,
                y - 0.63,
                f"{v.coverage:.1%}",
                ha="center",
                va="center",
                color=blue,
                bbox=dict(fc="white", ec="none", pad=0.1),
            )
    d.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1),
        frameon=False,
        ncol=2,
        fontsize=7.5,
        handletextpad=0.2,
        columnspacing=0.6,
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            gen / f"diagnostics.{ext}",
            dpi=300,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def diagnostic_macros(summary, pairs, batches, tails, info):
    """Encode diagnostic records as unique letter-only LaTeX commands."""
    import re

    digits = "Zero One Two Three Four Five Six Seven Eight Nine".split()

    def camel(s):
        return "".join(
            digits[int(x)] if x.isdigit() else x.capitalize()
            for x in re.findall("[A-Za-z]+|[0-9]", str(s))
        )

    commands = {}

    def export(prefix, record):
        prefix = "Diag" + "".join(map(camel, prefix))
        for key, value in record.items():
            if isinstance(value, str) or pd.isna(value):
                continue
            name = prefix + camel(key)
            assert name not in commands, name
            commands[name] = np.format_float_positional(
                float(value), precision=10, fractional=False, trim="-"
            )
        if "lo" in record:
            commands[prefix + "CI"] = r"\ensuremath{%.6f\,[%.6f,\,%.6f]}" % (
                record["difference"],
                record["lo"],
                record["hi"],
            )

    for r in summary.to_dict("records"):
        export([r["part"], r["scenario"], r["method"]], r)
    for r in pairs.to_dict("records"):
        export([r["part"], r["scenario"], "vs", r["reference"], r["metric"]], r)
    for r in batches.to_dict("records"):
        export(["batch", r["scenario"], r["metric"], r["batch"]], r)
    for r in tails.to_dict("records"):
        export(["tail", r["scenario"]], r)
    for sc, r in info.items():
        export(["forecast", sc], r)
    gen = GEN
    gen.mkdir(exist_ok=True, parents=True)

    def write(name, lines):
        (gen / f"diag_{name}.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

    write("numbers", [r"\newcommand{\%s}{%s}" % item for item in commands.items()])
    diagnostic_tables()


def latex(summary, paired, meta, rr):
    guided, actg, commands = [], [], []
    names = dict(
        aligned="LiveAligned",
        shifted="LiveReversed",
        weak="LiveWeak",
        H0="LiveNull",
        actg175="Actg",
    )
    methods = {"CR": "CR", "RARR": "RARR", "LLM-RARR": "LLMRARR"}

    def macro(key, value):
        commands.append(r"\newcommand{\%s}{%s}" % (key, value))

    def camel(key):
        return "".join(word.capitalize() for word in key.split("_")).replace("P95", "PNinetyFive")

    for sc, title in {**LABEL, ACTG: "Week-20 CD4"}.items():
        rows = actg if sc == ACTG else guided
        if rows:
            rows.append(r"\addlinespace")
        for m in METHODS:
            v = summary.loc[sc, m]
            cells = [
                title if m == "CR" else "",
                m,
                f"{v.bias:.3f}",
                f"{v.rmse_aipw:.3f}",
                f"{v.p95_abs_err:.2f}",
                f"{v.max_abs_err:.2f}",
                f"{v.rmse_standardized:.3f}",
                f"{100 * v.coverage:.1f}",
                f"{100 * v.rejection:.1f}",
                f"{v.regret:.3f}",
                f"{v.nia:.1f}",
            ]
            rows.append(" & ".join(cells) + r" \\")
            for key, val in v.items():
                if key not in ("R", "modse_definition") and pd.notna(val):
                    macro(names[sc] + methods[m] + camel(key), f"{val:.5f}")
    for panel, frame in [("A", summary.drop(ACTG, level=0)), ("B", summary.loc[ACTG])]:
        macro(f"AppPanel{panel}MaxCovMCSE", f"{100 * frame.coverage_mcse.max():.2f}")
        macro(f"AppPanel{panel}MaxRejMCSE", f"{100 * frame.rejection_mcse.max():.2f}")
        macro(f"AppPanel{panel}MaxRegretMCSE", f"{frame.regret_mcse.max():.4f}")
        macro(f"AppPanel{panel}MaxNiaMCSE", f"{frame.nia_mcse.max():.2f}")
    for (sc, ref, key), v in paired.iterrows():
        base = names[sc] + "Vs" + ref + camel(key)
        macro(base + "CI", r"\ensuremath{%.7f\;[%.7f,\,%.7f]}" % (v.difference, v.lo, v.hi))
        macro(base + "Mcse", f"{v.mcse:.6f}")
    for prefix in ("Live", "Actg"):
        macro(prefix + "Reps", str(summary.R.iloc[0]))
    for key in (
        "tau_actg",
        "cate_min",
        "cate_max",
        "favor0",
        "favor1",
        "sigma0",
        "sigma1",
        "r0",
        "r1",
        "r_delta",
        "n0",
        "n1",
    ):
        label = camel(key).replace("0", "Zero").replace("1", "One").replace("TauActg", "Tau")
        macro("Actg" + label, f"{meta[key]:.5f}" if not key.startswith("n") else str(meta[key]))
    macro("RrReps", str(int(rr.batches.iloc[0])))
    for key, val in rr.iloc[-1].items():
        if key != "batch":
            macro("Rr" + camel(key), f"{val:.5f}" if isinstance(val, float) else str(val))
    for key in ("mean_ratio", "reduction_pct", "mean_tries", "mean_active"):
        macro("RrMin" + camel(key), f"{rr[key].iloc[:-1].min():.4f}")
        macro("RrMax" + camel(key), f"{rr[key].iloc[:-1].max():.4f}")
    rows = [
        r"\multicolumn{11}{l}{\textit{Panel A: Clinical-guidance live-LLM sensitivity on digital coaching}} \\",
        *guided,
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel B: ACTG 175 clinical trial plasmode (Week-20 CD4, 100 cells/mm$^3$)}} \\",
        *actg,
    ]
    for file, lines in [
        ("app_rows", rows),
        ("app_numbers", commands),
        ("app_guided_rows", guided),
        ("app_actg_rows", actg),
    ]:
        (GEN / (file + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")


def figure(summary, paired, meta, raw):

    slate, red, blue = "#4D5C6B", "#C85200", "#0072B2"
    styles = [(slate, "^"), (red, "s"), (blue, "o")]
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#89949D",
            "axes.linewidth": 0.65,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.6))
    fig.subplots_adjust(left=0.092, right=0.974, top=0.928, bottom=0.195, wspace=0.39, hspace=0.64)
    a, b, c, d = axes.flat
    for ax, title in zip(
        axes.flat,
        [
            f"A   Live gpt-6.3-astra coaching ({summary.R.iloc[0]:,} trials)",
            "B   ACTG 175 forecast calibration",
            "C   ACTG 175 efficiency and welfare",
            "D   ACTG 175 paired differences",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", pad=8)
        ax.tick_params(length=3, pad=3)
    mu = np.array(meta["mu_actg"])
    limits = [min(mu.min(), raw.min()) - 0.2, max(mu.max(), raw.max()) + 0.2]
    b.plot(limits, limits, "--", color="0.55", lw=0.9)
    for i, (color, marker) in enumerate([("#7A5195", "v"), ("#009E73", "D")]):
        b.scatter(
            raw[:, i],
            mu[:, i],
            marker=marker,
            color=color,
            s=17,
            edgecolor="white",
            linewidth=0.35,
            label=["ZDV", "ZDV+ddI"][i] + rf"  $\rho_{i}={meta['r' + str(i)]:.2f}$",
        )
    b.set(
        xlim=limits,
        ylim=limits,
        xlabel="gpt-6.3-astra forecast (100 cells/mm³)",
        ylabel="Fitted mean (100 cells/mm³)",
    )
    b.text(0.63, 0.89, "Ideal (y = x)", transform=b.transAxes, ha="center", color=slate)
    b.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.1, borderpad=0)
    cr, ra, lm = (summary.loc[ACTG, m] for m in METHODS)
    for m, (color, marker), dx in zip(METHODS, styles, (-7, 7, 7)):
        v = summary.loc[ACTG, m]
        xy = (v.regret, v.rmse_standardized)
        c.plot(*xy, marker, color=color, ms=7, mec="white", mew=0.6)
        c.annotate(
            m,
            xy,
            (dx, 0),
            textcoords="offset points",
            color=color,
            va="center",
            ha="right" if dx < 0 else "left",
            weight="bold",
        )
    c.set(
        xlim=(0.17, 0.355),
        ylim=(0.159, 0.183),
        xlabel="Mean conditional regret (100 cells/mm³, ↓)",
        ylabel="Std. RMSE (100 cells/mm³, ↓)",
    )
    c.annotate(
        "Better",
        (0.06, 0.29),
        (0.18, 0.49),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=slate),
        color=slate,
    )
    folder = DIAG
    share = pd.read_csv(folder / "tails.csv").set_index("scenario").loc[ACTG, "top1_share"]
    c.text(
        0.98,
        0.97,
        f"Trade-off: RARR lowers regret, but\n"
        f"heavy AIPW tails (RMSE {ra.rmse_aipw:.3f}; {share:.0%} from 1 trial)\n"
        f"and lower power ({ra.rejection:.1%})",
        transform=c.transAxes,
        ha="right",
        va="top",
        color=red,
        fontsize=7.1,
    )
    c.text(
        0.5,
        0.055,
        f"LLM-RARR vs CR: −{1 - lm.regret / cr.regret:.1%} regret (≈ cont. CD4), −{cr.nia - lm.nia:.1f} NIA\n"
        f"AIPW RMSE {lm.rmse_aipw:.3f} (same as CR), Power {lm.rejection:.1%}",
        transform=c.transAxes,
        color=blue,
        ha="center",
        fontsize=7.1,
    )

    neutral = (
        pd.read_csv(folder / "summary.csv")
        .query("part == 'D2'")
        .set_index(["scenario", "method"], verify_integrity=True)
    )
    scenarios = ("aligned", "shifted")
    for i, sc in enumerate(scenarios * 2):
        metric = "regret" if i < 2 else "rmse_standardized"
        reference = "CR" if i < 2 else "RARR"
        for m, (color, marker), offset in zip(METHODS, styles, (-0.22, 0, 0.22)):
            xy = (i + offset, neutral.loc[(sc, m), metric])
            a.errorbar(
                *xy,
                yerr=1.96 * neutral.loc[(sc, m), metric + "_mcse"],
                fmt=marker,
                color=color,
                ms=5,
                mec="white",
                mew=0.5,
                capsize=2,
                elinewidth=0.85,
                barsabove=True,
                ecolor="#202932",
            )
            if m in (reference, "LLM-RARR"):
                above = m == reference
                a.annotate(
                    f"{xy[1]:.2f}",
                    xy,
                    (0, 5 if above else -5),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    va="bottom" if above else "top",
                )
    a.set_xticks(range(4), ["Aligned", "Reversed"] * 2)
    a.set(xlim=(-0.55, 3.55), ylim=(0.32, 1.52), ylabel="PHQ-9 points (↓ lower is better)")
    a.axvline(1.5, color="0.83", lw=0.7)
    for x, label in [(0.5, "Regret (↓)"), (2.5, "Std. RMSE (↓)")]:
        a.text(x, -0.19, label, transform=a.get_xaxis_transform(), ha="center")

    a.text(
        0.5,
        -0.31,
        "Neutral single-patient forecasts (\u00b11.96 MCSE)",
        transform=a.transAxes,
        ha="center",
        color="#44505A",
        fontsize=7,
    )

    def reduction(metric, ref):
        values = [
            1 - neutral.loc[(sc, "LLM-RARR"), metric] / neutral.loc[(sc, ref), metric]
            for sc in scenarios
        ]
        return f"−{min(values):.0%} to −{max(values):.0%}"

    guided = summary.xs("LLM-RARR", level="method").loc[list(scenarios)]
    a.text(
        0.5,
        0.79,
        f"LLM-RARR vs CR:\n{reduction('regret', 'CR')} regret",
        color=blue,
        ha="center",
        va="top",
        weight="bold",
    )
    a.text(
        0.5,
        0.57,
        f"Guided Astra: {guided.regret.iloc[0]:.2f} / {guided.regret.iloc[1]:.2f},\n"
        f"Std. RMSE {guided.rmse_standardized.iloc[0]:.2f} / {guided.rmse_standardized.iloc[1]:.2f}",
        color=blue,
        ha="center",
        va="top",
        fontsize=7,
    )
    a.text(
        2.5,
        1.46,
        f"{reduction('rmse_standardized', 'RARR')}\nStd. RMSE vs RARR",
        color=blue,
        ha="center",
        va="top",
        weight="bold",
    )
    d.set_axis_off()
    refs = [("CR", "#1B9E77", "D"), ("RARR", "#7570B3", "v")]
    for bottom, key, label, ticks in [
        (0.61, "mse_standardized", "Std. MSE", [-0.004, -0.002, 0, 0.002]),
        (0.12, "regret", "Regret", [-0.08, -0.04, 0, 0.04, 0.08]),
    ]:
        sub = d.inset_axes([0, bottom, 1, 0.28])
        sub.axvline(0, color="0.55", ls="--", lw=0.8)
        for y, (ref, color, mark) in zip([1, 0], refs):
            v = paired.loc[ACTG, ref, key]
            sub.errorbar(
                v.difference,
                y,
                xerr=[[v.difference - v.lo], [v.hi - v.difference]],
                fmt=mark,
                color=color,
                capsize=2.5,
                ms=4,
                lw=1,
            )
        sub.set(ylim=(-0.65, 1.65), yticks=[0.5], yticklabels=[label])
        sub.set_xticks(ticks)
        sub.tick_params(length=2, pad=2, labelsize=7)
        if key == "regret":
            sub.set_xlim(-0.088, 0.088)
        else:
            sub.margins(x=0.09)
    sub.set_xlabel("← Negative values favor LLM-RARR", labelpad=3)
    d.legend(
        handles=[
            Line2D([], [], marker=m, color=color, ls="none", ms=4, label="LLM-RARR \u2212 " + ref)
            for ref, color, m in refs
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        ncol=2,
        fontsize=7,
        handletextpad=0.25,
        borderaxespad=0,
    )
    handles = [Line2D([], [], marker=m, color=color, ls="none", ms=6) for color, m in styles]
    fig.legend(
        handles, METHODS, loc="lower center", ncol=3, frameon=False, handletextpad=0.2, fontsize=8
    )
    for ext in ["pdf", "png"]:
        fig.savefig(GEN / ("application." + ext), dpi=300)
    plt.close(fig)


def normalize_modse(summary, paired):
    """Earlier releases stored RMS separately and paired arithmetic mean SE."""
    if "rms_se" in summary:
        summary.rename(
            columns={"modse": "mean_se", "modse_mcse": "mean_se_mcse", "rms_se": "modse"},
            inplace=True,
        )
        paired.loc[paired.metric == "modse", "metric"] = "mean_se"
    if "modse_definition" in summary and not summary.modse_definition.eq("rms").all():
        raise ValueError("Unknown ModSE definition")


def application_assets():
    """Join archived application estimates and align scores to vignette order."""

    def load(kind, keys):
        frames = [
            pd.read_csv(APP / f"{stem}_{kind}.csv", float_precision="round_trip")
            for stem in ("live_coaching", ACTG)
        ]
        return pd.concat(frames).set_index(keys, verify_integrity=True)

    summary = load("summary", ["scenario", "method"])
    paired = load("paired", ["scenario", "reference", "metric"])
    meta = json.loads((APP / "actg175_metadata.json").read_text())
    # Align the archived forecasts to the vignette order used for the fitted means.
    frame = pd.read_csv(INPUTS / "actg175_vignettes.csv")
    scores = pd.read_csv(INPUTS / "actg175_llm_scores.csv")
    raw = (
        frame[["vid"]]
        .merge(scores, on="vid", validate="one_to_one")[["llm_m0", "llm_m1"]]
        .to_numpy(float)
    )
    rr = pd.read_csv(OUT / "batch_rr_3000.csv", float_precision="round_trip")
    normalize_modse(summary, paired)
    latex(summary, paired, meta, rr)
    figure(summary, paired, meta, raw / 100)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def write_tex(name, rows):
    (GEN / f"smmr_{name}.tex").write_text("\n".join(rows) + "\n", encoding="ascii")


def smmr_tables():
    pairs = read(OUT / "null12k_paired.csv").set_index("scenario", verify_integrity=True)
    for stem, scenarios, methods in [
        ("null12k", NULLS, ("CR", LLM)),
        ("rarr_sens", SC, (*CONFIG, LLM)),
    ]:
        data = read(OUT / f"{stem}_summary.csv").set_index(KEY, verify_integrity=True)
        tex = []
        for sc, label in scenarios.items():
            for m in methods:
                v = data.loc[sc, m]
                cells = [label if m == methods[0] else "", m]
                if stem == "null12k":
                    interval = "---"
                    if m != "CR":
                        interval = "$" + "{difference:+.2f} [{lo:+.2f}, {hi:+.2f}]$".format(
                            **pairs.loc[sc]
                        )
                    cells.extend(f"{v[k]:.4f}" for k in ("bias", "rmse_aipw", "empse", "modse"))
                    cells.extend(f"{100 * v[k]:.2f}" for k in ("coverage", "rejection"))
                    cells.append(interval)
                else:
                    if m in CONFIG:
                        lower, budget = CONFIG[m]
                        corridor = "[0.1,0.9]" if lower == 0.1 else "[1/3,2/3]"
                        title = {
                            "RARR": "Baseline RARR",
                            "rarr_matched_info": "RARR matched-$Z$",
                        }.get(m, "RARR")
                        cells[1] = f"{title} $" + corridor + f", B={budget}$"
                    for key, places in [
                        ("bias", 3),
                        ("rmse_aipw", 3),
                        ("p95_abs_err", 2),
                        ("max_abs_err", 2),
                        ("rmse_standardized", 3),
                        ("coverage", 1),
                        ("rejection", 1),
                        ("regret", 3),
                        ("nia", 1),
                        ("pct_lt_0p1", 2),
                        ("pct_lt_0p01", 2),
                        ("pct_lt_third", 2),
                    ]:
                        x = v[key] * (100 if key in ("coverage", "rejection") else 1)
                        cells.append(f"{x:.{places}f}")
                tex.append(" & ".join(cells) + r" \\")

        write_tex(stem + "_rows", tex)


def panel_numbers(summary):
    """MCSE maxima over all methods and scenarios displayed in each panel."""
    commands = {}

    def add(key, value):
        if key in commands or not key.isalpha():
            raise ValueError(key)
        commands[key] = value

    panels = dict(
        Neutral=summary[summary.part == "D2"],
        Stress=summary[summary.part == "D5"],
        Guided=read(APP / "live_coaching_summary.csv"),
        Actg=read(APP / "actg175_summary.csv"),
    )
    for panel, frame in panels.items():
        for field, key, places in [
            ("bias", "Bias", 4),
            ("rmse_aipw", "Aipw", 4),
            ("rmse_standardized", "Std", 4),
            ("coverage", "Cov", 2),
            ("rejection", "Rej", 2),
            ("regret", "Regret", 4),
            ("nia", "Nia", 2),
        ]:
            val = frame[field + "_mcse"].max() * (100 if key in ("Cov", "Rej") else 1)
            add(panel + "Max" + key + "MCSE", f"{val:.{places}f}")
    aliases = dict(
        zip(
            (*CONFIG, LLM, "CR"),
            ("Baseline", "Corridor", "Small", "CorridorSmall", "Matched", "Lm", "Cr"),
        )
    )
    labels = {**NULLS, "aligned": "Aligned", "weak": "Weak"}
    for stem in ("null12k_summary", "null12k_paired", "rarr_sens_summary"):
        path = OUT / f"{stem}.csv"
        if not path.exists():
            continue
        for record in read(path).to_dict("records"):
            prefix = (
                labels[record["scenario"]]
                + aliases[record["method"]]
                + ("Paired" if stem.endswith("paired") else "")
            )
            for field, x in record.items():
                if isinstance(x, str):
                    continue
                key = "".join(w.capitalize() for w in field.split("_"))
                key = key.replace("95", "NinetyFive").replace("0", "Zero").replace("1", "One")
                if field in ("coverage", "rejection", "rejection_mcse"):
                    x *= 100
                add(prefix + key, f"{x:.12g}")
    path = OUT / "batch_rr_3000.csv"
    if path.exists():
        rr = read(path).iloc[-1]
        add("Reduction", f"{rr.reduction_pct:.1f}")
        add("Tries", f"{rr.mean_tries:.2f}")
    write_tex("numbers", [r"\newcommand{\Smmr%s}{%s}" % item for item in commands.items()])


def checked_export(fig, fmt):
    """Audit the labels actually drawn by each backend in its native coordinates."""
    from matplotlib.text import Text

    boxes, axes = {}, {}
    draw = Text.draw
    buffer = BytesIO()

    def capture(label, renderer):
        draw(label, renderer)
        if label.get_visible() and label.get_text().strip():
            boxes[label] = Text.get_window_extent(label, renderer).frozen()
            axes[None] = fig.bbox.frozen()
            if label.axes is not None:
                axes[label.axes] = label.axes.bbox.frozen()

    with patch.object(Text, "draw", capture):
        fig.savefig(buffer, format=fmt, dpi=300)
    outside, collisions = [], []
    for t, b in boxes.items():
        ax = t.axes
        bounds = axes[ax] if ax is not None and t in ax.texts else axes[None]
        if not all(bounds.contains(*point) for point in b.get_points()):
            outside.append(t.get_text())
    for a, b in combinations(boxes, 2):
        if boxes[a].fully_overlaps(boxes[b]):
            collisions.append((a.get_text(), b.get_text()))
    if not boxes or outside or collisions:
        raise ValueError((fmt, outside, collisions))
    print(fmt, len(boxes), "labels, 0 overlaps, 0 clipped")
    return buffer.getvalue()


def trajectory_figure(df):
    from matplotlib.ticker import NullLocator

    data = df.set_index(KEY + ["batch"]).sort_index()

    def series(m, field, sc="aligned"):
        return data.loc[(sc, m), field].to_numpy()

    styles = {
        m: dict(
            color=color,
            marker=marker,
            ls=ls,
            lw=lw,
            zorder=z,
            ms=4,
            markevery=[0, *range(1, K, 2)],
            label=m,
        )
        for m, (ls, lw, z) in zip(METHODS, [("--", 1.6, 3), ("-.", 1.7, 4), ("-", 2.2, 5)])
        for color, marker in [STYLES[m]]
    }
    blue = styles[LLM]["color"]
    with plt.rc_context(PRINT):
        fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.2), sharex=True)
        fig.subplots_adjust(
            left=0.087, right=0.98, top=0.943, bottom=0.158, hspace=0.39, wspace=0.275
        )
        a, b, c, d = axs.flat
        titles = [
            "A   Cumulative regret: Aligned & Reversed",
            "B   Per-batch optimal-arm rate: Aligned",
            "C   Cumulative AIPW RMSE: Aligned",
            "D   Batch probability collapse (min p < 0.10)",
        ]
        labels = [
            "Cumulative regret\n↓ lower is better",
            "Optimal-arm assignment (%)\n↑ higher is better",
            "Cumulative AIPW RMSE\n↓ lower is better",
            "Assignments with min $p_i$ < 0.10 (%)\n↓ lower is better",
        ]
        for ax, title, ylabel in zip(axs.flat, titles, labels):
            ax.set_title(title, loc="left", fontsize=9.1, pad=8)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_xlim(0.45, 20.55)
            ax.tick_params(length=3, labelbottom=True)
            ax.spines[["left", "bottom"]].set_color("#87919A")
            ax.grid(axis="y")
        handles = []
        for m in METHODS:
            handles.extend(a.plot(BATCH, series(m, "cum_regret"), **styles[m]))
            rate = series(m, "batch_opt_rate")
            width = 1.96 * series(m, "batch_opt_rate_mcse")
            b.fill_between(
                BATCH, rate - width, rate + width, color=styles[m]["color"], alpha=0.12, lw=0
            )
            b.plot(BATCH, rate, **styles[m])
            c.plot(BATCH, series(m, "cum_aipw_rmse"), **styles[m])
        (rev,) = a.plot(
            BATCH,
            series(LLM, "cum_regret", "shifted"),
            color=blue,
            ls=":",
            lw=1.4,
            marker="o",
            markevery=(2, 2),
            ms=5,
            mfc="white",
            zorder=4.9,
            label="LLM-RARR (Reversed)",
        )
        a.set_ylim(0.97, 1.38)
        a.legend(handles=[rev], loc="center right", frameon=False, fontsize=8, handlelength=3)
        b.set_ylim(47, 65)
        b.set_yticks([50, 54, 58, 62])
        b.axhline(50, color="#50575D", ls="--", lw=0.9)
        b.text(20, 47.6, "Balanced 50%", ha="right", fontsize=7.6, color="#4D5C6B")
        rate = series(LLM, "batch_opt_rate")
        b.text(
            20,
            56.7,
            f"LLM-RARR   {rate[0]:.1f}% → {rate[-1]:.1f}%",
            ha="right",
            color=blue,
            fontsize=8.4,
            weight="bold",
        )
        b.text(20, 55, "Bands show ±1.96 MCSE", ha="right", fontsize=7.6)
        c.set_yscale("log")
        c.set_ylim(0.4, 2.45)
        ticks = [0.45, 0.6, 0.8, 1, 1.5, 2]
        c.set_yticks(ticks, [str(t) for t in ticks])
        c.yaxis.set_minor_locator(NullLocator())
        c.text(0.97, 0.9, "Log scale", transform=c.transAxes, ha="right", fontsize=8)
        collapse = "batch_collapse_010"
        d.plot(
            BATCH,
            series("RARR", collapse),
            **(styles["RARR"] | dict(ls="-", label="RARR (Aligned)")),
        )
        d.plot(
            BATCH,
            series("RARR", collapse, "weak"),
            color="#E69F00",
            ls="--",
            lw=1.7,
            marker="d",
            ms=4,
            markevery=styles[LLM]["markevery"],
            label="RARR (No text signal)",
        )
        d.plot(BATCH, series(LLM, collapse), **(styles[LLM] | dict(label="_nolegend_")))
        d.set_ylim(-1, 23)
        d.set_yticks([0, 5, 10, 15, 20])
        d.legend(loc="upper center", frameon=False, ncol=2, fontsize=7.4, columnspacing=1)
        d.text(
            20,
            1.4,
            "LLM-RARR: 0% below 1/3 at every batch",
            color=blue,
            ha="right",
            fontsize=7.8,
            weight="bold",
        )
        fig.supxlabel("Batch $k$ (cumulative $N = 10k$)", y=0.078, fontsize=9.5)
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, handlelength=3)
        outputs = {"trajectories." + fmt: checked_export(fig, fmt) for fmt in ("pdf", "png")}
        plt.close(fig)
        return outputs


def trajectory_assets(df):
    primary = read(PRIMARY / "summary.csv").set_index(KEY)
    end = df[df.batch == K].set_index(KEY, verify_integrity=True)
    if len(end) != 9 or len(df) != 9 * K or df.duplicated(KEY + ["batch"]).any():
        raise ValueError("Incomplete trajectory grid")
    np.testing.assert_allclose(
        end[["R", "cum_regret", "cum_nia", "cum_aipw_rmse"]].to_numpy(),
        primary.loc[end.index, ["R", "regret", "nia", "rmse_aipw"]].to_numpy(),
        atol=1e-10,
        rtol=0,
    )
    outputs = trajectory_figure(df)
    lines = [
        "% Generated by build_paper_assets.py. Optimal-arm and collapse rates are percentages."
    ]
    batches = {2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}
    for row in df.itertuples():
        if row.batch in batches:
            tag = TAGS[row.scenario] + DESIGNS[row.method] + batches[row.batch]
            for metric, value in [
                ("Regret", f"{row.cum_regret:.3f}"),
                ("Opt", f"{row.batch_opt_rate:.2f}"),
                ("Rmse", f"{row.cum_aipw_rmse:.3f}"),
                ("Collapse", f"{row.batch_collapse_010:.2f}"),
            ]:
                lines.append(r"\newcommand{\traj" + tag + metric + "}{" + value + "}")
    outputs["traj_numbers.tex"] = ("\n".join(lines) + "\n").encode()

    for name, content in outputs.items():
        (GEN / name).write_bytes(content)


def main(root=ROOT):
    """Regenerate each figure in an isolated style context to preserve print settings."""
    global GEN, PRIMARY, DIAG, APP, OUT
    GEN = root / "paper/generated"
    PRIMARY, DIAG, APP = (root / "results" / k for k in ("primary", "diagnostics", "application"))
    OUT = root / "runs/smmr_checks"
    sync(PRIMARY)

    def read(name):
        return pd.read_csv(DIAG / (name + ".csv"), float_precision="round_trip")

    with plt.rc_context():
        summary, paired = read("summary"), read("paired")
        normalize_modse(summary, paired)
        diagnostic_macros(
            summary,
            paired,
            read("batch_summary"),
            read("tails"),
            json.loads((DIAG / "correlations.json").read_text()),
        )
    with plt.rc_context():
        application_assets()
    smmr_tables()
    panel_numbers(read("summary"))
    trajectory_assets(pd.read_csv(OUT / "batch_trajectories.csv", float_precision="round_trip"))
    print("Generated manuscript assets in", GEN)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    main(parser.parse_args().output_dir.resolve())
