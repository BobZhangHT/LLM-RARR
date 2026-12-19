"""Render all manuscript tables, macros and figures offline from archived estimates."""

import csv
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
CONTRASTS = (('CR', '#4D5C6B', '^', .21), ('RARR', '#C85200', 's', -.21))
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
    """Format a signed estimate and its pointwise Monte Carlo interval."""
    return f"{d.difference:+.{digits}f}{space}[{d.lo:+.{digits}f}, {d.hi:+.{digits}f}]"


def diagnostics(frame, a, R):
    """Compute precision, error quantiles and MC uncertainty from primary trial rows."""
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
    """Format primary and paired rows in manuscript order."""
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
    """Export primary estimates and uncertainty with stable LaTeX command names."""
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
        macros["MaxError" if not suffix else "MaxErr" + code] = f"{a.loc[sc, 'RARR'].max_abs_err:.2f}"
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
    macros.update(
        MaxStdBias=f"{diag.std_bias.abs().max():.4f}",
        MaxCovMCSE=f"{100 * diag.cov_mcse.max():.2f}",
        MaxPowMCSE=f"{100 * a.loc[alternatives, 'rejection_mcse'].max():.2f}",
        MaxRegretMCSE=f"{a.regret_mcse.max():.4f}",
        MaxNiaMCSE=f"{diag.nia_mcse.max():.2f}",
    )
    tex = "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in macros.items())
    (target / "numbers.tex").write_text(tex, encoding="utf-8")


def save(fig, target, name, handles):
    """Save the vector and raster versions with the same legend extent."""
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, borderaxespad=0.2)
    try:
        fig.savefig(target / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(target / f"{name}.png", dpi=300)
    finally:
        plt.close(fig)


def method_style(m, opened=False):
    """Return the marker and color for a design, optionally with an open center."""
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
    """Plot precision against welfare, retaining the two null comparisons."""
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
        ax.text(0.03, 0.63, "Filled   Aligned\nOpen   Reversed", transform=ax.transAxes, fontsize=7.6)
        offsets = {"CR": (-8, 4), "RARR": (10, 2), "LLM-RARR": (8, 1)}
    else:
        ax.set_title("B  No incremental text signal", pad=9)
        ax.set(xlim=(0.285, 0.455), ylim=(0.351, 0.435), xticks=[0.30, 0.35, 0.40, 0.45])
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
                bbox=(dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.85)
                              if informative and m == 'LLM-RARR' else
                              dict(facecolor='white', edgecolor='none', pad=.6)),
            )
    if not informative:
        ra, lm = (a.loc["weak", m] for m in ("RARR", "LLM-RARR"))
        ax.text(
            0.96,
            0.96,
            f"RARR AIPW RMSE {ra.rmse_aipw:.2f}\nMax |Err| {ra.max_abs_err:.1f}, Cov {ra.coverage:.1%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#933B00",
        )
        ax.text(
            0.84,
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
        (0.15, 0.095),
        xycoords="axes fraction",
        fontsize=8.5,
        color="#56616B",
        arrowprops=dict(arrowstyle="->", color="#56616B", lw=0.9),
    )


def tradeoff(target, a, diag):
    """Render the primary operating characteristics in the publication layout."""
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
    """Compare accepted quadratic ratios with the unscreened expectation of one."""
    ax.set_title("D  Step-3 within-batch quadratic\ndiscrepancy ratio", pad=8)
    diag_path = APP / "batch_rr_diagnostics.csv"
    if not diag_path.exists():
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            "Batch diagnostics unavailable",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#56616B",
        )
        return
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
    ax.text(11, 1.035, "Unscreened independent draws (1.0)", fontsize=8, ha="center", color="#56616B")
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
    """Show paired differences and pointwise intervals relative to zero."""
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
            ax.set_xlim(right=0.38)
            ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
            ax.xaxis.set_major_formatter("{x:.2f}")
        if metric == "nia":
            ax.set_xlim(-25, 28)
        ax.set_yticks(range(4), list(reversed(LABELS.values())))
        ax.set_ylim(-0.48, 3.48)
        ax.tick_params(length=0, pad=4)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x")
    discrepancy_panel(axes[1, 1])
    save(fig, target, "paired", handles)


def sync(source):
    """Require complete primary cells before writing tables, macros and both figures."""
    target = ROOT / "paper" / "generated"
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
        "mod_r05": r"Moderate ($r_\Delta=0.50$)",
        "trend": "Time trend",
    }

    def interval(sc, ref, metric):
        if sc == "H0" and metric in ("regret", "nia"):
            return "---"
        v = pairs[sc, ref, metric]
        digits = 1 if metric == "nia" else 4 if sc == "actg175" else 3
        diff, lo, hi = (f"{float(v[k]):+.{digits}f}" for k in ("difference", "lo", "hi"))
        return f"{diff} [{lo},{hi}]"

    ab = []
    for sc, label in {**coaching, "actg175": "ACTG 175"}.items():
        if ab:
            ab.append(r"\addlinespace")
        refs = [("no_step3", "No screen"), ("no_llm", "Severity")]
        if sc == "actg175":
            refs = [("actg_no_step3", "No screen"), ("actg_cont_cd4", "Cont. CD4")]
        for i, (ref, title) in enumerate(refs):
            cells = [interval(sc, ref, m) for m in ("mse_aipw", "mse_standardized", "regret", "nia")]
            ab.append(" & ".join([label if i == 0 else "", title, *cells]) + r" \\")

    stress = []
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
    for title, settings, methods in panels:
        if stress:
            stress.append(r"\addlinespace")
        stress.append(r"\multicolumn{11}{l}{\textit{" + title + r"}} \\")
        for i, (sc, label) in enumerate(settings.items()):
            if i and settings is coaching:
                stress.append(r"\addlinespace")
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
                stress.append(" & ".join(cells) + r" \\")

    gen = ROOT / "paper/generated"
    gen.mkdir(parents=True, exist_ok=True)
    for name, lines in [("ablation", ab), ("stress", stress)]:
        (gen / f"diag_{name}_rows.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

    diagnostic_figure(gen)


def diagnostic_figure(gen):
    """Plot mechanism contrasts, early losses, tail risk and stress checks."""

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
            "B   Forecasts cut regret with signal",
            "C   RARR probability collapse",
            "D   Operational stress checks",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=29)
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
        a.annotate(f"{v.difference:.2f}", (v.hi, y), (5, 0), textcoords="offset points", va="center")

    live = pd.read_csv(APP / "actg175_paired.csv")
    actg_cr = live.query(
        "scenario == 'actg175' and reference == 'CR' and metric == 'regret'"
    ).set_index("scenario", verify_integrity=True).loc["actg175"]
    b.set(
        xlim=(-0.36, 0.14),
        yticks=range(4),
        yticklabels=["ACTG 175\n(100 CD4)", "No text", "Reversed", "Aligned"],
        xlabel="Mean regret difference (← lower favors LLM)",
    )
    for y, sc in enumerate(["actg175", "weak", "shifted", "aligned"]):
        if sc == "actg175":
            full = pairs.loc[("D3", sc, "actg_cont_cd4")]
            vs_cr = actg_cr
        else:
            full = pairs.loc[("D1", sc, "no_llm")]
            vs_cr = pairs.loc[("D2", sc, "CR")]
        for row, dy, mark, color, label in [
            (full, 0.20, "D", "#009E73", "Full vs severity or cont. CD4"),
            (vs_cr, -0.20, "v", "#7A5195", "Live gpt-6.3-astra vs CR"),
        ]:
            x, lo, hi = row.difference, row.lo, row.hi
            b.errorbar(
                x, y + dy, xerr=[[max(0.0, x - lo)], [max(0.0, hi - x)]],
                fmt=mark, color=color, ms=5, capsize=2, lw=1.1, label=label if y == 0 else None,
            )
            left = -0.13 < x < -0.0005
            b.annotate(
                f"{x:+.3f}" if abs(x) >= 0.0005 else "0.000",
                (lo if left else hi, y + dy),
                (-7 if left else 7, 0),
                ha="right" if left else "left",
                textcoords="offset points",
                va="center",
                color=color,
            )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        fontsize=7.5,
        borderaxespad=0,
        handletextpad=0.2,
        labelspacing=0.25,
    )

    data = tails.loc[regimes + ["actg175"]]
    for j, (key, color, threshold) in enumerate(
        [("pct_lt_0p1", "#F4B082", "0.10"), ("pct_lt_0p01", red, "0.01")]
    ):
        bars = c.bar(
            [i + (j - 0.5) * 0.38 for i in range(5)],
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
                (5.5 if j else 0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
    c.set(ylim=(0, 22), xlim=(-0.62, 4.64), ylabel="RARR collapsed probs (%)\n(↓ lower is better)")
    c.set_xticks(
        range(5),
        ["Aligned", "Reversed", "No text", "Null", "ACTG 175"],
        rotation=38,
        ha="right",
        fontsize=7.5,
    )
    c.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.2, labelspacing=0.2)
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
            r"Mod. $r_\Delta = 0.50$",
            "K=20, n=10 (Null)",
            "K=10, n=20 (Null)",
            "K=5, n=40 (Null)",
        ],
    )
    d.text(97.1, 1.04, "Proposals (↓)", transform=d.get_xaxis_transform(), ha="center", fontsize=7.5)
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
    """Export guided coaching, ACTG and active-set statistics at publication precision."""
    rows, commands = [], []
    names = dict(
        aligned="LiveAligned", shifted="LiveReversed", weak="LiveWeak", H0="LiveNull", actg175="Actg"
    )
    methods = {"CR": "CR", "RARR": "RARR", "LLM-RARR": "LLMRARR"}

    def macro(key, value):
        commands.append(r"\newcommand{\%s}{%s}" % (key, value))

    def camel(key):
        return "".join(word.capitalize() for word in key.split("_")).replace("P95", "PNinetyFive")

    for sc, title in {**LABEL, ACTG: "Week-20 CD4"}.items():
        if sc == "aligned":
            rows.append(
                r"\multicolumn{11}{l}{\textit{Panel A: Clinical-guidance live-LLM sensitivity on digital coaching}} \\"
            )
        elif sc == ACTG:
            rows.extend(
                [
                    r"\midrule",
                    r"\multicolumn{11}{l}{\textit{Panel B: ACTG 175 clinical trial plasmode (Week-20 CD4, 100 cells/mm$^3$)}} \\",
                ]
            )
        else:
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
                if key != "R" and pd.notna(val):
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
        macro(prefix + "Reps", str(meta["R"]))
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
    macro("RrReps", "400")
    for key, val in rr.iloc[-1].items():
        if key != "batch":
            macro("Rr" + camel(key), f"{val:.5f}" if isinstance(val, float) else str(val))
    for key in ("mean_ratio", "reduction_pct", "mean_tries", "mean_active"):
        macro("RrMin" + camel(key), f"{rr[key].iloc[:-1].min():.4f}")
        macro("RrMax" + camel(key), f"{rr[key].iloc[:-1].max():.4f}")
    for file, lines in [("app_rows", rows), ("app_numbers", commands)]:
        (GEN / (file + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")


def figure(summary, paired, meta, raw):
    """Plot vignette calibration, ACTG performance and live coaching comparisons."""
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
            "A   ACTG 175 forecast calibration",
            "B   ACTG 175 efficiency and welfare",
            "C   Live gpt-6.3-astra coaching (3,000 trials)",
            "D   ACTG 175 paired differences",
        ],
    ):
        ax.set_title(title, loc="left", weight="bold", pad=8)
        ax.tick_params(length=3, pad=3)
    mu = np.array(meta["mu_actg"])
    limits = [min(mu.min(), raw.min()) - 0.2, max(mu.max(), raw.max()) + 0.2]
    a.plot(limits, limits, "--", color="0.55", lw=0.9)
    for i, (color, marker) in enumerate([('#7A5195','v'),('#009E73','D')]):
        a.scatter(
            raw[:, i],
            mu[:, i],
            marker=marker,
            color=color,
            s=17,
            edgecolor="white",
            linewidth=0.35,
            label=["ZDV", "ZDV+ddI"][i] + rf"  $r_{i}={meta['r' + str(i)]:.2f}$",
        )
    a.set(
        xlim=limits,
        ylim=limits,
        xlabel="gpt-6.3-astra forecast (100 cells/mm³)",
        ylabel="Fitted mean (100 cells/mm³)",
    )
    a.text(0.63, 0.89, "Ideal (y = x)", transform=a.transAxes, ha="center", color=slate)
    a.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.1, borderpad=0)
    cr, ra, lm = (summary.loc[ACTG, m] for m in METHODS)
    for m, (color, marker), dx in zip(METHODS, styles, (-7, 7, 7)):
        v = summary.loc[ACTG, m]
        xy = (v.regret, v.rmse_standardized)
        b.plot(*xy, marker, color=color, ms=7, mec='white', mew=.6)
        b.annotate(m, xy, (dx, 0), textcoords='offset points', color=color,
                   va='center', ha='right' if dx < 0 else 'left', weight='bold')
    b.set(xlim=(.17,.355), ylim=(.159,.180),
          xlabel='Mean conditional regret (100 cells/mm³, ↓)', ylabel='Std. RMSE (100 cells/mm³, ↓)')
    b.annotate('Better', (.06,.29), (.18,.49), xycoords='axes fraction',
               arrowprops=dict(arrowstyle='->', color=slate), color=slate)
    folder = DIAG
    share = pd.read_csv(folder/'tails.csv').set_index('scenario').loc[ACTG,'top1_share']
    b.text(.98,.97,f'RARR AIPW RMSE {ra.rmse_aipw:.3f} ({ra.rmse_aipw/cr.rmse_aipw:.1f}×), Power {ra.rejection:.1%}\n'
           f'({share:.0%} of squared error from 1 trial)', transform=b.transAxes,
           ha='right', va='top', color=red, fontsize=7.4)
    b.text(.5,.055,f'LLM-RARR vs CR: −{1-lm.regret/cr.regret:.1%} regret (≈ cont. CD4), −{cr.nia-lm.nia:.1f} NIA\n'
           f'AIPW RMSE {lm.rmse_aipw:.3f} (same as CR), Power {lm.rejection:.1%}',
           transform=b.transAxes, color=blue, ha='center', fontsize=7.1)

    neutral = pd.read_csv(folder/'summary.csv').query("part == 'D2'").set_index(
        ['scenario','method'], verify_integrity=True)
    scenarios = ('aligned','shifted')
    for i, sc in enumerate(scenarios * 2):
        metric = 'regret' if i < 2 else 'rmse_aipw'
        reference = 'CR' if i < 2 else 'RARR'
        for m, (color, marker), offset in zip(METHODS, styles, (-.22, 0, .22)):
            xy = (i + offset, neutral.loc[(sc, m), metric])
            c.plot(*xy, marker, color=color, ms=6, mec='white', mew=.6)
            if m in (reference, 'LLM-RARR'):
                above = m == reference
                c.annotate(f'{xy[1]:.2f}', xy, (0, 5 if above else -5),
                           textcoords='offset points', ha='center', color=color,
                           va='bottom' if above else 'top')
    c.set_xticks(range(4), ['Aligned','Reversed']*2)
    c.set(xlim=(-.55,3.55), ylim=(.32,1.52), ylabel='PHQ-9 points (↓ lower is better)')
    c.axvline(1.5, color='0.83', lw=.7)
    for x, label in [(.5,'Regret (↓)'), (2.5,'AIPW RMSE (↓)')]:
        c.text(x,-.19,label,transform=c.get_xaxis_transform(),ha='center')

    c.text(.5, -.31, 'Markers show neutral 1-patient forecasts',
           transform=c.transAxes, ha='center', color='#44505A', fontsize=7)

    def reduction(metric, ref):
        values = [1 - neutral.loc[(sc,'LLM-RARR'),metric] / neutral.loc[(sc,ref),metric]
                  for sc in scenarios]
        return f'−{min(values):.0%} to −{max(values):.0%}'

    guided = summary.xs('LLM-RARR', level='method').loc[list(scenarios)]
    c.text(.5,.79,f"LLM-RARR vs CR:\n{reduction('regret','CR')} regret",
           color=blue, ha='center', va='top', weight='bold')
    c.text(.5,.57,f'Guided Astra: {guided.regret.iloc[0]:.2f} / {guided.regret.iloc[1]:.2f},\n'
           f'RMSE {guided.rmse_aipw.iloc[0]:.2f} / {guided.rmse_aipw.iloc[1]:.2f}',
           color=blue, ha='center', va='top', fontsize=7)
    c.text(2.5,1.46,f"{reduction('rmse_aipw','RARR')}\nAIPW RMSE vs RARR",
           color=blue, ha='center', va='top', weight='bold')
    d.set_axis_off()
    refs = [('CR', slate, '^'), ('RARR', red, 's')]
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
        if key == 'regret':
            sub.set_xlim(-.088, .088)
        else:
            sub.margins(x=.09)
    sub.set_xlabel("← Negative values favor LLM-RARR", labelpad=3)
    d.legend(
        handles=[
            Line2D([], [], marker=m, color=color, ls="none", ms=4, label="vs. " + ref)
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
        fig.savefig(
            GEN / ("application." + ext),
            dpi=300,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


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
    rr = pd.read_csv(APP / "batch_rr_diagnostics.csv", float_precision="round_trip")
    latex(summary, paired, meta, rr)
    figure(summary, paired, meta, raw / 100)


def main():
    """Regenerate each figure in an isolated style context to preserve print settings."""
    sync(PRIMARY)

    def read(name):
        return pd.read_csv(DIAG / (name + ".csv"), float_precision="round_trip")

    with plt.rc_context():
        diagnostic_macros(
            read("summary"),
            read("paired"),
            read("batch_summary"),
            read("tails"),
            json.loads((DIAG / "correlations.json").read_text()),
        )
    with plt.rc_context():
        application_assets()
    print("Generated manuscript assets in", GEN)


if __name__ == "__main__":
    main()
