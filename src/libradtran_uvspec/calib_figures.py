"""Figures for the frequentist estimation (outputs/calib/figures/), in the team style.

Team style (Michael, 2026-11-30): plotting.plotParams() rcParams, figsize (9, 7),
no titles (axis labels and legends carry the information).

    python -m libradtran_uvspec.calib_figures

Inputs: outputs/calib/day_nominal.parquet, frequentist/<case>.json, frequentist/transfer.json,
heldout/*.npz. A figure is skipped when its inputs are missing.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import calib_frequentist as cf  # noqa: E402
from . import calib_surrogate as cs  # noqa: E402
from .plotting import plotParams  # noqa: E402

FIG = cs.OUT / "figures"
SIZE = (9, 7)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
UNITS = "(W m$^{-2}$)"
# Colour = which QoIs enter the fit (fixed order, validated with the dataviz palette checker).
QSET_COLOR = {"DNI": "#257de0", "DHI": "#f47230", "DNI+DHI": "#00b894"}
# Residual and band figures: one colour per case (slots 1, 5, 2, 3 of the same palette).
CASE_COLOR = {"dni": "#257de0", "dni_c": "#ee7fac", "dhi": "#f47230", "joint": "#00b894",
              "joint_c": "#008a17", "joint_wide": "#f2a600", "dhi_gfix": "#f47230", "joint_gfix": "#00b894",
              "dhi_aer": "#f47230", "joint_aer": "#00b894"}
CASE_LABEL = {"dni": "DNI only", "dni_c": "DNI only, with c$_{DNI}$", "dhi": "DHI only",
              "dhi_gfix": "DHI only, g fixed", "joint": "DNI + DHI", "joint_gfix": "DNI + DHI, g fixed",
              "joint_wide": "DNI + DHI, SSA from 0.5", "joint_c": "DNI + DHI, with c$_{DNI}$",
              "dhi_aer": "DHI only, AERONET SSA, g", "joint_aer": "DNI + DHI, AERONET SSA, g"}
AERONET_FILL = "#d9d9d9"


def _fig():
    fig, ax = plt.subplots(figsize=SIZE)
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


def _hours(idx):
    idx = pd.DatetimeIndex(idx)
    return idx.hour + idx.minute / 60


def _load(name):
    path = cf.OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _qset(R):
    return "+".join(R["qois"])


def fig_nominal():
    """Model at AERONET inputs (k = 1, SSA 0.93, g 0.72) vs BSRN over 2020-07-31."""
    path = cs.OUT / "day_nominal.parquet"
    if not path.exists():
        return
    d = pd.read_parquet(path)
    h = _hours(d.index)
    for q in ("DNI", "DHI"):
        fig, ax = _fig()
        ax.plot(h, d[f"{q.lower()}_obs"], "o", color=INK, ms=7, label="BSRN measured")
        ax.plot(h, d[q], "-", color=INK2, label="Model, AERONET inputs")
        ax.set_xlabel("Time, 2020-07-31 (UTC, h)")
        ax.set_ylabel(f"{q} {UNITS}")
        ax.legend(frameon=False)
        _save(fig, f"f1_{q.lower()}_nominal.png")


def fig_estimates():
    """Point estimates and 95% confidence intervals of each parameter, one row per case.

    A parameter that ends on a bound has no asymptotic interval: open marker, no bar.
    """
    rows = [(c, _load(c)) for c in cf.CASES]
    rows = [(c, R) for c, R in rows if R is not None]
    if not rows:
        return
    params = ["k", "ssa", "g", "c_dni"]
    ref = {"k": (1.0, "AERONET"), "ssa": (0.93, "Team value"), "g": (0.72, "Team value"), "c_dni": (1.0, "No scaling")}
    try:
        aer = cs.aeronet_l15()
    except (OSError, ValueError):
        aer = None
    fig, axes = plt.subplots(1, 4, figsize=SIZE, sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, p in zip(axes, params):
        ax.grid(True, axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        if aer is not None and p in aer:
            ax.axvspan(aer[p]["min"], aer[p]["max"], color=AERONET_FILL, lw=0, zorder=0)
        ax.axvline(ref[p][0], color=INK2, ls="--", lw=1.5)
        for y, (c, R) in zip(ypos, rows):
            if R.get("fixed") and p in ("ssa", "g"):
                ax.plot(R["theta_hat"][cs.NAMES.index(p)], y, "D", color=INK2, ms=7)
            if p not in R["estimate"]:
                continue
            j = R["estimate"].index(p)
            th = R["theta_hat"][cs.NAMES.index(p)]
            col = QSET_COLOR[_qset(R)]
            if R["at_bound"][j]:
                ax.plot(th, y, "o", mfc="white", mec=col, mew=2, ms=9)
            else:
                lo, hi = R["ci"][j]
                ax.errorbar(th, y, xerr=[[th - lo], [hi - th]], fmt="o", color=col, ms=8, capsize=4, lw=2)
        ax.set_xlabel({"k": "k", "ssa": "SSA", "g": "g", "c_dni": "c$_{DNI}$"}[p])
        ax.tick_params(axis="x", labelsize=13)
        ax.minorticks_off()
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([CASE_LABEL[c] for c, _ in rows], fontsize=13)
    handles = [plt.Line2D([], [], color=v, marker="o", ls="", ms=8, label=f"fit to {k.replace('+', ' + ')}")
               for k, v in QSET_COLOR.items()]
    handles.append(plt.Line2D([], [], color=INK2, marker="o", mfc="white", ls="", ms=8, label="on a bound (no CI)"))
    handles.append(plt.Line2D([], [], color=INK2, ls="--", label="Reference value"))
    if aer is not None:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=AERONET_FILL, label="AERONET L1.5 range, 07-31"))
    if any(R.get("fixed") for _, R in rows):
        handles.append(plt.Line2D([], [], color=INK2, marker="D", ls="", ms=7, label="fixed at AERONET"))
    handles.append(plt.Line2D([], [], ls="", label="DNI + DHI intervals: approximate"))
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    _save(fig, "fq_estimates.png")


def fig_k_conflict(cases=("dni", "dhi_aer", "joint_aer")):
    """k from DNI alone, DHI alone and both, with SSA and g at the AERONET values.

    DNI does not depend on SSA or g (direct beam), so the DNI-only case needs no fixing.
    """
    rows = [(c, _load(c)) for c in cases]
    rows = [(c, R) for c, R in rows if R is not None]
    if len(rows) < 2:
        return
    fig, ax = _fig()
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, lw=1)
    ax.axvline(1.0, color=INK2, ls="--", lw=1.5, label="k = 1: AERONET AOD as measured")
    ypos = np.arange(len(rows))[::-1]
    labels = []
    for y, (c, R) in zip(ypos, rows):
        j = R["estimate"].index("k")
        th = R["theta_hat"][cs.NAMES.index("k")]
        lo, hi = R["ci"][j]
        ax.errorbar(th, y, xerr=[[th - lo], [hi - th]], fmt="o", color=QSET_COLOR[_qset(R)], ms=10, capsize=6, lw=2.5)
        sig = ", ".join(f"$\\sigma_{{{q}}}$ = {s:.1f}" for q, s in zip(R["qois"], R["sigma"]))
        labels.append(f"{' + '.join(R['qois'])}\n{sig} W m$^{{-2}}$")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_ylim(ypos.min() - 0.6, ypos.max() + 0.6)
    ax.minorticks_off()
    ax.set_xlabel("AOD scale factor k (95% CI)")
    handles = [plt.Line2D([], [], color=INK2, ls="--", lw=1.5, label="k = 1: AERONET AOD as measured"),
               plt.Line2D([], [], ls="", label="SSA and g at AERONET Level 1.5 values (07-31)"),
               plt.Line2D([], [], ls="", label="DNI + DHI interval: approximate")]
    ax.legend(handles=handles, frameon=False, fontsize=14, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, "fq_k_conflict.png")


def fig_residuals(cases=("dni", "dni_c", "dhi", "joint")):
    """Model minus BSRN vs solar zenith angle: AERONET inputs and least-squares fits."""
    base = next((R for R in map(_load, cases) if R is not None), None)
    if base is None:
        return
    sza = np.array(base["zenith"])
    obs = np.array(base["obs"])
    nom = np.array(base["nominal_model"])
    cal = np.array(base["role"]) == "cal"
    for j, q in enumerate(("DNI", "DHI")):
        fig, ax = _fig()
        ax.axhline(0, color=INK2, lw=1.5)
        ax.plot(sza, nom[:, j] - obs[:, j], "s", color=INK2, ms=8, label="AERONET inputs")
        for c in cases:
            R = _load(c)
            if R is None or q not in R["qois"]:
                continue
            r = np.array(R["prediction"][q]["y"]) - obs[:, j]
            ax.plot(sza[cal], r[cal], "o", color=CASE_COLOR[c], ms=8, label=f"Fit, {CASE_LABEL[c]}")
            ax.plot(sza[~cal], r[~cal], "o", mfc="white", mec=CASE_COLOR[c], mew=2, ms=8)
        ax.plot([], [], "o", color=INK2, ms=8, label="filled: calibration, open: validation minutes")
        ax.set_xlabel("Solar zenith angle (deg)")
        ax.set_ylabel(f"{q} model $-$ BSRN {UNITS}")
        ax.legend(frameon=False, fontsize=13, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
        _save(fig, f"fq_residuals_{q.lower()}.png")


def fig_bands(name):
    """95% confidence band of the mean response and 95% prediction band vs time."""
    R = _load(name)
    if R is None:
        return
    h = _hours(pd.to_datetime(R["times"]))
    order = np.argsort(h)
    h = h[order]
    obs = np.array(R["obs"])[order]
    cal = np.array(R["role"])[order] == "cal"
    col = CASE_COLOR[name]
    for j, q in enumerate(("DNI", "DHI")):
        P = R["prediction"][q]
        if "pred" not in P:
            continue
        fig, ax = _fig()
        pred, conf = np.array(P["pred"])[:, order], np.array(P["conf"])[:, order]
        note = []
        if R.get("conditional_on_bounds"):
            fixed = [p for p, b in zip(R["estimate"], R["at_bound"]) if b]
            note.append(f"{', '.join(fixed)} at bound")
        if len(R["qois"]) > 1:
            note.append("approximate")
        tail = f" ({'; '.join(note)})" if note else ""
        ax.fill_between(h, pred[0], pred[1], color=col, alpha=0.18, lw=0, label=f"95% prediction interval{tail}")
        ax.fill_between(h, conf[0], conf[1], color=col, alpha=0.5, lw=0, label=f"95% confidence interval{tail}")
        ax.plot(h, np.array(P["y"])[order], "-", color=col, label="Least-squares fit")
        ax.plot(h[cal], obs[cal, j], "o", color=INK, ms=8, label="BSRN, calibration minutes")
        ax.plot(h[~cal], obs[~cal, j], "o", mfc="white", mec=INK, mew=2, ms=8, label="BSRN, validation minutes")
        ax.set_xlabel("Time, 2020-07-31 (UTC, h)")
        ax.set_ylabel(f"{q} {UNITS}")
        ax.legend(frameon=False, fontsize=13)
        _save(fig, f"fq_bands_{q.lower()}_{name}.png")


def fig_transfer(by_qoi=(("DNI", ("dni", "dni_c", "joint_c")), ("DHI", ("dhi", "joint", "joint_c")))):
    """Fits from 2020-07-31 applied to 07-30 and 08-01: prediction intervals vs BSRN."""
    path = cf.OUT / "transfer.json"
    if not path.exists():
        return
    T = json.loads(path.read_text())
    for q, cases in by_qoi:
        cases = [c for c in cases if c in T]
        if not cases:
            continue
        rows = T[cases[0]]
        labels = [pd.Timestamp(r["time"]).strftime("%m-%d\n%H:%M") for r in rows]
        x = np.arange(len(rows))
        j = cs.QOIS.index(q)
        fig, ax = _fig()
        ax.axvline(len([r for r in rows if r["time"].startswith("2020-07-30")]) - 0.5, color=INK2, lw=1)
        ax.plot(x, [r["nominal"][j] for r in rows], "s", color=INK2, ms=8, label="Model, AERONET inputs")
        width = 0.22
        for i, c in enumerate(cases):
            rr = T[c]
            xs = x + (i - (len(cases) - 1) / 2) * width
            y = np.array([r["y"][j] for r in rr])
            lo = np.array([r[q]["pred"][0] for r in rr])
            hi = np.array([r[q]["pred"][1] for r in rr])
            n_in = sum(r[q]["inside"] for r in rr)
            ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt="o", color=CASE_COLOR[c], ms=7, capsize=3, lw=2,
                        label=f"Fit, {CASE_LABEL[c]} ({n_in}/{len(rr)} inside)")
        ax.plot(x, [r["obs"][j] for r in rows], "o", color=INK, ms=9, label="BSRN measured")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12)
        ax.minorticks_off()
        ax.set_ylabel(f"{q} {UNITS}")
        ax.legend(frameon=False, fontsize=13, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        _save(fig, f"fq_transfer_{q.lower()}.png")


def fig_identifiability():
    """Condition number of the scaled information matrix, per case (log scale)."""
    rows = [(c, _load(c)) for c in cf.CASES]
    rows = [(c, R) for c, R in rows if R is not None and len(R["estimate"]) > 1]
    if not rows:
        return
    fig, ax = _fig()
    y = np.arange(len(rows))[::-1]
    for yi, (c, R) in zip(y, rows):
        ax.barh(yi, np.log10(R["info_condition"]), color=QSET_COLOR[_qset(R)], height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{CASE_LABEL[c]}\n({', '.join(R['estimate'])})" for c, R in rows], fontsize=12)
    ax.minorticks_off()
    ax.set_xlabel("log$_{10}$ condition number of $\\chi^T\\chi$ (scaled)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v, label=f"fit to {k.replace('+', ' + ')}") for k, v in QSET_COLOR.items()]
    ax.legend(handles=handles, frameon=False, fontsize=13, loc="upper right")
    _save(fig, "fq_identifiability.png")


def fig_parity():
    """Backup: surrogate (cubic interpolation) minus direct uvspec at the held-out points."""
    sur = cs.Surrogate(allow_partial=True)
    F, Y = [], []
    for i, t in enumerate(sur.times):
        path = cs.OUT / "heldout" / f"{t:%H%M}.npz"
        if path.exists():
            z = np.load(path)
            F.append(sur.many(z["X"])[:, i, :])
            Y.append(z["Y"][:, :2])
    if not F:
        return
    F, Y = np.vstack(F), np.vstack(Y)
    for j, q in enumerate(("DNI", "DHI")):
        fig, ax = _fig()
        err = F[:, j] - Y[:, j]
        ax.plot(Y[:, j], err, "o", color=INK2, ms=6, alpha=0.7)
        ax.axhline(0, color=INK2, lw=1.5)
        ax.set_xlabel(f"Direct uvspec {q} {UNITS}")
        ax.set_ylabel(f"Surrogate $-$ direct {UNITS}")
        ax.text(0.03, 0.95, f"N = {len(err)}, RMS {np.sqrt(np.mean(err ** 2)):.3f}, max {np.abs(err).max():.3f}",
                transform=ax.transAxes, va="top", color=INK)
        _save(fig, f"f8_surrogate_{q.lower()}.png")


def main():
    plotParams()
    fig_nominal()
    fig_estimates()
    fig_k_conflict()
    fig_residuals()
    for name in ("dni", "dni_c", "dhi", "joint", "joint_wide", "joint_c", "dhi_aer", "joint_aer"):
        fig_bands(name)
    fig_transfer()
    fig_identifiability()
    fig_parity()


if __name__ == "__main__":
    main()
