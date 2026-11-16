"""One-at-a-time local sensitivity of the DISORT model (disort_model.py).

Each parameter i is perturbed by Delta x_i while the others stay at x0:

    S_i  ~ [Y(x_i0 + Delta x_i) - Y(x_i0)] / Delta x_i          (forward, default)
    S_i  ~ [Y(x_i0 + Delta x_i) - Y(x_i0 - Delta x_i)] / (2 Delta x_i)   (central)

Also reported: the normalised sensitivity (elasticity) S_i * x_i0 / Y0, the %
change in Y per 1% change in x_i, which can be compared across parameters with
different units.

Usage:

    from libradtran_uvspec import disort_model as dm, local_sensitivity as ls

    row = dm.load_day().iloc[300]       # x0 = the observed inputs at this minute

    # Absolute deltas, one per parameter (e.g. the retrieval uncertainty)
    sens = ls.local_sensitivity(row, {"aod500": 0.01, "alpha": 0.1, "pwv": 0.7,
                                      "o3": 5.0, "pressure": 1.0, "ssa": 0.03})

    # Several deltas per parameter, to check how much S depends on the step:
    # 0.25x, 0.5x, 1x and 2x a base delta per parameter
    sens = ls.local_sensitivity(row, ls.scaled_deltas(ls.BASE_DELTAS, [0.25, 0.5, 1, 2]))
    ls.compare_deltas(sens)                  # S per (param, output) x step
    ls.plot_deltas(sens, "outputs/s_vs_delta.png")

    # Several times of day
    sens = ls.run_cases(dm.load_day(), ls.BASE_DELTAS, n_cases=6)

`deltas` maps a parameter name to one Delta or a list of them; parameters left
out are not perturbed. Delta is in the parameter's own units (pwv mm, o3 DU,
pressure hPa).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import disort_model as dm

# Physical limits; a perturbed point outside them is an error, not a clip.
BOUNDS = dm.BOUNDS

# Placeholder base deltas, in each parameter's units. Replace with the
# retrieval uncertainties you settle on.
BASE_DELTAS = {
    "aod500":   0.01,
    "alpha":    0.1,
    "pwv":      0.7,    # mm
    "o3":       5.0,    # DU
    "pressure": 1.0,    # hPa
    "ssa":      0.03,
}


def scaled_deltas(base, factors):
    """{param: [f * base[param] for f in factors]}, e.g. factors [0.5, 1, 2]."""
    return {k: [f * d for f in np.atleast_1d(factors)] for k, d in base.items()}


def relative_deltas(fractions, x0):
    """Deltas as fractions of x0 (e.g. dm.nominal(row)): [0.01, 0.05] -> 1% and 5% steps."""
    fractions = np.atleast_1d(fractions)
    return {k: [f * x0[k] for f in fractions] for k in dm.PARAM_NAMES}


def _points(deltas, x0, scheme):
    """List of (param, step, delta, sign, x) for every perturbed run needed."""
    signs = {"forward": (+1,), "central": (+1, -1)}[scheme]
    pts = []
    for name, ds in deltas.items():
        if name not in x0:
            raise KeyError(f"unknown parameter {name!r}; expected one of {dm.PARAM_NAMES}")
        for step, d in enumerate(np.atleast_1d(ds)):
            if d <= 0:
                raise ValueError(f"delta for {name} must be > 0, got {d}")
            for s in signs:
                x = dict(x0)
                x[name] = x0[name] + s * d
                lo, hi = BOUNDS[name]
                if not lo <= x[name] <= hi:
                    raise ValueError(f"{name} = {x0[name]} {'+-'[s < 0]} {d} = {x[name]} "
                                     f"is outside [{lo}, {hi}]")
                pts.append((name, step, float(d), s, x))
    return pts


def local_sensitivity(row, deltas, x0=None, scheme="forward", n_jobs=8):
    """Local sensitivities at one BSRN minute `row`.

    deltas : {param: delta or [delta, ...]} in the parameter's units.
    x0     : base point as a dict; defaults to the observed inputs at `row`
             (dm.nominal(row)). Missing keys take the observed value.
    scheme : "forward" (the formula above) or "central".

    Returns a long DataFrame, one row per (param, delta, output) with
    columns time, sza, param, step, x0, delta, rel_delta, output, Y0, Y_plus,
    [Y_minus,] S, S_norm. `step` is the delta's position in that param's list.
    """
    x0 = {**dm.nominal(row), **(x0 or {})}
    pts = _points(deltas, x0, scheme)

    # Base point and every perturbed point in one parallel batch.
    X = np.array([[x0[k] for k in dm.PARAM_NAMES]] +
                 [[x[k] for k in dm.PARAM_NAMES] for *_, x in pts])
    Y = pd.DataFrame(dm.evaluate_many(X, row, n_jobs=n_jobs), columns=dm.OUTPUTS)
    y0, Yp = Y.iloc[0], Y.iloc[1:].reset_index(drop=True)

    runs = pd.DataFrame([p[:4] for p in pts], columns=["param", "step", "delta", "sign"])
    runs = pd.concat([runs, Yp], axis=1)

    out = []
    for (name, step, d), g in runs.groupby(["param", "step", "delta"], sort=False):
        plus = g[g.sign > 0].iloc[0]
        minus = g[g.sign < 0].iloc[0] if scheme == "central" else None
        for k in dm.OUTPUTS:
            if scheme == "central":
                S = (plus[k] - minus[k]) / (2 * d)
            else:
                S = (plus[k] - y0[k]) / d
            out.append(dict(
                time=row.name, sza=float(row.zenith), param=name, step=step,
                x0=x0[name], delta=d, rel_delta=d / x0[name], output=k,
                Y0=y0[k], Y_plus=plus[k],
                **({"Y_minus": minus[k]} if scheme == "central" else {}),
                S=S, S_norm=S * x0[name] / y0[k],
            ))
    sens = pd.DataFrame(out)
    sens.attrs["scheme"] = scheme
    return sens


def run_cases(day, deltas, n_cases=6, **kwargs):
    """local_sensitivity at `n_cases` evenly spaced minutes of `day`."""
    cases = day.iloc[np.linspace(0, len(day) - 1, n_cases).astype(int)]
    return pd.concat([local_sensitivity(r, deltas, **kwargs) for _, r in cases.iterrows()],
                     ignore_index=True)


def compare_deltas(sens, value="S"):
    """Table of `value` (S or S_norm) per (time, param, output) x step,
    next to the delta used at each step.

    Adds `spread_%`: (max - min) / |mean| across deltas. A few % means the
    linear estimate is insensitive to the step; a large spread means the
    response is nonlinear over that range (or the step is so small that
    uvspec's printed precision dominates).
    """
    idx = ["time", "param", "output"]
    tab = sens.pivot_table(index=idx, columns="step", values=value, sort=False)
    vals = tab.to_numpy()
    delta = sens.pivot_table(index=idx, columns="step", values="delta", sort=False)
    tab.columns = [f"{value}[{c}]" for c in tab.columns]
    delta.columns = [f"delta[{c}]" for c in delta.columns]
    tab = pd.concat([delta, tab], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = 100 * (np.nanmax(vals, 1) - np.nanmin(vals, 1)) / np.abs(np.nanmean(vals, 1))
    # S == 0 at every step (e.g. DNI vs ssa: the beam only sees extinction) -> no spread
    tab["spread_%"] = np.where(np.all(vals == 0, axis=1), 0.0, spread)
    return tab


def plot_deltas(sens, path=None, value="S_norm"):
    """`value` against relative delta, one panel per output, one line per parameter."""
    import matplotlib.pyplot as plt

    times = np.sort(sens.time.unique())
    first = sens[sens.time == times[len(times) // 2]]   # middle time; call per time if needed
    fig, axes = plt.subplots(1, len(dm.OUTPUTS), figsize=(4 * len(dm.OUTPUTS), 3.5),
                             sharex=True, constrained_layout=True)
    for ax, k in zip(axes, dm.OUTPUTS):
        for name, g in first[first.output == k].groupby("param", sort=False):
            g = g.sort_values("rel_delta")
            ax.plot(100 * g.rel_delta, g[value], marker="o", label=name)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set(title=k, xlabel="Delta x / x0 (%)", xscale="log")
    axes[0].set_ylabel({"S_norm": "S x0 / Y0", "S": "S (W/m2 per unit)"}[value])
    axes[-1].legend(frameon=False)
    fig.suptitle(f"{sens.attrs.get('scheme', '')} difference, "
                 f"{pd.Timestamp(first.time.iloc[0]):%Y-%m-%d %H:%M}, sza {first.sza.iloc[0]:.1f}")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    # 0.25x .. 2x the base deltas at a few times of day.
    day = dm.load_day("2020-07-31")
    n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    sens = run_cases(day, scaled_deltas(BASE_DELTAS, [0.25, 0.5, 1, 2]), n_cases=n_cases)

    out = dm.observations.DATA_DIR.parent / "outputs"
    out.mkdir(exist_ok=True)
    sens.to_parquet(out / "local_sensitivity.parquet", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(compare_deltas(sens, "S_norm").round(4))
    plot_deltas(sens, out / "s_norm_vs_delta.png")
    print(f"\nwrote {out / 'local_sensitivity.parquet'} and {out / 's_norm_vs_delta.png'}")
