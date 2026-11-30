"""Measurement uncertainty of the 6 DISORT inputs at one BSRN minute.

Each input is centred on its observed value at the minute (dm.nominal(row))
and spread by the error of the instrument or retrieval it came from:

    aod500, alpha  AERONET L2 AOD error of +-AOD_ERR at 440 and 870 nm, each
                   independent and normal. Both aod500 and alpha are rebuilt
                   from the perturbed pair, so their errors are correlated, and
                   alpha's error grows as AOD shrinks:
                   d(alpha) ~ AOD_ERR sqrt(1/tau440^2 + 1/tau870^2) / ln(870/440)
                   (about 0.5 at Gobabeb's tau500 ~ 0.065).
                   AERONET fits alpha over 4 channels (440-870 nm), so this
                   two-channel version slightly overstates its error.
    pwv            lognormal, median = observed, log-sd PWV_REL
    o3             normal, sd O3_REL x observed
    pressure       normal, sd PRESSURE_ERR hPa
    ssa            observed from AERONET -> normal, sd SSA_ERR
                   prior (no retrieval)  -> scaled Beta(2, 2) on
                   observed +- SSA_HALF_WIDTH, capped at 1

Samples outside dm.BOUNDS are rejected and redrawn. The Nataf transform fitted
on these samples (fit_nataf) is what sparse_grid.sparse_grid_pce takes. The
transform is centred on one minute, so fit one per minute.

The values below are typical literature numbers; check them against the
sources you cite:
    AOD     Giles et al. 2019 (AERONET V3), Eck et al. 1999
    PWV     Perez-Ramirez et al. 2014
    SSA     Dubovik et al. 2000 (+-0.03 when AOD440 > 0.4)

Usage:

    from libradtran_uvspec import disort_model as dm, input_uncertainty as iu

    row = dm.load_day().iloc[300]
    s = iu.sample(row, n=100_000)            # DataFrame, columns dm.PARAM_NAMES
    nt = iu.fit_nataf(row)                   # Nataf fitted on such a sample
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__" and not __package__:
    # Run as a plain script: put src/ on the path for the relative imports.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "libradtran_uvspec"

from . import disort_model as dm
from .nataf import Nataf

AOD_ERR = 0.01          # absolute, per channel (440 and 870 nm)
PWV_REL = 0.10          # log-sd, ~10 %
O3_REL = 0.05           # 5 % of the column
PRESSURE_ERR = 1.0      # hPa
SSA_ERR = 0.03          # when SSA comes from an AERONET inversion
SSA_HALF_WIDTH = 0.06   # when SSA is the prior

_SEED_FILE = Path(__file__).resolve().parents[2] / "randomseed"
SEED = int(_SEED_FILE.read_text().split()[0]) if _SEED_FILE.is_file() else 0


def _draw(row, n, rng):
    """n unscreened draws around the observed inputs at `row`."""
    x0 = dm.nominal(row)

    # aod500 / alpha from independently perturbed AOD at 440 and 870 nm.
    tau = lambda wl: x0["aod500"] * (wl / 500) ** -x0["alpha"]
    t440 = tau(440) + rng.normal(0, AOD_ERR, n)
    t870 = tau(870) + rng.normal(0, AOD_ERR, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = -np.log(t440 / t870) / np.log(440 / 870)
        aod500 = t440 * (500 / 440) ** -alpha

    if row.get("ssa_source", "prior") == "aeronet":
        ssa = rng.normal(x0["ssa"], SSA_ERR, n)
    else:
        lo = x0["ssa"] - SSA_HALF_WIDTH
        hi = min(x0["ssa"] + SSA_HALF_WIDTH, 1.0)
        ssa = lo + (hi - lo) * rng.beta(2, 2, n)

    return pd.DataFrame({
        "aod500": aod500,
        "alpha": alpha,
        "pwv": x0["pwv"] * np.exp(rng.normal(0, PWV_REL, n)),
        "o3": rng.normal(x0["o3"], O3_REL * x0["o3"], n),
        "pressure": rng.normal(x0["pressure"], PRESSURE_ERR, n),
        "ssa": ssa,
    })[dm.PARAM_NAMES]


def _inside(s):
    ok = np.isfinite(s).all(axis=1)
    for k, (lo, hi) in dm.BOUNDS.items():
        ok &= (s[k] > lo) & (s[k] < hi)
    return ok


def sample(row, n=100_000, seed=SEED):
    """n joint draws of the 6 inputs at `row`, all inside dm.BOUNDS.

    Raises if more than half the draws fall outside the bounds (the errors
    are then too large for this minute).
    """
    rng = np.random.default_rng(seed)
    parts, have, rejected = [], 0, 0
    while have < n:
        s = _draw(row, n, rng)
        ok = _inside(s)
        rejected += int((~ok).sum())
        if rejected > n // 2:
            raise ValueError(f"more than half the draws at {row.name} fall outside the "
                             f"bounds; check the error settings against {dm.nominal(row)}")
        parts.append(s[ok])
        have += int(ok.sum())
    return pd.concat(parts, ignore_index=True).iloc[:n]


def fit_nataf(row, n=100_000, seed=SEED):
    """Nataf transform fitted on sample(row, n, seed)."""
    nt = Nataf()
    nt.foward(sample(row, n, seed), timeIndex=False)
    return nt


def summary(s, row=None):
    """Mean, sd, 2.5 / 97.5 % of each input (and the observed value)."""
    tab = pd.DataFrame({"mean": s.mean(), "sd": s.std(),
                        "q2.5": s.quantile(0.025), "q97.5": s.quantile(0.975)})
    if row is not None:
        tab.insert(0, "observed", pd.Series(dm.nominal(row)))
    return tab


if __name__ == "__main__":
    # python input_uncertainty.py  -> summary, correlations and a corner plot
    from .nataf import corrPlot

    day = dm.load_day("2020-07-31")
    row = day.iloc[len(day) // 2]
    s = sample(row)
    pd.set_option("display.width", 200)
    print(f"{row.name}, ssa from {row.get('ssa_source', 'prior')}\n")
    print(summary(s, row).round(4), "\n")
    print(s.corr().round(2))

    out = dm.observations.DATA_DIR.parent / "outputs"
    out.mkdir(exist_ok=True)
    fig, _ = corrPlot(s.sample(5000, random_state=0), title=f"Input uncertainty at {row.name}")
    fig.savefig(out / "input_uncertainty.png", dpi=120)
    print(f"\nwrote {out / 'input_uncertainty.png'}")
