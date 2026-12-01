"""Grid surrogate of uvspec (DNI, DHI) at the calibration and validation minutes.

Reads the tables written by calib_grid.py (outputs/calib/grid/*.npz, one per
minute, on a k x ssa x g tensor grid) and interpolates them with a cubic
RegularGridInterpolator. Checked against direct uvspec runs at Latin
hypercube points (outputs/calib/heldout/, `surrogate_check`).

This module does not import the model, so it runs without libRadtran.

Parameters theta = (k, ssa, g, c_dni):

    k      scale factor on the observed AERONET aod500 at each minute
    ssa    aerosol single scattering albedo
    g      aerosol asymmetry parameter
    c_dni  multiplicative factor on the modelled DNI (exploratory: a DNI bias
           that does not grow with air mass, e.g. instrument or spectral);
           1 unless a case estimates it

    python -m libradtran_uvspec.calib_surrogate     # interpolation error on the held-out runs
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "calib"
QOIS = ["DNI", "DHI"]
NAMES = ["k", "ssa", "g", "c_dni"]
# AERONET aod500 (k = 1), the team SSA prior 0.93, the team g 0.72, no DNI scaling
NOMINAL = np.array([1.0, 0.93, 0.72, 1.0])
# Physical bounds; the grid itself spans ssa 0.50-1.00 so WIDE can show where the data push it.
PHYS = {"k": (0.0, 2.5), "ssa": (0.70, 1.00), "g": (0.55, 0.85), "c_dni": (0.90, 1.10)}
WIDE = {**PHYS, "ssa": (0.50, 1.00)}
LABEL = {"k": "AOD scale factor k", "ssa": "SSA", "g": "Asymmetry parameter g",
         "c_dni": "DNI scale factor c$_{DNI}$"}


# AERONET V3 Level 1.5 almucantar inversions at Gobabeb, 2020-07-30 to 08-02 (web service
# print_web_data_inv_v3, products SSA and ASY, AVG=10, ALM15=1; downloaded 2026-11-30).
# Level 2.0 has no SSA here: AOD440 is 0.07-0.15, below its 0.4 threshold.
AERONET_L15 = {"ssa": REPO / "data" / "20200730_20200802_Gobabeb_ALM15.ssa",
               "g": REPO / "data" / "20200730_20200802_Gobabeb_ALM15.asy"}
AERONET_COL = {"ssa": "Single_Scattering_Albedo[{}nm]", "g": "Asymmetry_Factor-Total[{}nm]"}


def aeronet_l15(day="2020-07-31"):
    """AERONET Level 1.5 SSA and g at 550 nm on `day`: mean, min, max, number of retrievals.

    550 nm values are linear in ln(wavelength) between 440 and 675 nm. Level 1.5 is not
    fully quality assured, and at this low AOD the retrieved SSA is uncertain.
    """
    w = (np.log(550) - np.log(440)) / (np.log(675) - np.log(440))
    out = {}
    for p, path in AERONET_L15.items():
        lines = path.read_text(encoding="utf-8").splitlines()
        head = next(i for i, line in enumerate(lines) if line.startswith("AERONET_Site,"))
        df = pd.read_csv(path, skiprows=head).replace(-999.0, np.nan)
        df = df[pd.to_datetime(df["Date(dd:mm:yyyy)"], format="%d:%m:%Y") == pd.Timestamp(day)]
        v = ((1 - w) * df[AERONET_COL[p].format(440)] + w * df[AERONET_COL[p].format(675)]).dropna()
        if v.empty:
            raise ValueError(f"no AERONET Level 1.5 {p} on {day} in {path.name}")
        out[p] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(len(v)))
    return out


def load_minutes():
    m = pd.read_parquet(OUT / "minutes.parquet")
    m.index = pd.DatetimeIndex(m.index).as_unit("ns")
    return m


class Surrogate:
    """Interpolated uvspec outputs (DNI, DHI) at the gridded minutes.

    sur(theta) -> (n_minutes, 2) for theta = (k, ssa, g[, c_dni]); minutes in the
    order of `self.times`. Raises if a minute of `roles` has no grid file,
    unless allow_partial (then `self.missing` lists them).
    """

    def __init__(self, method="cubic", roles=("cal", "val"), allow_partial=False):
        mins = load_minutes()
        mins = mins[mins.role.isin(roles)]
        self.missing = [t for t in mins.index if not (OUT / "grid" / f"{t:%H%M}.npz").exists()]
        if self.missing and not allow_partial:
            raise FileNotFoundError(f"grid files missing for {[f'{t:%H:%M}' for t in self.missing]}")
        Ys, times = [], []
        for t in mins.index:
            if t in self.missing:
                continue
            z = np.load(OUT / "grid" / f"{t:%H%M}.npz")
            nodes = (z["k"], z["ssa"], z["g"])
            if Ys and not all(np.array_equal(a, b) for a, b in zip(nodes, self.nodes)):
                raise ValueError(f"grid nodes of {t:%H:%M} differ from the first minute's")
            self.nodes = nodes
            Ys.append(z["Y"][..., :2])          # DNI, DHI
            times.append(t)
        if not Ys:
            raise FileNotFoundError(f"no grid files in {OUT / 'grid'}")
        self.times = pd.DatetimeIndex(times)
        self.minutes = mins.loc[self.times]
        values = np.stack(Ys, axis=3)           # (nk, ns, ng, n_minutes, 2)
        self.rgi = RegularGridInterpolator(self.nodes, values, method=method, bounds_error=True)
        self.method = method

    def many(self, thetas):
        """(n, 3 or 4) -> (n, n_minutes, 2)."""
        thetas = np.atleast_2d(np.asarray(thetas, float))
        F = self.rgi(thetas[:, :3])
        if thetas.shape[1] > 3:
            F[..., 0] *= thetas[:, 3][:, None]
        return F

    def __call__(self, theta):
        return self.many(theta)[0]


def surrogate_check(methods=("linear", "cubic")):
    """RMS and max interpolation error against the held-out direct uvspec runs."""
    out = {}
    for method in methods:
        sur = Surrogate(method, allow_partial=True)
        errs = []
        for i, t in enumerate(sur.times):
            path = OUT / "heldout" / f"{t:%H%M}.npz"
            if path.exists():
                z = np.load(path)
                errs.append(sur.many(z["X"])[:, i, :] - z["Y"][:, :2])
        if not errs:
            print("no held-out files yet")
            return None
        E = np.vstack(errs)
        out[method] = {q: dict(rms=float(np.sqrt(np.mean(E[:, j] ** 2))), max=float(np.max(np.abs(E[:, j]))),
                               n=int(len(E))) for j, q in enumerate(QOIS)}
        out[method]["n_minutes"] = len(errs)
    (OUT / "surrogate_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    surrogate_check()
