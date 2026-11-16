"""libRadtran DISORT clear-sky model for Gobabeb (GOB) with 6 uncertain inputs.

    aod500    aerosol optical depth at 500 nm          (aerosol_angstrom)
    alpha     440-870 nm Angstrom exponent             (aerosol_angstrom)
    pwv       precipitable water vapour, mm            (mol_modify H2O .. MM)
    o3        ozone column, DU                         (mol_modify O3 .. DU)
    pressure  surface pressure, hPa                    (pressure)
    ssa       aerosol single scattering albedo         (aerosol_modify ssa set)

The aerosol optical depth follows tau(lambda) = aod500 * (lambda / 500 nm)^-alpha
at every wavelength. Nominal values come from the observations at each BSRN
minute (see observations.py), so `load_day` returns rows that carry them.

Usage:

    from libradtran_uvspec import disort_model as dm

    day = dm.load_day("2020-07-31")              # BSRN minutes + observed inputs
    row = day.iloc[300]
    dm.nominal(row)                              # {'aod500':.., 'alpha':.., ...}
    dm.model(dm.nominal(row), row)               # {'GHI':..,'DNI':..,'DHI':..}
    dm.model({"aod500": 0.10}, row)              # others stay at the observed values
    Y = dm.evaluate_many(X, row)                 # X (n, 6) in PARAM_NAMES order -> (n, 3)

Everything else (aerosol type and asymmetry, surface albedo, atmosphere
profile, solver settings) is held fixed; see FIXED, GG and the albedo column.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import observations, shared

# Use the libRadtran from the active conda env (`libradtran`), not shared.py's
# ~/libRadtran-2.0.6 default.
DATA = Path(sys.prefix) / "share/libRadtran/data"
shared.UVSPEC = Path(sys.prefix) / "bin/uvspec"
assert shared.UVSPEC.is_file(), f"uvspec not found: {shared.UVSPEC}"

GOB_PARQUET = observations.DATA_DIR / "GOB.parquet"     # not in git (246 MB)

# Units and physical limits of each uncertain input.
PARAMS = {
    "aod500":   dict(units="-",   bounds=(0.0, np.inf)),
    "alpha":    dict(units="-",   bounds=(-1.0, 4.0)),
    "pwv":      dict(units="mm",  bounds=(0.0, np.inf)),
    "o3":       dict(units="DU",  bounds=(0.0, np.inf)),
    "pressure": dict(units="hPa", bounds=(500.0, 1100.0)),
    "ssa":      dict(units="-",   bounds=(0.0, 1.0)),
}
PARAM_NAMES = list(PARAMS)
BOUNDS = {k: v["bounds"] for k, v in PARAMS.items()}
OUTPUTS = ["GHI", "DNI", "DHI"]

GG = 0.72               # aerosol asymmetry parameter, fixed
DEFAULT_ALBEDO = 0.25   # used only when a row has no albedo column

# Held fixed in every run.
FIXED = dict(
    data_files_path=f"{DATA}/",
    atmosphere_file=str(DATA / "atmmod/afglms.dat"),   # midlatitude summer
    rte_solver="disort",
    number_of_streams=16,
    mol_abs_param="kato2",
    wavelength=None,              # kato2 -> its full shortwave band set
    altitude=0.407,               # km, GOB station height; zout is then relative to it
    zout=0,
    aerosol_default=True,         # Shettle rural background, rescaled below
    output_user="edir edn",
    output_process="sum",         # broadband W/m2
)


def load_day(date="2020-07-31", max_zenith=75):
    """Clear-sky BSRN minutes for one day, with the observed model inputs attached.

    Adds the PARAM_NAMES columns (see observations.attach) and `albedo`, the
    day's median gri/ghi within 10 degrees of the minimum zenith.
    """
    df = pd.read_parquet(GOB_PARQUET)
    day = df.loc[date]
    day = day[day.is_clear & (day.zenith < max_zenith)]
    day = day.dropna(subset=["ghi", "dni", "dhi", "zenith", "pressure"])
    noon = day[day.zenith < day.zenith.min() + 10]
    albedo = (noon.gri / noon.ghi).replace([np.inf, -np.inf], np.nan).median()
    day = day.assign(albedo=albedo if np.isfinite(albedo) else DEFAULT_ALBEDO)
    return observations.attach(day)


def nominal(row):
    """The observed inputs at `row` as a dict."""
    return {k: float(row[k]) for k in PARAM_NAMES}


def _as_dict(p, row):
    if isinstance(p, dict):
        return {**nominal(row), **p}
    p = np.asarray(p, dtype=float)
    assert p.shape == (len(PARAM_NAMES),), f"expected {len(PARAM_NAMES)} values, got {p.shape}"
    return dict(zip(PARAM_NAMES, p))


def model(p, row):
    """Run DISORT once.

    p   : dict (missing keys take the observed value at `row`) or a vector in
          PARAM_NAMES order.
    row : one row of `load_day` (needs zenith, albedo, the PARAM_NAMES columns
          and a timestamp as .name).

    Returns {'GHI', 'DNI', 'DHI'} in W/m2 at the surface.
    """
    p = _as_dict(p, row)
    sza = float(row.zenith)
    # aerosol_angstrom takes beta = tau at 1 um: tau(lambda) = beta * lambda[um]^-alpha.
    beta = p["aod500"] * 0.5 ** p["alpha"]
    # Lines are written in this order; aerosol_angstrom and aerosol_modify must
    # follow aerosol_default (in FIXED).
    df = shared.run(
        **FIXED,
        sza=sza,
        day_of_year=pd.Timestamp(row.name).dayofyear,
        pressure=p["pressure"],
        albedo=float(row.get("albedo", DEFAULT_ALBEDO)),
        mol_modify=[("H2O", p["pwv"], "MM"), ("O3", p["o3"], "DU")],
        aerosol_angstrom=(p["alpha"], beta),
        aerosol_modify=[("gg", "set", GG), ("ssa", "set", p["ssa"])],
    )
    edir, edn = df.loc[0, ["edir", "edn"]]
    return {"GHI": edir + edn, "DNI": edir / np.cos(np.deg2rad(sza)), "DHI": edn}


def evaluate_many(X, row, n_jobs=8):
    """Run model for each row of X (n, 6); returns an (n, 3) array of GHI, DNI, DHI.

    uvspec is a subprocess, so threads run it in parallel.
    """
    X = np.atleast_2d(X)
    with ThreadPoolExecutor(n_jobs) as pool:
        ys = list(pool.map(lambda x: model(x, row), X))
    return np.array([[y[k] for k in OUTPUTS] for y in ys])


if __name__ == "__main__":
    day = load_day()
    cases = day.iloc[np.linspace(0, len(day) - 1, 6).astype(int)]
    print(cases[PARAM_NAMES + ["albedo", "ssa_source"]].round(3), "\n")
    mod = pd.DataFrame([model(nominal(r), r) for _, r in cases.iterrows()], index=cases.index)
    obs = cases[["ghi", "dni", "dhi"]].rename(columns=str.upper)
    pd.set_option("display.width", 200)
    print(pd.concat({"model": mod, "obs": obs, "model-obs": mod - obs}, axis=1).round(1))
