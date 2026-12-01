"""Calibration wrapper around the team model (disort_model.py) for parameter estimation.

Calibrated parameters theta = (k, ssa, g):

    k    scale factor on the observed AERONET aod500 at each minute, so
         aod500 = k * aod500_obs keeps AERONET's diurnal shape (k = 1: AERONET as is)
    ssa  aerosol single scattering albedo (AERONET L2 has none at GOB: team value 0.93)
    g    aerosol asymmetry parameter (fixed at disort_model.GG = 0.72 in the team model)

Everything else (alpha, pwv, o3, pressure, albedo, atmosphere, solver) is held
at the observed or fixed values of disort_model, so at theta = (1, 0.93, 0.72)
`run_theta` reproduces `disort_model.model(nominal(row), row)` exactly
(checked by `check_consistency`).

The model wraps disort_model; it does not edit it. Run on Linux/WSL with
libRadtran (disort_model asserts sys.prefix/bin/uvspec exists).

BSRN file: set CEE362_GOB_PARQUET to the path of GOB.parquet if it is not in
the repo's data/ folder (it is not in git).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import disort_model as dm
from . import observations, shared

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "calib"
GOB_PARQUET = Path(os.environ.get("CEE362_GOB_PARQUET", dm.GOB_PARQUET))

# Parameter registry: physical bounds of the estimation (the grid extends ssa down to 0.50).
THETA = {
    "k":   dict(units="-", bounds=(0.0, 2.5), nominal=1.0, label="AOD scale factor k",
                source="assumption: covers AERONET (k = 1) and a DNI/DHI conflict of a factor 3"),
    "ssa": dict(units="-", bounds=(0.70, 1.00), nominal=observations.SSA_PRIOR, label="SSA",
                source="assumption: desert/background aerosol range; AERONET L2 SSA missing at GOB"),
    "g":   dict(units="-", bounds=(0.55, 0.85), nominal=dm.GG, label="asymmetry parameter g",
                source="assumption: typical aerosol range around the team value 0.72"),
}
THETA_NAMES = list(THETA)
QOIS = ["DNI", "DHI"]            # GHI = DNI cos(sza) + DHI in the model: not independent

# Minutes on 2020-07-31: calibration on the hour, validation on the half hour (UTC).
CAL_TIMES = [f"{h:02d}:00" for h in range(7, 16)]            # 9 minutes
VAL_TIMES = [f"{h:02d}:30" for h in range(7, 15)]            # 8 minutes
MAX_OFFSET = pd.Timedelta("3min")                           # nearest clear minute must be this close


def _sds(sd, name):
    """One MODIS HDF4 dataset as a masked float array, unpacked as netCDF4 would:
    raw values equal to _FillValue or outside valid_range are masked, then
    value = scale_factor * raw + add_offset (add_offset is 0 for these fields)."""
    ds = sd.select(name)
    attrs = ds.attributes()
    raw = ds.get().astype(float)
    bad = raw == attrs.get("_FillValue", np.nan)
    lo, hi = attrs.get("valid_range", (-np.inf, np.inf))
    bad |= (raw < lo) | (raw > hi)
    return np.ma.masked_array(attrs.get("scale_factor", 1.0) * raw + attrs.get("add_offset", 0.0), bad)


def modis_ozone_pyhdf(path=observations.MODIS_07, radius_km=25.0):
    """observations.modis_ozone read with pyhdf instead of netCDF4.

    PyPI netCDF4 wheels are built without HDF4, so the team reader fails outside
    a conda env. Same selection and statistics as observations.modis_ozone.
    """
    from pyhdf.SD import SD, SDC

    sd = SD(str(path), SDC.READ)
    lat, lon, o3, t = (_sds(sd, n) for n in ("Latitude", "Longitude", "Total_Ozone", "Scan_Start_Time"))
    sd.end()
    t0 = pd.Timestamp("1993-01-01", tz="UTC") + pd.Timedelta(seconds=float(t.mean()))
    dist = 111.2 * np.hypot(lat - observations.SITE_LAT,
                            (lon - observations.SITE_LON) * np.cos(np.deg2rad(observations.SITE_LAT)))
    near = (np.ma.filled(dist, np.inf) < radius_km) & ~np.ma.getmaskarray(o3)
    if not near.any():
        raise ValueError(f"no valid MODIS ozone within {radius_km} km of the site in {path}")
    vals = np.ma.getdata(o3)[near]
    return {"o3": float(vals.mean()), "std": float(vals.std()), "n": int(near.sum()), "time": t0}


OZONE_READER = "observations.modis_ozone (netCDF4)"


def _ensure_ozone_reader():
    """Swap in the pyhdf reader when netCDF4 cannot open HDF4 files."""
    global OZONE_READER
    try:
        observations.modis_ozone()
    except (OSError, ImportError):
        from functools import lru_cache
        observations.modis_ozone = lru_cache(modis_ozone_pyhdf)
        OZONE_READER = "calib_model.modis_ozone_pyhdf (pyhdf)"


def load_day(date="2020-07-31", max_zenith=75):
    """Team `load_day` with the BSRN path taken from CEE362_GOB_PARQUET."""
    _ensure_ozone_reader()
    dm.GOB_PARQUET = GOB_PARQUET
    return dm.load_day(date, max_zenith)


def select_minutes(day, date="2020-07-31"):
    """Nearest clear minute to each calibration and validation time.

    Returns a copy of those rows with a `role` column ('cal' or 'val') and the
    target time; raises if a target has no clear minute within MAX_OFFSET.
    """
    rows = []
    for role, times in (("cal", CAL_TIMES), ("val", VAL_TIMES)):
        for t in times:
            target = pd.Timestamp(f"{date} {t}", tz="UTC")
            i = day.index.get_indexer([target], method="nearest")[0]
            if abs(day.index[i] - target) > MAX_OFFSET:
                raise ValueError(f"no clear minute within {MAX_OFFSET} of {target}")
            rows.append(day.iloc[i].copy())
            rows[-1]["role"], rows[-1]["target"] = role, target
    out = pd.DataFrame(rows)
    out.index.name = "time"
    return out.sort_index()


def run_theta(row, k, ssa, g, pseudospherical=False):
    """One uvspec run: the disort_model call with aod500 = k * observed, ssa and g set.

    Returns (DNI, DHI, GHI) in W/m2.
    """
    sza = float(row.zenith)
    alpha = float(row.alpha)
    beta = k * float(row.aod500) * 0.5 ** alpha        # tau at 1 um, as in disort_model.model
    df = shared.run(
        **dm.FIXED,
        sza=sza,
        day_of_year=pd.Timestamp(row.name).dayofyear,
        pressure=float(row.pressure),
        albedo=float(row.get("albedo", dm.DEFAULT_ALBEDO)),
        mol_modify=[("H2O", float(row.pwv), "MM"), ("O3", float(row.o3), "DU")],
        aerosol_angstrom=(alpha, beta),
        aerosol_modify=[("gg", "set", float(g)), ("ssa", "set", float(ssa))],
        pseudospherical=True if pseudospherical else None,
    )
    edir, edn = df.loc[0, ["edir", "edn"]]
    return np.array([edir / np.cos(np.deg2rad(sza)), edn, edir + edn])


def check_consistency(row):
    """Max |run_theta(1, ssa_obs, GG) - disort_model.model(nominal)| over DNI, DHI, GHI (W/m2)."""
    ref = dm.model(dm.nominal(row), row)
    mine = run_theta(row, 1.0, float(row.ssa), dm.GG)
    return float(np.max(np.abs(mine - np.array([ref["DNI"], ref["DHI"], ref["GHI"]]))))
