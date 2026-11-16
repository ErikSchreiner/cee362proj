"""Observed model inputs at Gobabeb, matched to BSRN minutes.

    aod500, alpha, pwv   AERONET V3 Level 2.0 direct sun (.lev20), linear in time
    ssa                  AERONET V3 Level 2.0 almucantar inversion (.ssa), else SSA_PRIOR
    o3                   MODIS Aqua MYD07_L2 Total_Ozone, mean of pixels near the site
    pressure             BSRN station pressure (already in GOB.parquet)

Usage:

    from libradtran_uvspec import observations as obs

    obs.aeronet()              # AOD 500 nm, 440-870 Angstrom exponent, PWV (mm), UTC index
    obs.aeronet_ssa()          # SSA at 440/675/870/1020 nm (NaN where AERONET has none)
    obs.modis_ozone()          # {'o3': DU, 'std': DU, 'n': pixels, 'time': granule start}
    obs.attach(bsrn_minutes)   # adds aod500 alpha pwv o3 ssa (+ *_source) columns
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# The repo's data/ folder (src/libradtran_uvspec/ -> repo root).
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
AERONET_AOD = DATA_DIR / "20200730_20200801_Gobabeb.lev20"
AERONET_SSA = DATA_DIR / "20200730_20200801_Gobabeb.ssa"
MODIS_07 = DATA_DIR / "MYD07_L2.A2020213.0055.061.2020213153451.hdf"

SITE_LAT, SITE_LON = -23.561619, 15.041058      # AERONET Gobabeb

# Level 2.0 SSA exists only when AOD440 > 0.4, which Gobabeb rarely reaches.
# Without it, use this prior (a typical value for clean desert/background
# aerosol at 550 nm; replace with your own).
SSA_PRIOR = 0.93

MAX_GAP = pd.Timedelta("30min")   # AERONET further than this from a minute -> no inputs
SSA_MAX_GAP = pd.Timedelta("2h")


def _read_aeronet(path):
    """AERONET V3 csv (6 header lines, -999 = missing) with a UTC DatetimeIndex."""
    df = pd.read_csv(path, skiprows=6, na_values=[-999, -999.0])
    t = pd.to_datetime(df["Date(dd:mm:yyyy)"] + " " + df["Time(hh:mm:ss)"],
                       format="%d:%m:%Y %H:%M:%S", utc=True)
    return df.set_index(t).sort_index()


@lru_cache
def aeronet(path=AERONET_AOD):
    df = _read_aeronet(path)
    return pd.DataFrame({
        "aod500": df["AOD_500nm"],
        "alpha": df["440-870_Angstrom_Exponent"],
        "pwv": 10 * df["Precipitable_Water(cm)"],     # cm -> mm
    }).dropna()


@lru_cache
def aeronet_ssa(path=AERONET_SSA):
    df = _read_aeronet(path)
    cols = {c: f"ssa{c.split('[')[1].rstrip('nm]')}" for c in df if c.startswith("Single_Scattering")}
    return df[list(cols)].rename(columns=cols)


@lru_cache
def modis_ozone(path=MODIS_07, radius_km=25.0):
    """Mean MODIS Total_Ozone (DU) over pixels within `radius_km` of the site."""
    import netCDF4                      # reads HDF4; scale_factor is applied on read

    with netCDF4.Dataset(path) as ds:
        lat, lon = ds["Latitude"][:], ds["Longitude"][:]
        o3 = ds["Total_Ozone"][:]
        t0 = pd.Timestamp("1993-01-01", tz="UTC") + pd.Timedelta(seconds=float(ds["Scan_Start_Time"][:].mean()))
    dist = 111.2 * np.hypot(lat - SITE_LAT, (lon - SITE_LON) * np.cos(np.deg2rad(SITE_LAT)))
    near = (dist < radius_km) & ~np.ma.getmaskarray(o3)
    if not near.any():
        raise ValueError(f"no valid MODIS ozone within {radius_km} km of the site in {path}")
    vals = np.ma.getdata(o3)[near]
    return {"o3": float(vals.mean()), "std": float(vals.std()), "n": int(near.sum()), "time": t0}


def _interp(src, times, max_gap):
    """Linear-in-time interpolation of every column of `src` onto `times`;
    NaN where the nearest source sample is more than `max_gap` away."""
    x, t = src.index.asi8, pd.DatetimeIndex(times).asi8
    out = pd.DataFrame({c: np.interp(t, x, src[c].to_numpy(), left=np.nan, right=np.nan)
                        for c in src}, index=times)
    nearest = np.abs(t[:, None] - x[None, :]).min(axis=1)
    out[nearest > max_gap.value] = np.nan
    return out


def _ssa550(ssa):
    """SSA at 550 nm, linear between 440 and 675 nm."""
    w = (550 - 440) / (675 - 440)
    return (1 - w) * ssa["ssa440"] + w * ssa["ssa675"]


def attach(minutes):
    """Add the observed inputs to a frame of BSRN minutes (UTC index).

    Minutes without AERONET direct-sun data within MAX_GAP are dropped.
    """
    out = minutes.join(_interp(aeronet(), minutes.index, MAX_GAP))
    out = out.dropna(subset=["aod500", "alpha", "pwv"])

    o3 = modis_ozone()
    out["o3"] = o3["o3"]

    ssa = aeronet_ssa().assign(ssa=_ssa550)[["ssa"]].dropna()
    out["ssa"] = _interp(ssa, out.index, SSA_MAX_GAP)["ssa"] if len(ssa) else np.nan
    out["ssa_source"] = np.where(out["ssa"].isna(), "prior", "aeronet")
    out["ssa"] = out["ssa"].fillna(SSA_PRIOR)
    return out


if __name__ == "__main__":
    print(aeronet().describe().round(3))
    df = _read_aeronet(AERONET_AOD)
    ssa = aeronet_ssa()
    print(f"\nAERONET SSA: {ssa.notna().any(axis=1).sum()} of {len(ssa)} inversions have values "
          f"-> {'using them' if ssa.notna().any().any() else f'SSA_PRIOR = {SSA_PRIOR}'}")
    o3 = modis_ozone()
    print(f"MODIS ozone {o3['o3']:.1f} +- {o3['std']:.1f} DU ({o3['n']} pixels, {o3['time']:%Y-%m-%d %H:%M} UTC)")
