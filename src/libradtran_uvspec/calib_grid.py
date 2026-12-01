"""Precompute uvspec on a (k, ssa, g) tensor grid at the calibration and validation minutes.

The estimation (calib_frequentist.py, through calib_surrogate.py) then interpolates
these tables instead of calling uvspec, so a fit with many starts costs seconds. The grid is
checked against direct runs at Latin hypercube points (`heldout`).

Run from WSL (libRadtran), from the folder where uvspec may write `randomseed`:

    cd outputs/calib
    PYTHONPATH=<repo>/src CEE362_GOB_PARQUET=<path to GOB.parquet> \
        python -m libradtran_uvspec.calib_grid all

Steps (each is resumable: finished minutes are skipped):
    minutes   select the 17 minutes and save minutes.parquet
    day       nominal run (k = 1, ssa 0.93, g 0.72) every 10 min of the clear window,
              plane-parallel and pseudospherical
    grid      tensor grid per minute -> grid/<HHMM>.npz
    heldout   N_HELDOUT Latin hypercube points per minute -> heldout/<HHMM>.npz
    all       the four steps in that order (calibration minutes before validation ones)
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import qmc

from . import calib_model as cm

DATE = "2020-07-31"
# Grid nodes. ssa goes below the physical bound (0.70) so a fit can show
# where the data want it; k and g cover their bounds.
K_NODES = np.round(np.arange(0.0, 2.5 + 1e-9, 0.125), 4)        # 21
SSA_NODES = np.round(np.arange(0.50, 1.00 + 1e-9, 0.05), 4)     # 11
G_NODES = np.round(np.arange(0.55, 0.85 + 1e-9, 0.05), 4)       # 7
N_HELDOUT = 30
HELDOUT_SEED = 7
N_JOBS = 8
OUT = cm.OUT


def _tag(t):
    return pd.Timestamp(t).strftime("%H%M")


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _run_many(row, X, pseudospherical=False):
    with ThreadPoolExecutor(N_JOBS) as pool:
        return np.array(list(pool.map(lambda x: cm.run_theta(row, *x, pseudospherical=pseudospherical), X)))


def step_minutes():
    day = cm.load_day(DATE)
    mins = cm.select_minutes(day, DATE)
    OUT.mkdir(parents=True, exist_ok=True)
    mins.to_parquet(OUT / "minutes.parquet")
    settings = dict(
        date=DATE, cal_times=cm.CAL_TIMES, val_times=cm.VAL_TIMES,
        k_nodes=K_NODES.tolist(), ssa_nodes=SSA_NODES.tolist(), g_nodes=G_NODES.tolist(),
        n_heldout=N_HELDOUT, heldout_seed=HELDOUT_SEED, heldout_seed_key="SeedSequence([seed, HHMM])",
        theta=cm.THETA,
        fixed=dict(cm.dm.FIXED), ozone_reader=cm.OZONE_READER,
        model="disort_model FIXED (plane-parallel), aod500 = k * AERONET aod500",
        n_clear_minutes=int(len(day)),
    )
    (OUT / "grid_settings.json").write_text(json.dumps(settings, indent=1, default=str))
    return day, mins


def step_day(day):
    """Nominal model over the day every 10 min, both geometries (direct runs)."""
    path = OUT / "day_nominal.parquet"
    if path.exists():
        return
    sel = day[day.index.minute % 10 == 0]
    X = [(1.0, cm.THETA["ssa"]["nominal"], cm.THETA["g"]["nominal"])]
    rows = []
    for t, row in sel.iterrows():
        pp = _run_many(row, X)[0]
        ps = _run_many(row, X, pseudospherical=True)[0]
        rows.append(dict(time=t, zenith=row.zenith, dni_obs=row.dni, dhi_obs=row.dhi, ghi_obs=row.ghi,
                         DNI=pp[0], DHI=pp[1], GHI=pp[2], DNI_ps=ps[0], DHI_ps=ps[1], GHI_ps=ps[2]))
    pd.DataFrame(rows).set_index("time").to_parquet(path)
    print(f"day: {len(rows)} minutes", flush=True)


def step_grid(mins):
    X = list(product(K_NODES, SSA_NODES, G_NODES))
    for t, row in mins.iterrows():
        path = OUT / "grid" / f"{_tag(t)}.npz"
        if path.exists():
            continue
        t0 = time.time()
        Y = _run_many(row, X).reshape(len(K_NODES), len(SSA_NODES), len(G_NODES), 3)
        _save(path, k=K_NODES, ssa=SSA_NODES, g=G_NODES, Y=Y, time=str(t), role=row.role)
        print(f"grid {t:%H:%M} ({row.role}): {len(X)} runs in {time.time() - t0:.0f} s", flush=True)


def step_heldout(mins):
    lo = np.array([K_NODES[0], SSA_NODES[0], G_NODES[0]])
    hi = np.array([K_NODES[-1], SSA_NODES[-1], G_NODES[-1]])
    for t, row in mins.iterrows():
        path = OUT / "heldout" / f"{_tag(t)}.npz"
        if path.exists():
            continue
        # one independent stream per minute, keyed by the minute (HHMM), not by its
        # position in the list passed in (review fix, 2026-11-30)
        key = int(_tag(t))
        seed = np.random.SeedSequence([HELDOUT_SEED, key])
        U = qmc.LatinHypercube(d=3, seed=np.random.default_rng(seed)).random(N_HELDOUT)
        X = qmc.scale(U, lo, hi)
        Y = _run_many(row, X)
        _save(path, X=X, Y=Y, time=str(t), role=row.role, seed_key=key)
        print(f"heldout {t:%H:%M}: {len(X)} runs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["minutes", "day", "grid", "heldout", "all"])
    a = ap.parse_args()
    day, mins = step_minutes()
    order = pd.concat([mins[mins.role == "cal"], mins[mins.role == "val"]])
    if a.step in ("day", "all"):
        step_day(day)
    if a.step == "all":
        step_grid(order[order.role == "cal"])
        step_heldout(order[order.role == "cal"])
        step_grid(order[order.role == "val"])
        step_heldout(order[order.role == "val"])
    elif a.step == "grid":
        step_grid(order)
    elif a.step == "heldout":
        step_heldout(order)


if __name__ == "__main__":
    main()
