"""Frequentist estimation of theta = (k, ssa, g[, c_dni]) by nonlinear least squares (Smith ch. 7).

Statistical model per QoI q in {DNI, DHI} at the calibration minutes i = 1..n
(9 BSRN minutes on 2020-07-31, see calib_model.CAL_TIMES):

    d_qi = f_qi(theta) + eps_qi,   eps_qi ~ N(0, sigma_q^2) iid

f comes from the uvspec grid surrogate (calib_surrogate.Surrogate).

One QoI
    theta_hat = argmin SS(theta) within the bounds, SS = sum_i (d_i - f_i(theta))^2
    sigma_hat^2 = SS(theta_hat) / (n - p)
    chi_ij = d f_i / d theta_j at theta_hat (sensitivity matrix, central differences)
    V = sigma_hat^2 (chi^T chi)^-1,   95% CI  theta_hat_j +- t(0.975, n - p) sqrt(V_jj)
Two QoIs (DNI + DHI)
    weighted least squares: residuals of QoI q divided by sigma_q, with sigma_q
    re-estimated from its residuals (sigma_q^2 = SS_q / (n - p/2), the residual degrees
    of freedom split equally between the QoIs) until the weights stop changing
    (iterated feasible generalized least squares); V = (chi_w^T chi_w)^-1 with the
    rows of chi divided by sigma_q. The t quantile uses the per-QoI residual degrees
    of freedom n - p/2, not 2n - p: estimating the two sigmas inside the weights adds
    uncertainty that V ignores. These intervals are approximate: on the linear
    benchmark (same design, check d) they cover about 93% for a nominal 95%
    (t(2n - p) gives about 91%). One-QoI intervals are exact under the model.
Parameters on a bound at theta_hat
    the asymptotic interval does not hold at a bound: those parameters are reported
    as 'at bound' and V is computed for the interior parameters with them held fixed,
    so the intervals and bands are conditional on the bound values. sigma and the
    degrees of freedom still count every estimated parameter (deliberately
    conservative: the residual dof of the fit that chose the bound).
    An interval can extend past a bound (asymptotic, symmetric): flagged
    'ci_beyond_bounds'.
Identifiability (lecture 06, Smith ch. 6)
    eigenvalues of the scaled information matrix D chi_w^T chi_w D (D = parameter
    ranges): a small eigenvalue means a combination of parameters the data do not fix.
Cases *_aer
    SSA and g fixed at the AERONET Level 1.5 inversions of the day (no Level 2.0 SSA at
    GOB), so only k is estimated: does measured SSA and g reconcile DNI and DHI?
Prediction at any gridded minute x (calibration and validation)
    y_hat = f(x, theta_hat), g = d f(x) / d theta
    confidence band  y_hat +- t sqrt(g V g^T)
    prediction band  y_hat +- t sqrt(sigma_q^2 + g V g^T)

    python -m libradtran_uvspec.calib_frequentist benchmark     # linear model, closed form + coverage
    python -m libradtran_uvspec.calib_frequentist fit [case ...]
    python -m libradtran_uvspec.calib_frequentist jaccheck [case ...]   # WSL: chi vs direct uvspec
    python -m libradtran_uvspec.calib_frequentist transfer [case ...]   # WSL: 2020-07-30 and 08-01
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t

from . import calib_surrogate as cs

OUT = cs.OUT / "frequentist"
CASES = {
    "dni":        dict(qois=["DNI"], estimate=["k"], bounds=cs.PHYS),
    "dni_c":      dict(qois=["DNI"], estimate=["k", "c_dni"], bounds=cs.PHYS),
    "dhi":        dict(qois=["DHI"], estimate=["k", "ssa", "g"], bounds=cs.PHYS),
    "dhi_gfix":   dict(qois=["DHI"], estimate=["k", "ssa"], bounds=cs.PHYS),
    "joint":      dict(qois=["DNI", "DHI"], estimate=["k", "ssa", "g"], bounds=cs.PHYS),
    "joint_gfix": dict(qois=["DNI", "DHI"], estimate=["k", "ssa"], bounds=cs.PHYS),
    "joint_wide": dict(qois=["DNI", "DHI"], estimate=["k", "ssa", "g"], bounds=cs.WIDE),
    "joint_c":    dict(qois=["DNI", "DHI"], estimate=["k", "ssa", "g", "c_dni"], bounds=cs.PHYS),
    # SSA and g fixed at the AERONET Level 1.5 day means (calib_surrogate.aeronet_l15)
    "dhi_aer":    dict(qois=["DHI"], estimate=["k"], bounds=cs.PHYS, fixed="aeronet"),
    "joint_aer":  dict(qois=["DNI", "DHI"], estimate=["k"], bounds=cs.PHYS, fixed="aeronet"),
}
DEFAULT_CASES = list(CASES)
N_STARTS = 16              # random starts (plus the nominal) for every least-squares pass
START_SEED = 0
H_REL = 0.02               # finite-difference step, fraction of the parameter range
BOUND_TOL = 1e-3           # 'at bound' if closer than this fraction of the range
MAX_ITER = 200             # weight iterations for two QoIs
LEVEL = 0.95
TRANSFER_DATES = ["2020-07-30", "2020-08-01"]
TRANSFER_TIMES = ["08:00", "10:00", "11:00", "12:00", "14:00"]


# ---------------------------------------------------------------- core
def _full(nominal, idx, x):
    th = np.array(nominal, float)
    th[idx] = x
    return th


def jacobian(model, theta, idx, lo, hi, h):
    """d model(theta) / d theta_j for j in idx by central differences, shortened to one
    side inside [lo, hi] near a bound. model(theta) -> (n, 2); returns (n, 2, len(idx))."""
    F0 = model(theta)
    J = np.empty(F0.shape + (len(idx),))
    for c, (j, l, u, hj) in enumerate(zip(idx, lo, hi, h)):
        tp, tm = theta.copy(), theta.copy()
        tp[j], tm[j] = min(theta[j] + hj, u), max(theta[j] - hj, l)
        J[..., c] = (model(tp) - model(tm)) / (tp[j] - tm[j])
    return J


def fit(model, d, qi, idx, lo, hi, nominal, n_starts=N_STARTS, seed=START_SEED):
    """Least squares (one QoI) or iterated weighted least squares (two QoIs).

    model(theta_full) -> (n, 2); d (n, 2) observations; qi QoI columns used;
    idx indices of the estimated parameters in theta_full, with bounds lo, hi.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n, nq, p = d.shape[0], len(qi), len(idx)
    rng = np.random.default_rng(seed)
    starts = np.vstack([np.clip(np.asarray(nominal, float)[idx], lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo)),
                        rng.uniform(lo, hi, (n_starts, p))])

    def resid(x, w):
        F = model(_full(nominal, idx, x))
        return ((d[:, qi] - F[:, qi]) * w).T.ravel()

    w = np.ones(nq)
    history = []
    for _ in range(MAX_ITER if nq > 1 else 1):
        best = None
        for x0 in starts:
            r = least_squares(resid, x0, bounds=(lo, hi), args=(w,), method="trf", x_scale=hi - lo,
                              xtol=1e-12, ftol=1e-12, gtol=1e-12)
            if best is None or r.cost < best.cost:
                best = r
        x = best.x
        F = model(_full(nominal, idx, x))
        ss = ((d[:, qi] - F[:, qi]) ** 2).sum(axis=0)
        sigma = np.sqrt(ss / (n - p / nq))           # n - p for one QoI
        history.append(dict(x=x.tolist(), sigma=sigma.tolist()))
        if nq == 1 or np.allclose(1 / sigma, w, rtol=1e-9):
            break
        w = 1 / sigma
    else:
        raise RuntimeError("weights did not converge")
    return dict(x=x, ss=ss, sigma=sigma, dof=n * nq - p, t_dof=n - p / nq, history=history, starts=starts)


def analyse(model, model_all, d, qi, idx, lo, hi, nominal, res):
    """Intervals, identifiability and prediction at theta_hat (see module docstring)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x, sigma, dof = res["x"], res["sigma"], res["dof"]
    theta = _full(nominal, idx, x)
    rng_ = hi - lo
    at_bound = (x - lo < BOUND_TOL * rng_) | (hi - x < BOUND_TOL * rng_)
    h = H_REL * rng_
    J_all = jacobian(model_all, theta, idx, lo, hi, h)         # (n_all, 2, p)
    F_all = model_all(theta)
    J = jacobian(model, theta, idx, lo, hi, h)                 # calibration minutes
    chi_w = np.vstack([J[:, q, :] / s for q, s in zip(qi, sigma)])      # (n nq, p)
    tq = float(student_t.ppf(0.5 + LEVEL / 2, res["t_dof"]))
    # identifiability, all estimated parameters, scaled by their ranges
    FI = (chi_w * rng_).T @ (chi_w * rng_)
    evals, evecs = np.linalg.eigh(FI)
    out = dict(theta_hat=theta.tolist(), at_bound=at_bound.tolist(), sigma=sigma.tolist(), dof=int(dof), t=tq,
               t_dof=float(res["t_dof"]),
               intervals="exact under the model" if len(qi) == 1 else
               "approximate (per-QoI dof; benchmark coverage about 93% for nominal 95%)",
               ss=res["ss"].tolist(), info_eigenvalues=evals.tolist(),
               info_condition=float(evals[-1] / max(evals[0], 1e-300)),
               weakest_direction=evecs[:, 0].tolist(), chi_cal=J.tolist())
    I = np.flatnonzero(~at_bound)
    se = np.full(len(idx), np.nan)
    corr = np.full((len(idx), len(idx)), np.nan)
    V = None
    if len(I):
        A = chi_w[:, I].T @ chi_w[:, I]
        V = np.linalg.inv(A)
        se[I] = np.sqrt(np.diag(V))
        corr[np.ix_(I, I)] = V / np.outer(se[I], se[I])
    out.update(se=se.tolist(), corr=corr.tolist(), V_interior=None if V is None else V.tolist(),
               interior=I.tolist(),
               ci=[[float(x[j] - tq * se[j]), float(x[j] + tq * se[j])] if j in I else None for j in range(len(idx))],
               ci_beyond_bounds=[bool(j in I and (x[j] - tq * se[j] < lo[j] or x[j] + tq * se[j] > hi[j]))
                                 for j in range(len(idx))],
               conditional_on_bounds=bool(at_bound.any()))
    # prediction at every gridded minute
    pred = {}
    for j in (0, 1):
        y = F_all[:, j]
        var_c = np.einsum("mi,ij,mj->m", J_all[:, j, I], V, J_all[:, j, I]) if V is not None else np.zeros(len(y))
        entry = dict(y=y.tolist(), conf=[(y - tq * np.sqrt(var_c)).tolist(), (y + tq * np.sqrt(var_c)).tolist()])
        if j in qi:
            s = sigma[qi.index(j)]
            half = tq * np.sqrt(s ** 2 + var_c)
            entry["pred"] = [(y - half).tolist(), (y + half).tolist()]
        pred[cs.QOIS[j]] = entry
    out["prediction"] = pred
    return out


# ---------------------------------------------------------------- project cases
def fit_case(name):
    spec = CASES[name]
    sur = cs.Surrogate()                                     # all 17 minutes must be gridded
    cal = (sur.minutes.role == "cal").to_numpy()
    d_all = sur.minutes[["dni", "dhi"]].to_numpy()
    d = d_all[cal]
    qi = [cs.QOIS.index(q) for q in spec["qois"]]
    idx = [cs.NAMES.index(p) for p in spec["estimate"]]
    lo = [spec["bounds"][p][0] for p in spec["estimate"]]
    hi = [spec["bounds"][p][1] for p in spec["estimate"]]

    base, fixed = cs.NOMINAL.copy(), {}
    if spec.get("fixed") == "aeronet":
        a = cs.aeronet_l15()
        for p in ("ssa", "g"):
            base[cs.NAMES.index(p)] = a[p]["mean"]
        fixed = dict(source="AERONET Level 1.5 almucantar, 2020-07-31 mean at 550 nm", **a)

    def model(th):
        return sur(th)[cal]

    res = fit(model, d, qi, idx, lo, hi, base)
    out = analyse(model, sur, d, qi, idx, lo, hi, base, res)
    role = sur.minutes.role.to_numpy()
    cov = {}
    for q in spec["qois"]:
        j = cs.QOIS.index(q)
        P = np.array(out["prediction"][q]["pred"])
        inside = (d_all[:, j] >= P[0]) & (d_all[:, j] <= P[1])
        cov[q] = {r: f"{int(inside[role == r].sum())}/{int((role == r).sum())}" for r in ("cal", "val")}
    F_nom = sur(cs.NOMINAL)
    out.update(case=name, **spec, names=cs.NAMES, estimated_index=idx, coverage=cov,
               times=[str(t) for t in sur.times], role=role.tolist(), zenith=sur.minutes.zenith.tolist(),
               obs=d_all.tolist(), nominal_model=F_nom.tolist(), n_cal=int(cal.sum()),
               settings=dict(n_starts=N_STARTS, start_seed=START_SEED, h_rel=H_REL, bound_tol=BOUND_TOL,
                             level=LEVEL, surrogate=sur.method, history=res["history"]))
    out["fixed"] = fixed
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    _print(name, out, spec)
    return out


def _print(name, out, spec):
    print(f"--- {name} (n_cal = {out['n_cal']}, QoIs {spec['qois']}, dof {out['dof']}, "
          f"t({out['t_dof']:g}) = {out['t']:.3f}, intervals {out['intervals']})")
    if out.get("fixed"):
        print("  fixed: " + ", ".join(f"{p} {out['theta_hat'][cs.NAMES.index(p)]:.4f}" for p in ("ssa", "g"))
              + f" ({out['fixed']['source']})")
    for c, p in enumerate(spec["estimate"]):
        th = out["theta_hat"][cs.NAMES.index(p)]
        if out["at_bound"][c]:
            print(f"  {p:5s} {th:.4f}  AT BOUND {spec['bounds'][p]} (no asymptotic CI)")
        else:
            lo, hi = out["ci"][c]
            flag = "  (extends past a bound)" if out["ci_beyond_bounds"][c] else ""
            print(f"  {p:5s} {th:.4f}  se {out['se'][c]:.4f}  95% CI [{lo:.4f}, {hi:.4f}]{flag}")
    for q, s in zip(spec["qois"], out["sigma"]):
        print(f"  sigma_{q} {s:.2f} W/m2   coverage {out['coverage'][q]}")
    print(f"  information eigenvalues {np.round(out['info_eigenvalues'], 3).tolist()}  "
          f"condition {out['info_condition']:.2e}  weakest {np.round(out['weakest_direction'], 3).tolist()}")


# ---------------------------------------------------------------- benchmark
def benchmark(M=2000):
    """Linear model y_q = X_q b + e_q (n = 9 per output, sigma = 0.5 and 0.2) through fit/analyse.

    (a) one output, each column (qi = [0] and [1]): b_hat, V and the confidence and
        prediction bands must equal closed-form OLS;
    (b) two outputs: at the converged weights, b_hat and V must equal weighted least
        squares (X^T W X)^-1 X^T W y and (X^T W X)^-1, and sigma_q^2 = SS_q / (n - p/2);
    (c) coverage through fit/analyse, one output, M data sets (seed 1): the 95% CIs of b
        and the 95% prediction interval of a new observation at x = 0.5;
    (d) coverage through fit/analyse, two outputs, M data sets (seed 5): reported, not
        required to reach 95% (approximate intervals, see the module docstring).
    """
    x = np.linspace(0, 1, 9)
    X = [np.column_stack([np.ones_like(x), x]), np.column_stack([np.ones_like(x), x ** 2])]
    b_true, sig = np.array([1.0, -0.5]), np.array([0.5, 0.2])
    lo, hi, nominal, idx = [-10, -10], [10, 10], np.zeros(2), [0, 1]

    def m(th):
        return np.column_stack([X[0] @ th, X[1] @ th])

    def run(d, qi):
        r = fit(m, d, qi, idx, lo, hi, nominal, n_starts=0)
        return r, analyse(m, m, d, qi, idx, lo, hi, nominal, r)

    rng = np.random.default_rng(0)
    y = [Xk @ b_true + s * rng.standard_normal(9) for Xk, s in zip(X, sig)]
    d = np.column_stack(y)
    out = {}
    # (a)
    worst = dict(b=0.0, V=0.0, band=0.0)
    for q in (0, 1):
        r, a = run(d, [q])
        XtXi = np.linalg.inv(X[q].T @ X[q])
        b_ols = XtXi @ X[q].T @ y[q]
        s2 = np.sum((y[q] - X[q] @ b_ols) ** 2) / (9 - 2)
        V_ols = s2 * XtXi
        tq = student_t.ppf(0.975, 7)
        yhat = X[q] @ b_ols
        var = np.einsum("mi,ij,mj->m", X[q], V_ols, X[q])
        hc, hp = tq * np.sqrt(var), tq * np.sqrt(s2 + var)
        P = a["prediction"][cs.QOIS[q]]
        band = max(np.max(np.abs(np.array(P["conf"]) - np.array([yhat - hc, yhat + hc]))),
                   np.max(np.abs(np.array(P["pred"]) - np.array([yhat - hp, yhat + hp]))))
        worst["b"] = max(worst["b"], float(np.max(np.abs(r["x"] - b_ols))))
        worst["V"] = max(worst["V"], float(np.max(np.abs(np.array(a["V_interior"]) - V_ols) / np.abs(V_ols))))
        worst["band"] = max(worst["band"], float(band))
    out["a"] = worst
    # (b)
    r, b_ = run(d, [0, 1])
    W = 1 / r["sigma"] ** 2
    A = sum(w * Xk.T @ Xk for w, Xk in zip(W, X))
    b_wls = np.linalg.solve(A, sum(w * Xk.T @ yk for w, Xk, yk in zip(W, X, y)))
    ss = np.array([np.sum((yk - Xk @ b_wls) ** 2) for Xk, yk in zip(X, y)])
    Ai = np.linalg.inv(A)
    out["b"] = dict(b_err=float(np.max(np.abs(r["x"] - b_wls))),
                    V_rel_err=float(np.max(np.abs(np.array(b_["V_interior"]) - Ai) / np.abs(Ai))),
                    sigma_err=float(np.max(np.abs(r["sigma"] - np.sqrt(ss / (9 - 1))))),
                    weight_iterations=len(r["history"]))
    se_cov = float(np.sqrt(0.95 * 0.05 / M))
    # (c) one output, through fit/analyse
    rng = np.random.default_rng(1)
    hits_b, hits_p = np.zeros(2), 0
    for _ in range(M):
        dd = np.column_stack([X[0] @ b_true + sig[0] * rng.standard_normal(9), np.zeros(9)])
        r, a = run(dd, [0])
        hits_b += np.abs(r["x"] - b_true) <= a["t"] * np.array(a["se"])
        lo_p, hi_p = a["prediction"]["DNI"]["pred"][0][4], a["prediction"]["DNI"]["pred"][1][4]
        y_new = X[0][4] @ b_true + sig[0] * rng.standard_normal()
        hits_p += lo_p <= y_new <= hi_p
    out["c"] = dict(coverage_b=(hits_b / M).tolist(), coverage_pred=hits_p / M, M=M, seed=1, mc_se=se_cov)
    # (d) two outputs, through fit/analyse
    rng = np.random.default_rng(5)
    hits, n_ok, fails = np.zeros(2), 0, 0
    for _ in range(M):
        dd = np.column_stack([Xk @ b_true + s * rng.standard_normal(9) for Xk, s in zip(X, sig)])
        try:
            r, a = run(dd, [0, 1])
        except RuntimeError:
            fails += 1
            continue
        n_ok += 1
        hits += np.abs(r["x"] - b_true) <= a["t"] * np.array(a["se"])
    out["d"] = dict(coverage_b=(hits / max(n_ok, 1)).tolist(), M=M, converged=n_ok, failed=fails, seed=5,
                    mc_se=se_cov, t_dof=9 - 2 / 2)
    out["pass_a"] = bool(worst["b"] < 1e-6 and worst["V"] < 1e-4 and worst["band"] < 1e-6)
    out["pass_b"] = bool(out["b"]["b_err"] < 1e-6 and out["b"]["V_rel_err"] < 1e-4 and out["b"]["sigma_err"] < 1e-8)
    out["pass_c"] = bool(all(abs(c - 0.95) < 3 * se_cov for c in out["c"]["coverage_b"] + [out["c"]["coverage_pred"]]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- WSL steps (need libRadtran)
def _direct(row, theta):
    from . import calib_model as cm
    y = cm.run_theta(row, *theta[:3])[:2].copy()
    y[0] *= theta[3]
    return y


def jaccheck(cases):
    """Sensitivity matrix from the surrogate vs central differences of direct uvspec runs."""
    from . import calib_model  # noqa: F401  (fails early without libRadtran)
    mins = cs.load_minutes()
    rows = [r for _, r in mins[mins.role == "cal"].iterrows()]
    out = {}
    for name in cases:
        R = json.loads((OUT / f"{name}.json").read_text())
        theta, idx = np.array(R["theta_hat"]), R["estimated_index"]
        lo = [R["bounds"][cs.NAMES[j]][0] for j in idx]
        hi = [R["bounds"][cs.NAMES[j]][1] for j in idx]
        h = H_REL * (np.array(hi) - np.array(lo))

        def direct_all(th):
            with ThreadPoolExecutor(8) as pool:
                return np.array(list(pool.map(lambda r: _direct(r, th), rows)))

        Jd = jacobian(direct_all, theta, idx, lo, hi, h)
        Js = np.array(R["chi_cal"])
        rel = {f"{cs.NAMES[j]}/{q}": float(np.linalg.norm(Js[:, qi, c] - Jd[:, qi, c]) / max(np.linalg.norm(Jd[:, qi, c]), 1e-12))
               for c, j in enumerate(idx) for qi, q in enumerate(cs.QOIS) if np.linalg.norm(Jd[:, qi, c]) > 1e-9}
        out[name] = rel
        print(name, {k: round(v, 4) for k, v in rel.items()}, flush=True)
    (OUT / "jaccheck.json").write_text(json.dumps(out, indent=1))
    return out


def transfer(cases):
    """Prediction intervals from theta_hat on other days, with direct uvspec runs.

    The interval uses sigma_hat and V from 2020-07-31, so it tests whether that
    error scale carries over to a day with a different aerosol load.
    """
    import pandas as pd
    from . import calib_model as cm

    out = {}
    for name in cases:
        R = json.loads((OUT / f"{name}.json").read_text())
        theta, idx, I = np.array(R["theta_hat"]), R["estimated_index"], R["interior"]
        V = np.array(R["V_interior"]) if R["V_interior"] is not None else None
        lo = np.array([R["bounds"][cs.NAMES[j]][0] for j in idx])
        hi = np.array([R["bounds"][cs.NAMES[j]][1] for j in idx])
        h = H_REL * (hi - lo)
        sig = dict(zip(R["qois"], R["sigma"]))
        res = []
        for date in TRANSFER_DATES:
            day = cm.load_day(date)
            for t in TRANSFER_TIMES:
                target = pd.Timestamp(f"{date} {t}", tz="UTC")
                i = day.index.get_indexer([target], method="nearest")[0]
                if abs(day.index[i] - target) > cm.MAX_OFFSET:
                    raise ValueError(f"no clear minute within {cm.MAX_OFFSET} of {target}")
                row = day.iloc[i]
                thetas = [theta]
                for c in I:
                    j = idx[c]
                    tp, tm = theta.copy(), theta.copy()
                    tp[j], tm[j] = min(theta[j] + h[c], hi[c]), max(theta[j] - h[c], lo[c])
                    thetas += [tp, tm]
                with ThreadPoolExecutor(8) as pool:
                    Y = np.array(list(pool.map(lambda th: _direct(row, th), thetas)))
                y = Y[0]
                g = np.column_stack([(Y[1 + 2 * c] - Y[2 + 2 * c]) / (thetas[1 + 2 * c][idx[I[c]]] - thetas[2 + 2 * c][idx[I[c]]])
                                     for c in range(len(I))]) if len(I) else np.zeros((2, 0))
                obs = np.array([row.dni, row.dhi])
                nom = _direct(row, cs.NOMINAL)
                entry = dict(time=str(row.name), zenith=float(row.zenith), aod500=float(row.aod500),
                             obs=obs.tolist(), y=y.tolist(), nominal=nom.tolist())
                for jq, q in enumerate(cs.QOIS):
                    if q not in sig:
                        continue
                    var_c = float(g[jq] @ V @ g[jq]) if V is not None else 0.0
                    half = R["t"] * np.sqrt(sig[q] ** 2 + var_c)
                    entry[q] = dict(pred=[float(y[jq] - half), float(y[jq] + half)],
                                    inside=bool(abs(obs[jq] - y[jq]) <= half))
                res.append(entry)
                print(f"{name} {row.name:%Y-%m-%d %H:%M} aod500 {row.aod500:.3f}: "
                      + "  ".join(f"{q} obs {obs[jq]:.0f} fit {y[jq]:.1f} nominal {nom[jq]:.1f}"
                                  + (f" PI [{entry[q]['pred'][0]:.0f}, {entry[q]['pred'][1]:.0f}]" if q in entry else "")
                                  for jq, q in enumerate(cs.QOIS)), flush=True)
        out[name] = res
    path = OUT / "transfer.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(out)
    path.write_text(json.dumps(old, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["benchmark", "fit", "jaccheck", "transfer"])
    ap.add_argument("cases", nargs="*", default=DEFAULT_CASES)
    a = ap.parse_args()
    if a.step == "benchmark":
        benchmark()
    elif a.step == "fit":
        for c in a.cases:
            fit_case(c)
    elif a.step == "jaccheck":
        jaccheck(a.cases)
    else:
        transfer(a.cases)


if __name__ == "__main__":
    main()
