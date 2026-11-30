"""Sparse-grid polynomial chaos surrogate of the DISORT model (disort_model.py).

The 6 inputs are first mapped to independent standard normals with the Nataf
transform (nataf.py):

    x = T^-1(u),   u ~ N(0, I_6)

and each output is expanded in orthonormal probabilists' Hermite polynomials

    Y(u) ~ sum_a c_a Psi_a(u),   Psi_a(u) = prod_i He_{a_i}(u_i) / sqrt(a_i!)

The coefficients come from Smolyak sparse pseudo-spectral projection (Conrad &
Marzouk 2013): at level L, every tensor Gauss-Hermite grid with n_i = l_i
points, sum(l) <= L + d - 1, is projected onto its own Hermite basis (a_i < l_i)
and the projections are added with the Smolyak combination coefficients. This
avoids the aliasing of plain sparse-quadrature projection. With linear growth
(n = l) the result is the full total-degree L - 1 expansion. Gauss-Hermite
rules are not nested, so the only shared node is u_i = 0; repeated points are
run once.

    level  degree  terms  runs (d = 6)
      2      1        7      13
      3      2       28      85
      4      3       84     389
      5      4      210    1433

Mean and variance follow from the coefficients (c_0 and sum c_a^2), and so do
the Sobol indices. They are indices of the *decorrelated* variables u: with
the Cholesky factor in nataf.py, u_1 is the first column alone, u_2 is the part
of column 2 not explained by column 1, and so on. So if the inputs are
correlated, the indices depend on the column order.

Usage:

    from libradtran_uvspec import disort_model as dm, input_uncertainty as iu, sparse_grid as sg

    row = dm.load_day().iloc[300]
    nt = iu.fit_nataf(row)                   # measurement uncertainty at this minute
                                             # (or any Nataf fitted on the 6 PARAM_NAMES)
    pce = sg.sparse_grid_pce(row, nt, level=3)
    pce.mean, pce.std                        # per output (GHI, DNI, DHI)
    pce.sobol()                              # first-order and total indices
    pce(U)                                   # surrogate at u-space points, shape (n, 3)
    sg.validate(pce, row, nt, n=50)          # surrogate vs DISORT at random points
"""
import sys
from itertools import product
from math import comb, factorial
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss

if __name__ == "__main__" and not __package__:
    # Run as a plain script (`python sparse_grid.py`): put src/ on the path so
    # the relative imports below resolve inside the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "libradtran_uvspec"

from . import disort_model as dm
from .nataf import Nataf

D = len(dm.PARAM_NAMES)


# ---------- 1-D building blocks ----------

def gauss_hermite(n):
    """n-point Gauss rule for N(0, 1): nodes and weights that sum to 1."""
    x, w = hermegauss(n)
    return x, w / w.sum()


def hermite_norm(x, p):
    """Orthonormal probabilists' Hermite polynomials He_k(x)/sqrt(k!), k = 0..p.

    Returns an array of shape x.shape + (p + 1,).
    """
    x = np.asarray(x, dtype=float)
    H = np.empty(x.shape + (p + 1,))
    H[..., 0] = 1.0
    if p >= 1:
        H[..., 1] = x
    for k in range(1, p):
        H[..., k + 1] = x * H[..., k] - k * H[..., k - 1]   # He_{k+1} = x He_k - k He_{k-1}
    return H / np.sqrt([factorial(k) for k in range(p + 1)])


# ---------- Smolyak index sets ----------

def _compositions(total, d):
    """All tuples of d positive ints summing to `total`."""
    if d == 1:
        yield (total,)
        return
    for first in range(1, total - d + 2):
        for rest in _compositions(total - first, d - 1):
            yield (first,) + rest


def smolyak_grids(level, d=D):
    """[(l, coefficient)] for the combination technique at `level` (l_i >= 1)."""
    q = level + d - 1
    out = []
    for s in range(max(d, q - d + 1), q + 1):
        c = (-1) ** (q - s) * comb(d - 1, q - s)
        out += [(l, c) for l in _compositions(s, d)]
    return out


def total_degree_indices(p, d=D):
    """Multi-indices with |a| <= p, in graded order (constant term first)."""
    idx = [a for a in product(range(p + 1), repeat=d) if sum(a) <= p]
    return np.array(sorted(idx, key=lambda a: (sum(a), tuple(-x for x in a))), dtype=int)


def sparse_points(level, d=D):
    """Unique u-space points of the level-`level` grid and, for each tensor
    grid, the indices of its points in that list.

    Returns (U, grids) where grids = [(l, c, tensor_nodes_idx, tensor_weights)].
    """
    keys, U, grids = {}, [], []
    for l, c in smolyak_grids(level, d):
        rules = [gauss_hermite(n) for n in l]
        pts = np.array(list(product(*[r[0] for r in rules])))
        wts = np.prod(np.array(list(product(*[r[1] for r in rules]))), axis=1)
        idx = []
        for x in pts:
            k = tuple(np.round(x, 12) + 0.0)     # + 0.0 folds -0.0 into 0.0
            if k not in keys:
                keys[k] = len(U)
                U.append(x)
            idx.append(keys[k])
        grids.append((l, c, np.array(idx), wts))
    return np.array(U), grids


# ---------- the surrogate ----------

class PCE:
    """Hermite polynomial chaos in u-space with coefficients `coef` (n_terms, n_out)."""

    def __init__(self, alpha, coef, outputs=dm.OUTPUTS, columns=dm.PARAM_NAMES):
        self.alpha = np.asarray(alpha, dtype=int)
        self.coef = np.asarray(coef, dtype=float)
        self.outputs = list(outputs)
        self.columns = list(columns)
        self.degree = int(self.alpha.sum(1).max())

    def basis(self, U):
        """Psi_a(U) for every multi-index, shape (n, n_terms)."""
        U = np.atleast_2d(U)
        H = hermite_norm(U, self.degree)                    # (n, d, p+1)
        d = np.arange(U.shape[1])
        return np.prod(H[:, d, self.alpha], axis=2)        # (n, n_terms, d) -> (n, n_terms)

    def __call__(self, U):
        """Surrogate outputs at u-space points U (n, d) -> (n, n_out)."""
        if isinstance(U, pd.DataFrame):
            U = U[self.columns].to_numpy(dtype=float)
        return self.basis(U) @ self.coef

    @property
    def mean(self):
        return pd.Series(self.coef[0], index=self.outputs)

    @property
    def var(self):
        return pd.Series((self.coef[1:] ** 2).sum(0), index=self.outputs)

    @property
    def std(self):
        return np.sqrt(self.var)

    def sobol(self):
        """First-order (S) and total (ST) Sobol indices of each u_i, per output."""
        c2 = self.coef ** 2
        var = c2[1:].sum(0)
        rows = []
        for i, name in enumerate(self.columns):
            only_i = (self.alpha[:, i] > 0) & (self.alpha.sum(1) == self.alpha[:, i])
            any_i = self.alpha[:, i] > 0
            for j, out in enumerate(self.outputs):
                rows.append(dict(param=name, output=out,
                                 S=c2[only_i, j].sum() / var[j],
                                 ST=c2[any_i, j].sum() / var[j]))
        return pd.DataFrame(rows).pivot(index="param", columns="output",
                                        values=["S", "ST"]).loc[self.columns]

    def to_frame(self):
        """Coefficients with one column per input's degree and one per output."""
        return pd.concat([pd.DataFrame(self.alpha, columns=self.columns),
                          pd.DataFrame(self.coef, columns=self.outputs)], axis=1)


def to_physical(U, nataf):
    """u-space points (n, d) -> physical inputs (n, d) in dm.PARAM_NAMES order."""
    missing = set(dm.PARAM_NAMES) - set(nataf.columns)
    if missing:
        raise ValueError(f"the Nataf transform is missing {sorted(missing)}")
    U = pd.DataFrame(np.atleast_2d(U), columns=dm.PARAM_NAMES)
    X = nataf.inverse(U[nataf.columns], timeIndex=False)
    return X[dm.PARAM_NAMES].to_numpy(dtype=float)


def sparse_grid_pce(row, nataf, level=3, n_jobs=8, out=None):
    """Hermite PCE of GHI, DNI, DHI at one BSRN minute `row`.

    row    : one row of dm.load_day() (sets sza, albedo and day of year).
    nataf  : a Nataf fitted (`.foward`) on samples of the 6 PARAM_NAMES.
    level  : Smolyak level L >= 1; the expansion is total degree L - 1.
    out    : optional parquet path for the runs (U, X and Y at every point).

    Returns a PCE. `pce.runs` holds the design (u, x and outputs at each point).
    """
    if level < 1:
        raise ValueError(f"level must be >= 1, got {level}")
    U, grids = sparse_points(level)
    X = to_physical(U, nataf)
    Y = dm.evaluate_many(X, row, n_jobs=n_jobs)

    alpha = total_degree_indices(level - 1)
    pos = {tuple(a): k for k, a in enumerate(alpha)}
    coef = np.zeros((len(alpha), Y.shape[1]))
    for l, c, idx, w in grids:
        # Tensor projection onto a_i < l_i; exact for these by Gauss orthogonality.
        a_l = np.array([a for a in alpha if all(ai < li for ai, li in zip(a, l))])
        H = hermite_norm(U[idx], max(l) - 1)                # (m, d, p+1)
        Psi = np.prod(H[:, np.arange(D), a_l], axis=2)     # (m, n_terms_l)
        coef[[pos[tuple(a)] for a in a_l]] += c * Psi.T @ (w[:, None] * Y[idx])

    pce = PCE(alpha, coef)
    pce.level = level
    pce.time = row.name
    pce.runs = pd.concat([
        pd.DataFrame(U, columns=[f"u_{k}" for k in dm.PARAM_NAMES]),
        pd.DataFrame(X, columns=dm.PARAM_NAMES),
        pd.DataFrame(Y, columns=dm.OUTPUTS),
    ], axis=1)
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        pce.runs.to_parquet(out, index=False)
    return pce


def validate(pce, row, nataf, n=50, seed=0, n_jobs=8):
    """Surrogate vs DISORT at `n` random u ~ N(0, I) points.

    Returns (table, summary): the points with model and surrogate outputs, and
    per output the RMSE, max |error| and relative RMSE (RMSE / model std).
    """
    U = np.random.default_rng(seed).standard_normal((n, D))
    Y = dm.evaluate_many(to_physical(U, nataf), row, n_jobs=n_jobs)
    Yhat = pce(U)
    err = Yhat - Y
    summary = pd.DataFrame({
        "rmse": np.sqrt((err ** 2).mean(0)),
        "max_abs": np.abs(err).max(0),
        "rel_rmse": np.sqrt((err ** 2).mean(0)) / Y.std(0),
    }, index=pce.outputs)
    table = pd.concat([pd.DataFrame(Y, columns=pce.outputs),
                       pd.DataFrame(Yhat, columns=[f"{k}_pce" for k in pce.outputs])], axis=1)
    return table, summary


if __name__ == "__main__":
    # python sparse_grid.py [level] [nataf.npz]
    # or  python -m libradtran_uvspec.sparse_grid [level] [nataf.npz]
    # Without a Nataf file, the inputs carry their measurement uncertainty at
    # the minute (input_uncertainty.py).
    from . import input_uncertainty as iu

    level = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    day = dm.load_day("2020-07-31")
    row = day.iloc[len(day) // 2]
    if len(sys.argv) > 2:
        nt = Nataf.load(sys.argv[2])
    else:
        nt = iu.fit_nataf(row)

    out = dm.observations.DATA_DIR.parent / "outputs"
    pce = sparse_grid_pce(row, nt, level=level, out=out / f"sparse_grid_L{level}.parquet")
    pce.to_frame().to_parquet(out / f"pce_coef_L{level}.parquet", index=False)

    pd.set_option("display.width", 200)
    print(f"{row.name}, sza {row.zenith:.1f}: level {level}, degree {pce.degree}, "
          f"{len(pce.runs)} runs, {len(pce.alpha)} terms\n")
    obs = row[["ghi", "dni", "dhi"]].astype(float).set_axis(dm.OUTPUTS)
    print(pd.DataFrame({"mean": pce.mean, "std": pce.std, "BSRN": obs,
                        "z = (BSRN - mean) / std": (obs - pce.mean) / pce.std}).round(2), "\n")
    print(pce.sobol().round(4), "\n")
    _, summary = validate(pce, row, nt, n=50)
    print("validation on 50 random points:\n", summary.round(3))
    print(f"\nwrote {out / f'sparse_grid_L{level}.parquet'} and {out / f'pce_coef_L{level}.parquet'}")
