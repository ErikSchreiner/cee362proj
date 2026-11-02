import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import cholesky, solve_triangular

class Nataf:

    def foward(self, X, columns=None, timeIndex=True):
        # select columns
        if columns is None:
            columns = X.columns
        self.columns = list(columns)
        index = X.index

        X = X[self.columns]
        if X.isna().any().any():
            raise ValueError(f"your data contains {X.isna().sum().sum()} nan values")

        # normalizes
        self.sorted = np.sort(X, axis=0) # used when taking inverse
        n = self.sorted.shape[0]
        self.p_grid = np.arange(1, n + 1) / (n + 1)    # Weibull positions k/(n+1)
        Xi = stats.rankdata(X, method='average', axis=0)
        self.cdf = Xi/(len(Xi) + 1)
        self.Z = stats.norm.ppf(self.cdf, 0)
    
        # uncorrelate
        self.corr = np.corrcoef(self.Z, rowvar=False)      # set columns as variables
        self.R = cholesky(self.corr, lower=False)          # get upper triangular
        U = solve_triangular(self.R, self.Z.T, trans="T", lower=False).T   # Z / R

        if timeIndex:
            U = pd.DataFrame(U, columns=columns, index=index)
        else:
            U = pd.DataFrame(U, columns=columns)
        return U

    def inverse(self, U, timeIndex=True):
        if isinstance(U, pd.DataFrame):
            index = U.index
            U = U[self.columns].to_numpy(dtype=float)
        else:
            index = None
            U = np.asarray(U, dtype=float)

        Z = U @ self.R
        cdf = stats.norm.cdf(Z)

        X = np.empty_like(cdf)
        for i in range(cdf.shape[1]):  # for each column
            X[:, i] = np.interp(cdf[:, i], self.p_grid, self.sorted[:, i])

        if timeIndex:
            X = pd.DataFrame(X, columns=self.columns, index=index)
        else:
            X = pd.DataFrame(X, columns=self.columns)

        return X

    def save(self, path):
        np.savez(path, sorted=self.sorted, p_grid=self.p_grid, R=self.R,
                 corr=self.corr, columns=np.array(self.columns))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        nt = cls()
        nt.sorted, nt.p_grid, nt.R, nt.corr = d["sorted"], d["p_grid"], d["R"], d["corr"]
        nt.columns = d["columns"].tolist()
        return nt


def corrPlot(df, columns=None, title=None, figsize=(12, 12),
             hist_kws=None, scatter_kws=None, title_kws=None, **fig_kws):
    if columns is None:
        columns = df.columns
    df = df[columns]

    corr = df.corr()
    k = len(columns)

    #defaults
    hist_kws = {"bins": 60, "color": "blue", "edgecolor": "white", "linewidth": 0.3,
                **(hist_kws or {})}
    scatter_kws = {"s": 0.5, "color": "blue", **(scatter_kws or {})}
    title_kws = {"fontsize": 8, "loc": "left", **(title_kws or {})}

    fig, axes = plt.subplots(k, k, figsize=figsize, squeeze=False, **fig_kws)
    for i, col1 in enumerate(columns):
        for j, col2 in enumerate(columns):
            ax = axes[i, j]
            if i == j:
                ax.hist(df[col1], **hist_kws)
            else:
                ax.scatter(df[col2], df[col1], **scatter_kws)
                ax.set_title(f"r = {corr.loc[col1, col2]:.3f}", **title_kws)
            if i == k - 1:
                ax.set_xlabel(col2, fontsize=8)
            if j == 0:
                ax.set_ylabel(col1, fontsize=8)

    if title:
        fig.suptitle(title, y=1.00)
    fig.tight_layout()
    return fig, axes
