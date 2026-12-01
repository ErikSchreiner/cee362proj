import time

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

class OrdinaryKrig():
    # THIS IS FOR ABSENSE OF MEASUREMENT NOISE
    # Q is a 2d array with shape (M p) where M are the "measurements" and p is the free parameters used to obtain those measurements
    # Y are the measurements
    def __init__(self, gamma=2.0, nugget=1e-10, n_restarts=10, seed=0, verbose=False):
        self.gamma = gamma # one of the hyperparamters pg 276, first seen in eq 13.13
        assert (self.gamma <= 2)
        assert (self.gamma > 0)
        self.nugget = nugget # top of page 277
        self.n_restarts = n_restarts # to addess the issue of "multiple local maxima" of eq 13.19 (pg 277-278) 
        self.seed = seed
        self.verbose = verbose # print progress during fit

    def fit(self, Q, Y):
        # looks for the minimum value of theta wrt loglike function
        # theta is the set of parameters we are looking for
        # we work in log space to make the minimimizer happier
        # (that is why the bounds an drng.uniform is logged) 

        # set up
        self.q_lo, self.q_hi = Q.min(axis=0), Q.max(axis=0)
        self.Qscaled = self._0_to_1_normalize(Q)
        self.Y = Y
        self.M, self.K = Y.shape
        self.p = Q.shape[1] 
        rng = np.random.default_rng(self.seed)
        bounds = [(np.log(1e-3), np.log(1e3))] * self.p # dont drift too far from start

        t_fit = time.time()
        if self.verbose:
            print(f"OrdinaryKrig.fit: M={self.M} points, p={self.p} inputs, K={self.K} outputs, "
                  f"{self.n_restarts} restarts", flush=True)

        best = None
        for s in range(self.n_restarts):
            if s == 0:
                x0 = np.zeros(self.p)  # for first starting point
            else:
                # randomize other starting points
                x0 = rng.uniform(np.log(1e-2), np.log(1e2), self.p)

            t_s = time.time()
            self._nfev = 0
            callback = None
            if self.verbose:
                it = [0]
                def callback(xk, s=s, it=it, t_s=t_s):
                    it[0] += 1
                    if it[0] % 5 == 0:
                        print(f"  restart {s + 1}/{self.n_restarts}  iter {it[0]:4d}  evals {self._nfev:5d}  "
                              f"-loglike {self._last_nll:.6g}  {time.time() - t_s:7.1f} s", flush=True)

            residual = minimize(self._negloglike, x0, method="L-BFGS-B", bounds=bounds, callback=callback)
            new_best = best is None or residual.fun < best.fun
            if new_best:
                best = residual
            if self.verbose:
                print(f"  restart {s + 1}/{self.n_restarts} done: -loglike {residual.fun:.6g}, "
                      f"{residual.nit} iters, {residual.nfev} evals, {time.time() - t_s:.1f} s"
                      f" (total {time.time() - t_fit:.1f} s)", flush=True)

        self.theta = np.exp(best.x) # take best result convert from log(theta) to theta
        if self.verbose:
            print(f"OrdinaryKrig.fit finished in {time.time() - t_fit:.1f} s", flush=True)

        # store what _predict needs to run
        self.C, self.Rinv1, self.beta0, self.w, self.s2, _ = self._solve(self.theta)
        return self


    @classmethod
    def from_theta(cls, Q, Y, theta, gamma=2.0, nugget=1e-10):
        # rebuild a fitted model from saved theta without re-running the optimizer.
        # Q, Y must be the same training data the theta was fitted on.
        k = cls(gamma=gamma, nugget=nugget)
        k.q_lo, k.q_hi = Q.min(axis=0), Q.max(axis=0)
        k.Qscaled = k._0_to_1_normalize(Q)
        k.Y = Y
        k.M, k.K = Y.shape
        k.p = Q.shape[1]
        k.theta = np.asarray(theta, dtype=float)
        k.C, k.Rinv1, k.beta0, k.w, k.s2, _ = k._solve(k.theta)
        return k


    def predict(self, Q, return_var=False):
        Q = np.atleast_2d(Q)
        r = self._corr_func(self._0_to_1_normalize(Q), self.Qscaled, self.theta)
        f = self.beta0 + r @ self.w # w is R^-1 * residual 13.14

        if not return_var:
            return f

        R_times_r = cho_solve(self.C, r.T)
        one_times_R_times_r = np.ones(len(self.Qscaled)) @ R_times_r 

        term1 = (1 - np.sum(r.T * R_times_r, axis=0) # 13.16
                + (1 - one_times_R_times_r) ** 2 / np.sum(self.Rinv1))

        return f, term1[:, None] * self.s2 


    def _solve(self, theta):
        # β₀ = (1ᵀR⁻¹y) / (1ᵀR⁻¹1) eq 13.15
        # s² = (1/M)(y − β₀1)ᵀR⁻¹(y − β₀1) eq 13.17
        # s² = (1/M)(residual)ᵀR⁻¹(residual) (rewritten)
        # going to factor R  = CC^T and use cho_solve to calculate R^(-1) 
        # ^ this should help with stability.
        R = self._corr_func(self.Qscaled, self.Qscaled, theta) + self.nugget * np.eye(self.M)
        C = cho_factor(R, lower=True)

        one = np.ones(self.M)
        R_times_one = cho_solve(C, one) # R⁻¹1
        beta0 = (R_times_one @ self.Y) / (one @ R_times_one) # eq 13.15

        residual = self.Y - beta0
        R_times_res = cho_solve(C, residual) # 13.17
        s2 = np.sum(residual * R_times_res, axis=0) / self.M # 13.17
        lnR = 2 * np.sum(np.log(np.diag(C[0])))

        return C, R_times_one, beta0, R_times_res, s2, lnR


    def _negloglike(self, log_theta):
        # trying to minimize 13.19
        self._nfev = getattr(self, "_nfev", 0) + 1 # for progress printing
        try: # do this in case of not being positive definite
            C, R_times_one, beta0, R_times_res, s2, lnR = self._solve(np.exp(log_theta))
        except np.linalg.LinAlgError:
            self._last_nll = 1e20
            return 1e20

        term1 = - (self.M / 2) * (np.log(2*np.pi) + 1)
        term2 = - (self.M / 2) * np.sum(np.log(s2))
        term3 =  - (self.K / 2) * lnR
        self._last_nll = -(term1 + term2 + term3)
        return self._last_nll # negative bc minimizing

    
    def _0_to_1_normalize(self, Q):
        # this is to get all estimated parameters on the same scale
        return (Q - self.q_lo) / (self.q_hi - self.q_lo)
    

    def _corr_func(self, A, B, theta):
        # equation 13.13
        # correlation matrix, gives similiarty between points
        # gamma essentially is how fast correlation falls off
        # theta is a hyperparemeter that gets fitted
        # subtract.outer does the summation
        exponent = np.zeros((len(A), len(B)))
        for k in range(A.shape[1]): # for each input (i.e. aod)
            diff = np.subtract.outer(A[:, k], B[:, k])
            exponent += theta[k] * np.abs(diff) ** self.gamma # role of the summation
        return np.exp(-exponent)
