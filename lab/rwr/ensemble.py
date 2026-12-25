"""Ensembles of small networks that can be fitted in closed form.

A member has one hidden layer of tanh units. Its hidden weights are drawn at random and kept; only the output
layer is fitted, by least squares with a small penalty, to its own bootstrap sample of the data. Members differ
in their hidden weights and in their sample. This is the bagged, random-feature version of a deep ensemble,
chosen because it fits in milliseconds and gives the same answer in Python and in a browser.

  e = Ensemble(rng, dim, M=10, width=40).fit(x, y, rng)      x (n, dim) scaled to about [-1, 1], y (n,) or (n, k)
  mu = e.members(x)                 (M, n) or (M, n, k): one prediction per member
  mean, sd_n, sd_e = e.predict(x)   after fit(..., noise=True): noise and ignorance standard deviations
With noise=True each member also fits ln(variance) = b0 + b1 x_1 + ... to its squared out-of-sample errors.
"""
import numpy as np

EULER = 1.2703628454614782          # -E[ln chi-square with 1 degree of freedom]


def ridge(A, y, lam):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)


class Ensemble:
    def __init__(self, rng, dim=1, M=10, width=40, scale=3.0, lam=1e-3):
        self.M, self.lam = M, lam
        self.a = rng.normal(0, scale, (M, width, dim))
        self.b = rng.uniform(-scale, scale, (M, width))

    def features(self, x, i):
        x = np.asarray(x, float)
        h = np.tanh(x @ self.a[i].T + self.b[i])
        return np.concatenate([np.ones((len(x), 1)), x, h], 1)

    def fit(self, x, y, rng, noise=False, index=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        n = len(x)
        self.index = rng.integers(0, n, (self.M, n)) if index is None else np.asarray(index)
        self.c, self.g = [], []
        for i, k in enumerate(self.index):
            F = self.features(x, i)
            c = ridge(F[k], y[k], self.lam * n)
            self.c.append(c)
            if noise:
                out = np.setdiff1d(np.arange(n), k)
                L = np.concatenate([np.ones((len(out), 1)), x[out]], 1)
                self.g.append(ridge(L, np.log((y[out] - F[out] @ c) ** 2 + 1e-12) + EULER, 1e-6))
        return self

    def members(self, x):
        return np.stack([self.features(x, i) @ c for i, c in enumerate(self.c)])

    def predict(self, x):
        mu = self.members(x)
        L = np.concatenate([np.ones((len(x), 1)), np.asarray(x, float)], 1)
        var = np.exp(np.stack([L @ g for g in self.g]))
        return mu.mean(0), np.sqrt(var.mean(0)), mu.std(0)
