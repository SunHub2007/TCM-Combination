"""Three-objective selection of a minimal compound combination.

For x in {0,1}^N and S = {i : x_i = 1}, all objectives are minimized:
    f1 = -( sum_t w_t a_t(S) / sum_t w_t + lam * sum_{i<j in S} c_ij / Z_c ),  a_t = 1 - exp(-sum_{i in S} e_i b_it)
    f2 = |S|
    f3 = max_{i in S} tau_i + lam * sum_{i<j in S} delta_ij / Z_delta
subject to 1 <= |S| <= K (the size limit, 10 by default).
"""
from __future__ import annotations

import pathlib

import numpy as np

K_MAX = 10      # size limit K; change it with set_size_limit() before loading an instance
DATA = pathlib.Path(__file__).resolve().parent.parent / 'data' / 'instances'
SUBPOOL_SIZES = (40, 60)
SUBPOOL_REPLICATES = 10


def set_size_limit(k):
    """Set the size limit K. The normalizers of the pairwise terms become K(K-1)/2 for instances loaded afterwards."""
    global K_MAX
    K_MAX = int(k)


def subpool_indices(n, r, pool_size):
    """Indices of the r-th random sub-pool of n compounds drawn from a pool of pool_size compounds.

    The draw is without replacement by NumPy's default generator (PCG64) with the seed 7,700,000 + 100 n + r;
    the sub-pools ALL_n<n>_r<r> in data/instances were drawn in this way from the merged pool ALL.
    """
    rng = np.random.default_rng(7_700_000 + 100 * n + r)
    return np.sort(rng.choice(pool_size, size=n, replace=False))


class Instance:
    """Arrays of one candidate pool: known pairs B (N x T), target weights w, exposure weights e, toxicity tox,
    complementarity CE (N x N), and CYP co-inhibition DDI (N x N)."""

    def __init__(self, path, no_exposure=False):
        d = np.load(path, allow_pickle=False)
        self.name = pathlib.Path(path).stem
        self.ik14 = d['ik14']
        self.B = d['B'].astype(float)
        self.w = d['w'].astype(float)
        self.e = np.ones(len(d['e'])) if no_exposure else d['e'].astype(float)
        self.tox = d['tox'].astype(float)
        self.CE = d['CE'].astype(float)
        self.DDI = d['DDI'].astype(float)
        self.Z_ce = float(d['Z_ce'])
        self.Z_ddi = float(d['Z_ddi'])
        if K_MAX != 10:     # the files store the normalizers for K = 10
            self.Z_ce = self.Z_ddi = K_MAX * (K_MAX - 1) / 2.0
        self.N, self.T = self.B.shape
        self.EB = self.e[:, None] * self.B
        self.W = float(self.w.sum())
        self.CEu = np.triu(self.CE, 1)
        self.DDIu = np.triu(self.DDI, 1)

    def objectives(self, X, lam):
        X = np.asarray(X, dtype=float)
        Y = X @ self.EB
        cov = (1.0 - np.exp(-Y)) @ self.w / self.W
        ce = np.einsum('ij,ij->i', X @ self.CEu, X) / self.Z_ce
        ddi = np.einsum('ij,ij->i', X @ self.DDIu, X) / self.Z_ddi
        mtox = np.max(np.where(X > 0.5, self.tox[None, :], 0.0), axis=1)
        return np.column_stack([-(cov + lam * ce), X.sum(axis=1), mtox + lam * ddi])


class Problem:
    """Binary problem with three objectives and two constraints (<= 0 is feasible)."""

    def __init__(self, inst: Instance, lam: float):
        self.inst, self.lam = inst, float(lam)
        self.M, self.D = 3, inst.N
        self.lower, self.upper = np.zeros(inst.N), np.ones(inst.N)
        self.encoding = 4 * np.ones(inst.N, dtype=int)
        self.name = f'{inst.name}_lam{lam:g}'

    def cal_dec(self, dec):
        return (np.asarray(dec) > 0.5).astype(float)

    def cal_obj(self, dec):
        return self.inst.objectives(dec, self.lam)

    def cal_con(self, dec):
        k = np.asarray(dec).sum(axis=1)
        return np.column_stack([1.0 - k, k - K_MAX])


def load(name, no_exposure=False):
    """Load an instance by name, e.g. 'F1', 'ALL', or the sub-pool 'ALL_n40_r3'."""
    return Instance(DATA / f'{name}.npz', no_exposure=no_exposure)
