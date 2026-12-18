"""Controlled exchangeability simulation for Proposition 4 (validity of the gate).

Generative model: K=10 classes with equal weights, means equally spaced on a circle
of radius 1.9 in R^2, X | Y=k ~ N(mu_k, I_2).  A training sample of n_tr=2000 pairs
is drawn once; a kNN classifier (k_n=10) is trained on the true class labels, and a
10-component Gaussian mixture is fitted to the training covariates as fallback g.
The components of g are mapped to class labels once by linear assignment (Hungarian)
between g's hard component predictions on the training sample and the true training
class labels.  This alignment uses training data only.

Then R=3000 independent replications draw n_cal=500 calibration pairs and n_test=1000
test pairs from the known mixture.  For every replication we compute the base score,
the saturation-aware gate, the always-fallback score and the smoothed randomized
conformal p-value (independent uniform per candidate), and record coverage, set size
and the base saturation event.  Output: exact_sim.json
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from gate_v2 import log_posterior

K = 10
N_TRAIN = 2000
N_CAL = 500
N_TEST = 1000
ALPHA = 0.10
K_N = 10
RAD = 1.9
SIG = 1.0
REPS = 3000


def main():
    rng = np.random.default_rng(20261218)
    ang = np.arange(K) * 2 * np.pi / K
    mu = np.stack([RAD * np.cos(ang), RAD * np.sin(ang)], 1)
    ytr = rng.integers(0, K, N_TRAIN)
    Xtr = rng.normal(mu[ytr], SIG)
    g = GaussianMixture(n_components=K, covariance_type="full", reg_covar=1e-3,
                        random_state=0, n_init=3, max_iter=200).fit(Xtr)
    comp = g.predict(Xtr)
    M = np.zeros((K, K), int)
    for c_, y_ in zip(comp, ytr):
        M[c_, y_] += 1
    rr, cc = linear_sum_assignment(-M)
    al = np.empty(K, int)
    al[rr] = cc
    clf = KNeighborsClassifier(n_neighbors=K_N).fit(Xtr, ytr)
    k = min(max(int(np.ceil((N_CAL + 1) * (1 - ALPHA))), 1), N_CAL)
    T = N_CAL - k + 1
    keys = ["sat", "base_cov", "base_size", "gate_cov", "gate_size",
            "p_cov", "p_size", "fb_cov", "fb_size", "z"]
    out = {key: np.zeros(REPS) for key in keys}
    for r in range(REPS):
        yc = rng.integers(0, K, N_CAL)
        Xc = rng.normal(mu[yc], SIG)
        yv = rng.integers(0, K, N_TEST)
        Xv = rng.normal(mu[yv], SIG)
        Pc, Pv = clf.predict_proba(Xc), clf.predict_proba(Xv)
        Lc_raw, Lv_raw = -log_posterior(g, Xc), -log_posterior(g, Xv)
        Lc = np.empty_like(Lc_raw); Lv = np.empty_like(Lv_raw)
        Lc[:, al] = Lc_raw; Lv[:, al] = Lv_raw
        s_cal = 1 - Pc[np.arange(N_CAL), yc]
        Nmax = int(np.sum(s_cal == 1))
        sb_sorted = np.sort(s_cal)
        q = sb_sorted[k - 1]
        qf = np.sort(Lc[np.arange(N_CAL), yc])[k - 1]
        base = (1 - Pv) <= q
        Nc = Nmax + (Pv == 0).astype(int)
        gate = np.where(Nc >= T, Lv <= qf, (1 - Pv) <= q)
        fb = Lv <= qf
        S = 1 - Pv
        pos_r = np.searchsorted(sb_sorted, S, side="right")
        pos_l = np.searchsorted(sb_sorted, S, side="left")
        gt = N_CAL - pos_r
        eq = pos_r - pos_l
        U = rng.random(S.shape)
        pset = ((gt + U * (1 + eq)) / (N_CAL + 1)) > ALPHA
        idx = np.arange(N_TEST)
        out["sat"][r] = Nmax >= T
        for name, st in [("base", base), ("gate", gate), ("p", pset), ("fb", fb)]:
            out[name + "_cov"][r] = st[idx, yv].mean()
            out[name + "_size"][r] = st.sum(1).mean()
        out["z"][r] = Nmax / N_CAL
    res = {key: dict(mean=float(vals.mean()),
                     se=float(vals.std(ddof=1) / np.sqrt(REPS))) for key, vals in out.items()}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(ROOT, "exact_sim.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
