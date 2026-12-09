"""K variation: does the number of clusters change saturation?

Simulated Gaussian mixture in d = 10 with K components, kNN classifier on the
stochastic training labels (the MNIST pipeline), n = 2000, n_cal = 500,
separation fixed at sigma^2 = 1.0, 30 runs per K, alpha = 0.10.
Reports the zero mass z, the count N_max against n - k + 1, and set size.

Writes paper/k_variation.json
"""
import os, sys, json, time
import numpy as np

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
sys.path.insert(0, os.path.join(ROOT, "paper", "wcc_repo"))

from weighted_conformal_clustering.utils import soft_predict
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment

ALPHA, D, N, N_CAL, VAR = 0.10, 10, 2000, 500, 1.0


def ref_map(src, dst, k):
    M = np.zeros((k, k))
    for a, b in zip(src, dst):
        M[a, b] += 1
    r, cc = linear_sum_assignment(-M)
    m = np.full(k, -1)
    for i in range(len(r)):
        m[r[i]] = cc[i]
    return m


def one(K, seed):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(K, D)) * 3.0
    y = rng.integers(0, K, N)
    X = means[y] + rng.normal(size=(N, D)) * np.sqrt(VAR)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, random_state=seed, stratify=y)
    X_cal, X_val, y_cal, y_val = train_test_split(X_rest, y_rest, test_size=0.5,
                                                  random_state=seed, stratify=y_rest)
    idx = rng.choice(len(X_cal), N_CAL, replace=False)
    Xc, yc = X_cal[idx], y_cal[idx]
    g = GaussianMixture(n_components=K, n_init=3, max_iter=200, reg_covar=1e-3,
                        random_state=seed).fit(X_tr)
    lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
    clf = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(X_tr)))).fit(X_tr, lab_tr)
    gc = GaussianMixture(n_components=K, n_init=3, max_iter=200, reg_covar=1e-3,
                         random_state=seed + 500).fit(Xc)
    yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
    P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_val)
    f_cal, f_val = clf.predict(Xc), clf.predict(X_val)
    m_cal = ref_map(yg, yc, K)
    m_clf = ref_map(f_cal, yc, K)
    al = np.argsort(m_clf)[m_cal]
    lab = al[yg]
    n_zero = int(np.sum(P_cal[np.arange(len(P_cal)), lab] == 0))
    k = min(max(int(np.ceil((len(P_cal) + 1) * (1 - ALPHA))), 1), len(P_cal))
    sat = n_zero >= len(P_cal) - k + 1
    s = 1 - P_cal[np.arange(len(P_cal)), lab]
    q = float(np.sort(s)[k - 1])
    sets = (1 - P_val) <= q
    oracle = ref_map(f_val, y_val, K)
    cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
    return dict(K=K, seed=seed, z=n_zero / len(P_cal), n_zero=n_zero, thr=len(P_cal) - k + 1,
                sat=bool(sat), size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()),
                cov=cov)


if __name__ == "__main__":
    rows = []
    t0 = time.time()
    for K in (3, 5, 10):
        for seed in range(30):
            rows.append(one(K, seed))
        print("K", K, "done", round(time.time() - t0, 1), "s", flush=True)
    json.dump(rows, open(os.path.join(ROOT, "paper", "k_variation.json"), "w"))
    print("rows", len(rows))
