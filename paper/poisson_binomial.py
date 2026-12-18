"""Exact conditional saturation probability: Poisson-binomial law (reference alignment).
Conditional on calibration X, fitted calibration mixture and fixed reference alignment,
B_j = 1{pi-hat(aligned label_j | X_j)=0} are independent Bernoulli(z_j), where
z_j = sum_c p_aligned(j,c) 1{pi-hat(c|X_j)=0}.  Pr(sum B_j >= n-k+1) computed exactly.
"""
import os, sys, json, time
import numpy as np
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
from gate_v2 import load_data, ref_map, log_posterior
from weighted_conformal_clustering.utils import soft_predict, label_alignment
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold


def poibin_tail(z, T):
    z = np.asarray(z, float)
    n = len(z)
    pmf = np.zeros(n + 1)
    pmf[0] = 1.0
    for j, p in enumerate(z):
        # update descending in place
        pmf[1:j + 2] = pmf[1:j + 2] * (1 - p) + pmf[:j + 1] * p
        pmf[0] *= (1 - p)
    return float(pmf[T:].sum())


def one_fold(name, fold):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    ncals = (500, 4500) if name in ("mnist", "fashion") else (500,)
    rows = []
    for seed in range(3):
        for n_cal in ncals:
            tr_cal, val = folds[fold]
            X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
            X_tr, X_cal, y_tr, y_cal = train_test_split(X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
            rng = np.random.default_rng(seed * 977 + 13)
            idx = rng.choice(len(X_cal), min(n_cal, len(X_cal)), replace=False)
            Xc, yc = X_cal[idx], y_cal[idx]
            K_ = K
            g = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed).fit(X_tr)
            lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
            clf = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(X_tr)))).fit(X_tr, lab_tr)
            gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed + 500).fit(Xc)
            gc_prob = gc.predict_proba(Xc)
            yg = soft_predict(gc_prob, seed=seed + 1000)
            P_cal = clf.predict_proba(Xc)
            f_cal = clf.predict(Xc)
            m_cal = ref_map(yg, yc, K)
            al = np.argsort(ref_map(f_cal, yc, K))[m_cal]
            P_mix = np.zeros_like(P_cal)
            for c in range(K):
                P_mix[:, al[c]] = gc_prob[:, c]
            z = (P_mix * (P_cal == 0)).sum(axis=1)
            lab = al[yg]
            Nmax = int(np.sum(P_cal[np.arange(len(Xc)), lab] == 0))
            n = len(Xc)
            for alpha in (0.10, 0.05):
                k = min(max(int(np.ceil((n + 1) * (1 - alpha))), 1), n)
                T = n - k + 1
                rows.append(dict(dataset=name, fold=fold, seed=seed, n_cal=int(n_cal), alpha=alpha,
                                 Nmax=Nmax, T=T, observed=int(Nmax >= T),
                                 pred=poibin_tail(z, T), mean_z=float(z.mean())))
    return rows


def main():
    allrows = []
    for name in ["mnist", "fashion", "digits", "uci_segment"]:
        t0 = time.time()
        res = Parallel(n_jobs=6)(delayed(one_fold)(name, f) for f in range(10))
        rows = [r for sub in res for r in sub]
        allrows += rows
        print(name, len(rows), round(time.time() - t0, 1), "s", flush=True)
    json.dump(allrows, open(os.path.join(ROOT, "paper", "poisson_binomial.json"), "w"))
    import pandas as pd
    d = pd.DataFrame(allrows)
    for (ds, nc, alpha), g in d.groupby(["dataset", "n_cal", "alpha"]):
        print(f"{ds:11s} {nc:4d} a={alpha}: observed={g.observed.mean():.3f} predicted={g.pred.mean():.3f} mean_z={g.mean_z.mean():.3f}")


if __name__ == "__main__":
    main()
