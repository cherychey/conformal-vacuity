"""Randomness of smoothed p-value sets: two independent U draws at the same test point.
MNIST/Fashion, estimated alignment, alpha=0.10, n_cal in {500,4500}, 10 folds x 3 seeds.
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


def psets(S, sb_sorted, alpha, U):
    n = len(sb_sorted)
    pos_r = np.searchsorted(sb_sorted, S, side="right")
    pos_l = np.searchsorted(sb_sorted, S, side="left")
    gt = n - pos_r
    eq = pos_r - pos_l
    return ((gt + U * (1 + eq)) / (n + 1)) > alpha


def one_fold(name, fold):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    rows = []
    for seed in range(3):
        for n_cal in (500, 4500):
            tr_cal, val = folds[fold]
            X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
            X_tr, X_cal, y_tr, y_cal = train_test_split(X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
            rng = np.random.default_rng(seed * 977 + 13)
            idx = rng.choice(len(X_cal), min(n_cal, len(X_cal)), replace=False)
            Xc, yc = X_cal[idx], y_cal[idx]
            g = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed).fit(X_tr)
            lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
            clf = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(X_tr)))).fit(X_tr, lab_tr)
            gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed + 500).fit(Xc)
            yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
            P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
            f_cal = clf.predict(Xc)
            al = label_alignment(f_cal, yg, K=K)
            lab = al[yg]
            n = len(Xc)
            sb_cal = 1 - P_cal[np.arange(n), lab]
            sb_sorted = np.sort(sb_cal)
            S = 1 - P_val
            alpha = 0.10
            r1 = np.random.default_rng(seed * 991 + fold * 37 + n_cal + 101)
            r2 = np.random.default_rng(seed * 991 + fold * 37 + n_cal + 202)
            sets1 = psets(S, sb_sorted, alpha, r1.random(S.shape))
            sets2 = psets(S, sb_sorted, alpha, r2.random(S.shape))
            diff = sets1 != sets2
            rows.append(dict(dataset=name, fold=fold, seed=seed, n_cal=int(n_cal),
                             prop_diff=float(diff.any(axis=1).mean()),
                             mean_abs_size_diff=float(np.abs(sets1.sum(1) - sets2.sum(1)).mean()),
                             mean_size1=float(sets1.sum(1).mean()),
                             mean_size2=float(sets2.sum(1).mean()),
                             mean_symdiff=float(diff.sum(1).mean())))
    return rows


def main():
    allrows = []
    for name in ("mnist", "fashion"):
        t0 = time.time()
        res = Parallel(n_jobs=6)(delayed(one_fold)(name, f) for f in range(10))
        rows = [r for sub in res for r in sub]
        allrows += rows
        print(name, len(rows), round(time.time() - t0, 1), "s", flush=True)
    json.dump(allrows, open(os.path.join(ROOT, "paper", "p_rand_var.json"), "w"))
    import pandas as pd
    d = pd.DataFrame(allrows)
    for (ds, nc), g in d.groupby(["dataset", "n_cal"]):
        print(f"{ds:8s} {nc:4d}: prop test points with different sets={g.prop_diff.mean():.3f}, mean |size diff|={g.mean_abs_size_diff.mean():.3f}, mean symmetric diff={g.mean_symdiff.mean():.3f}")


if __name__ == "__main__":
    main()
