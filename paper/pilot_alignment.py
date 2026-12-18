"""Pilot-split alignment: estimate sigma on training covariates/labels of the
calibration mixture and classifier, independently of the calibration labels.
Evaluated at n_cal=500, alpha=0.10, all four datasets, 10 folds x 3 seeds.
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


def one_fold(name, fold):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    rows = []
    for seed in range(3):
        n_cal = 500
        tr_cal, val = folds[fold]
        X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
        X_tr, X_cal, y_tr, y_cal = train_test_split(X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
        rng = np.random.default_rng(seed * 977 + 13)
        idx = rng.choice(len(X_cal), n_cal, replace=False)
        Xc, yc = X_cal[idx], y_cal[idx]
        g = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed).fit(X_tr)
        lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
        clf = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(X_tr)))).fit(X_tr, lab_tr)
        gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed + 500).fit(Xc)
        gc_prob = gc.predict_proba(Xc)
        yg = soft_predict(gc_prob, seed=seed + 1000)
        P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
        f_cal, f_val, f_tr = clf.predict(Xc), clf.predict(X_all[val]), clf.predict(X_tr)
        # pilot alignment: raw labels from the calibration mixture on training covariates
        yg_tr = soft_predict(gc.predict_proba(X_tr), seed=seed + 2000)
        sigma_pilot = label_alignment(f_tr, yg_tr, K=K)
        P_cal = clf.predict_proba(Xc); P_val = clf.predict_proba(X_all[val])
        L_cal, L_val = -log_posterior(g, Xc), -log_posterior(g, X_all[val])
        n = len(Xc); k = min(max(int(np.ceil((n + 1) * 0.9)), 1), n); T = n - k + 1
        lab = sigma_pilot[yg]
        Nmax = int(np.sum(P_cal[np.arange(n), lab] == 0))
        sb_cal = 1 - P_cal[np.arange(n), lab]; sb_sorted = np.sort(sb_cal)
        sf_cal = L_cal[np.arange(n), lab]; qf = np.sort(sf_cal)[k - 1]
        qb = sb_sorted[k - 1]
        sb = 1 - P_val
        Nc = Nmax + (P_val == 0).astype(int)
        gate = ((Nc >= T) & (L_val <= qf)) | ((Nc < T) & (sb <= qb))
        oracle = ref_map(f_val, y_all[val], K)
        y_val = y_all[val]
        def met(sets):
            cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
            return dict(cov=cov, size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()))
        rows.append(dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, alignment="pilot_train",
                         Nmax=Nmax, sat=int(Nmax >= T), base=met(sb <= qb), gate=dict(sat=0, **met(gate))))
    return rows


def main():
    allrows = []
    for name in ["mnist", "fashion", "digits", "uci_segment"]:
        t0 = time.time()
        res = Parallel(n_jobs=6)(delayed(one_fold)(name, f) for f in range(10))
        rows = [r for sub in res for r in sub]
        allrows += rows
        print(name, len(rows), round(time.time() - t0, 1), "s", flush=True)
    json.dump(allrows, open(os.path.join(ROOT, "paper", "pilot_alignment.json"), "w"))
    import pandas as pd
    d = pd.DataFrame(allrows)
    for ds, g in d.groupby("dataset"):
        print(f"{ds:11s} sat={g.sat.mean():.3f} base_size={g['base'].apply(lambda x:x['size']).mean():.2f} gate_size={g['gate'].apply(lambda x:x['size']).mean():.2f} gate_cov={g['gate'].apply(lambda x:x['cov']).mean():.3f}")


if __name__ == "__main__":
    main()
