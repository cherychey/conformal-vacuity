"""Major-reviewer experiments: alpha grid, smoothed randomized p-values,
gate vs fallback, TV diagnostic.

Datasets: MNIST, Fashion-MNIST (alpha .05,.10,.15,.25 at n_cal=500; .05,.10 at 4500),
digits and UCI Segmentation (alpha .05,.10 at n_cal=500).
All runs: 10 folds x 3 seeds, both alignments. Training mixture log posterior in log space.
Writes paper/major_results.json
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


def metrics(sets, oracle, y_val):
    cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
    return dict(cov=cov, size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()))


def randomized_sets(S_test_scores, sb_sorted, alpha, U_ind):
    n = len(sb_sorted)
    pos_r = np.searchsorted(sb_sorted, S_test_scores, side="right")
    pos_l = np.searchsorted(sb_sorted, S_test_scores, side="left")
    gt = n - pos_r
    eq = pos_r - pos_l
    p = (gt + U_ind * (1 + eq)) / (n + 1)
    return p > alpha


def one_fold(name, fold):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    ncals = (500, 4500) if name in ("mnist", "fashion") else (500,)
    rows = []
    for seed in range(3):
        for n_cal in ncals:
            alphas = (0.05, 0.10, 0.15, 0.25) if (n_cal == 500 and name in ("mnist", "fashion")) else (0.05, 0.10)
            tr_cal, val = folds[fold]
            X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
            X_tr, X_cal, y_tr, y_cal = train_test_split(
                X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
            rng = np.random.default_rng(seed * 977 + 13)
            idx = rng.choice(len(X_cal), min(n_cal, len(X_cal)), replace=False)
            Xc, yc = X_cal[idx], y_cal[idx]
            n_neighbors = int(np.sqrt(len(X_tr)))
            g = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3,
                                random_state=seed).fit(X_tr)
            lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
            clf = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X_tr, lab_tr)
            gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3,
                                 random_state=seed + 500).fit(Xc)
            gc_prob = gc.predict_proba(Xc)
            yg = soft_predict(gc_prob, seed=seed + 1000)
            P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
            f_cal, f_val = clf.predict(Xc), clf.predict(X_all[val])
            L_cal, L_val = -log_posterior(g, Xc), -log_posterior(g, X_all[val])
            y_val = y_all[val]
            m_cal = ref_map(yg, yc, K)
            oracle = ref_map(f_val, y_val, K)
            n = len(Xc)
            for aname in ("ref", "est"):
                if aname == "ref":
                    al = np.argsort(ref_map(f_cal, yc, K))[m_cal]
                else:
                    al = label_alignment(f_cal, yg, K=K)
                lab = al[yg]
                N_max = int(np.sum(P_cal[np.arange(n), lab] == 0))
                sb_cal = 1 - P_cal[np.arange(n), lab]
                sf_cal = L_cal[np.arange(n), lab]
                sb_sorted = np.sort(sb_cal)
                sb_test = 1 - P_val
                sf_test = L_val
                P_mix = np.zeros_like(P_cal)
                for c in range(K):
                    P_mix[:, al[c]] = gc_prob[:, c]
                tv_mean = float(np.mean(0.5 * np.abs(P_mix - P_cal).sum(axis=1)))
                for alpha in alphas:
                    k = min(max(int(np.ceil((n + 1) * (1 - alpha))), 1), n)
                    T = n - k + 1
                    q_base = float(sb_sorted[k - 1])
                    q_fb = float(np.sort(sf_cal)[k - 1])
                    base_sets = sb_test <= q_base
                    fb_sets = sf_test <= q_fb
                    N_c = N_max + (P_val == 0).astype(int)
                    gate_sets = ((N_c >= T) & fb_sets) | ((N_c < T) & base_sets)
                    rg = np.random.default_rng(seed * 7919 + fold * 31 + n_cal + int(alpha * 1000))
                    U_ind = rg.random((len(P_val), K))
                    rg2 = np.random.default_rng(seed * 7919 + fold * 31 + n_cal + int(alpha * 1000) + 17)
                    U_share = rg2.random((len(P_val), 1))
                    p_ind_sets = randomized_sets(sb_test, sb_sorted, alpha, U_ind)
                    p_share_sets = randomized_sets(sb_test, sb_sorted, alpha, U_share)
                    rec = dict(dataset=name, fold=fold, seed=seed, n_cal=int(n_cal),
                               alpha=float(alpha), alignment=aname, N_max=N_max, T=T,
                               tv_mean=tv_mean, z=N_max / n)
                    rec["base"] = dict(sat=int(N_max >= T), **metrics(base_sets, oracle, y_val))
                    rec["fallback"] = dict(sat=0, **metrics(fb_sets, oracle, y_val))
                    rec["gate"] = dict(sat=0, **metrics(gate_sets, oracle, y_val))
                    rec["p_ind"] = metrics(p_ind_sets, oracle, y_val)
                    rec["p_share"] = metrics(p_share_sets, oracle, y_val)
                    rows.append(rec)
    return rows


def main():
    names = sys.argv[1:] or ["mnist", "fashion", "digits", "uci_segment"]
    allrows = []
    for name in names:
        t0 = time.time()
        res = Parallel(n_jobs=6)(delayed(one_fold)(name, f) for f in range(10))
        rows = [r for sub in res for r in sub]
        print(name, len(rows), "rows", round(time.time() - t0, 1), "s", flush=True)
        allrows += rows
    json.dump(allrows, open(os.path.join(ROOT, "paper", "major_results.json"), "w"))


if __name__ == "__main__":
    main()
