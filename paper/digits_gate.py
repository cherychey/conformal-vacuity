"""Third dataset (sklearn digits) + saturation-gated conformal clustering.

Gate: compute N_max = #{j : pi-hat(aligned drawn label | X_j) = 0} on the
calibration sample. If N_max < n-k+1 use the one-minus-probability score of the
kNN classifier; otherwise fall back to the negative log posterior of the trained
mixture, which never saturates in our runs.

Writes paper/digits_gate.json
"""
import os, sys, json, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper", "wcc_repo"))
from weighted_conformal_clustering.utils import soft_predict, label_alignment
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

ALPHA, K = 0.10, 10


def ref_map(src, dst, k=K):
    M = np.zeros((k, k))
    for a, b in zip(src, dst):
        M[a, b] += 1
    r, cc = linear_sum_assignment(-M)
    m = np.full(k, -1)
    for i in range(len(r)):
        m[r[i]] = cc[i]
    return m


def run_one(X_all, y_all, folds, fold, seed, n_cal):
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
    yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
    f_cal, f_val = clf.predict(Xc), clf.predict(X_all[val])
    P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
    G_cal, G_val = g.predict_proba(Xc), g.predict_proba(X_all[val])
    y_val = y_all[val]
    m_cal = ref_map(yg, yc)
    out = {}
    for aname in ("ref", "est"):
        if aname == "ref":
            m_clf = ref_map(f_cal, yc)
            al = np.argsort(m_clf)[m_cal]
        else:
            al = label_alignment(f_cal, yg, K=K)
        lab = al[yg]
        n = len(Xc)
        k = min(max(int(np.ceil((n + 1) * (1 - ALPHA))), 1), n)
        # base score 1 - p
        s = 1 - P_cal[np.arange(n), lab]
        q = float(np.sort(s)[k - 1])
        sets = (1 - P_val) <= q
        N_max = int(np.sum(P_cal[np.arange(n), lab] == 0))
        sat = int(N_max >= n - k + 1)
        oracle = ref_map(f_val, y_val)
        cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
        out[f"{aname}_base"] = dict(q=q, sat=sat, N_max=N_max, cov=cov,
                                    size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()))
        # fallback score -log p (mixture posterior)
        with np.errstate(divide="ignore"):
            sl = -np.log(G_cal[np.arange(n), lab])
            Sl = -np.log(G_val)
        q2 = float(np.sort(sl)[k - 1])
        sets2 = Sl <= q2
        cov2 = float(np.mean([int(y_val[i] in oracle[np.where(sets2[i])[0]]) for i in range(len(y_val))]))
        sat2 = int(np.sum(sl >= np.max(sl)) >= n - k + 1) if np.isfinite(np.max(sl)) else 0
        out[f"{aname}_logp"] = dict(q=q2, sat=sat2, cov=cov2,
                                    size=float(sets2.sum(1).mean()), allK=float(sets2.all(1).mean()))
        # gated
        if sat:
            out[f"{aname}_gated"] = dict(sat=sat2, cov=cov2, size=float(sets2.sum(1).mean()),
                                         allK=float(sets2.all(1).mean()))
        else:
            out[f"{aname}_gated"] = dict(sat=0, cov=cov, size=float(sets.sum(1).mean()),
                                         allK=float(sets.all(1).mean()))
    return out


def main():
    from sklearn.datasets import load_digits
    dig = load_digits()
    X = PCA(n_components=10, random_state=0).fit_transform(dig.data.astype(np.float64))
    y = dig.target
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X, y))
    rows = []
    t0 = time.time()
    for fold in range(10):
        for seed in range(3):
            r = run_one(X, y, folds, fold, seed, 500)
            for key, v in r.items():
                rows.append(dict(dataset="digits", fold=fold, seed=seed, n_cal=500, method=key, **v))
    json.dump(rows, open(os.path.join(ROOT, "paper", "digits_gate.json"), "w"))
    print("digits runs:", len(rows), "in", round(time.time() - t0, 1), "s")
    import pandas as pd
    d = pd.DataFrame(rows)
    for m in ("ref_base", "est_base", "ref_logp", "est_logp", "ref_gated", "est_gated"):
        g = d[d.method == m]
        print(f"{m:10s}: cov={g.cov.mean():.3f} size={g['size'].mean():.2f} allK={g.allK.mean():.3f} sat={g.sat.mean():.3f}")


if __name__ == "__main__":
    main()
