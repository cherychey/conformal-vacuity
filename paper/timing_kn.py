"""Timing table and k_n sweep for the saturation-aware gate."""
import os, sys, time, json, pickle, gzip
import numpy as np
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
from gate_v2 import load_data, ref_map, log_posterior
from weighted_conformal_clustering.utils import soft_predict, label_alignment, WeightedConformalClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA


def _fit_mnist(fold=0, seed=0, n_cal=500):
    X_all, y_all, K = load_data("mnist")
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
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
    yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
    return X_tr, y_tr, Xc, yc, X_all[val], y_all[val], g, clf, gc, yg


def timing():
    X_tr, y_tr, Xc, yc, Xv, yv, g, clf, gc, yg = _fit_mnist()
    n = len(Xc); K = 10; alpha = 0.10
    k = min(max(int(np.ceil((n + 1) * (1 - alpha))), 1), n)
    T = n - k + 1
    P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(Xv)
    L_cal, L_val = -log_posterior(g, Xc), -log_posterior(g, Xv)
    m_cal = ref_map(yg, yc, K)
    f_cal = clf.predict(Xc)
    al = np.argsort(ref_map(f_cal, yc, K))[m_cal]
    lab = al[yg]
    N_max = int(np.sum(P_cal[np.arange(n), lab] == 0))
    sb_cal = 1 - P_cal[np.arange(n), lab]; sb = 1 - P_val
    sf_cal = L_cal[np.arange(n), lab]; sf = L_val
    res = {}
    def tm(name, fn, reps=7):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
        res[name] = float(np.median(ts))
    def run_base():
        Pc = clf.predict_proba(Xc); Pv = clf.predict_proba(Xv)
        qb = np.sort(1 - Pc[np.arange(n), lab])[k - 1]
        return (1 - Pv) <= qb
    def run_fb():
        Lc = -log_posterior(g, Xc); Lv = -log_posterior(g, Xv)
        qf = np.sort(Lc[np.arange(n), lab])[k - 1]
        return Lv <= qf
    def run_gate():
        Pc = clf.predict_proba(Xc); Pv = clf.predict_proba(Xv)
        Lc = -log_posterior(g, Xc); Lv = -log_posterior(g, Xv)
        qb = np.sort(1 - Pc[np.arange(n), lab])[k - 1]
        qf = np.sort(Lc[np.arange(n), lab])[k - 1]
        Nm = int(np.sum(Pc[np.arange(n), lab] == 0))
        Nc = Nm + (Pv == 0).astype(int)
        return ((Nc >= T) & (Lv <= qf)) | ((Nc < T) & ((1 - Pv) <= qb))
    tm("base", run_base)
    tm("fallback", run_fb)
    tm("gate", run_gate)
    # WCC single test point (refits mixture on calibration + x)
    wc = WeightedConformalClustering(X_tr, Xc)
    wc.set_classifier("kNN", n_neighbors=int(np.sqrt(len(X_tr))))
    wc.train("GMMS", random_state=0, gen_seed_tr=0, n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, covariance_type="full")
    ts = []
    for i in range(3):
        t0 = time.perf_counter()
        cs = wc.conformal_set(Xv[i][None, :], "GMMS", gen_seed_cal=1000, random_state=500,
                              n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, covariance_type="full")
        ts.append(time.perf_counter() - t0)
    res["wcc_per_point"] = float(np.median(ts))
    res["n_test"] = len(Xv)
    res["base_per_1000"] = res["base"] / len(Xv) * 1000
    res["gate_per_1000"] = res["gate"] / len(Xv) * 1000
    res["fallback_per_1000"] = res["fallback"] / len(Xv) * 1000
    res["wcc_per_1000"] = res["wcc_per_point"] * 1000
    print("timing:", json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(ROOT, "paper", "timing.json"), "w"))


def one_fold_k(name, fold, kn_list):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    out = []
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
        gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, random_state=seed + 500).fit(Xc)
        yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
        L_cal, L_val = -log_posterior(g, Xc), -log_posterior(g, X_all[val])
        y_val = y_all[val]
        m_cal = ref_map(yg, yc, K)
        for kn in kn_list:
            clf = KNeighborsClassifier(n_neighbors=kn).fit(X_tr, lab_tr)
            P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
            f_cal, f_val = clf.predict(Xc), clf.predict(X_all[val])
            oracle = ref_map(f_val, y_val, K)
            for aname in ("ref", "est"):
                if aname == "ref":
                    al = np.argsort(ref_map(f_cal, yc, K))[m_cal]
                else:
                    al = label_alignment(f_cal, yg, K=K)
                lab = al[yg]
                n = len(Xc); k = min(max(int(np.ceil((n + 1) * 0.9)), 1), n); T = n - k + 1
                Nmax = int(np.sum(P_cal[np.arange(n), lab] == 0))
                sb_cal = 1 - P_cal[np.arange(n), lab]
                sb = 1 - P_val
                sf_cal = L_cal[np.arange(n), lab]
                sf = L_val
                qb = float(np.sort(sb_cal)[k - 1]); qf = float(np.sort(sf_cal)[k - 1])
                base = sb <= qb
                Nc = Nmax + (P_val == 0).astype(int)
                gate = ((Nc >= T) & (sf <= qf)) | ((Nc < T) & (sb <= qb))
                def met(sets):
                    cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
                    return dict(cov=cov, size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()))
                out.append(dict(dataset=name, fold=fold, seed=seed, kn=kn, alignment=aname,
                                Nmax=Nmax, z=Nmax / n, sat=int(Nmax >= T),
                                base=met(base), gate=met(gate)))
    return out


def kn_sweep():
    kn_list = [5, 10, 20, 31, 50, 67, 100]
    rows = []
    for name in ("mnist", "fashion"):
        t0 = time.time()
        res = Parallel(n_jobs=6)(delayed(one_fold_k)(name, f, kn_list) for f in range(10))
        rows += [r for sub in res for r in sub]
        print(name, "kn done", round(time.time() - t0, 1), "s", flush=True)
    json.dump(rows, open(os.path.join(ROOT, "paper", "kn_sweep.json"), "w"))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("timing", "all"):
        timing()
    if mode in ("kn", "all"):
        kn_sweep()
