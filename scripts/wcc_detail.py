"""WCC, detailed saturation accounting.

For every test point we record, per candidate label, whether the weighted
quantile is +inf (test weight alone above alpha), equals s_max (calibration mass
at the maximum), or is finite. We then measure how much of each set is there
because of saturation, and what coverage would be left if those labels were
dropped.

Design: 30 runs per dataset (10 folds x 3 seeds), 50 test points per run,
n_cal = 500. Writes paper/wcc_detail.json incrementally, one dataset at a time.
"""
import os, sys, json, time, gzip, pickle
import numpy as np
from joblib import Parallel, delayed

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "wcc_detail.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import (WeightedConformalClustering,
                                                 weighted_quantile, label_alignment)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA

K = 10
GM = dict(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, covariance_type="full")


def load_mnist():
    with open(os.path.join(REPO, "Reproducible_Code", "Results", "MNIST_10D.pkl"), "rb") as fh:
        o = pickle.load(fh)
    return np.asarray(o["X_10d"], dtype=np.float64), o["y_true"]


def _idx(path):
    with gzip.open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        n = int.from_bytes(f.read(4), "big")
        if magic == 2051:
            r = int.from_bytes(f.read(4), "big")
            c = int.from_bytes(f.read(4), "big")
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r, c)
        return np.frombuffer(f.read(), dtype=np.uint8)[:n]


def load_fashion():
    X = _idx(os.path.join(DATA, "t10k-images-idx3-ubyte.gz")).astype(np.float32).reshape(10000, -1) / 255.
    y = _idx(os.path.join(DATA, "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
    return np.asarray(PCA(n_components=10, random_state=0).fit_transform(X), dtype=np.float64), y


def run_one(name, X_all, y_all, folds, fold, seed, n_cal, n_test):
    tr_cal, val = folds[fold]
    X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
    rng = np.random.default_rng(seed * 977 + 13)
    idx = rng.choice(len(X_cal), min(n_cal, len(X_cal)), replace=False)
    Xc, yc = X_cal[idx], y_cal[idx]
    n_neighbors = int(np.sqrt(len(X_tr)))
    X_val, y_val = X_all[val], y_all[val]
    pick = rng.choice(len(X_val), n_test, replace=False)

    wc = WeightedConformalClustering(X_tr, Xc)
    wc.set_classifier("kNN", n_neighbors=n_neighbors)
    wc.train("GMMS", random_state=seed, gen_seed_tr=seed, **GM)

    rows = []
    for i in pick:
        cs = wc.conformal_set(X_val[i][None, :], "GMMS", gen_seed_cal=seed + 1000,
                              random_state=seed + 500, **GM)
        cov, size = wc.validate(y_val[i], cs, X_val, y_val)
        s = 1 - wc.cal_prob[np.arange(len(wc.cal_prob)), wc.y_cal_al]
        q = weighted_quantile(s, wc.weight, 1 - wc.alpha)[0]     # (K,)
        fin = np.isfinite(q)
        n_inf = int(np.sum(~fin))
        n_fin_sat = int(np.sum(fin & (q >= 1 - 1e-12)))
        sat = (~fin) | (fin & (q >= 1 - 1e-12))                  # saturated candidate labels
        align = label_alignment(wc.clf.predict(X_val), y_val, wc.K)
        y_al = int(align[y_val[i]])
        dropped = set(cs.tolist()) - set(np.where(sat)[0].tolist())
        rows.append(dict(n_inf=n_inf, n_fin_sat=n_fin_sat, size=int(size),
                         sat_in_set=int(np.sum(sat[cs])), cov=int(cov),
                         cov_drop=int(y_al in dropped)))
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, n_test=len(pick), **agg)


def main():
    name = sys.argv[2] if len(sys.argv) > 2 else "mnist"
    t0 = time.time()
    X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    jobs = [(fold, seed) for fold in range(10) for seed in range(3)]
    res = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_one)(name, X_all, y_all, folds, f, s, 500, 50) for f, s in jobs)
    old = []
    if os.path.exists(OUT):
        old = [r for r in json.load(open(OUT)) if r["dataset"] != name]
    json.dump(old + res, open(OUT, "w"))
    print(name, "done", len(res), "runs in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
