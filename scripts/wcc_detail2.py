"""WCC detailed saturation accounting, parameterised by n_cal and clip_min.

Usage: python wcc_detail2.py <dataset> <n_cal> <n_test> <clip> <n_seeds> [pilot]
Writes paper/wcc_detail2.json, merging by (dataset, n_cal, clip).
"""
import os, sys, json, time, gzip, pickle
import numpy as np
from joblib import Parallel, delayed

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "wcc_detail2.json")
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


def run_one(name, X_all, y_all, folds, fold, seed, n_cal, n_test, clip):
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
                              random_state=seed + 500, clip_min=clip, **GM)
        cov, size = wc.validate(y_val[i], cs, X_val, y_val)
        s = 1 - wc.cal_prob[np.arange(len(wc.cal_prob)), wc.y_cal_al]
        q = weighted_quantile(s, wc.weight, 1 - wc.alpha)[0]
        fin = np.isfinite(q)
        sat = (~fin) | (fin & (q >= 1 - 1e-12))
        align = label_alignment(wc.clf.predict(X_val), y_val, wc.K)
        y_al = int(align[y_val[i]])
        rows.append(dict(size=int(size), n_inf=int(np.sum(~fin)),
                         n_fin_sat=int(np.sum(fin & (q >= 1 - 1e-12))),
                         sat_in_set=int(np.sum(sat[cs])), cov=int(cov),
                         true_in_sat=int(bool(sat[y_al])), true_in_set=int(cov)))
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, clip=clip,
                n_test=len(pick), **agg)


def main():
    name, n_cal, n_test, clip, n_seeds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    pilot = len(sys.argv) > 6 and sys.argv[6] == "pilot"
    t0 = time.time()
    X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    jobs = [(f, s) for f in range(10) for s in range(n_seeds)]
    if pilot:
        jobs = jobs[:1]
    res = Parallel(n_jobs=-1, verbose=5)(
        delayed(run_one)(name, X_all, y_all, folds, f, s, n_cal, n_test, clip) for f, s in jobs)
    print(name, n_cal, clip, "->", len(res), "runs in", round(time.time() - t0, 1), "s", res[0] if pilot else "")
    if pilot:
        return
    key = (name, n_cal, clip, n_test)
    old = []
    if os.path.exists(OUT):
        old = [r for r in json.load(open(OUT))
               if (r["dataset"], r["n_cal"], r["clip"], r["n_test"]) != key]
    json.dump(old + res, open(OUT, "w"))


if __name__ == "__main__":
    main()

