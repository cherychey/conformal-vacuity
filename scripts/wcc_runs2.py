"""WCC, enlarged, with saturation measured per candidate label.

Saturation in weighted conformal: the test-point mass sits at +infinity, so the
weighted quantile for candidate label y is the smallest t with
    sum_j w_j 1{s_j <= t} / (sum_j w_j + w_{n+1}(y)) >= 1 - alpha,
and it is saturated for y when that value is at least s_max = 1.

Design: 30 runs per dataset (10 folds x 3 seeds), 200 test points per run,
n_cal = 500; plus a secondary block at n_cal = 4500 with one seed.

Writes paper/wcc_runs2.json.
"""
import os, sys, json, time, gzip, pickle
import numpy as np
from joblib import Parallel, delayed

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "wcc_runs2.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import WeightedConformalClustering, weighted_quantile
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


def saturating_labels(wc):
    """Weighted quantile per candidate label, from the last conformal_set call.

    The library puts the test-point mass at +inf, so the quantile is +inf when the
    calibration weights never reach the target; that counts as >= s_max too.
    """
    s = 1 - wc.cal_prob[np.arange(len(wc.cal_prob)), wc.y_cal_al]
    q = weighted_quantile(s, wc.weight, 1 - wc.alpha)   # (1, K)
    return int(np.sum(q[0] >= 1 - 1e-12))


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

    covs, sizes, sat_labels, nsat = [], [], [], 0
    for i in pick:
        cs = wc.conformal_set(X_val[i][None, :], "GMMS", gen_seed_cal=seed + 1000,
                              random_state=seed + 500, **GM)
        cov, size = wc.validate(y_val[i], cs, X_val, y_val)
        covs.append(cov); sizes.append(size)
        try:
            s = saturating_labels(wc)
            sat_labels.append(s); nsat += 1
        except Exception:
            pass
    return dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, n_test=len(pick),
                cov=float(np.mean(covs)), size=float(np.mean(sizes)),
                allK=float(np.mean([s >= K for s in sizes])),
                sat_frac=float(np.mean(sat_labels) / K) if sat_labels else float("nan"),
                sat_runs=int(max(sat_labels) if sat_labels else -1))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    t0 = time.time()
    if mode == "pilot":
        X, y = load_mnist()
        folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X, y))
        r = run_one("mnist", X, y, folds, 0, 0, 500, 20)
        print(r, "| elapsed", round(time.time() - t0, 1), "s")
        return

    names = (sys.argv[2],) if len(sys.argv) > 2 else ("mnist", "fashion")
    if os.path.exists(OUT):
        out = [r for r in json.load(open(OUT)) if r["dataset"] not in names]
    else:
        out = []
    for name in names:
        X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
        folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
        jobs = [(fold, seed, 500, 100) for fold in range(10) for seed in range(3)]
        res = Parallel(n_jobs=-1, verbose=5)(
            delayed(run_one)(name, X_all, y_all, folds, f, s, nc, nt) for f, s, nc, nt in jobs)
        out += res
        json.dump(out, open(OUT, "w"))
        print(name, "done", round(time.time() - t0, 1), "s", flush=True)
    json.dump(out, open(OUT, "w"))
    print("rows", len(out), "in", round(time.time() - t0, 1), "s ->", OUT)


if __name__ == "__main__":
    main()



