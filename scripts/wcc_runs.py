"""WCC on the same MNIST/Fashion runs, reduced test set.

The package refits the clustering on calibration âˆª {x} for every test point, so
the cost is one mixture fit per test point. We therefore evaluate T test points
per run instead of 1000 and say so in the paper.

Writes paper/wcc_runs.json.
"""
import os, sys, json, time, gzip
import numpy as np

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "wcc_runs.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import WeightedConformalClustering
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA

K = 10
N_CAL = 500
T_TEST = 50
GM = dict(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3, covariance_type="full")


def load_mnist():
    import pickle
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


def run_dataset(name, seed=0, folds_to_run=range(10)):
    X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    out = []
    for fold in folds_to_run:
        tr_cal, val = folds[fold]
        X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
        rng = np.random.default_rng(seed * 977 + 13)
        idx = rng.choice(len(X_cal), min(N_CAL, len(X_cal)), replace=False)
        Xc, yc = X_cal[idx], y_cal[idx]
        n_neighbors = int(np.sqrt(len(X_tr)))
        X_val, y_val = X_all[val], y_all[val]
        pick = rng.choice(len(X_val), T_TEST, replace=False)

        wc = WeightedConformalClustering(X_tr, Xc)
        wc.set_classifier("kNN", n_neighbors=n_neighbors)
        wc.train("GMMS", random_state=seed, gen_seed_tr=seed, **GM)

        covs, sizes = [], []
        for i in pick:
            cs = wc.conformal_set(X_val[i][None, :], "GMMS", gen_seed_cal=seed + 1000,
                                  random_state=seed + 500, **GM)
            cov, size = wc.validate(y_val[i], cs, X_val, y_val)
            covs.append(cov); sizes.append(size)
        out.append(dict(dataset=name, fold=fold, seed=seed, n_cal=N_CAL, n_test=len(pick),
                        cov=float(np.mean(covs)), size=float(np.mean(sizes)),
                        allK=float(np.mean([s >= K for s in sizes]))))
        print(f"{name} fold {fold}: cov={out[-1]['cov']:.3f} size={out[-1]['size']:.2f} "
              f"allK={out[-1]['allK']:.2f}", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    t0 = time.time()
    if mode == "pilot":
        rows = run_dataset("mnist", folds_to_run=[0])
        print("pilot elapsed", round(time.time() - t0, 1), "s")
    else:
        rows = run_dataset("mnist") + run_dataset("fashion")
        json.dump(rows, open(OUT, "w"))
        print("rows", len(rows), "in", round(time.time() - t0, 1), "s ->", OUT)
