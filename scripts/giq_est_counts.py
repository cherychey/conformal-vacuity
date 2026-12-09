"""Estimated-alignment GIQ saturation counts.

Only pi-hat and the drawn calibration labels are needed, so the SVC and logistic
fits are skipped. Counts #{j : pi-hat(aligned drawn label | X_j) = 0} per run and
compares it with n - k + 1 at alpha = 0.10.

Writes paper/giq_est_counts.json.
"""
import os, sys, json, pickle, time, gzip
import numpy as np

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "giq_est_counts.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import soft_predict, label_alignment
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

K, ALPHA = 10, 0.10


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


def ref_map(src, dst, k=K):
    M = np.zeros((k, k))
    for a, b in zip(src, dst):
        M[a, b] += 1
    r, cc = linear_sum_assignment(-M)
    m = np.full(k, -1)
    for i in range(len(r)):
        m[r[i]] = cc[i]
    return m


def main():
    out = []
    t0 = time.time()
    for name in ("mnist", "fashion"):
        X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
        folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
        for fold in range(10):
            for seed in range(3):
                for n_cal in (500, 4500):
                    tr_cal, val = folds[fold]
                    X_fold, y_fold = X_all[tr_cal], y_all[tr_cal]
                    X_tr, X_cal, y_tr, y_cal = train_test_split(
                        X_fold, y_fold, test_size=0.5, random_state=fold, stratify=y_fold)
                    rng = np.random.default_rng(seed * 977 + 13)
                    idx = rng.choice(len(X_cal), min(n_cal, len(X_cal)), replace=False)
                    Xc, yc = X_cal[idx], y_cal[idx]
                    g = GaussianMixture(n_components=K, max_iter=200, n_init=3,
                                        reg_covar=1e-3, random_state=seed).fit(X_tr)
                    lab_tr = soft_predict(g.predict_proba(X_tr), seed=seed)
                    clf = KNeighborsClassifier(n_neighbors=int(np.sqrt(len(X_tr)))).fit(X_tr, lab_tr)
                    gc = GaussianMixture(n_components=K, max_iter=200, n_init=3,
                                         reg_covar=1e-3, random_state=seed + 500).fit(Xc)
                    yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)
                    f_cal = clf.predict(Xc)
                    P_cal = clf.predict_proba(Xc)
                    al_est = label_alignment(f_cal, yg, K=K)
                    lab = al_est[yg]
                    n_zero = int(np.sum(P_cal[np.arange(len(P_cal)), lab] == 0))
                    k = min(max(int(np.ceil((len(P_cal) + 1) * (1 - ALPHA))), 1), len(P_cal))
                    out.append(dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal,
                                    n_zero=n_zero, thr=int(len(P_cal) - k + 1),
                                    sat=bool(n_zero >= len(P_cal) - k + 1)))
        print(name, "done", round(time.time() - t0, 1), "s", flush=True)
    json.dump(out, open(OUT, "w"))
    print("rows", len(out))


if __name__ == "__main__":
    main()
