"""Extension runs for article-vacuity.

Adds, on the same folds/seeds/calibration subsamples as 2x2_fixed.json:
  * the generalised inverse quantile (GIQ) score of Romano et al. (2020),
    via weighted_conformal_clustering.utils.conformal_arc;
  * three classifiers whose probabilities are never exactly zero and are not a
    monotone function of neighbour counts: SVC with Platt scaling, multinomial
    logistic regression, and the trained mixture posterior.

Writes paper/vacuity_ext.json. Base kNN cells are recomputed so the script can
be checked against the archived 2x2_fixed.json table.
"""
import os, sys, json, pickle, time, gzip
import numpy as np

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "vacuity_ext.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import soft_predict, label_alignment, conformal_arc
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

ALPHA, K = 0.10, 10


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


def smooth(P, n_neighbors):
    return (np.round(P * n_neighbors) + 1) / (n_neighbors + K)


def metrics(sets, oracle, y_val):
    cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
    return dict(allK=float(sets.all(1).mean()),
                size=float(sets.sum(1).mean()),
                cov=cov)


def one_minus_p(P_cal, P_val, lab_cal, f_val, y_val):
    sc = 1 - P_cal[np.arange(len(P_cal)), lab_cal]
    n = len(sc)
    k = min(max(int(np.ceil((n + 1) * (1 - ALPHA))), 1), n)
    q = float(np.sort(sc)[k - 1])
    sets = (1 - P_val) <= q
    oracle = ref_map(f_val, y_val)
    out = metrics(sets, oracle, y_val)
    out["qmax"] = float(q >= 1 - 1e-9)
    out["zero"] = float(np.mean(P_cal[np.arange(len(P_cal)), lab_cal] == 0))
    out["q"] = q
    return out


def giq(P_cal, P_val, lab_cal, f_val, y_val, rng_seed):
    np.random.seed(rng_seed)
    sets = conformal_arc(P_cal, lab_cal, P_val, weight=None, alpha=ALPHA)
    oracle = ref_map(f_val, y_val)
    out = metrics(sets, oracle, y_val)
    out["zero"] = float(np.mean(P_cal[np.arange(len(P_cal)), lab_cal] == 0))
    return out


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

    X_val, y_val = X_all[val], y_all[val]

    clfs = {
        "knn": KNeighborsClassifier(n_neighbors=n_neighbors).fit(X_tr, lab_tr),
        "svc": SVC(probability=True, random_state=seed).fit(X_tr, lab_tr),
        "lr": LogisticRegression(max_iter=2000, random_state=seed).fit(X_tr, lab_tr),
    }

    gc = GaussianMixture(n_components=K, max_iter=200, n_init=3, reg_covar=1e-3,
                         random_state=seed + 500).fit(Xc)
    yg = soft_predict(gc.predict_proba(Xc), seed=seed + 1000)

    m_cal = ref_map(yg, yc)

    probs = {}
    for name, clf in clfs.items():
        probs[name] = (clf.predict_proba(Xc), clf.predict_proba(X_val), clf.predict(Xc), clf.predict(X_val))
    probs["gmm"] = (g.predict_proba(Xc), g.predict_proba(X_val),
                    g.predict(Xc), g.predict(X_val))

    rows = {}
    for name, (P_cal, P_val, f_cal, f_val) in probs.items():
        m_clf = ref_map(f_cal, yc)
        al_ref = np.argsort(m_clf)[m_cal]
        agree = float(np.mean(al_ref[yg] == f_cal))
        if agree <= 2.0 / K:
            raise RuntimeError(f"label space wrong: {name} agree={agree:.3f}")
        lab = al_ref[yg]
        rows[name + "_agree"] = agree
        rows[name + "_oneMinusP"] = one_minus_p(P_cal, P_val, lab, f_val, y_val)
        rows[name + "_giq"] = giq(P_cal, P_val, lab, f_val, y_val,
                                  rng_seed=seed * 7919 + fold * 31 + n_cal)

    # base cells: kNN, both alignments, raw and smoothed probabilities
    P_cal, P_val, f_cal, f_val = probs["knn"]
    m_clf = ref_map(f_cal, yc)
    al_ref = np.argsort(m_clf)[m_cal]
    al_h = label_alignment(f_cal, yg, K=K)
    for aname, al in (("ref", al_ref), ("hard", al_h)):
        lab = al[yg]
        for pname in ("raw", "smooth"):
            Pc = P_cal if pname == "raw" else smooth(P_cal, n_neighbors)
            Pv = P_val if pname == "raw" else smooth(P_val, n_neighbors)
            rows[f"knn_base_{aname}_{pname}"] = one_minus_p(Pc, Pv, lab, f_val, y_val)

    return rows


def main():
    out = []
    t0 = time.time()
    for name in ("mnist", "fashion"):
        X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
        folds = list(StratifiedKFold(n_splits=10, shuffle=True,
                                     random_state=42).split(X_all, y_all))
        for fold in range(10):
            for seed in range(3):
                for n_cal in (500, 4500):
                    r = run_one(X_all, y_all, folds, fold, seed, n_cal)
                    for method, v in r.items():
                        if method.endswith("_agree"):
                            out.append(dict(dataset=name, fold=fold, seed=seed,
                                            n_cal=n_cal, method=method, agree=float(v)))
                        else:
                            out.append(dict(dataset=name, fold=fold, seed=seed,
                                            n_cal=n_cal, method=method, **v))
        print(f"{name} done {time.time()-t0:.0f}s", flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    print("rows", len(out), "->", OUT, flush=True)


if __name__ == "__main__":
    main()
