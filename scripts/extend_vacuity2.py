"""Second extension: score ordering, alignment usability, alpha curve.

Adds, on the same folds/seeds/calibration subsamples:
  * GIQ with the calibrated quantile q stored per run (to test saturation);
  * the -log p score for the mixture posterior and for kNN (floating-point test);
  * a RAPS-style rank penalty (Angelopoulos et al., ICLR 2021) on kNN and SVC;
  * every method under both alignments, reference and estimated;
  * all of the above on a grid of alpha, so the saturation lemma can be checked
    directly against the (n - k + 1)/n boundary.

Writes paper/vacuity_ext2.json.
"""
import os, sys, json, pickle, time, gzip
import numpy as np

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data", "fashion")
OUT = os.path.join(ROOT, "paper", "vacuity_ext2.json")
sys.path.insert(0, REPO)

from weighted_conformal_clustering.utils import soft_predict, label_alignment, conformal_arc
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

ALPHAS = (0.05, 0.10, 0.15, 0.25)
K = 10
LAM, KREG = 0.01, 2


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


def quantile_index(n, alpha):
    return min(max(int(np.ceil((n + 1) * (1 - alpha))), 1), n)


def evaluate(s_cal, S_test, oracle, y_val, alpha):
    n = len(s_cal)
    k = quantile_index(n, alpha)
    q = float(np.sort(s_cal)[k - 1])
    sets = S_test <= q
    cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
    return dict(q=q, allK=float(sets.all(1).mean()), size=float(sets.sum(1).mean()), cov=cov)


def neg_log(P):
    with np.errstate(divide="ignore"):
        return -np.log(P)


def raps_scores(P):
    order = np.argsort(-P, axis=1)
    Ps = np.take_along_axis(P, order, axis=1)
    cum = np.cumsum(Ps, axis=1)
    ranks = np.argsort(order, axis=1)          # rank per label, 0-based
    S = np.empty_like(P)
    np.put_along_axis(S, order, cum + LAM * np.maximum(ranks - KREG, 0), axis=1)
    return S


def arc_cal_scores(P_cal, lab, seed_):
    """Reproduce conformal_arc's calibration scores and hence its quantile."""
    np.random.seed(seed_)
    order = np.argsort(-P_cal, axis=1)
    Ps = np.take_along_axis(P_cal, order, axis=1)
    cum = np.cumsum(Ps, axis=1)
    ranks = np.argsort(order, axis=1)
    rank_lab = ranks[np.arange(len(P_cal)), lab]
    U = np.random.random_sample(len(P_cal))
    idx = np.arange(len(P_cal))
    return cum[idx, rank_lab] - Ps[idx, rank_lab] * U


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

    probs = {n: (c.predict_proba(Xc), c.predict_proba(X_val), c.predict(Xc), c.predict(X_val))
             for n, c in clfs.items()}
    probs["gmm"] = (g.predict_proba(Xc), g.predict_proba(X_val), g.predict(Xc), g.predict(X_val))

    rows = {}
    for name, (P_cal, P_val, f_cal, f_val) in probs.items():
        m_clf = ref_map(f_cal, yc)
        al_ref = np.argsort(m_clf)[m_cal]
        al_est = label_alignment(f_cal, yg, K=K)
        oracle = ref_map(f_val, y_val)
        rows[f"{name}_identical_to_ref"] = float(np.array_equal(al_ref, al_est))
        for aname, al in (("ref", al_ref), ("est", al_est)):
            agree = float(np.mean(al[yg] == f_cal))
            if agree <= 2.0 / K:
                raise RuntimeError(f"{name}/{aname} label space: agree={agree:.3f}")
            rows[f"{name}_{aname}_agree"] = agree
            lab = al[yg]

            s_cal = 1 - P_cal[np.arange(len(P_cal)), lab]
            for a in ALPHAS:
                rows[f"{name}_{aname}_oneminusp@{a}"] = evaluate(s_cal, 1 - P_val, oracle, y_val, a)
                rows[f"{name}_{aname}_nzero@{a}"] = int(np.sum(s_cal >= 1 - 1e-9))

            if name in ("knn", "gmm"):
                sl = neg_log(P_cal)[np.arange(len(P_cal)), lab]
                Sl = neg_log(P_val)
                for a in ALPHAS:
                    rows[f"{name}_{aname}_logp@{a}"] = evaluate(sl, Sl, oracle, y_val, a)

            if name in ("knn", "svc"):
                sr = raps_scores(P_cal)[np.arange(len(P_cal)), lab]
                Sr = raps_scores(P_val)
                for a in ALPHAS:
                    rows[f"{name}_{aname}_raps@{a}"] = evaluate(sr, Sr, oracle, y_val, a)

    # GIQ: kNN probabilities, both alignments, quantile stored
    P_cal, P_val, f_cal, f_val = probs["knn"]
    m_clf = ref_map(f_cal, yc)
    al_ref = np.argsort(m_clf)[m_cal]
    al_est = label_alignment(f_cal, yg, K=K)
    oracle = ref_map(f_val, y_val)
    for aname, al in (("ref", al_ref), ("est", al_est)):
        lab = al[yg]
        for a in ALPHAS:
            s_ = seed * 7919 + fold * 31 + n_cal + int(a * 1000)
            cal = arc_cal_scores(P_cal, lab, s_)
            k = quantile_index(len(cal), a)
            q = float(np.sort(cal)[k - 1])
            np.random.seed(s_)
            sets = conformal_arc(P_cal, lab, P_val, weight=None, alpha=a)
            cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]])
                                 for i in range(len(y_val))]))
            rows[f"knn_{aname}_giq@{a}"] = dict(q=q, allK=float(sets.all(1).mean()),
                                                size=float(sets.sum(1).mean()), cov=cov)

    # base cells at alpha = 0.10 (reproduction check against 2x2_fixed.json)
    for aname, al in (("ref", al_ref), ("hard", al_est)):
        lab = al[yg]
        for pname in ("raw", "smooth"):
            Pc = P_cal if pname == "raw" else smooth(P_cal, n_neighbors)
            Pv = P_val if pname == "raw" else smooth(P_val, n_neighbors)
            s_cal = 1 - Pc[np.arange(len(Pc)), lab]
            rows[f"knn_base_{aname}_{pname}@0.1"] = evaluate(s_cal, 1 - Pv, oracle, y_val, 0.10)
    return rows


def main():
    out = []
    t0 = time.time()
    for name in ("mnist", "fashion"):
        X_all, y_all = load_mnist() if name == "mnist" else load_fashion()
        folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
        for fold in range(10):
            for seed in range(3):
                for n_cal in (500, 4500):
                    r = run_one(X_all, y_all, folds, fold, seed, n_cal)
                    for method, v in r.items():
                        rec = dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, method=method)
                        if isinstance(v, dict):
                            rec.update(v)
                        else:
                            rec["val"] = float(v)
                        out.append(rec)
        print(f"{name} done {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(OUT, "w"))
    print("rows", len(out), "->", OUT, flush=True)


if __name__ == "__main__":
    main()
