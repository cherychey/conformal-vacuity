"""Gate v2: augmented per-candidate gate, training-mixture fallback in log space.

For each dataset and run:
  * base score 1 - pi-hat of the kNN classifier;
  * fallback score -log g, where g is the mixture fitted on the TRAINING sample
    (the same mixture that generated the classifier labels), computed with
    predict_log_proba so no underflow to zero occurs;
  * gate(A): for candidate c at query x, N_c = N_max + 1{pi-hat(c|x)=0};
    use base if N_c < n-k+1, otherwise fallback. This selection is symmetric in
    the augmented sample of n+1 points.

Datasets: MNIST, Fashion-MNIST, sklearn digits, UCI Image Segmentation (tabular,
19 features, 7 classes). Writes paper/gate_v2.json
"""
import os, sys, json, gzip, pickle, time
import numpy as np
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "paper", "wcc_repo")
DATA = os.path.join(ROOT, ".data")
sys.path.insert(0, REPO)
from weighted_conformal_clustering.utils import soft_predict, label_alignment
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.mixture._gaussian_mixture import _estimate_log_gaussian_prob

ALPHA = 0.10


def log_posterior(g, X):
    """Log posterior of GaussianMixture, computed directly in log space."""
    comp = _estimate_log_gaussian_prob(X, g.means_, g.precisions_cholesky_,
                                       g.covariance_type) + g._estimate_log_weights()
    return comp - logsumexp(comp, axis=1, keepdims=True)


def load_data(name):
    if name == "mnist":
        with open(os.path.join(REPO, "Reproducible_Code", "Results", "MNIST_10D.pkl"), "rb") as fh:
            o = pickle.load(fh)
        return np.asarray(o["X_10d"], dtype=np.float64), np.asarray(o["y_true"]), 10
    if name == "fashion":
        def idx(path):
            with gzip.open(path, "rb") as f:
                magic = int.from_bytes(f.read(4), "big")
                n = int.from_bytes(f.read(4), "big")
                if magic == 2051:
                    r = int.from_bytes(f.read(4), "big")
                    c = int.from_bytes(f.read(4), "big")
                    return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r, c)
                return np.frombuffer(f.read(), dtype=np.uint8)[:n]
        X = idx(os.path.join(DATA, "fashion", "t10k-images-idx3-ubyte.gz")).astype(np.float32).reshape(10000, -1) / 255.
        y = idx(os.path.join(DATA, "fashion", "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
        return PCA(n_components=10, random_state=0).fit_transform(X).astype(np.float64), y, 10
    if name == "digits":
        from sklearn.datasets import load_digits
        dig = load_digits()
        X = PCA(n_components=10, random_state=0).fit_transform(dig.data.astype(np.float64))
        return X, dig.target, 10
    if name == "uci_segment":
        base = os.path.join(DATA, "uci_segment")
        rows, ys, classes = [], [], {}
        for fn in ("segmentation.data", "segmentation.test"):
            for line in open(os.path.join(base, fn), encoding="latin1"):
                line = line.strip()
                if not line or line.startswith(";"):
                    continue
                if line.startswith("REGION-CENTROID-COL"):
                    continue
                parts = line.split(",")
                if len(parts) != 20:
                    continue
                lab = parts[0].strip()
                if lab not in classes:
                    classes[lab] = len(classes)
                ys.append(classes[lab])
                rows.append([float(v) for v in parts[1:]])
        X = StandardScaler().fit_transform(np.array(rows, dtype=np.float64))
        print("uci_segment:", X.shape, "classes", len(classes), classes)
        return X, np.array(ys), len(classes)
    raise ValueError(name)


def ref_map(src, dst, k):
    M = np.zeros((k, k))
    for a, b in zip(src, dst):
        M[a, b] += 1
    r, cc = linear_sum_assignment(-M)
    m = np.full(k, -1)
    for i in range(len(r)):
        m[r[i]] = cc[i]
    return m


def run_one(X_all, y_all, folds, fold, seed, n_cal, K):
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
    P_cal, P_val = clf.predict_proba(Xc), clf.predict_proba(X_all[val])
    f_cal, f_val = clf.predict(Xc), clf.predict(X_all[val])
    # fallback: training mixture, log posterior directly, no underflow
    L_cal, L_val = -log_posterior(g, Xc), -log_posterior(g, X_all[val])
    y_val = y_all[val]
    m_cal = ref_map(yg, yc, K)
    n = len(Xc)
    k = min(max(int(np.ceil((n + 1) * (1 - ALPHA))), 1), n)
    T = n - k + 1
    oracle = ref_map(f_val, y_val, K)
    out = {}
    for aname in ("ref", "est"):
        if aname == "ref":
            m_clf = ref_map(f_cal, yc, K)
            al = np.argsort(m_clf)[m_cal]
        else:
            al = label_alignment(f_cal, yg, K=K)
        lab = al[yg]
        N_max = int(np.sum(P_cal[np.arange(n), lab] == 0))
        sb_cal = 1 - P_cal[np.arange(n), lab]
        q_base = float(np.sort(sb_cal)[k - 1])
        sf_cal = L_cal[np.arange(n), lab]
        q_fb = float(np.sort(sf_cal)[k - 1])
        sb = 1 - P_val
        sf = L_val
        base_sets = sb <= q_base
        fb_sets = sf <= q_fb
        N_c = N_max + (P_val == 0).astype(int)
        # candidate uses fallback threshold when N_c >= T, base threshold otherwise
        gate_sets = ((N_c >= T) & (sf <= q_fb)) | ((N_c < T) & (sb <= q_base))
        old_sets = fb_sets if N_max >= T else base_sets

        def met(sets):
            cov = float(np.mean([int(y_val[i] in oracle[np.where(sets[i])[0]]) for i in range(len(y_val))]))
            return dict(cov=cov, size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean()))

        out[f"{aname}_base"] = dict(sat=int(N_max >= T), N_max=N_max, **met(base_sets))
        out[f"{aname}_fallback"] = dict(sat=0, **met(fb_sets))
        out[f"{aname}_gate"] = dict(sat=0, **met(gate_sets))
        out[f"{aname}_oldgate"] = dict(sat=int(N_max >= T), **met(old_sets))
    return out


def one_fold(name, fold):
    X_all, y_all, K = load_data(name)
    folds = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_all, y_all))
    rows = []
    ncals = (500, 4500) if name in ("mnist", "fashion") else (500,)
    for seed in range(3):
        for n_cal in ncals:
            r = run_one(X_all, y_all, folds, fold, seed, n_cal, K)
            for m, v in r.items():
                rows.append(dict(dataset=name, fold=fold, seed=seed, n_cal=n_cal, method=m, **v))
    return rows


def main():
    names = sys.argv[1:] or ["mnist", "fashion", "digits", "uci_segment"]
    allrows = []
    for name in names:
        t0 = time.time()
        res = Parallel(n_jobs=6, verbose=1)(delayed(one_fold)(name, f) for f in range(10))
        rows = [r for sub in res for r in sub]
        print(name, "done", len(rows), "rows", round(time.time() - t0, 1), "s", flush=True)
        p = os.path.join(ROOT, "paper", f"gate_v2_{name}.json")
        json.dump(rows, open(p, "w"))
        allrows += rows
    json.dump(allrows, open(os.path.join(ROOT, "paper", "gate_v2.json"), "w"))


if __name__ == "__main__":
    main()
