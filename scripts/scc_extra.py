"""SCC's GaMM (2D, K=3) and high-dimensional GMM (p=50, K=5) simulations.

Both variants: hard labels (their Algorithm 0.2) and stochastic labels (Algorithm 1).
Evaluates 500 fresh test points per run and reports coverage, set size and all-K.

Usage: python scc_extra.py <gamm|p50> <n_seeds> [pilot]
Writes paper/scc_extra_<mode>.json
"""
import os, sys, json, time
import numpy as np
from joblib import Parallel, delayed

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
SCC = os.path.join(ROOT, "paper", "scc_repo")
sys.path.insert(0, SCC)
from conformal_clustering.utils import ConformalClustering, sample_gmm, sample_gamm

ALPHA = 0.1
N_TEST = 500


def setup(mode):
    if mode == "gamm":
        K = 3
        means = np.array([[4, 9], [9, 4], [2, 2]], dtype=float)
        base_cov = np.array([np.eye(2) for _ in range(K)])
        base_scales = np.zeros((K, 2))
        base_shapes = np.zeros((K, 2))
        for k in range(K):
            base_scales[k] = base_cov[k].diagonal() / means[k]
            base_shapes[k] = means[k] / base_scales[k]
        weights = np.ones(K) / K
        return dict(K=K, kind="gamm", means=means, base_cov=base_cov,
                    base_shapes=base_shapes, base_scales=base_scales,
                    weights=weights, n=1000, fit=dict(n_components=K, max_iter=1000, n_init=25))
    K, d = 5, 50
    m2 = 4 * np.vstack([np.cos(np.pi * np.linspace(0, 2, K, endpoint=False)),
                        np.sin(np.pi * np.linspace(0, 2, K, endpoint=False))]).T
    means = np.zeros((K, d))
    means[:, :2] = m2
    return dict(K=K, kind="gmm", means=means, base_cov=np.array([np.eye(d) for _ in range(K)]),
                weights=np.ones(K) / K, n=5000,
                fit=dict(n_components=K, max_iter=200, n_init=5))


def sample(cfg, var, n, seed):
    if cfg["kind"] == "gamm":
        shapes = cfg["base_shapes"] / var
        scales = cfg["base_scales"] * var
        return sample_gamm(shapes, scales, cfg["weights"], n_samples=n, seed=seed)
    return sample_gmm(cfg["means"], cfg["base_cov"] * var, cfg["weights"], n_samples=n, seed=seed)


def one_minus_p(cc, X_te, X_al, y_al):
    from scipy.optimize import linear_sum_assignment
    C = cc.conformal_set(X_al, method="narc").astype(int)
    ymat = np.zeros((len(y_al), cc.K)); ymat[np.arange(len(y_al)), y_al] = 1
    _, a = linear_sum_assignment(-(ymat.T @ C))
    P = cc.cal_prob
    s = 1 - P[np.arange(len(P)), cc.y_cal_al]
    n = len(s); k = min(max(int(np.ceil((n + 1) * (1 - ALPHA))), 1), n)
    q = float(np.sort(s)[k - 1])
    sets = (1 - cc.clf.predict_proba(X_te)) <= q
    yal = a[y_al[:0]].size and None
    return sets, q


def run(mode, cfg, var, seed):
    n, n_al = cfg["n"], min(100, cfg["n"] // 10)
    X, y = sample(cfg, var, n + n_al, seed)
    X_tr, X_cal = X[:n // 2], X[n // 2:n]
    X_al, y_al = X[n:n + n_al], y[n:n + n_al]
    X_te, y_te = sample(cfg, var, N_TEST, int(seed) + 10_000_017)

    out = []
    for clu, label in (("GMM", "naive"), ("GMMS", "stochastic")) if cfg["kind"] == "gmm" else \
                      (("GaMM", "naive"), ("GaMMS", "stochastic")):
        cc = ConformalClustering(X_tr, X_cal)
        cc.set_classifier("SVC", random_state=0, probability=True)
        attempt = 0
        while True:
            try:
                cc.fit(clu, random_state=attempt, **cfg["fit"])
                break
            except ValueError:
                attempt += 1
                if attempt > 20:
                    return out
        from scipy.optimize import linear_sum_assignment
        C = cc.conformal_set(X_al, method="narc").astype(int)
        ymat = np.zeros((len(y_al), cc.K)); ymat[np.arange(len(y_al)), y_al] = 1
        _, a = linear_sum_assignment(-(ymat.T @ C))
        y_aligned = a[y_te]

        sets = cc.conformal_set(X_te, method="narc")
        cov = float(np.mean([int(y_aligned[i] in np.where(sets[i])[0]) for i in range(len(y_te))]))
        out.append(dict(var=float(var), seed=int(seed), variant=label, method="narc",
                        cov=cov, size=float(sets.sum(1).mean()), allK=float(sets.all(1).mean())))

        P, lab = cc.cal_prob, cc.y_cal_al
        s = 1 - P[np.arange(len(P)), lab]
        kk = min(max(int(np.ceil((len(s) + 1) * (1 - ALPHA))), 1), len(s))
        q = float(np.sort(s)[kk - 1])
        sp = (1 - cc.clf.predict_proba(X_te)) <= q
        cov2 = float(np.mean([int(y_aligned[i] in np.where(sp[i])[0]) for i in range(len(y_te))]))
        out.append(dict(var=float(var), seed=int(seed), variant=label, method="oneMinusP",
                        cov=cov2, size=float(sp.sum(1).mean()), allK=float(sp.all(1).mean())))
    return out


def main():
    mode = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    pilot = len(sys.argv) > 3 and sys.argv[3] == "pilot"
    cfg = setup(mode)
    var_range = np.linspace(0.3, 2.1, 10)
    seeds = np.random.default_rng(0).permutation(10 * B)[:B]
    if pilot:
        seeds = seeds[:1]; var_range = var_range[:1]
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(
        delayed(run)(mode, cfg, var, int(s)) for var in var_range for s in seeds)
    rows = [r for sub in res for r in sub]
    print(mode, len(rows), "rows in", round(time.time() - t0, 1), "s")
    if pilot:
        print(rows)
        return
    json.dump(rows, open(os.path.join(ROOT, "paper", f"scc_extra_{mode}.json"), "w"))


if __name__ == "__main__":
    main()
