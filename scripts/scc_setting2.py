"""SCC's GMM simulation with BOTH variants, to match Figure 3 of Hur et al.

  'GMM'  -> GaussianMixture.fit_predict: hard, deterministic labels (Algorithm 0.2,
            the naive variant).
  'GMMS' -> GaussianMixtureS.predict(seed): stochastic labels (Algorithm 1).

Same data, same splits, same SVC with Platt scaling, same 500 test points.

Writes paper/scc_gmm_runs2.json.
"""
import os, sys, json, time
import numpy as np
from joblib import Parallel, delayed

ROOT = r"C:\Users\ahaku\OneDrive\Documents\deepseek-harness\rki-2026"
SCC = os.path.join(ROOT, "paper", "scc_repo")
OUT = os.path.join(ROOT, "paper", "scc_gmm_runs2.json")
sys.path.insert(0, SCC)

from conformal_clustering.utils import ConformalClustering, sample_gmm

K = 3
MEANS = np.array([[1, 1], [3, 4], [4, 1]])
BASE_COV = np.array([np.eye(2) for _ in range(K)])
WEIGHTS = np.ones(K) / K
ALPHA = 0.1
N = 1000
N_TEST = 500


def one_minus_p_sets(cc, X_test, alpha=ALPHA):
    P_cal, lab = cc.cal_prob, cc.y_cal_al
    s = 1 - P_cal[np.arange(len(P_cal)), lab]
    n = len(s)
    k = min(max(int(np.ceil((n + 1) * (1 - alpha))), 1), n)
    q = float(np.sort(s)[k - 1])
    return (1 - cc.clf.predict_proba(X_test)) <= q


def align_true_to_sets(cc, X_al, y_al, method):
    from scipy.optimize import linear_sum_assignment
    C = cc.conformal_set(X_al, method=method).astype(int)
    y_mat = np.zeros((len(y_al), cc.K))
    y_mat[np.arange(len(y_al)), y_al] = 1
    _, a = linear_sum_assignment(-(y_mat.T @ C))
    return a


def run(var, seed):
    cov = BASE_COV * var
    n_al = min(100, N // 10)
    X, y = sample_gmm(MEANS, cov, WEIGHTS, n_samples=N + n_al, seed=seed)
    X_tr, y_tr = X[:N // 2], y[:N // 2]
    X_cal, y_cal = X[N // 2:N], y[N // 2:N]
    X_al, y_al = X[N:N + n_al], y[N:N + n_al]
    X_te, y_te = sample_gmm(MEANS, cov, WEIGHTS, n_samples=N_TEST,
                            seed=int(seed) + 10_000_017)

    out = []
    for clu, label in (("GMM", "naive"), ("GMMS", "stochastic")):
        cc = ConformalClustering(X_tr, X_cal)
        cc.set_classifier("SVC", random_state=0, probability=True)
        attempt = 0
        while True:
            try:
                cc.fit(clu, n_components=K, covariance_type="diag",
                       max_iter=200, n_init=5, random_state=attempt)
                break
            except ValueError:
                attempt += 1
                if attempt > 20:
                    return out
        a = align_true_to_sets(cc, X_al, y_al, "narc")
        y_te_al = a[y_te]

        sets = cc.conformal_set(X_te, method="narc")
        cov_rate = float(np.mean([int(y_te_al[i] in np.where(sets[i])[0])
                                  for i in range(len(y_te))]))
        out.append(dict(var=float(var), seed=int(seed), variant=label, method="narc",
                        allK=float(sets.all(1).mean()), size=float(sets.sum(1).mean()),
                        cov=cov_rate))

        sets = one_minus_p_sets(cc, X_te)
        cov_rate = float(np.mean([int(y_te_al[i] in np.where(sets[i])[0])
                                  for i in range(len(y_te))]))
        out.append(dict(var=float(var), seed=int(seed), variant=label, method="oneMinusP",
                        allK=float(sets.all(1).mean()), size=float(sets.sum(1).mean()),
                        cov=cov_rate))
    return out


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    var_range = np.linspace(0.3, 2.1, 10)
    seeds = np.random.default_rng(0).permutation(10 * B)[:B]
    t0 = time.time()
    res = Parallel(n_jobs=-1, verbose=5)(
        delayed(run)(var, int(seed)) for var in var_range for seed in seeds)
    rows = [r for sub in res for r in sub]
    json.dump(rows, open(OUT, "w"))
    print(f"runs {len(rows)} in {time.time()-t0:.0f}s -> {OUT}")
