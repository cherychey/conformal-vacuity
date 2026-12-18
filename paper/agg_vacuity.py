import os
"""Aggregate vacuity_ext.json: rates, Clopper-Pearson CIs, run-level structure."""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "paper", "vacuity_ext.json")
BASE = os.path.join(ROOT, "paper", "2x2_fixed.json")
OUT = os.path.join(ROOT, "paper", "vacuity_ext_summary.json")

N_RUNS = 30


def cp(k, n=N_RUNS, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


EXT_METHODS = {
    "knn_base_ref_raw": "1-pi, kNN, reference, raw",
    "knn_base_ref_smooth": "1-pi, kNN, reference, smoothed",
    "knn_base_hard_raw": "1-pi, kNN, estimated, raw",
    "knn_base_hard_smooth": "1-pi, kNN, estimated, smoothed",
    "knn_giq": "GIQ, kNN, reference",
    "svc_oneMinusP": "1-pi, SVC-Platt, reference",
    "svc_giq": "GIQ, SVC-Platt, reference",
    "lr_oneMinusP": "1-pi, logistic, reference",
    "lr_giq": "GIQ, logistic, reference",
    "gmm_oneMinusP": "1-pi, GMM posterior, reference",
    "gmm_giq": "GIQ, GMM posterior, reference",
}


def main():
    rows = json.load(open(EXT))
    df = pd.DataFrame(rows)
    df = df[df["method"].isin(EXT_METHODS)]
    print("rows:", len(df), "| datasets:", sorted(df.dataset.unique()))

    # --- 1. base cells reproduce the archived table? ---
    arch = pd.DataFrame(json.load(open(BASE)))
    arch = arch[arch["cell"].isin(["ref_raw", "ref_smooth", "hard_raw", "hard_smooth"])]
    a = arch.groupby(["dataset", "n_cal", "cell"])[["allK", "size"]].mean()
    b = (df[df.method.str.startswith("knn_base_")]
         .assign(cell=lambda d: d.method.str.replace("knn_base_", "", regex=False))
         .groupby(["dataset", "n_cal", "cell"])[["allK", "size"]].mean())
    j = a.join(b, lsuffix="_arch", rsuffix="_new", how="inner")
    j["d_allK"] = (j["allK_arch"] - j["allK_new"]).abs()
    j["d_size"] = (j["size_arch"] - j["size_new"]).abs()
    print("\n=== base reproduction (archived vs new) ===")
    print(j.round(6).to_string())
    print("max |d allK| =", round(j["d_allK"].max(), 8),
          "| max |d size| =", round(j["d_size"].max(), 6))

    # --- 2. per-method summary ---
    out = {}
    print("\n=== summary ===")
    for meth, label in EXT_METHODS.items():
        sub = df[df.method == meth]
        for (ds, ncal), g in sub.groupby(["dataset", "n_cal"]):
            allk = g["allK"].to_numpy()
            k_vac = int((allk >= 1 - 1e-9).sum())
            lo, hi = cp(k_vac)
            key = f"{meth}|{ds}|{ncal}"
            out[key] = dict(
                label=label, dataset=ds, n_cal=int(ncal),
                mean_allK=float(allk.mean()),
                rate=k_vac / N_RUNS, k=k_vac, n=N_RUNS, ci_lo=lo, ci_hi=hi,
                size_mean=float(g["size"].mean()),
                size_nonvac=(float(g.loc[allk < 1 - 1e-9, "size"].mean())
                             if (allk < 1 - 1e-9).any() else None),
                cov=float(g["cov"].mean()),
                zero=float(g["zero"].mean()),
            )
            print(f"{label:34s} {ds:8s} n={int(ncal):5d} | "
                  f"rate={k_vac}/30={k_vac/N_RUNS:.3f} [{lo:.3f},{hi:.3f}] "
                  f"meanAllK={allk.mean():.3f} size={g['size'].mean():5.2f} "
                  f"sizeNonVac={out[key]['size_nonvac'] if out[key]['size_nonvac'] is None else round(out[key]['size_nonvac'],2)} "
                  f"cov={g['cov'].mean():.3f} zero={g['zero'].mean():.3f}")

    # --- 3. run-level structure of base cells ---
    print("\n=== per-run allK values, base cells (should be 0/1) ===")
    for meth in ("knn_base_ref_raw", "knn_base_hard_raw"):
        for (ds, ncal), g in df[df.method == meth].groupby(["dataset", "n_cal"]):
            vals = np.unique(np.round(g["allK"].to_numpy(), 6))
            print(f"  {meth:22s} {ds:8s} n={ncal:5d} unique allK: {vals}")

    json.dump(out, open(OUT, "w"), indent=1)
    print("\nwritten:", OUT)


if __name__ == "__main__":
    main()
