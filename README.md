## Version 2.0.0

Version 2.0.0 adds saturation-aware conformal clustering, the smoothed randomized
p-value comparator, the controlled exchangeability simulation, the exact
Poisson-binomial saturation probability, the split-sample alignment, the k_n sweep
and timing measurements.

- `paper/article-vacuity.pdf` — current manuscript (20 pages)
- `paper/*.py` — v2 analysis scripts
- `paper/*.json` — cached run tables for the v2 tables and figures
- `paper/figures/` — Figures 1–2
- `paper/README.md` — table-to-script map and runtime notes
- `.data/` — Fashion-MNIST and UCI Image Segmentation raw data

Legacy v1 files remain in `scripts/` and `results/`.

Code and data: concept DOI 10.5281/zenodo.25047067 (version 2.0.0).

# Code for "Vacuous Prediction Sets in Conformal Clustering: When the Conformity Score Saturates"

This repository contains the analysis scripts and the cached run tables that produce every
table and every number in the manuscript.

## What is here

```
scripts/     analysis scripts (Python 3.11)
results/     cached run tables (JSON) that the tables are computed from
```

## Requirements

```
pip install -r requirements.txt
```

The scripts import `weighted_conformal_clustering`, the package released with Nath, Hur
and Allen (2026). Clone it and put it on the path:

```
git clone https://github.com/DataSlingers/Weighted_Conformal_Clustering.git
export PYTHONPATH="$PYTHONPATH:$(pwd)/Weighted_Conformal_Clustering"
```

On Windows PowerShell:

```powershell
git clone https://github.com/DataSlingers/Weighted_Conformal_Clustering.git
$env:PYTHONPATH = "$env:PYTHONPATH;$PWD\Weighted_Conformal_Clustering"
```

Data:
- MNIST: the ten-dimensional autoencoder embedding `Reproducible_Code/Results/MNIST_10D.pkl`
  in the repository above. No download needed.
- Fashion-MNIST: downloaded by `torchvision` on first use.

## Which script produces which table

| Script | Produces |
|---|---|
| `extend_vacuity.py`, `extend_vacuity2.py` | main design: saturation rates, all-K, size, coverage (Tables 1–2) |
| `agg_vacuity.py` | aggregates `vacuity_ext.json` into rates with Clopper–Pearson intervals |
| `scc_setting.py`, `scc_setting2.py` | Gaussian-mixture simulation of Hur et al. (Table 4) |
| `scc_extra.py` | GaMM simulation and the p=50 Gaussian setting |
| `giq_est_counts.py` | GIQ saturation counts under the estimated alignment |
| `k_variation.py` | the number of clusters K (zero mass and saturation) |
| `wcc_runs.py`, `wcc_runs2.py` | weighted conformal clustering, run level |
| `wcc_detail.py`, `wcc_detail2.py` | weighted construction, per-candidate-label accounting |

## Order of execution

```
python scripts/extend_vacuity.py
python scripts/extend_vacuity2.py
python scripts/agg_vacuity.py
python scripts/scc_setting2.py
python scripts/scc_extra.py
python scripts/giq_est_counts.py
python scripts/k_variation.py
python scripts/wcc_runs2.py
python scripts/wcc_detail.py
python scripts/wcc_detail2.py --n_cal 4500 --clip 1e-6
```

Total runtime is dominated by the WCC scripts, which refit the mixture once per test point;
on a laptop they take tens of minutes. The `results/` files are the outputs of exactly these
scripts and can be used to recompute the tables without rerunning the experiments.

## Cached results

`results/` contains the JSON tables used in the manuscript. Each row is one run: fold, seed,
calibration size, alignment, score, and the measured quantities (saturation indicator, all-K
fraction, set size, coverage, zero mass). They are included so that every number in the paper
can be checked without a full rerun.

## License

Code: MIT (add the licence file you prefer). Data derived from MNIST and Fashion-MNIST keep
their original licences; the MNIST embedding is redistributed from Nath et al. (2026).

## Citation

If you use this code, cite the manuscript and the archived release:

> [Authors]. Vacuous Prediction Sets in Conformal Clustering: When the Conformity Score
> Saturates. Manuscript, 2026. Code and data: DOI [to be inserted]
