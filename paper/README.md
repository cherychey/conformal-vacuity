# v2.0.1 manuscript and analysis: script-to-result map

This folder contains the manuscript, figures, analysis scripts and cached run tables for
*Saturation-Aware Conformal Clustering: Diagnosing and Avoiding Vacuous Prediction Sets*.

Run every script from this folder (`paper/`) with Python 3.11 and the packages in the
repository root `requirements.txt` (numpy, scipy, scikit-learn, pandas, matplotlib, joblib).

## Dependency

Several scripts import `weighted_conformal_clustering` and read the MNIST embedding from the
upstream repository of Nath, Hur and Allen (2026). That repository has no licence file, so its
code is not copied here. From the repository root run:

```bash
git clone https://github.com/DataSlingers/Weighted_Conformal_Clustering.git paper/wcc_repo
```

The scripts expect that path (`paper/wcc_repo`); the clone supplies both the package and
`Reproducible_Code/Results/MNIST_10D.pkl`.

## Manuscript item to script and cached result

| Manuscript item | Script | Cached result |
|---|---|---|
| Tables 1 and 2 (saturation prevalence and alpha table) | `extend_vacuity.py`, `extend_vacuity2.py`, `agg_vacuity.py` | `vacuity_ext.json`, `vacuity_ext2.json` (base table also `2x2_fixed.json`) |
| Table 3 (gate, fallback) | `gate_v2.py` | `gate_v2.json` |
| Table 3 smoothed-p columns | `major_exp.py` | `major_results.json` |
| Table 4 (controlled exchangeability simulation) | `exact_sim.py` | `exact_sim.json` |
| Table 5 (alpha = 0.05) | `major_exp.py` | `major_results.json` |
| Table 6 (timing) | `timing_kn.py` (mode `timing`) | `timing.json` |
| k_n sweep (results paragraph) | `timing_kn.py` (mode `kn`) | `kn_sweep.json` |
| Table 7 (remedies: GIQ, mixture posterior, rank-penalised, SVM-Platt) | `extend_vacuity.py`, `extend_vacuity2.py` | `vacuity_ext.json`, `vacuity_ext2.json` |
| Estimated-alignment GIQ counts (text) | `giq_est_counts.py` | `giq_est_counts.json` |
| Table 8 (Gaussian-mixture simulation of Hur et al.) | `scc_setting2.py` | `scc_gmm_runs2.json` |
| GaMM simulation paragraph | `scc_extra.py gamm` | `scc_extra_gamm.json` |
| Table 9 (zero mass, mean TV, observed saturation) | `major_exp.py` | `major_results.json` |
| Table 9 Poisson-binomial prediction | `poisson_binomial.py` | `poisson_binomial.json` |
| Table 10 (split-sample/pilot alignment) | `pilot_alignment.py` | `pilot_alignment.json` |
| Figures 1 and 2 | `figures.py` | `figures/fig_alpha.pdf`, `figures/fig_zhist.pdf` (also PNG), from `major_results.json` |
| Randomness of the smoothed p-value sets (paragraph) | `p_rand_var.py` | `p_rand_var.json` |
| Appendix A (weighted conformal clustering) | `wcc_detail.py`, `wcc_detail2.py` | `wcc_detail.json`, `wcc_detail2.json` |
| `digits_gate.py` (LEGACY) | uses the earlier per-run gate, superseded by `gate_v2.py` and `major_exp.py` | `digits_gate.json` kept for provenance only; not used for the v2 tables |

Notes:

- The legacy v1.0.0 copies of the v1 scripts and results live in the repository-level
  `scripts/` and `results/` folders. The files in this `paper/` folder are the v2 working
  copies used for the current manuscript.
- `major_exp.py` is the source for the smoothed-p columns, the alpha = 0.05 table, the
  total-variation/zero-mass numbers, and the data behind both figures.
- `gate_v2.py` computes the base, fallback and per-candidate gate at alpha = 0.10; its
  `gate_v2.json` reproduces the gate/fallback columns of Table 3.
- Runtime is dominated by `wcc_detail.py` and `wcc_detail2.py`, which refit a mixture per
  test point; cached JSON files let every table be checked without rerunning them.
