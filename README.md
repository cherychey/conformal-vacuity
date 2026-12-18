# Saturation-Aware Conformal Clustering: Diagnosing and Avoiding Vacuous Prediction Sets

Code, cached run tables and manuscript for the paper of the same title (version 2.0.1).

## Versions

- **v2.0.1 (current)**: everything in `paper/`: manuscript, figures, analysis scripts, cached run tables, and the script-to-result map in `paper/README.md`.
- **v2.0.0**: archived previous release of the v2 package; v2.0.1 only updates the manuscript version string and tidies the documentation.
- **v1.0.0 (legacy)**: the original submission under the title "Vacuous Prediction Sets in Conformal Clustering: When the Conformity Score Saturates". Its files remain in `scripts/` and `results/` for the historical record and are not used by the v2 tables.

## Repository layout

```
paper/                  v2 manuscript, figures and analysis package
  article-vacuity.tex   manuscript source
  article-vacuity.pdf   compiled manuscript
  README.md             v2 script-to-result map and runtime notes
  figures/              Figures 1 and 2 (PDF and PNG)
  *.py                 v2 analysis scripts
  *.json               cached run tables for the v2 results
scripts/, results/      legacy v1.0.0 scripts and cached results
.data/                  Fashion-MNIST and UCI Image Segmentation raw data
```

## Requirements

```bash
pip install -r requirements.txt
```

## Third-party dependency: weighted_conformal_clustering

The scripts import `weighted_conformal_clustering` and the MNIST embedding from the repository released with Nath, Hur and Allen (2026). That repository has no licence file, so its code is **not** redistributed here. Clone it into `paper/wcc_repo` from the repository root:

```bash
git clone https://github.com/DataSlingers/Weighted_Conformal_Clustering.git paper/wcc_repo
```

On Windows PowerShell:

```powershell
git clone https://github.com/DataSlingers/Weighted_Conformal_Clustering.git paper\wcc_repo
```

The clone provides both `paper/wcc_repo/weighted_conformal_clustering/` and the MNIST embedding `paper/wcc_repo/Reproducible_Code/Results/MNIST_10D.pkl`.

## Quick start

Run the scripts from `paper/`:

```bash
cd paper
python exact_sim.py        # controlled exchangeability simulation, about 15 seconds
python major_exp.py        # main gate/alpha/p-value/TV results
```

See `paper/README.md` for the complete manuscript-item-to-script mapping and which cached JSON file backs each table and figure.

## Data and attribution

- **MNIST**: the ten-dimensional autoencoder embedding `MNIST_10D.pkl` distributed in the upstream repository of Nath, Hur and Allen (2026), obtained by the clone command above. Original MNIST: LeCun, Cortes and Burges.
- **Fashion-MNIST**: Xiao, Rasul and Vollgraf (2017), *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. Files `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz` are included in `.data/fashion/` under the MIT licence of the Fashion-MNIST dataset.
- **UCI Image Segmentation**: University of California, Irvine, Machine Learning Repository, *Image Segmentation* dataset (19 features, 7 classes, 2310 instances), https://archive.ics.uci.edu/dataset/50/image+segmentation. Included in `.data/uci_segment/` under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence, https://creativecommons.org/licenses/by/4.0/. Attribution: UCI Machine Learning Repository.
- **scikit-learn digits**: loaded at run time with `sklearn.datasets.load_digits`; no raw data file is stored here.

## Citation

If you use this code or data, cite the manuscript and the archived release:

> Husty Serviana Husain, Utari Wijayanti and Fitriani Agustina. *Saturation-Aware Conformal Clustering: Diagnosing and Avoiding Vacuous Prediction Sets.* Manuscript, 2026. Code and data: concept DOI [10.5281/zenodo.25047067](https://doi.org/10.5281/zenodo.25047067), version 2.0.1. Version 1.0.0: DOI 10.5281/zenodo.25047068.

## Licence

Code: MIT License, Copyright (c) 2026 Husty Serviana Husain, Utari Wijayanti and Fitriani Agustina. Third-party data retain their own licences as stated above.
