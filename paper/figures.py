"""Generate Figures 1 and 2 of the v2 manuscript from major_results.json.

Run from paper/:  python figures.py
Outputs: figures/fig_alpha.pdf, figures/fig_alpha.png,
         figures/fig_zhist.pdf, figures/fig_zhist.png
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
OUT = os.path.join(PAPER, "figures")
os.makedirs(OUT, exist_ok=True)

d = pd.DataFrame(json.load(open(os.path.join(PAPER, "major_results.json"))))

# Figure 1: saturation rate vs alpha, estimated alignment, n_cal = 500
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for ds, color in (("mnist", "tab:blue"), ("fashion", "tab:orange")):
    g = d[(d.dataset == ds) & (d.n_cal == 500) & (d.alignment == "est")]
    al = sorted(g.alpha.unique())
    rate = [g[g.alpha == a]["base"].apply(lambda x: x["sat"]).mean() for a in al]
    grate = [g[g.alpha == a]["gate"].apply(lambda x: x["sat"]).mean() for a in al]
    ax.plot(al, rate, marker="o", label=f"base, {ds}")
    ax.plot(al, grate, marker="s", linestyle="--", label=f"gate, {ds}")
ax.set_xlabel(r"nominal level $\alpha$")
ax.set_ylabel("saturation rate (fraction of runs)")
ax.set_xticks(sorted(d.alpha.unique()))
ax.set_ylim(-0.05, 1.05)
ax.grid(alpha=.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_alpha.pdf"))
fig.savefig(os.path.join(OUT, "fig_alpha.png"), dpi=150)
plt.close(fig)

# Figure 2: histogram of z_n per run, n_cal=500, both alignments
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=False)
for ax, ds in zip(axes, ("mnist", "fashion")):
    g = d[(d.dataset == ds) & (d.n_cal == 500)]
    z = g.z.values
    ax.hist(z, bins=18, color="tab:gray", edgecolor="white")
    ax.axvline(0.10, color="tab:red", linestyle="--",
               label=r"threshold $(n-k+1)/n=0.10$")
    ax.set_title(ds)
    ax.set_xlabel(r"$z_n$ (zero mass per run)")
    ax.set_ylabel("runs")
    ax.legend(fontsize=7)
    ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_zhist.pdf"))
fig.savefig(os.path.join(OUT, "fig_zhist.png"), dpi=150)
plt.close(fig)
print("Figures written to", OUT)
