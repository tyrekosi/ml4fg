"""Where the training data is thin, and what relaxing the SNP threshold would add there. Analysis only.

    python studies/data_expansion/gaps.py        (after scenarios.py)

Left: radiocarbon-dated training genomes per region and millennium (the report's set), with the number the
HO panel at >= 10k SNPs would add. Right: the GP field's mean predictive SD over the same cells (fold fit on
all dated genomes), which is where new genomes would sharpen the field most.

Writes results/studies/data_expansion/gaps.csv and figures/out/data_gaps.pdf/.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenarios import OUT, cascade, load, region  # noqa: E402
from gpbayes.paths import ANNO_PATH, FIGS_DIR, RESULTS_DIR  # noqa: E402
from gpbayes.plotting import INK2, apply_style  # noqa: E402

REGIONS = ["W Europe / British Isles", "N Europe / Baltic", "Central Europe", "Mediterranean (It, Balkans)",
           "N Africa / Iberia S", "Anatolia / Levant", "Steppe / E Europe", "Caucasus / Iran / Central Asia"]


def main() -> None:
    apply_style()
    ho = load(ANNO_PATH)
    base, more = cascade(ho), cascade(ho, min_snps=10_000)
    new = more[~more.gid.isin(base.gid)]
    def tab(x):
        x = x.assign(r=[region(a, b) for a, b in zip(x.lat, x.lon)], k=np.minimum(9, (x.date // 1000).astype(int)))
        return x.groupby(["r", "k"]).size().unstack(fill_value=0).reindex(index=REGIONS, columns=range(10), fill_value=0)
    n, add = tab(base), tab(new)

    z = np.load(RESULTS_DIR / "web" / "field_fold5.npz", allow_pickle=True)
    sd = z["sd"].mean(-1)                                  # lat x lon x t, mean over PCs
    LA, LO = np.meshgrid(z["lat"], z["lon"], indexing="ij")
    sites = base[["lat", "lon"]].to_numpy()
    near = np.zeros(LA.shape, bool)                        # cells within ~250 km of a findspot
    for la, lo in sites:
        near |= (np.abs(LA - la) < 2.25) & (np.abs(LO - lo) < 2.25 / max(0.3, np.cos(np.radians(la))))
    reg = np.array([[region(a, b) for b in z["lon"]] for a in z["lat"]])
    S = pd.DataFrame(np.nan, index=REGIONS, columns=range(10))
    for r in REGIONS:
        m = near & (reg == r)
        for k in range(10):
            ti = (z["t"] >= 1000 * k) & (z["t"] < 1000 * (k + 1))
            if m.any():
                S.loc[r, k] = sd[m][:, ti].mean()

    for t in (n, add, S):
        t.index.name, t.columns.name = "region", "millennium_kyr_bp"
    long = pd.concat([n.stack().rename("n"), add.stack().rename("added_10k"), S.stack(future_stack=True).rename("field_sd")], axis=1)
    long.to_csv(OUT / "gaps.csv")
    print(long.sort_values("field_sd", ascending=False).head(15).to_string())

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw=dict(wspace=0.32))
    for j, (ax, M, cmap, lab) in enumerate(((axs[0], np.log10(n.to_numpy() + 1), "Blues", "dated genomes (log scale)"),
                                            (axs[1], S.to_numpy(), "Oranges", "mean predictive SD (PC units)"))):
        im = ax.imshow(M, cmap=cmap, aspect="auto")
        ax.set_xticks(range(10), [f"{k}–{k + 1}" for k in range(10)], fontsize=6)
        ax.set_xlabel("thousand years BP", fontsize=7)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=6); cb.set_label(lab, fontsize=6.5)
        if j == 0:
            cb.set_ticks([0, 1, 2, np.log10(301)]); cb.set_ticklabels(["0", "9", "99", "300"])
    axs[0].set_yticks(range(len(REGIONS)), REGIONS, fontsize=6.5); axs[1].set_yticks([])
    for i in range(len(REGIONS)):
        for k in range(10):
            c, a = n.iat[i, k], add.iat[i, k]
            axs[0].text(k, i, f"{c}" + (f"\n+{a}" if a else ""), ha="center", va="center", fontsize=4.6,
                        color="white" if c > 60 else INK2, linespacing=0.9)
    axs[0].set_title("Training genomes (+ added at ≥10k SNPs)", fontsize=7.5)
    axs[1].set_title("Where the field is least certain", fontsize=7.5)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGS_DIR / f"data_gaps.{ext}", bbox_inches="tight", dpi=200)
    print("wrote", FIGS_DIR / "data_gaps.png")


if __name__ == "__main__":
    main()
