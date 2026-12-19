"""Appendix D: Case-study figures (Motya walkthrough & context; Trypillia counterfactual & ancestry). Plot-only."""
from __future__ import annotations

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from gpbayes.config import GP_FEATS, GRID, QS
from gpbayes.paths import CASE_STUDIES_DIR, FIGS_DIR, RESULTS_DIR
from gpbayes.plotting import CAT, GRID_COLOR, INK, INK2, SEQ, SURF, apply_style


def plot_motya_walkthrough() -> None:
    with open(CASE_STUDIES_DIR / "walk_cache.pkl", "rb") as fh:
        c = pickle.load(fh)
    with open(CASE_STUDIES_DIR / "walk_motya.pkl", "rb") as fh:
        m = pickle.load(fh)

    te, tr = c["te"], c["tr"]
    i = te.index[te.gid == "I22232.AG"][0]
    true = m["date"]
    GREEN, GOLD, PINK, GREY = CAT[2], CAT[3], CAT[4], "#a3a29c"
    norm = lambda p: p / p.sum()
    lik = norm(np.exp(c["ll"][i] - c["ll"][i].max()))
    prior = norm(np.exp(c["lp"][i]))
    pf, ps = c["Pf"][i], c["Ps"][i]
    cdf = np.cumsum(ps)
    lo, hi = (GRID[np.argmax(cdf >= q)] for q in (0.05, 0.95))

    km = 6371.0 * np.radians(np.hypot(tr.lat - m["lat"], (tr.lon - m["lon"]) * np.cos(np.radians(m["lat"]))))
    near = tr.date[km < 300].values

    fig = plt.figure(figsize=(7.2, 2.7))
    L, W, GAP, B, H = 0.065, 0.19, 0.055, 0.2, 0.62
    ax_pc = [fig.add_axes([L, B + H / 2 + 0.03, W, H / 2 - 0.03]), fig.add_axes([L, B, W, H / 2 - 0.03])]
    ax = [fig.add_axes([L + k * (W + GAP), B, W, H]) for k in (1, 2, 3)]

    def style(a, xlabels=True):
        a.set_xlim(10_000, 0)
        a.set_xticks([10_000, 7500, 5000, 2500, 0])
        a.grid(False)
        a.set_yticks([])
        a.set_xticklabels(["10k", "", "5k", "", "0"] if xlabels else [], fontsize=7)
        if xlabels:
            a.set_xlabel("date (years BP)", fontsize=7.5)

    for a, k, name in zip(ax_pc, (0, 2), ("PC1", "PC3")):
        mu, sd = m["mu"][:, k], m["sd"][:, k]
        a.fill_between(GRID, mu - 2 * sd, mu + 2 * sd, color=GREEN, alpha=0.2, linewidth=0)
        a.plot(GRID, mu, color=GREEN, lw=1.5)
        a.axhline(m["y"][k], color=INK, lw=0.9, ls="--")
        a.set_ylabel(name, fontsize=7.5, rotation=0, labelpad=12, va="center")
        style(a, xlabels=(k == 2))
    ax_pc[0].set_title("a  Expected ancestry\n    at Motya over time", fontsize=8, loc="left")
    ax_pc[0].text(9800, m["y"][0], "this genome", fontsize=6.3, va="bottom", color=INK)

    ax[0].fill_between(GRID, 0, lik, color=GOLD, alpha=0.3, linewidth=0)
    ax[0].plot(GRID, lik, color=GOLD, lw=1.5)
    ax[0].set_title("b  How well each date\n    fits its PC1–5", fontsize=8, loc="left")
    style(ax[0])
    ax[0].set_ylim(bottom=0)

    ax[1].fill_between(GRID, 0, prior, color=GREY, alpha=0.25, linewidth=0)
    ax[1].plot(GRID, prior, color=INK2, lw=1.5)
    ax[1].plot(near, np.full(len(near), -prior.max() * 0.06), "|", color=INK2, ms=6, mew=0.8, clip_on=False)
    ax[1].text(9800, prior.max() * 0.92, f"{len(near)} dated samples\nwithin 300 km", fontsize=6.3, va="top", color=INK2)
    ax[1].set_title("c  × What dates are\n    common near Motya", fontsize=8, loc="left")
    style(ax[1])
    ax[1].set_ylim(bottom=0)

    ax[2].plot(GRID, pf, color=GREY, lw=1.2, ls=":", label="flat prior")
    msk = (GRID >= lo) & (GRID <= hi)
    ax[2].fill_between(GRID[msk], 0, ps[msk], color=PINK, alpha=0.3, linewidth=0)
    ax[2].plot(GRID, ps, color=PINK, lw=1.6, label="spatial prior")
    ax[2].axvline(true, color=INK, lw=1)
    ax[2].text(true - 180, ps.max() * 1.0, f"¹⁴C\n{true:,.0f}", fontsize=6.3, va="top", ha="left")
    ax[2].legend(fontsize=6.3, loc="upper left", handlelength=1.4)
    ax[2].set_title("d  = Posterior,\n    with true date", fontsize=8, loc="left")
    style(ax[2])
    ax[2].set_ylim(0, ps.max() * 1.08)

    fig.savefig(FIGS_DIR / "fig12_motya_walkthrough.png", dpi=220)
    plt.close(fig)


def plot_trypillia() -> None:
    with open(CASE_STUDIES_DIR / "tryp.pkl", "rb") as fh:
        c = pickle.load(fh)
    oof = pd.read_parquet(RESULTS_DIR / "oof_predictions.parquet")
    tps = float(oof.loc[oof.gid == "VERT031.SG", "TPS-like: ancestry props (RF)"].iloc[0])
    r, sites = c["row"], c["sites"]
    PINK, GREY = CAT[4], "#a3a29c"

    sd = sites[GP_FEATS].std().values
    sites = sites.assign(g=np.sqrt((((sites[GP_FEATS].values - r[GP_FEATS].values.astype(float)) / sd) ** 2).sum(1)))
    look = sites.nsmallest(20, "g")

    fig = plt.figure(figsize=(7.0, 2.9))
    axA = fig.add_axes([0.02, 0.2, 0.44, 0.64])
    axC = fig.add_axes([0.56, 0.17, 0.41, 0.67])

    axA.scatter(sites.lon, sites.lat, s=2, color="#d9d8d3", linewidth=0)
    sc = axA.scatter(look.lon, look.lat, c=look.date, cmap=SEQ, vmin=1000, vmax=7000, s=22,
                     edgecolor=INK2, linewidth=0.4, zorder=3)
    axA.scatter(r.lon, r.lat, marker="*", s=190, color=PINK, edgecolor=INK, linewidth=0.7, zorder=5)
    axA.annotate("Verteba Cave", (r.lon, r.lat), xytext=(4, 9), textcoords="offset points", fontsize=6.8, fontweight="bold")
    axA.annotate("older lookalikes\nnearby", (28.0, 44.4), xytext=(38, 38.5), textcoords="data", fontsize=6.3,
                 ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axA.annotate("younger lookalikes\nin Italy", (12.0, 39.5), xytext=(2, 33), textcoords="data", fontsize=6.3,
                 ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axA.set(xlim=(-12, 50), ylim=(28, 62))
    axA.set_aspect(1.3)
    axA.set_xticks([])
    axA.set_yticks([])
    for sp in axA.spines.values():
        sp.set_visible(False)
    axA.grid(False)
    cax = fig.add_axes([0.08, 0.13, 0.3, 0.025])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6)
    cb.set_label("date of the 20 closest genomes (BP)", fontsize=6.5)
    axA.set_title("a  Where are the 20 most similar genomes?", fontsize=8.5, loc="left")

    for n, col, ls, lab in [("Verteba Cave", PINK, "-", "found in Ukraine"), ("Sicily", GREY, "--", "if found in Sicily")]:
        q = c["post_by_place"][n]
        if n == "Verteba Cave":
            axC.fill_between(GRID, 0, q, color=col, alpha=0.25, linewidth=0)
        axC.plot(GRID, q, color=col, lw=1.6, ls=ls, label=lab)
    top = c["post_by_place"]["Verteba Cave"].max()
    axC.axvline(r.date, color=INK, lw=1)
    axC.text(r.date + 120, top * 0.75, f"¹⁴C date\n{r.date:,.0f} BP", fontsize=6.5, va="top", ha="right")
    axC.plot([tps], [top * 0.04], marker="v", color=CAT[1], ms=6, clip_on=False, zorder=5)
    axC.annotate(f"ancestry-only\nmodel: {tps:,.0f}", (tps, top * 0.06), xytext=(tps - 300, top * 0.42), fontsize=6.3,
                 ha="left", color=CAT[1], arrowprops=dict(arrowstyle="-", color=CAT[1], lw=0.6))
    axC.set_xlim(10_000, 0)
    axC.set_xticks([10_000, 5000, 0])
    axC.set_xticklabels(["10k", "5k", "0"])
    axC.set_ylim(0, top * 1.1)
    axC.set_yticks([])
    axC.grid(False)
    axC.tick_params(labelsize=7)
    axC.set_xlabel("date (years BP)", fontsize=7.5)
    axC.legend(fontsize=6.8, loc="upper right", handlelength=1.8)
    axC.set_title("b  Same genome, different place,\n    different date", fontsize=8.5, loc="left")

    fig.savefig(FIGS_DIR / "fig0_trypillia.png", dpi=220)
    plt.close(fig)


def plot_trypillia_ancestry() -> None:
    with open(CASE_STUDIES_DIR / "tryp.pkl", "rb") as fh:
        c = pickle.load(fh)
    r, s = c["row"], c["sites"]
    sd = s[GP_FEATS].std().values
    s = s.assign(
        g=np.sqrt((((s[GP_FEATS].values - r[GP_FEATS].values.astype(float)) / sd) ** 2).sum(1)),
        km=6371.0 * np.radians(np.hypot(s.lat - r.lat, (s.lon - r.lon) * np.cos(np.radians(r.lat)))),
    )
    look = s.nsmallest(20, "g")
    groups = [
        ("This genome", [r]),
        ("Similar, nearby", [x for _, x in look[look.km < 1000].nsmallest(5, "g").iterrows()]),
        ("Similar, in Italy (younger)", [x for _, x in look[(look.km > 1000) & look.group.str.startswith("Italy")].nsmallest(5, "g").iterrows()]),
        ("Nearby, same era but NOT similar", [x for _, x in s[(s.km < 400) & s.date.between(5300, 6000)].nlargest(3, "g").iterrows()]),
    ]
    cols = [CAT[0], CAT[2], CAT[1], CAT[6]]
    names = ["WHG", "Anatolia N", "Steppe", "Iran N"]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    y, yt, yl, bold = 0.0, [], [], []
    for g, rows in groups:
        yt.append(-y); yl.append(g); bold.append(True); y += 0.9
        for x in rows:
            left = 0.0
            for q, col in zip(QS, cols):
                ax.barh(-y, x[q], left=left, color=col, height=0.8, edgecolor=SURF, linewidth=0.4)
                left += x[q]
            lab = "VERT031, Verteba Cave · 5,646 BP" if g == "This genome" else f"{x.group.replace('_', ' ')[:30]} · {x.date:,.0f} BP"
            yt.append(-y); yl.append(lab); bold.append(False); y += 1.0
        y += 0.4
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.3)
    for t, b in zip(ax.get_yticklabels(), bold):
        if b:
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_ylim(-y + 0.7, 0.6)
    ax.set_xlabel("ancestry proportion (supervised NNLS)", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(handles=[Patch(color=c_, label=n) for c_, n in zip(cols, names)], fontsize=6.5, ncol=4,
              loc="lower center", bbox_to_anchor=(0.3, 1.0), handlelength=1)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig15_trypillia_ancestry.png", dpi=200)
    plt.close(fig)


def plot_motya_context() -> None:
    d = pd.read_parquet(CASE_STUDIES_DIR / "motya_ctx.parquet")
    me = d[d.gid == "I22232.AG"].iloc[0]
    K = int(me.fold)
    tr = d[d.fold != K]
    near = tr[tr.km < 600]

    fig = plt.figure(figsize=(7.2, 3.3))
    axA = fig.add_axes([0.07, 0.15, 0.33, 0.72])
    axC = fig.add_axes([0.41, 0.15, 0.012, 0.72])
    axB = fig.add_axes([0.66, 0.15, 0.32, 0.72])

    sc = axA.scatter(near.PC1, near.PC3, c=near.date, cmap=SEQ, vmin=0, vmax=8000, s=14, edgecolor="white", linewidth=0.3)
    axA.scatter(me.PC1, me.PC3, marker="*", s=200, color=CAT[4], edgecolor=INK, linewidth=0.7, zorder=5)
    axA.annotate("this genome\n(2,403 BP)", (me.PC1, me.PC3), xytext=(14, -26), textcoords="offset points",
                 fontsize=6.8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    for lab, sel in [
        ("Iron Age Sicily\n(mostly Punic)", near.date.between(2000, 2800) & (near.km < 150)),
        ("Neolithic Sardinia", near.group.str.contains("Sardinia_N|Sardinia_C")),
    ]:
        s = near[sel]
        off = (-48, 30) if "Iron" in lab else (-50, -22)
        axA.annotate(
            lab, (s.PC1.median(), s.PC3.median()), xytext=off, textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6),
            fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec=GRID_COLOR, alpha=0.85),
        )
    cb = fig.colorbar(sc, cax=axC)
    cb.set_label("date (BP)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    axA.set(xlabel="PC1", ylabel="PC3", xlim=(-15, 60), ylim=(-50, 25))
    axA.tick_params(labelsize=7)
    axA.set_title("a  Training genomes within 600 km", fontsize=8.5, loc="left")

    rows = [("This genome", me, "")]
    for _, r in tr.nsmallest(4, "km").iterrows():
        rows.append(("Nearest by distance", r, f"{r.date:,.0f} BP · {r.km:.0f} km"))
    for _, r in tr.nsmallest(4, "gdist").iterrows():
        rows.append(("Nearest by genetics", r, f"{r.date:,.0f} BP · {r.km:.0f} km"))
    for _, r in near[near.date.between(4800, 6400)].nsmallest(4, "gdist").iterrows():
        rows.append(("Nearest at 4.8–6.4k BP", r, f"{r.date:,.0f} BP · {r.km:.0f} km"))

    cols = [CAT[0], CAT[2], CAT[1], CAT[6]]
    names = ["WHG", "Anatolia N", "Steppe", "Iran N"]
    y, ypos, ylab, bold, prev = 0.0, [], [], [], None
    for grp, r, lab in rows:
        if grp != prev:
            if prev is not None:
                y += 0.4
            ypos.append(-y); ylab.append(grp); bold.append(True); y += 0.9; prev = grp
        left = 0.0
        for q, c in zip(QS, cols):
            axB.barh(-y, r[q], left=left, color=c, height=0.8, edgecolor=SURF, linewidth=0.4)
            left += r[q]
        ypos.append(-y); ylab.append(lab or "I22232, Motya"); bold.append(False); y += 1.0
    axB.set_yticks(ypos)
    axB.set_yticklabels(ylab, fontsize=6.5)
    for t, b in zip(axB.get_yticklabels(), bold):
        if b:
            t.set_fontweight("bold")
            t.set_color(INK)
    axB.tick_params(axis="y", length=0)
    axB.set_xlim(0, 1)
    axB.set_xticks([0, 0.5, 1])
    axB.tick_params(axis="x", labelsize=7)
    axB.grid(False)
    axB.set_xlabel("ancestry proportion (supervised NNLS)", fontsize=7.5)
    axB.set_ylim(-y + 0.3, 0.6)
    axB.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], fontsize=6.3, ncol=4,
               loc="upper center", bbox_to_anchor=(0.4, 1.12), handlelength=1, columnspacing=0.8)
    axB.set_title("b  Ancestry of its neighbours", fontsize=8.5, loc="left", pad=18, x=-0.55)

    fig.savefig(FIGS_DIR / "fig13_motya_context.png", dpi=220)
    plt.close(fig)


def main() -> None:
    apply_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    plot_motya_walkthrough()
    plot_trypillia()
    plot_trypillia_ancestry()
    plot_motya_context()


if __name__ == "__main__":
    main()
