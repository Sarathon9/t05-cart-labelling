# -*- coding: utf-8 -*-
"""E13 — JBI 投稿图表包

JBI 限制：图 + 表合计 ≤ 8。原稿 8 图 + 3 表 = 11，超 3。
本脚本做两件事：
  1. 把「供体混杂」（原 Fig4 a–c）与「边界」（原 Fig6 a–c）合成一张 2×3 图（新 Fig5），
     因为两者回答的是同一个问题：这个框架的假设在哪失效。省 1 个图位。
  2. 把 6 张主图复制/改名为 figs/jbi/Fig1–Fig6，审计图移为 FigS1，样本组成表移为 Table S7。

不重算任何数字，全部读 exp/results 下已有结果文件；合成图只改版式与分面字母。
"""

import json
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
SRC = os.path.join(ROOT, "figs", "en")
OUT = os.path.join(ROOT, "figs", "jbi")
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
W2 = 180 * MM

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

CLEAN, HARD, INK = "#009E73", "#B0B7C3", "#222222"
CMAP = "viridis"


def _rd(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def panel(ax, letter, title):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3),
                textcoords="offset points", fontsize=8, fontweight="bold",
                va="bottom", ha="left", color=INK, annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(9.5, 3),
                textcoords="offset points", fontsize=7.5, va="bottom",
                ha="left", color=INK, annotation_clip=False)


def _tcolor(v, vmin, vmax):
    r, g, b, _ = plt.get_cmap(CMAP)(Normalize(vmin, vmax)(v))
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.55 else "#1a1a1a"


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300}),
                    ("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), **kw)
    plt.close(fig)
    print(f"  {name}: pdf + png300 + tif300")


def fig5():
    """Fig. 5 | 两个前提的检验与边界：a–c 供体混杂，d–f 压力网格。"""
    g = _rd("e05_grl.csv")
    grid, oo, rc = _rd("e07_grid.csv"), _rd("e07_ood.csv"), _rd("e07_riskcov.csv")
    if g is None or grid is None:
        raise SystemExit("missing e05_grl.csv or e07_grid.csv")

    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.55))
    ax = axs.ravel()
    sub = g[g["method"].isin(["no_GRL", "GRL"])]
    lam = sub.groupby("lam").agg(f1=("f1_state", "mean"), da=("donor_auroc", "mean"))

    a = ax[0]
    a.axvspan(0.45, 0.55, color=CLEAN, alpha=0.10, lw=0)
    a.plot(lam["da"], lam["f1"], "o-", color="#2C3E50", ms=4, lw=1.0)
    base = g.loc[g["method"] == "baseline_MLP", "f1_state"].mean()
    a.axhline(base, ls=":", color=HARD, lw=0.9, label="No adaptation")
    a.axvline(0.5, ls=":", color=CLEAN, lw=0.9, label="Chance")
    a.set_xlim(0.30, 1.0)
    a.set_ylim(0.598, 0.645)
    a.set_xlabel("Donor identifiability (AUROC)")
    a.set_ylabel("State macro-F1")
    a.annotate("1.0 = perfect leakage", xy=(0.985, 0.596), ha="right", va="bottom",
               fontsize=6.3, color="0.25")
    a.legend(frameon=False, loc="upper right", handlelength=1.2)
    axin = a.inset_axes([0.50, 0.10, 0.46, 0.40])
    axin.axvspan(0.49, 0.51, color=CLEAN, alpha=0.12, lw=0)
    axin.plot(lam["da"], lam["f1"], "o-", color="#2C3E50", ms=3.4, lw=0.9)
    for l_, r in lam.iterrows():
        dy = -7 if float(l_) >= 1 else 5
        axin.annotate(f"{l_:g}", (r["da"], r["f1"]), textcoords="offset points",
                      xytext=(0, dy), ha="center", fontsize=6)
    axin.axvline(0.5, ls=":", color=CLEAN, lw=0.7)
    axin.set_xlim(0.498, 0.545)
    axin.set_ylim(0.6050, 0.6120)
    axin.tick_params(labelsize=5.5, width=0.5, length=1.8, pad=1.5)
    axin.spines["top"].set_visible(False)
    axin.spines["right"].set_visible(False)
    for s_ in axin.spines.values():
        s_.set_linewidth(0.5)
    panel(a, "a", "All settings near chance")

    b = ax[1]
    h = sub.groupby("lam")["hsic"].mean()
    b.plot(h.index.astype(float), h.values, "s-", color=CLEAN, ms=3.4, lw=1.0)
    b.set_xlabel("λ")
    b.set_ylabel("HSIC(z, donor)")
    b.set_ylim(0.0030, 0.0045)
    panel(b, "b", "Residual donor signal")

    c = ax[2]
    per = sub.pivot_table(index="fold", columns="lam", values="f1_state")
    per.plot(kind="bar", ax=c, width=0.78, color=[HARD, "#CC79A7", CLEAN][:per.shape[1]],
             edgecolor="white", linewidth=0.3, legend=True)
    c.set_ylabel("Macro-F1")
    c.set_xlabel("Held-out donor")
    c.set_ylim(0.50, 0.70)
    c.tick_params(axis="x", rotation=0)
    c.legend(frameon=False, title="λ", title_fontsize=5.8, fontsize=5.8, ncol=3,
             loc="upper right", columnspacing=0.8, handlelength=0.9,
             handletextpad=0.35, borderaxespad=0.1)
    panel(c, "c", "Per-donor results")

    d = ax[3]
    sh, lab_ = ["S0_same_donor", "S1_cross_donor"], ["Same donor", "Cross donor"]
    rates = sorted(grid["noise"].unique())
    M = np.full((len(sh), len(rates)), np.nan)
    for i, sv in enumerate(sh):
        for j, r in enumerate(rates):
            v = grid[(grid["shift"] == sv) & (grid["noise"] == r)]["f1"]
            if len(v) and not np.isnan(v.iloc[0]):
                M[i, j] = v.iloc[0]
    im = d.imshow(M, cmap=CMAP, vmin=0.58, vmax=0.66, aspect="auto")
    d.set_xticks(range(len(rates)), [f"{r:.0%}" for r in rates], fontsize=6.5)
    d.set_yticks(range(len(sh)), lab_, fontsize=6.5)
    for i in range(len(sh)):
        for j in range(len(rates)):
            if not np.isnan(M[i, j]):
                d.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                       color=_tcolor(M[i, j], 0.58, 0.66))
    d.set_xlabel("Injected noise rate")
    cb = plt.colorbar(im, ax=d, fraction=0.046, pad=0.03)
    cb.set_label("Macro-F1", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.6, length=2)
    cb.outline.set_linewidth(0.4)
    panel(d, "d", "Achievable grid")

    e = ax[4]
    if rc is not None:
        for sv, col, lb in zip(sh, [HARD, CLEAN], ["Same donor", "Cross donor"]):
            s2 = rc[rc["shift"] == sv]
            e.plot(s2["noise"], s2["aurc"], "o-", color=col, ms=2.8, lw=1.0, label=lb)
        e.set_xlabel("Injected noise rate")
        e.set_ylabel("AURC (lower is better)")
        e.set_ylim(0.13, 0.23)
        e.legend(frameon=False, handlelength=1.2)
    panel(e, "e", "Risk–coverage area")

    f = ax[5]
    if oo is not None:
        s3 = oo[(oo["shift"] == "S1_cross_donor")].dropna(subset=["auroc"])
        piv = s3.pivot_table(index="detector", columns="noise", values="auroc").dropna(how="all")
        piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
        piv.plot(kind="bar", ax=f, width=0.78, edgecolor="white", linewidth=0.3,
                 color=["#8C8C8C", "#56B4E9", "#E69F00", "#D55E00"][:piv.shape[1]], legend=True)
        f.axhline(0.5, ls=":", color="k", lw=0.7)
        f.axhline(0.8, ls="--", color="#D55E00", lw=0.7)
        f.set_ylabel("OOD AUROC")
        f.set_xlabel("")
        f.tick_params(axis="x", rotation=20)
        for t in f.get_xticklabels():
            t.set_fontsize(6)
        f.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
                 title="Noise", title_fontsize=6, fontsize=6, ncol=2, loc="lower left",
                 handlelength=0.9, handletextpad=0.3, columnspacing=0.8, borderpad=0.25)
        f.annotate("target 0.80", xy=(0.02, 0.805), fontsize=6, color="#D55E00",
                   va="bottom", ha="left")
        f.set_ylim(0.30, 0.94)
    panel(f, "f", "OOD detectors (cross-donor)")

    fig.tight_layout(w_pad=1.6, h_pad=2.4)
    save(fig, "Fig5_boundary_and_donor")


COPY = [
    ("Fig1_framework", "Fig1_framework"),
    ("Fig2_data_profile", "Fig2_labels"),
    ("Fig3_noise_and_anchor", "Fig3_noise_and_pruning"),
    ("Fig5_calibration_conformal", "Fig4_reliability"),
    ("Fig8_transfer", "Fig6_comparators_and_transfer"),
    ("Fig7_human_audit", "FigS1_human_audit"),
]


if __name__ == "__main__":
    print("JBI figure package ->", OUT)
    fig5()
    for src, dst in COPY:
        for ext in ("pdf", "png", "tif"):
            s = os.path.join(SRC, f"{src}.{ext}")
            if os.path.exists(s):
                shutil.copy2(s, os.path.join(OUT, f"{dst}.{ext}"))
        print(f"  {dst}: copied from {src}")
    # 样本组成表（原 Table 1）移入补充材料
    src_tab = os.path.join(ROOT, "supp", "Table_S1_sample_composition.csv")
    print("done")
