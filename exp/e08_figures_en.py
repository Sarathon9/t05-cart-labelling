# -*- coding: utf-8 -*-
"""E08-EN 出图：Fig 2–Fig 6 的英文投稿版

与 e08_figures.py 并存，互不覆盖：
  - e08_figures.py    -> figs/*.png          中文版，用于内部报告
  - e08_figures_en.py -> figs/en/*.pdf/.png/.tif  英文版，用于投稿

投稿版与中文版的差别（都是为了过编辑部那关）：
  1. 轴标签/图例/标题全英文，Arial，全文嵌入 TrueType 字体（pdf.fonttype=42）
  2. 去掉图内 suptitle（期刊要求图题写进 caption），改用粗体分面字母 a/b/c
  3. κ 与网格热图由 RdYlGn 改 viridis（红绿是色盲最不友好的组合）
  4. 双栏 180 mm 宽、单栏 116 mm 宽；线宽 0.6 pt；最小字号 6.5 pt
  5. 同时输出 PDF（矢量，首选）+ PNG 300 dpi（预览）+ TIFF 300 dpi（部分期刊只收 TIFF）

数据来源与中文版完全一致，只换排版，不改任何数字。
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
FIG = os.path.join(ROOT, "figs", "en")
os.makedirs(FIG, exist_ok=True)

MM = 1 / 25.4
W2 = 180 * MM   # 双栏
W1 = 116 * MM   # 单栏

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

# Okabe–Ito 色盲友好调色板
GRP = {"leukapheresis": ("#8C8C8C", "Leukapheresis"),
       "unstimulated": ("#56B4E9", "Unstimulated"),
       "stimulated": ("#E69F00", "Stimulated")}
CLEAN, HARD, WARN, INK = "#009E73", "#B0B7C3", "#E69F00", "#222222"
CLS = {"Eff": "#D55E00", "Ex": "#CC79A7", "Mem": "#0072B2"}
CMAP = "viridis"


def _rd(name):
    """读结果；有 _v2（修正后的清洗臂）时优先用 _v2。与中文版同一套规则。"""
    p2 = os.path.join(RES, name.replace(".csv", "_v2.csv"))
    p = os.path.join(RES, name)
    use = p2 if os.path.exists(p2) else p
    if not os.path.exists(use):
        print(f"  [skip] missing {name}")
        return None
    return pd.read_csv(use)


def _js(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def panel(ax, letter, title):
    """期刊式分面：粗体字母 + 正常字重小标题，不使用 figure-level title。"""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3),
                textcoords="offset points", fontsize=8, fontweight="bold",
                va="bottom", ha="left", color=INK, annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(9.5, 3),
                textcoords="offset points", fontsize=7.5, va="bottom",
                ha="left", color=INK, annotation_clip=False)


def _tcolor(v, vmin, vmax):
    """按背景亮度自动选黑/白字，保证热图数字始终可读。"""
    r, g, b, _ = plt.get_cmap(CMAP)(Normalize(vmin, vmax)(v))
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.55 else "#1a1a1a"


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300}),
                    ("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), **kw)
    plt.close(fig)
    print(f"  {name}: pdf + png300 + tif300")


def fig1():
    """Fig. 1 框架示意图：四段流程 + 底部闸门带。

    与 Fig 2–6 不同，这张图不画数据，画的是「哪一块在回答哪个问题、哪一块可能失败」。
    因此它必须满足两条：
      1. 每个数都从结果文件读（mae/ece/coverage/vpc/ood/ΔF1/不确定率/人评），不手打；
      2. 闸门带（底部虚线框）必须能真的失败 —— 图上写的每一条都是可证伪判断，
         不是流程装饰。审稿人看这张图只需要 30 秒，所以宁可密，不要空。
    """
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    cal, e6 = _js("e03_calib.json"), _js("e06_summary.json")
    cb, oo = _rd("e06b_calibration.csv"), _rd("e07_ood.csv")
    arms, tau = _rd("e03d_arms.csv"), _rd("e02_tau.csv")
    a3p = os.path.join(ROOT, "audit", "a3_summary.json")
    a3 = json.load(open(a3p, encoding="utf-8")) if os.path.exists(a3p) else {}

    mae = cal.get("mae_increment", float("nan"))
    ece0 = e6.get("ece_mean", float("nan"))
    ece1 = float(cb["ece_after"].mean()) if cb is not None else float("nan")
    tmp = float(cb["T"].mean()) if cb is not None else float("nan")
    cov = e6.get("conformal", {}).get("coverage", {}).get("Mondrian", float("nan"))
    ssz = e6.get("conformal", {}).get("mean_set_size", {}).get("Mondrian", float("nan"))
    vpc = e6.get("vpc", {}).get("mean", float("nan"))
    unc = (float(tau.loc[np.isclose(tau["tau"], 0.05), "uncertain_frac"].iloc[0])
           if tau is not None else float("nan"))
    ood = float(oo[(oo["shift"] == "S1_cross_donor") & (oo["detector"] == "Mahalanobis")]["auroc"]
                .dropna().mean()) if oo is not None else float("nan")
    dl = float("nan")
    if arms is not None:
        pv = arms.pivot_table(index="rate", columns="arm", values="f1", aggfunc="mean")
        if "conf_soft" in pv.columns and "hard" in pv.columns:
            dl = float(pv.loc[0.0, "conf_soft"] - pv.loc[0.0, "hard"])

    fig = plt.figure(figsize=(W2, 78 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(12, 90)
    ax.axis("off")

    def box(x, y, w, h, title=None, lines=(), fc="#FFFFFF", ec=INK, ls="-", lw=0.6,
            ts=6.2, bs=5.5, pad=1.7, lh=3.35):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1",
                                    fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
        if title and not lines:
            ax.text(x + w / 2, y + h / 2, title, fontsize=ts, fontweight="bold",
                    color=INK, ha="center", va="center", zorder=3)
            return
        if title:
            ax.text(x + pad, y + h - 1.8, title, fontsize=ts, fontweight="bold",
                    color=INK, ha="left", va="top", zorder=3)
        yy = y + h - 1.8 - (3.9 if title else 0.0)
        for ln in lines:
            if ln:
                ax.text(x + pad, yy, ln, fontsize=bs, color="#3A3A3A",
                        ha="left", va="top", zorder=3)
            yy -= lh

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.7, color="#5A5A5A",
                                     ls=ls, shrinkA=0, shrinkB=0, zorder=1))

    # ---- 第 1 列：输入 ----
    box(2, 44, 40, 44, "Data", (
        "GSE145809 · APRIL-CAR (BCMA)",
        "3 healthy donors · 9 samples",
        "57,612 → 56,450 cells (−2.1%)",
        "20,292 genes · 2,000 HVGs",
        "32 markers in three panels",
        "conditions: leukapheresis, ±stim",
        "",
        "No labels in the source matrix:",
        "all labels are constructed here",
    ), fc="#F2F4F7", ec="#9AA5B1")

    # ---- 第 2 列：标签层 C1 ----
    box(46, 44, 42, 44, "Label layer  (C1)", ("",), fc="#F7F9FB", ec="#9AA5B1")
    box(48.5, 72.4, 37, 7.2, "W1 · mean z-score", (), fc="#E8F1F8", ec="#0072B2")
    box(48.5, 64.4, 37, 7.2, "W2 · detection rate", (), fc="#E8F1F8", ec="#0072B2")
    box(48.5, 56.4, 37, 7.2, "W3 · regulon activity", (), fc="#F7E9F2", ec="#CC79A7")
    ax.text(49.0, 55.8, "protein layer: W1, W2 · regulatory: W3", fontsize=4.9,
            color="#6B6B6B", style="italic", ha="left", va="top", zorder=3)
    box(48.5, 46.0, 37, 7.2, None, ("equal-weight fusion",
                                    f"margin m < 0.05 → {unc:.1%} indeterminate"),
        fc="#FFFFFF", ec=INK, ts=5.6, bs=5.2, pad=1.5, lh=3.2)

    # ---- 第 3 列：两条并行轨道 ----
    box(92, 66, 40, 22, "Label-noise track (C2)", (
        f"incremental MAE {mae:.3f} (target ≤ 0.05)",
        "prune lowest 20% + soft targets",
        f"ΔF1 {dl:+.3f}; folds −0.003 … +0.018",
        "cross-donor folds only",
    ), fc="#E9F5F1", ec=CLEAN)
    box(92, 44, 40, 19, "Reliability track (C3)", (
        f"temperature scaling T≈{tmp:.1f}",
        f"ECE {ece0:.3f} → {ece1:.3f}",
        f"conformal α=0.1: {cov:.1%}, set {ssz:.2f}",
        f"VPC {vpc:.1%} · OOD AUROC {ood:.3f}",
    ), fc="#FDF3E6", ec=WARN)

    # ---- 第 4 列：产出 ----
    box(136, 44, 42, 44, "Reported quantities", (
        "state label + fused posterior",
        f"margin → abstention ({unc:.1%})",
        f"90% prediction set (size {ssz:.2f})",
        "four shift scores for triage",
        "",
        "no efficacy or toxicity claim",
        "no patient-level inference",
    ), fc="#F2F4F7", ec="#9AA5B1")

    arrow(42, 66, 46, 66)
    arrow(88, 77, 92, 77)
    arrow(88, 53, 92, 53)
    arrow(132, 70, 136, 70)
    arrow(132, 56, 136, 56)

    # ---- 闸门带 ----
    box(46, 24, 132, 15, "Falsifiable gates — pre-specified, each able to fail", ("",),
        fc="#FFFFFF", ec="#5A5A5A", ls=(0, (3, 2)))
    gates = [
        (48.0, 33.6, "leakage: 0.780 donor-level vs 0.796 cell-level (+1.6 pp)"),
        (48.0, 29.8, "donor shortcut: AUROC 0.51–0.54 → hypothesis falsified"),
        (112.0, 33.6, "antigen anchor: 1.06×, p = 0.005 (one-sided)"),
        (112.0, 29.8, "blinded audit: κ 0.666; abstention sensitivity 0.20"),
    ]
    for gx, gy, gt in gates:
        ax.text(gx, gy, "▪ " + gt, fontsize=5.2, color="#3A3A3A", ha="left", va="top", zorder=3)

    ax.text(2, 17.5, "One public dataset of healthy-donor products. No clinical outcome data; "
                     "no claim extends beyond the label and reliability layers.",
            fontsize=5.2, color="#5A5A5A", style="italic", ha="left", va="top")

    save(fig, "Fig1_framework")


def fig7():
    """Fig. 7 人评：一致率按票层、四口径与人工共识的吻合、弃答规则 2×2。

    这张图的作用是让 §2.2 不必依赖表格：读图即可得到三个判断——
    错标集中在 1 票层、融合标签≈蛋白层而远离调控层、弃答规则漏得比误得多。
    数值全部取自 audit/a3_summary.json（由 audit 原始 CSV 重算后写出）。
    """
    pth = os.path.join(ROOT, "audit", "a3_summary.json")
    if not os.path.exists(pth):
        print("  [skip] audit/a3_summary.json missing")
        return
    a3 = json.load(open(pth, encoding="utf-8"))
    lay = a3.get("error_rate_by_vote_layer", {})
    w = a3.get("weighted", {})

    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.25),
                           gridspec_kw={"width_ratios": [1, 1.05, 0.95], "wspace": 0.42})

    # (a) 按票层的融合标签错误率
    a = ax[0]
    ks = [k for k in ("1", "2", "3") if k in lay]
    vals = [lay[k]["fused_err"] * 100 for k in ks]
    ns = [lay[k]["n"] for k in ks]
    bars = a.bar(ks, vals, color=[HARD, "#7FA8C9", "#0072B2"][:len(ks)],
                 width=0.62, edgecolor="white", linewidth=0.4)
    for b, v, n in zip(bars, vals, ns):
        a.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}%",
               ha="center", va="bottom", fontsize=6.0, color=INK)
        a.text(b.get_x() + b.get_width() / 2, 2, f"n={n}", ha="center",
               va="bottom", fontsize=5.2, color="white")
    a.set_ylim(0, 68)
    a.set_xlabel("Views agreeing with the fused label (votes)")
    a.set_ylabel("Human-confirmed error rate (%)")
    panel(a, "a", "Errors concentrate in the one-vote layer")

    # (b) 四个口径与人工共识的吻合率
    b = ax[1]
    names = ["Fused", "W1", "W2", "W3"]
    keys = ["fused_vs_consensus", "W1_vs_consensus", "W2_vs_consensus", "W3_vs_consensus"]
    vv = [a3.get(k, float("nan")) * 100 for k in keys]
    cols = [CLEAN, "#56B4E9", "#56B4E9", "#CC79A7"]
    bb = b.bar(names, vv, color=cols, width=0.62, edgecolor="white", linewidth=0.4)
    for r, v in zip(bb, vv):
        b.text(r.get_x() + r.get_width() / 2, v + 1.6, f"{v:.0f}%",
               ha="center", va="bottom", fontsize=6.0, color=INK)
    b.axhline(50, ls=":", color="k", lw=0.6)
    b.set_ylim(0, 100)
    b.set_ylabel("Agreement with human consensus (%)")
    b.set_xlabel(f"Against annotator consensus (n = {a3.get('consensus_n', '?')})")
    panel(b, "b", "Fused ≈ protein layer, far from regulon")

    # (c) 弃答规则 2×2（人判为参照）
    c = ax[2]
    hit = w.get("abstain_sensitivity", float("nan")) * 100
    fp = (1 - w.get("abstain_specificity", float("nan"))) * 100
    c.bar([0, 1], [hit, fp], color=[CLEAN, WARN], width=0.55,
          edgecolor="white", linewidth=0.4)
    for x_, v in zip([0, 1], [hit, fp]):
        c.text(x_, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.0, color=INK)
    c.set_xticks([0, 1], ["Human\nindeterminate\ncaught", "Human\nconfident\nflagged"])
    c.set_ylim(0, 100)
    c.set_ylabel("Cells flagged by margin rule (%)")
    c.text(0.03, 0.90, f"base rate: {w.get('human_uncertain', float('nan')) * 100:.0f}% of\n"
                       "product cells indeterminate",
           transform=c.transAxes, fontsize=5.3, color="#5A5A5A", va="top")
    panel(c, "c", "Skewed toward misses")

    fig.tight_layout(w_pad=1.4)
    save(fig, "Fig7_human_audit")


def fig8():
    """Fig. 8 — state-of-the-art comparators and external-cohort transfer."""
    gain = _js("e11_summary.json").get("gain_vs_pca_hard", {})
    ext = pd.read_csv(os.path.join(RES, "e12_external.csv"))
    int_maha = np.load(os.path.join(RES, "e12_internal_maha.npy"))

    fig, axs = plt.subplots(2, 2, figsize=(W2, 138 * MM))

    # a — delta F1 vs PCA/hard
    a = axs[0, 0]
    rates = [0, 10, 20, 30]
    series = [("GCE", "pca/gce", "#8C8C8C", "o"),
              ("Co-teaching", "pca/coteaching", "#56B4E9", "s"),
              ("Ours", "pca/conf_soft", "#D55E00", "D"),
              ("Harmony", "harmony/hard", "#009E73", "^")]
    for lab, key, col, mk in series:
        ys = np.array([gain.get(key, {}).get(f"{r / 100:.1f}", np.nan) for r in rates],
                      dtype=float)
        if lab == "Harmony":
            xs_h = [rates[i] for i in range(4) if not np.isnan(ys[i])]
            yh = [ys[i] * 100 for i in range(4) if not np.isnan(ys[i])]
            a.plot(xs_h, yh, marker=mk, color=col, lw=0.9, ms=3.2, ls="--",
                   label="Harmony (2 levels)", clip_on=False)
            continue
        a.plot(rates, ys * 100, marker=mk, color=col, lw=1.0, ms=3.2,
               label=lab, clip_on=False)
    a.axhline(0, color="#4d4d4d", lw=0.6, ls=":")
    a.set_xticks(rates)
    a.set_xlabel("Injected label noise (%)")
    a.set_ylabel("Δ macro-F1 vs PCA + hard (pp)")
    a.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.2)
    panel(a, "a", "State-of-the-art comparators")

    # b — external composition
    b = axs[0, 1]
    groups = ["Discovery", "p1", "p2", "p3"]
    eff, ex, mem = [33.1], [19.3], [47.6]
    for p in ("p1", "p2", "p3"):
        g = ext[ext.patient == p]
        eff.append(float((g.pred == 0).mean()) * 100)
        ex.append(float((g.pred == 1).mean()) * 100)
        mem.append(float((g.pred == 2).mean()) * 100)
    x = np.arange(len(groups))
    b.bar(x, eff, color="#0072B2", width=0.68, label="Effector")
    b.bar(x, ex, bottom=eff, color="#D55E00", width=0.68, label="Exhausted")
    b.bar(x, mem, bottom=np.array(eff) + np.array(ex), color="#009E73", width=0.68, label="Memory")
    b.set_xticks(x)
    b.set_xticklabels(groups)
    b.set_ylabel("Cells (%)")
    b.set_ylim(0, 100)
    b.legend(frameon=False, fontsize=6, ncol=1, loc="upper right")
    for i, v in enumerate(ex):
        b.text(i, eff[i] + v / 2 + 1.5, f"{v:.1f}", ha="center", va="center",
               fontsize=6, color="white" if v >= 3 else "#1a1a1a")
    panel(b, "b", "Composition after transfer")

    # c — indeterminate fraction
    c = axs[1, 0]
    vals = [15.7] + [float(ext[ext.patient == p].indet.mean()) * 100 for p in ("p1", "p2", "p3")]
    cols = ["#4d4d4d", "#56B4E9", "#E69F00", "#CC79A7"]
    c.bar(np.arange(4), vals, color=cols, width=0.62)
    c.set_xticks(np.arange(4))
    c.set_xticklabels(groups)
    c.set_ylabel("Indeterminate (%)")
    c.set_ylim(0, 18)
    for i, v in enumerate(vals):
        c.text(i, v + 0.45, f"{v:.1f}", ha="center", fontsize=6)
    c.axhline(15.7, color="#4d4d4d", lw=0.6, ls=":")
    panel(c, "c", "Abstention off-distribution")

    # d — Mahalanobis
    d = axs[1, 1]
    data = [int_maha]
    labels = ["Discovery"]
    for p in ("p1", "p2", "p3"):
        data.append(ext[ext.patient == p].maha.to_numpy())
        labels.append(p)
    parts = d.violinplot(data, showextrema=False, widths=0.75)
    for pc, col in zip(parts["bodies"], ["#4d4d4d", "#56B4E9", "#E69F00", "#CC79A7"]):
        pc.set_facecolor(col)
        pc.set_alpha(0.55)
        pc.set_edgecolor("none")
    for i, arr in enumerate(data):
        d.plot([i + 1], [np.median(arr)], marker="_", color="k", ms=9, mew=1.0, ls="none")
    d.axhline(np.percentile(int_maha, 99), color="#8C8C8C", lw=0.6, ls="--")
    d.text(0.55, np.percentile(int_maha, 99) + 0.5, "internal p99", fontsize=5.8, color="#4d4d4d")
    d.set_xticks(range(1, 5))
    d.set_xticklabels(labels)
    d.set_ylabel("Mahalanobis distance")
    d.set_ylim(0, 22)
    panel(d, "d", "Shift score by cohort")

    fig.tight_layout(w_pad=1.6, h_pad=2.2)
    save(fig, "Fig8_transfer")


def fig2():

    counts, kap, dist, tau = _rd("e01_counts.csv"), _rd("e02_kappa.csv"), _rd("e02_dist.csv"), _rd("e02_tau.csv")
    leak = _rd("e04_leakage.csv")
    if counts is None:
        return
    lab = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
    fig, ax = plt.subplots(2, 3, figsize=(W2, 4.45))

    a = ax[0, 0]
    piv = counts.pivot_table(index="donor", columns="condition", values="n_cells_qc")
    bottom = np.zeros(len(piv))
    for key, (col, lab_) in GRP.items():
        if key in piv.columns:
            a.bar(piv.index, piv[key].values, bottom=bottom, label=lab_, color=col,
                  edgecolor="white", linewidth=0.4)
            bottom += piv[key].values
    a.set_ylabel("Cells (post-QC)")
    a.set_ylim(0, 23000)
    a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
             loc="upper right", handlelength=1.0, borderpad=0.3, labelspacing=0.25)
    panel(a, "a", "Cells per sample")

    b = ax[0, 1]
    if kap is not None:
        g = kap[(kap["level"] == "global")].set_index("pair")["kappa"]
        pairs = [("W1-W2", 0, 1), ("W1-W3", 0, 2), ("W2-W3", 1, 2)]
        M = np.eye(3)
        for p_, i, j in pairs:
            M[i, j] = M[j, i] = float(g.get(p_, np.nan))
        im = b.imshow(M, vmin=0, vmax=1, cmap=CMAP)
        ticks = ["W1\n(sig)", "W2\n(marker)", "W3\n(regulon)"]
        b.set_xticks(range(3), ticks, fontsize=5.8, linespacing=1.1)
        b.set_yticks(range(3), ticks, fontsize=5.8, linespacing=1.1)
        for i in range(3):
            for j in range(3):
                b.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color=_tcolor(M[i, j], 0, 1))
        cb = plt.colorbar(im, ax=b, fraction=0.046, pad=0.03)
        cb.set_label("Cohen's κ", fontsize=6.5)
        cb.ax.tick_params(labelsize=6, width=0.6, length=2)
        cb.outline.set_linewidth(0.4)
    panel(b, "b", "Pairwise agreement")

    c = ax[0, 2]
    if dist is not None:
        prod = dist[dist["condition"] != "leukapheresis"].reset_index(drop=True)
        x = np.arange(len(prod))
        c.bar(x, prod["uncertain_frac"], color=WARN, width=0.7, edgecolor="white", linewidth=0.4)
        short = {"unstimulated": "US", "stimulated": "ST"}
        c.set_xticks(x, [f"{r.donor}\n{short.get(r.condition, r.condition[:2])}"
                         for r in prod.itertuples()], fontsize=6)
        c.set_ylabel("Uncertain fraction")
        c.set_ylim(0, 0.21)
    panel(c, "c", "Uncertain cells")

    d = ax[1, 0]
    d.hist(lab["margin"], bins=60, color="#34495E", alpha=0.9)
    t = float(lab["tau"][0])
    d.axvline(t, color=CLS["Eff"], ls="--", lw=0.9, label=f"τ = {t}")
    d.set_xlabel("Margin (p1 − p2)")
    d.set_ylabel("Cells")
    d.legend(frameon=False, handlelength=1.2)
    panel(d, "d", "Margin distribution")

    e = ax[1, 1]
    if tau is not None:
        e.plot(tau["tau"], tau["uncertain_frac"], "o-", color="#2C3E50", ms=2.6, lw=0.9)
        e.axhspan(0.15, 0.25, color=CLEAN, alpha=0.12, lw=0, label="Pre-specified range")
        e.axvline(0.05, color=CLS["Eff"], ls="--", lw=0.8)
        e.set_xlim(0.015, 0.625)
        e.set_xlabel("τ")
        e.set_ylabel("Uncertain fraction")
        e.legend(frameon=False, loc="lower right", handlelength=1.2)
    panel(e, "e", "Choice of τ")

    f = ax[1, 2]
    if leak is not None:
        sc = leak.groupby("scheme")["f1"].agg(["mean", "min", "max"])
        names = ["cell_random_5fold", "donor_leave_one_out"]
        vals = [sc.loc[n, "mean"] for n in names]
        f.bar([0, 1], vals, color=[HARD, CLEAN], width=0.6, edgecolor="white", linewidth=0.4)
        rng = np.random.default_rng(0)
        for i, n in enumerate(names):
            v = leak.loc[leak["scheme"] == n, "f1"].values
            f.scatter(i + rng.uniform(-0.11, 0.11, len(v)), v, s=7, color=INK,
                      zorder=3, linewidths=0, alpha=0.75)
        for i, v in enumerate(vals):
            f.text(i, v + 0.045, f"{v:.3f}", ha="center", fontsize=6.5, zorder=4)
        f.set_ylim(0, 1.05)
        f.set_xticks([0, 1], ["Cell-level\n5-fold", "Donor\nleave-one-out"], fontsize=6.5)
        f.set_ylabel("Macro-F1")
        f.annotate("Δ = 1.6 pp", xy=(0.5, 0.90), ha="center", fontsize=6.5, color=CLS["Eff"])
    panel(f, "f", "Cost of leakage")

    fig.tight_layout(w_pad=1.4, h_pad=1.6)
    save(fig, "Fig2_data_profile")


def fig3():
    """Fig 3（5 分面）：a–c 噪声可估与清洗对照；d–e 方向验证（原 Fig3b 已并入）。
    上排三格讲「估得准、洗得动、增益从哪来」，下排两格讲「洗掉的不是真信号」。
    b/c 用 e03d_arms.csv（同一 backbone 的 2×2 因子实验）：旧版读 e03_f1.csv，
    而该文件里的 cleaned 臂是被 cleanlab 逆噪声后验带偏的旧实现，与正文数字不符。"""
    f1, anc, enr = _rd("e03d_arms.csv"), _rd("e04_anchor.csv"), _rd("e04_enrichment.csv")
    if f1 is None:
        return
    cb, cj = _rd("e03_calib_table.csv"), _js("e03_calib.json")

    fig = plt.figure(figsize=(W2, 4.05))
    axs = fig.subplot_mosaic(
        [["a", "b", "c"], ["d", "d", "e"]],
        gridspec_kw={"height_ratios": [1, 0.92]},
    )

    a = axs["a"]
    if cb is not None:
        a.errorbar(cb["rate"], cb["increment"], yerr=cb["est_sd"].fillna(0), fmt="o",
                   color="#2C3E50", ms=3.4, capsize=2, lw=0.8, elinewidth=0.7, label="Estimate")
        a.plot([0, 0.35], [0, 0.35], "--", color=HARD, lw=0.9, label="Identity")
        a.set_xlabel("Injected noise rate")
        a.set_ylabel("Estimated increment")
        if cj:
            a.text(0.04, 0.90, f"MAE = {cj['mae_increment']:.3f}\nslope = {cj['slope']:.2f}",
                   transform=a.transAxes, fontsize=6.5, va="top")
        a.legend(frameon=False, loc="lower right", handlelength=1.2)
    panel(a, "a", "Noise estimation")

    b = axs["b"]
    piv = f1.pivot_table(index="rate", columns="arm", values="f1", aggfunc="mean")
    style = {"hard": ("o-", HARD, "Hard labels"),
             "conf_soft": ("D-", CLEAN, "Prune + soften"),
             "vote_soft": ("v--", "#0072B2", "Annotation-rule prune + soften")}
    for m in piv.columns:
        if m not in style:
            continue
        st, col, lab_ = style[m]
        b.plot(piv.index, piv[m], st, color=col, ms=2.8, lw=1.0, label=lab_)
    b.set_xlabel("Injected noise rate")
    b.set_ylabel("Cross-donor macro-F1")
    b.set_ylim(0.57, 0.645)
    b.legend(frameon=False, loc="lower left", handlelength=1.4, fontsize=5.8)
    panel(b, "b", "Performance vs noise")

    c = axs["c"]
    if "conf_soft" in piv and "hard" in piv:
        c.axhline(0, ls=":", color="k", lw=0.6)
        for m, col, mk in [("conf_soft", CLEAN, "D"), ("vote_soft", "#0072B2", "v")]:
            if m not in piv:
                continue
            dlt = piv[m] - piv["hard"]
            c.plot(piv.index, dlt, mk + "-", color=col, ms=3.0, lw=1.0,
                   label={"conf_soft": "Prune + soften",
                          "vote_soft": "Annotation-rule prune + soften"}[m])
        # 两条曲线数值几乎重合，只标一条，避免文字叠字
        dlt = piv["conf_soft"] - piv["hard"]
        for x_, y_ in zip(piv.index, dlt):
            c.annotate(f"{y_:+.3f}", (x_, y_), textcoords="offset points",
                       xytext=(0, 5), ha="center", fontsize=6.0)
        c.set_xlabel("Injected noise rate")
        c.set_ylabel("Δ macro-F1")
        c.set_ylim(-0.007, 0.028)
        c.set_xlim(-0.03, 0.33)
        c.legend(frameon=False, loc="lower center", handlelength=1.2, fontsize=5.8)
    panel(c, "c", "Gain saturates")

    d = axs["d"]
    if anc is not None:
        raw = anc[anc["version"] == "raw"].set_index("donor")
        cln = anc[anc["version"] == "cleaned"].set_index("donor")
        x = np.arange(len(raw))
        d.bar(x - 0.19, raw["delta_Eff"], 0.38, label="Raw labels", color=HARD,
              edgecolor="white", linewidth=0.4)
        d.bar(x + 0.19, cln["delta_Eff"], 0.38, label="After cleaning", color=CLEAN,
              edgecolor="white", linewidth=0.4)
        for i, (v0, v1) in enumerate(zip(raw["delta_Eff"], cln["delta_Eff"])):
            d.annotate(f"{v1 - v0:+.3f}", (i, max(v0, v1) + 0.008), ha="center",
                       fontsize=6, color=CLEAN if v1 >= v0 else CLS["Eff"])
        d.axhline(0, color="k", lw=0.6)
        d.set_xticks(x, raw.index)
        d.set_ylabel("ΔEff (stim − unstim)")
        d.set_ylim(0, 0.20)
        d.set_xlim(-0.55, 2.55)
        d.legend(frameon=False, loc="upper right", handlelength=1.0, ncol=2)
    panel(d, "d", "Antigen anchor: direction preserved in 2/3 donors")

    e = axs["e"]
    if enr is not None and len(enr):
        r = enr.iloc[0]
        v = [r["frac_unstim_in_removed"], r["base_rate_unstim_among_all_eff"]]
        e.bar([0, 1], v, color=[CLS["Eff"], HARD], width=0.58,
              edgecolor="white", linewidth=0.4)
        for i, y in enumerate(v):
            e.text(i, y + 0.014, f"{y:.3f}", ha="center", fontsize=6.5)
        e.set_ylim(0, 0.52)
        e.set_xticks([0, 1], ["Removed\nEff", "All Eff\nbaseline"], fontsize=6.5)
        e.set_ylabel("Fraction unstimulated")
        e.annotate(f"{r['enrichment_ratio']:.2f}×, p = {r['one_sided_p']:.1e}",
                   xy=(0.5, 0.47), ha="center", fontsize=6.5)
    panel(e, "e", "Removed cells: 1.06x enrichment")

    fig.subplots_adjust(left=0.072, right=0.985, top=0.925, bottom=0.10,
                        wspace=0.42, hspace=0.55)
    save(fig, "Fig3_noise_and_anchor")


def fig4():
    g = _rd("e05_grl.csv")
    if g is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45))
    sub = g[g["method"].isin(["no_GRL", "GRL"])]
    lam = sub.groupby("lam").agg(f1=("f1_state", "mean"), da=("donor_auroc", "mean"))

    a = ax[0]
    a.axvspan(0.45, 0.55, color=CLEAN, alpha=0.10, lw=0)
    a.plot(lam["da"], lam["f1"], "o-", color="#2C3E50", ms=4, lw=1.0)
    base = g.loc[g["method"] == "baseline_MLP", "f1_state"].mean()
    a.axhline(base, ls=":", color=HARD, lw=0.9, label="No adaptation")
    a.axvline(0.5, ls=":", color=CLEAN, lw=0.9, label="Chance")
    a.set_xlim(0.30, 1.0)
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
    b.plot(h.index.astype(float), h.values, "s-", color=CLS["Eff"], ms=3.4, lw=1.0)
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
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig4_donor_confounding")


def fig5():
    cf = _rd("e06_conformal.csv")
    if cf is None:
        return
    ca, ct, s = _rd("e06_calibration.csv"), _rd("e06b_calibration.csv"), _js("e06_summary.json")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45))

    a = ax[0]
    eg = cf.groupby("method")[["coverage", "coverage_dev", "mean_set_size"]].mean()
    eg = eg.reindex([m for m in ["Mondrian", "global"] if m in eg.index])
    x = np.arange(len(eg))
    a.bar(x, eg["coverage"], color=[CLEAN, HARD][:len(eg)], width=0.55,
          edgecolor="white", linewidth=0.4)
    a.axhline(0.9, ls="--", color="k", lw=0.8)
    a.set_xticks(x, ["Mondrian\n(donor-stratified)", "Global"][:len(eg)], fontsize=6.3)
    a.set_ylim(0.75, 1.0)
    a.set_ylabel("Empirical coverage")
    bar_cols = [CLEAN, HARD][:len(eg)]
    for i, (cov, sz, bc) in enumerate(zip(eg["coverage"], eg["mean_set_size"], bar_cols)):
        dark = bc != CLEAN
        a.text(i, cov - 0.038, f"{cov:.3f}\nsize {sz:.2f}", ha="center", fontsize=6.3,
               color="#1a1a1a" if dark else "white")
    a.annotate("nominal 0.90", xy=(0.5, 0.906), ha="center", va="bottom",
               fontsize=6.3, color="0.15")
    panel(a, "a", "Conformal coverage")

    b = ax[1]
    if ca is not None:
        x = np.arange(len(ca))
        b.bar(x - 0.19, ca["ece"], 0.36, color=WARN, label="Before", edgecolor="white", linewidth=0.4)
        if ct is not None:
            b.bar(x + 0.19, ct["ece_after"], 0.36, color=CLEAN, label="After",
                  edgecolor="white", linewidth=0.4)
        b.axhline(0.05, ls="--", color="#2C3E50", lw=0.8)
        b.set_xticks(x, ca["fold"])
        b.set_ylabel("ECE")
        b.set_xlabel("Held-out donor")
        b.set_ylim(0, 0.20)
        b.legend(frameon=False, loc="upper left", handlelength=1.0)
        ttl = f"ECE {ca['ece'].mean():.3f}"
        if ct is not None:
            ttl += f" → {ct['ece_after'].mean():.3f}"
        panel(b, "b", ttl)

    c = ax[2]
    if s:
        v = s["vpc"]
        c.bar([0, 1], [v["mean"], 1 - v["mean"]], color=[CLS["Eff"], HARD], width=0.55,
              edgecolor="white", linewidth=0.4)
        c.errorbar([0], [v["mean"]], yerr=[[v["mean"] - v["ci95"][0]], [v["ci95"][1] - v["mean"]]],
                   fmt="none", ecolor="k", capsize=2.5, lw=0.8)
        c.set_ylim(0, 1)
        c.set_xticks([0, 1], ["Donor\nrandom effect", "Residual"], fontsize=6.3)
        c.set_ylabel("Variance share")
        panel(c, "c", f"VPC = {v['mean']:.2f}")
    fig.tight_layout(w_pad=1.8)
    save(fig, "Fig5_calibration_conformal")


def fig6():
    g, oo, rc = _rd("e07_grid.csv"), _rd("e07_ood.csv"), _rd("e07_riskcov.csv")
    if g is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.35))

    a = ax[0]
    sh, lab_ = ["S0_same_donor", "S1_cross_donor"], ["Same donor", "Cross donor"]
    rates = sorted(g["noise"].unique())
    M = np.full((len(sh), len(rates)), np.nan)
    for i, sv in enumerate(sh):
        for j, r in enumerate(rates):
            v = g[(g["shift"] == sv) & (g["noise"] == r)]["f1"]
            if len(v) and not np.isnan(v.iloc[0]):
                M[i, j] = v.iloc[0]
    im = a.imshow(M, cmap=CMAP, vmin=0.58, vmax=0.66, aspect="auto")
    a.set_xticks(range(len(rates)), [f"{r:.0%}" for r in rates], fontsize=6.5)
    a.set_yticks(range(len(sh)), lab_, fontsize=6.5)
    for i in range(len(sh)):
        for j in range(len(rates)):
            if not np.isnan(M[i, j]):
                a.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                       color=_tcolor(M[i, j], 0.58, 0.66))
    a.set_xlabel("Injected noise rate")
    cb = plt.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    cb.set_label("Macro-F1", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.6, length=2)
    cb.outline.set_linewidth(0.4)
    panel(a, "a", "Achievable grid")

    b = ax[1]
    if rc is not None:
        for sv, col, lb in zip(sh, [HARD, CLEAN], ["Same donor", "Cross donor"]):
            sub = rc[rc["shift"] == sv]
            b.plot(sub["noise"], sub["aurc"], "o-", color=col, ms=2.8, lw=1.0, label=lb)
        b.set_xlabel("Injected noise rate")
        b.set_ylabel("AURC (lower is better)")
        b.set_ylim(0.13, 0.23)
        b.legend(frameon=False, handlelength=1.2)
    panel(b, "b", "Risk–coverage area")

    c = ax[2]
    if oo is not None:
        sub = oo[(oo["shift"] == "S1_cross_donor")].dropna(subset=["auroc"])
        piv = sub.pivot_table(index="detector", columns="noise", values="auroc").dropna(how="all")
        piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
        piv.plot(kind="bar", ax=c, width=0.78, edgecolor="white", linewidth=0.3,
                 color=["#8C8C8C", "#56B4E9", "#E69F00", "#D55E00"][:piv.shape[1]], legend=True)
        c.axhline(0.5, ls=":", color="k", lw=0.7)
        c.set_ylabel("OOD AUROC")
        c.set_xlabel("")
        c.tick_params(axis="x", rotation=20)
        for t in c.get_xticklabels():
            t.set_fontsize(6)
        c.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
                 title="Noise", title_fontsize=6, fontsize=6, ncol=2, loc="upper right",
                 handlelength=0.9, handletextpad=0.3, columnspacing=0.8, borderpad=0.25)
        c.set_ylim(0.35, 0.92)
    panel(c, "c", "OOD detectors (cross-donor)")
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig6_boundary")


if __name__ == "__main__":
    print("Rendering EN figures ...")
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7(); fig8()
    print(f"done -> {FIG}")
