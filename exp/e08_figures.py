# -*- coding: utf-8 -*-
"""E08 出图：Fig 2–Fig 6（论文 §5 图表规划）

所有图从 exp/results/*.csv 与 data/interim/*.npz 生成，不手工改数字。
缺失的结果文件会跳过并在日志里说明，不会伪造数据。
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import dccar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
C = {"Eff": "#c0392b", "Ex": "#8e44ad", "Mem": "#2980b9",
     "clean": "#0f7b4f", "hard": "#b0b7c3", "warn": "#b45309"}


def _rd(name):
    """读结果文件；若存在 _v2 版本（修正后的清洗臂）优先用它。"""
    p2 = os.path.join(RES, name.replace(".csv", "_v2.csv"))
    p = os.path.join(RES, name)
    use = p2 if os.path.exists(p2) else p
    if not os.path.exists(use):
        print(f"  [skip] 缺 {name}")
        return None
    df = pd.read_csv(use)
    if use == p2:
        print(f"  [use] {os.path.basename(use)}")
    return df


def fig2():
    counts = _rd("e01_counts.csv")
    kap = _rd("e02_kappa.csv")
    dist = _rd("e02_dist.csv")
    tau = _rd("e02_tau.csv")
    leak = _rd("e04_leakage.csv")
    lab = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
    if counts is None:
        return
    fig, ax = plt.subplots(2, 3, figsize=(13.2, 7.2))

    # (a) 样本组成堆叠柱
    a = ax[0, 0]
    piv = counts.pivot_table(index="donor", columns="condition", values="n_cells_qc")
    order = ["leukapheresis", "unstimulated", "stimulated"]
    bottom = np.zeros(len(piv))
    for c in [o for o in order if o in piv.columns]:
        a.bar(piv.index, piv[c].values, bottom=bottom, label=c,
              color={"leukapheresis": "#95a5a6", "unstimulated": "#5dade2",
                     "stimulated": "#e67e22"}[c])
        bottom += piv[c].values
    a.set_title("(a) 样本细胞数（QC 后）")
    a.set_ylabel("细胞数")
    a.legend(fontsize=7, frameon=False)

    # (b) κ 热图
    b = ax[0, 1]
    if kap is not None:
        g = kap[kap["level"] == "global"].set_index("pair")["kappa"]
        pairs = ["W1-W2", "W1-W3", "W2-W3"]
        M = np.full((3, 3), np.nan)
        for i, j, p_ in [(0, 1, "W1-W2"), (0, 2, "W1-W3"), (1, 2, "W2-W3")]:
            M[i, j] = M[j, i] = float(g.get(p_, np.nan))
        np.fill_diagonal(M, 1.0)
        im = b.imshow(M, vmin=0, vmax=1, cmap="RdYlGn")
        b.set_xticks(range(3)); b.set_yticks(range(3))
        b.set_xticklabels(["W1 sig", "W2 marker", "W3 regulon"], fontsize=7)
        b.set_yticklabels(["W1 sig", "W2 marker", "W3 regulon"], fontsize=7)
        for i in range(3):
            for j in range(3):
                if not np.isnan(M[i, j]):
                    b.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8)
        b.set_title("(b) 三源两两一致性 κ")
        plt.colorbar(im, ax=b, fraction=0.046)

    # (c) 每供体×状态的 uncertain 比例
    c = ax[0, 2]
    if dist is not None:
        prod = dist[dist["condition"] != "leukapheresis"]
        x = np.arange(len(prod))
        c.bar(x, prod["uncertain_frac"].values, color=C["warn"], alpha=.8)
        c.set_xticks(x)
        c.set_xticklabels([f"{r.donor}\n{r.condition[:5]}" for r in prod.itertuples()], fontsize=6)
        c.set_ylabel("Uncertain 比例")
        c.set_title("(c) 不确定细胞比例")
        c.axhline(0.2, ls=":", color="k", lw=.8)

    # (d) margin 分布
    d = ax[1, 0]
    d.hist(lab["margin"], bins=60, color="#34495e", alpha=.85)
    t = float(lab["tau"][0])
    d.axvline(t, color=C["Eff"], ls="--", lw=1.2, label=f"τ={t}")
    d.set_xlabel("margin（top1−top2 后验差）")
    d.set_ylabel("细胞数")
    d.set_title("(d) 融合后验的 margin 分布")
    d.legend(fontsize=7, frameon=False)

    # (e) τ → uncertain 比例
    e = ax[1, 1]
    if tau is not None:
        e.plot(tau["tau"], tau["uncertain_frac"], "o-", color="#2c3e50", ms=3)
        e.axhspan(0.15, 0.25, color=C["clean"], alpha=.12, label="论文预期区间")
        e.set_xlabel("τ"); e.set_ylabel("uncertain 比例")
        e.set_title("(e) τ 的选择")
        e.legend(fontsize=7, frameon=False)

    # (f) 泄漏代价
    f = ax[1, 2]
    if leak is not None:
        sc = leak.groupby("scheme")["f1"].agg(["mean", "min", "max"])
        names = ["cell_random_5fold", "donor_leave_one_out"]
        vals = [sc.loc[n, "mean"] for n in names]
        f.bar(["细胞级随机划分", "供体级留一"], vals, color=[C["hard"], C["clean"]])
        for i, v in enumerate(vals):
            f.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=8)
        f.set_ylim(0, 1.05)
        f.set_ylabel("macro-F1")
        f.set_title("(f) 泄漏的代价（守门实验）")

    fig.suptitle("Fig 2 数据画像：标签从来就不是一致的金标准", fontsize=11, y=.995)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_noise_profile.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig2 ok")


def fig3():
    f1 = _rd("e03_f1.csv")
    cal = _rd("e03_calibration.csv")
    anc = _rd("e04_anchor.csv")
    enr = _rd("e04_enrichment.csv")
    if f1 is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))

    # (a) 增量口径：估计器测的是「总噪声」= 基线分歧 + 注入噪声，
    #     因此要画增量（est − est@0）对注入率，恒等线才是有意义的参照
    a = ax[0]
    cb = _rd("e03_calib_table.csv")
    if cb is not None:
        a.errorbar(cb["rate"], cb["increment"], yerr=cb["est_sd"].fillna(0),
                   fmt="o", color="#2c3e50", ms=5, capsize=3, label="估计增量")
        lim = [0, 0.35]
        a.plot(lim, lim, "--", color=C["hard"], lw=1, label="恒等线（理想）")
        a.set_xlabel("注入噪声率")
        a.set_ylabel("估计噪声增量")
        try:
            cj = json.load(open(os.path.join(RES, "e03_calib.json"), encoding="utf-8"))
            a.set_title(f"(a) A1 增量口径 MAE={cj['mae_increment']:.3f}，斜率={cj['slope']:.2f}")
            a.text(0.03, 0.93, f"基线噪声={cj['baseline_noise_est']:.2f}",
                   transform=a.transAxes, fontsize=7, color=C["warn"])
        except Exception:  # noqa: BLE001
            a.set_title("(a) A1 校准")
        a.legend(fontsize=7, frameon=False, loc="lower right")

    # (b)(c) F1 随噪声
    b = ax[1]
    piv = f1.pivot_table(index="rate", columns="method", values="f1", aggfunc="mean")
    style = {"hard": ("o-", C["hard"]), "soft": ("s-", "#8e44ad"),
             "rand_relabel10": ("^--", "#95a5a6"), "cleaned": ("D-", C["clean"])}
    for m in piv.columns:
        st, col = style.get(m, ("-", "k"))
        b.plot(piv.index, piv[m], st, color=col, ms=4, lw=1.4, label=m)
    b.set_xlabel("注入噪声率"); b.set_ylabel("跨供体 macro-F1")
    b.set_title("(b) 清洗前后随噪声的变化")
    b.legend(fontsize=7, frameon=False)

    c = ax[2]
    if "cleaned" in piv and "hard" in piv:
        c.plot(piv.index, piv["cleaned"] - piv["hard"], "D-", color=C["clean"], ms=5)
        c.axhline(0, ls=":", color="k", lw=.8)
        c.set_xlabel("注入噪声率"); c.set_ylabel("ΔF1（cleaned − hard）")
        c.set_title("(c) 增益是否随噪声单调增")
    fig.suptitle("Fig 3a–c 噪声可估、清洗有效", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_noise.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig3 ok")

    # Fig 3d-e：方向验证
    if anc is not None:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        a = ax[0]
        raw = anc[anc["version"] == "raw"].set_index("donor")
        cln = anc[anc["version"] == "cleaned"].set_index("donor")
        x = np.arange(len(raw))
        a.bar(x - .18, raw["delta_Eff"], .36, label="原始标签", color=C["hard"])
        a.bar(x + .18, cln["delta_Eff"], .36, label="清洗后", color=C["clean"])
        a.axhline(0, color="k", lw=.8)
        a.set_xticks(x); a.set_xticklabels(raw.index)
        a.set_ylabel("ΔEff（刺激 − 未刺激）")
        a.set_title("(d) A2 抗原锚：方向是否正确")
        a.legend(fontsize=7, frameon=False)

        b = ax[1]
        if enr is not None and len(enr):
            r = enr.iloc[0]
            b.bar(["被剔 Eff 中\n未刺激占比", "全体 Eff 中\n未刺激基线"],
                  [r["frac_unstim_in_removed"], r["base_rate_unstim_among_all_eff"]],
                  color=[C["Eff"], C["hard"]])
            b.set_ylim(0, 1)
            b.set_title(f"(e) 被剔 Eff 的组别富集（{r['enrichment_ratio']:.2f}×, p={r['one_sided_p']:.1e}）")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig3_anchor.png"), bbox_inches="tight")
        plt.close(fig)
        print("  fig3 anchor ok")


def fig4():
    g = _rd("e05_grl.csv")
    lin = _rd("e05_lineage.csv")
    if g is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))

    a = ax[0]
    lam = g[g["method"].isin(["no_GRL", "GRL"])].groupby("lam").agg(
        f1=("f1_state", "mean"), da=("donor_auroc", "mean"))
    a.plot(lam["da"], lam["f1"], "o-", color="#2c3e50", ms=6)
    for l, r in lam.iterrows():
        a.annotate(f"λ={l}", (r["da"], r["f1"]), fontsize=7,
                   textcoords="offset points", xytext=(4, 4))
    base = g[g["method"] == "baseline_MLP"]["f1_state"].mean()
    a.axhline(base, ls=":", color=C["hard"], lw=1, label="无校正基线 F1")
    a.axvline(0.5, ls=":", color=C["clean"], lw=1, label="随机水平 AUROC=0.5")
    a.set_xlim(0.35, 1.0)
    a.set_xlabel("donor 可识别性 AUROC（越低越好）")
    a.set_ylabel("状态 macro-F1（越高越好）")
    a.set_title("(a) Pareto：全部落在随机水平附近")
    a.legend(fontsize=7, frameon=False)

    b = ax[1]
    h = g[g["method"].isin(["no_GRL", "GRL"])].groupby("lam")["hsic"].mean()
    b.plot(h.index.astype(float), h.values, "s-", color=C["Eff"], ms=6)
    b.set_xlabel("λ_max"); b.set_ylabel("HSIC(z, donor)")
    b.set_title("(b) 表示中残留的供体信息")

    c = ax[2]
    per = g[g["method"].isin(["no_GRL", "GRL"])].pivot_table(
        index="fold", columns="lam", values="f1_state")
    per.plot(kind="bar", ax=c, color=["#b0b7c3", "#e67e22", C["clean"]][:per.shape[1]])
    c.set_ylabel("macro-F1"); c.set_xlabel("held-out 供体")
    c.set_title("(c) 逐供体结果（3 个都报）")
    c.set_ylim(0, 0.75)
    c.legend(fontsize=6, frameon=False, title="λ", title_fontsize=6, loc="upper right")

    fig.suptitle("Fig 4 供体捷径可移除、状态力保留", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_donor.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig4 ok")


def fig5():
    cf = _rd("e06_conformal.csv")
    ca = _rd("e06_calibration.csv")
    if cf is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))

    a = ax[0]
    eg = cf.groupby("method")[["coverage", "coverage_dev", "mean_set_size"]].mean()
    x = np.arange(len(eg))
    a.bar(x, eg["coverage"], color=[C["clean"], C["hard"]][:len(eg)])
    a.axhline(0.9, ls="--", color="k", lw=1, label="名义 1−α = 0.90")
    a.set_xticks(x); a.set_xticklabels(eg.index)
    a.set_ylim(0.7, 1.0)
    a.set_ylabel("经验覆盖率")
    for i, (cov, sz) in enumerate(zip(eg["coverage"], eg["mean_set_size"])):
        a.text(i, cov + .005, f"{cov:.3f}\n集大小 {sz:.2f}", ha="center", fontsize=7)
    a.set_title("(a) 共形覆盖率（Mondrian vs 全局）")
    a.legend(fontsize=7, frameon=False)

    b = ax[1]
    ct = _rd("e06b_calibration.csv")
    if ca is not None:
        x = np.arange(len(ca))
        b.bar(x - .2, ca["ece"], .4, color=C["warn"], label="温度缩放前")
        if ct is not None:
            b.bar(x + .2, ct["ece_after"], .4, color=C["clean"], label="温度缩放后")
        b.axhline(0.05, ls="--", color="#2c3e50", lw=1, label="目标 ECE ≤0.05")
        b.set_xticks(x); b.set_xticklabels(ca["fold"])
        b.set_ylabel("ECE"); b.set_xlabel("held-out 供体")
        ttl = f"(b) ECE {ca['ece'].mean():.3f}"
        if ct is not None:
            ttl += f" → {ct['ece_after'].mean():.3f}"
        b.set_title(ttl)
        b.legend(fontsize=6, frameon=False)

    c = ax[2]
    p = os.path.join(RES, "e06_summary.json")
    if os.path.exists(p):
        s = json.load(open(p, encoding="utf-8"))
        v = s["vpc"]
        c.bar(["供体随机效应\nVPC", "残差\n(1−VPC)"], [v["mean"], 1 - v["mean"]],
              color=[C["Eff"], C["hard"]])
        c.errorbar([0], [v["mean"]],
                   yerr=[[v["mean"] - v["ci95"][0]], [v["ci95"][1] - v["mean"]]],
                   fmt="none", ecolor="k", capsize=4)
        c.set_ylim(0, 1)
        c.set_ylabel("方差占比")
        c.set_title(f"(c) VPC = {v['mean']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")

    fig.suptitle("Fig 5 校准、共形与供体方差分解", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_calibration.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig5 ok")


def fig6():
    g = _rd("e07_grid.csv")
    oo = _rd("e07_ood.csv")
    rc = _rd("e07_riskcov.csv")
    if g is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9))

    a = ax[0]
    sh = ["S0_same_donor", "S1_cross_donor"]
    M = np.full((2, len(dccar.__dict__.get("x", []) or [0])), np.nan)
    rates = sorted(g["noise"].unique())
    M = np.full((len(sh), len(rates)), np.nan)
    for i, s in enumerate(sh):
        for j, r in enumerate(rates):
            v = g[(g["shift"] == s) & (g["noise"] == r)]["f1"]
            if len(v) and not np.isnan(v.iloc[0]):
                M[i, j] = v.iloc[0]
    im = a.imshow(M, cmap="RdYlGn", vmin=0.50, vmax=0.75, aspect="auto")
    a.set_xticks(range(len(rates))); a.set_xticklabels([f"{r:.0%}" for r in rates])
    a.set_yticks(range(len(sh))); a.set_yticklabels(sh, fontsize=8)
    for i in range(len(sh)):
        for j in range(len(rates)):
            if not np.isnan(M[i, j]):
                a.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9)
    a.set_xlabel("注入噪声率"); a.set_title("(a) 可构造的网格（S2–S5 见 N/A）")
    plt.colorbar(im, ax=a, fraction=0.046)

    b = ax[1]
    if rc is not None:
        for s, col in zip(["S0_same_donor", "S1_cross_donor"], [C["hard"], C["clean"]]):
            sub = rc[rc["shift"] == s]
            b.plot(sub["noise"], sub["aurc"], "o-", color=col, label=s)
        b.set_xlabel("注入噪声率"); b.set_ylabel("AURC（越低越好）")
        b.set_title("(b) risk–coverage 面积")
        b.legend(fontsize=7, frameon=False)

    c = ax[2]
    if oo is not None:
        sub = oo[oo["shift"] == "S1_cross_donor"]
        piv = sub.pivot_table(index="detector", columns="noise", values="auroc")
        piv.plot(kind="bar", ax=c, legend=True, fontsize=7)
        c.set_ylabel("OOD AUROC")
        c.set_title("(c) 四种 OOD 检测器（跨供体）")
        c.legend(fontsize=6, title="噪声", title_fontsize=6, ncol=2)

    fig.suptitle("Fig 6 二维压力网格与边界", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_boundary.png"), bbox_inches="tight")
    plt.close(fig)
    print("  fig6 ok")


if __name__ == "__main__":
    print("出图…")
    fig2(); fig3(); fig4(); fig5(); fig6()
    print(f"完成 → {FIG}")
