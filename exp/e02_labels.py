# -*- coding: utf-8 -*-
"""E02 三源弱标签 + 一致性 κ + Uncertain 比例（论文 §3.2/3.3、§4.1）

只产出标签侧资产，不碰任何下游性能，避免标签被结果反向调参。

输出：
  data/interim/labels.npz           每细胞三源概率、融合后验、硬标签、margin
  exp/results/e02_kappa.csv         三源两两 κ（总体 + 每供体 + 每条件）
  exp/results/e02_dist.csv          每供体×条件的标签构成
  exp/results/e02_tau.csv           τ 网格 → uncertain 比例（选 τ 用）
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import anndata as ad
import dccar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
os.makedirs(RES, exist_ok=True)

t0 = time.time()
print("=" * 64)
print("E02 三源弱标签与一致性")
print("=" * 64)

adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
print(f"细胞 {adata.n_obs}，基因 {adata.n_vars}")

# 只保留 CAR-T 产品细胞做主任务（PBMC 作为外部参照，后面 A2 锚要用到，先留着）
print("\n[1/4] 计算三源打分…")
src_probs = dccar.three_scores(adata)
P, hard, margin = dccar.combine_sources(src_probs)
print(f"  融合后验形状 {P.shape}")

# 每源硬标签
lab = dccar.per_source_labels(src_probs)

# ---------------- κ
print("\n[2/4] 三源一致性 κ…")
rows = []
pairs = [("W1", "W2"), ("W1", "W3"), ("W2", "W3")]
for a, b in pairs:
    rows.append({"scope": "all", "level": "global", "pair": f"{a}-{b}",
                 "kappa": dccar.cohen_kappa(lab[a], lab[b]), "n": len(lab[a])})
for d in sorted(adata.obs["donor"].unique()):
    m = (adata.obs["donor"].values == d)
    for a, b in pairs:
        rows.append({"scope": d, "level": "donor", "pair": f"{a}-{b}",
                     "kappa": dccar.cohen_kappa(lab[a][m], lab[b][m]), "n": int(m.sum())})
for c in sorted(adata.obs["condition"].unique()):
    m = (adata.obs["condition"].values == c)
    for a, b in pairs:
        rows.append({"scope": c, "level": "condition", "pair": f"{a}-{b}",
                     "kappa": dccar.cohen_kappa(lab[a][m], lab[b][m]), "n": int(m.sum())})
# 三源全一致率
agree_all = float(((lab["W1"] == lab["W2"]) & (lab["W2"] == lab["W3"])).mean())
kappa_df = pd.DataFrame(rows)
kappa_df.to_csv(os.path.join(RES, "e02_kappa.csv"), index=False)
print(kappa_df[kappa_df["level"] == "global"].to_string(index=False))
print(f"  三源全一致细胞占比: {agree_all:.3f}")

# ---------------- τ 网格
print("\n[3/4] τ 网格 → uncertain 比例…")
tau_grid = np.round(np.arange(0.05, 0.61, 0.05), 2)
tau_rows = []
for tau in tau_grid:
    unc = margin < tau
    tau_rows.append({
        "tau": float(tau),
        "uncertain_frac": float(unc.mean()),
        "n_certain": int((~unc).sum()),
        # 只对确定集统计类别构成，看是否会塌到某一类
        "frac_Eff": float((hard[~unc] == 0).mean()) if (~unc).sum() else np.nan,
        "frac_Ex": float((hard[~unc] == 1).mean()) if (~unc).sum() else np.nan,
        "frac_Mem": float((hard[~unc] == 2).mean()) if (~unc).sum() else np.nan,
    })
tau_df = pd.DataFrame(tau_rows)
tau_df.to_csv(os.path.join(RES, "e02_tau.csv"), index=False)
print(tau_df.to_string(index=False))

# 选定 τ：取 uncertain 落在 0.15–0.25 区间的最近点（论文预期区间），正式稿需用 A3 人审集重选
cand = tau_df[(tau_df["uncertain_frac"] >= 0.15) & (tau_df["uncertain_frac"] <= 0.25)]
TAU = float(cand["tau"].min()) if len(cand) else 0.25
print(f"  选定 τ = {TAU}（uncertain={float((margin < TAU).mean()):.3f}）")

# ---------------- 分布
print("\n[4/4] 每供体×条件标签构成…")
unc = margin < TAU
df = pd.DataFrame({
    "donor": adata.obs["donor"].values,
    "condition": adata.obs["condition"].values,
    "cell_type": adata.obs["cell_type"].values,
    "label": hard,
    "uncertain": unc,
    "margin": margin,
    "pmax": P.max(1),
})
dist = []
for (d, c), g in df.groupby(["donor", "condition"], observed=True):
    n = len(g)
    dist.append({
        "donor": d, "condition": c, "n": n,
        "frac_Eff": float((g["label"] == 0).mean()),
        "frac_Ex": float((g["label"] == 1).mean()),
        "frac_Mem": float((g["label"] == 2).mean()),
        "uncertain_frac": float(g["uncertain"].mean()),
    })
dist = pd.DataFrame(dist).sort_values(["condition", "donor"])
dist.to_csv(os.path.join(RES, "e02_dist.csv"), index=False)
print(dist.to_string(index=False))

# ---------------- 保存
np.savez_compressed(
    os.path.join(ROOT, "data", "interim", "labels.npz"),
    obs_names=adata.obs_names.to_numpy().astype(str),
    P=P.astype(np.float32),
    hard=hard.astype(np.int8),
    margin=margin.astype(np.float32),
    P_W1=src_probs["W1"].astype(np.float32),
    P_W2=src_probs["W2"].astype(np.float32),
    P_W3=src_probs["W3"].astype(np.float32),
    tau=np.array([TAU]),
)

summary = {
    "n_cells": int(adata.n_obs),
    "kappa_global": {f"{a}-{b}": dccar.cohen_kappa(lab[a], lab[b]) for a, b in pairs},
    "three_way_agree": agree_all,
    "tau": TAU,
    "uncertain_frac": float(unc.mean()),
    "label_frac": {s: float((hard == i).mean()) for i, s in enumerate(dccar.STATE_ORDER)},
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e02_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n用时 {summary['runtime_sec']} s → data/interim/labels.npz")
