# -*- coding: utf-8 -*-
"""E03c 重做「清洗」臂（用校准过的 OOF 概率当软标签）

E03 里的 cleaned 臂用了 cleanlab 的逆噪声矩阵后验，样本少时该后验接近 one-hot，
等于没做软标签，还把 20% 数据丢了 → 结果被这个实现细节带偏。
本脚本只重做这一臂，其余臂（hard / soft / rand_relabel10）沿用 e03_f1.csv。

改动只有两处：
1) 软标签 = OOF 概率（已校准、保留类别间不确定性）
2) 保留集 = OOF 自置信度前 80%（固定清洗预算，与 τ 对应的 uncertain 比例同量级）

输出：exp/results/e03_f1_v2.csv（合并后的完整结果）
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import anndata as ad
import scanpy as sc
import dccar

torch.set_num_threads(4)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")

NOISE = [0.0, 0.10, 0.20, 0.30]
N_EPOCH = 100
KEEP_Q = 0.20

t0 = time.time()
print("=" * 64)
print("E03c 重做清洗臂（OOF 软标签）")
print("=" * 64)

adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()
y = npz["hard"][mask].astype(np.int64)
donor = adata.obs["donor"].to_numpy()

sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", layer="lognorm")
X = adata.layers["lognorm"][:, adata.var["highly_variable"].to_numpy()]
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10).astype(np.float32)
from sklearn.decomposition import PCA

X = PCA(n_components=50, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
DONORS = sorted(pd.unique(donor))
print(f"细胞 {X.shape[0]}，特征 {X.shape[1]}")

rows = []
for rate in NOISE:
    rng = np.random.default_rng(dccar.RNG + int(rate * 100))
    y_n, _flip, _ = dccar.inject_noise(y, rate, rng)
    for fold, d in enumerate(DONORS):
        te = donor == d
        tr = ~te
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y_n[tr], y[te]

        est, cld, oof = dccar.cl_estimate(Xtr, ytr, donor[tr], n_epoch=N_EPOCH)
        p_given = oof[np.arange(len(ytr)), ytr]
        keep = p_given >= np.quantile(p_given, KEEP_Q)
        # 软标签用 OOF 概率（保留跨类别不确定性），并对保留集再做一次归一化
        soft = oof[keep] / oof[keep].sum(1, keepdims=True)

        p = dccar.train_mlp(Xtr[keep], ytr[keep], Xte, seed=fold, soft=soft,
                            label_smooth=0.05, n_epoch=N_EPOCH)
        f1 = dccar.macro_f1(yte, p.argmax(1))
        rows.append({"rate": rate, "fold": d, "method": "cleaned",
                     "f1": f1, "acc": float((p.argmax(1) == yte).mean()),
                     "n_train": int(tr.sum()), "n_keep": int(keep.sum())})
        print(f"  rate={rate:.0%} fold {d}: est={est:.3f} keep={keep.mean():.3f} F1={f1:.4f}")

new = pd.DataFrame(rows)
old = pd.read_csv(os.path.join(RES, "e03_f1.csv"))
old = old[old["method"] != "cleaned"]
merged = pd.concat([old, new], ignore_index=True)
merged.to_csv(os.path.join(RES, "e03_f1_v2.csv"), index=False)

piv = merged.pivot_table(index="rate", columns="method", values="f1", aggfunc="mean")
print("\n合并后：")
print(piv.round(4).to_string())
piv["gain"] = piv["cleaned"] - piv["hard"]
print("\n增益：")
print(piv[["hard", "cleaned", "gain"]].round(4).to_string())

r0 = merged[merged["rate"] == 0.0]
d0 = {}
for d in DONORS:
    g = r0[r0["fold"] == d].set_index("method")["f1"]
    d0[d] = float(g["cleaned"] - g["hard"])
vals = np.array(list(d0.values()))
rng = np.random.default_rng(dccar.RNG)
boot = np.array([rng.choice(vals, 3, replace=True).mean() for _ in range(2000)])
out = {
    "delta_f1_per_donor": d0,
    "delta_f1_mean": float(vals.mean()),
    "delta_f1_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "gain_by_rate": {str(r): float(piv.loc[r, "gain"]) for r in piv.index},
    "keep_frac": 1 - KEEP_Q,
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e03c_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"\n真实标签下 ΔF1 per-donor: { {k: round(v,3) for k,v in d0.items()} }")
print(f"  均值 {out['delta_f1_mean']:+.4f}, CI {out['delta_f1_ci95']}")
print(f"用时 {out['runtime_sec']} s")
