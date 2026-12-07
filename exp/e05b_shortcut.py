# -*- coding: utf-8 -*-
"""E05b 供体捷径的决定性检验（§3.5「负对照」的另一半）

思路：与其争论「donor AUROC 该是多少」，不如直接问：
    把供体身份当特征喂进模型，状态判别会不会变好？
- 若不涨（ΔF1≈0）：说明模型没有在利用供体身份，所谓「供体捷径」在该标签体系下不存在。
- 若明显涨：捷径真实存在，去混杂才有意义。

同时加一个「供体可分性」诊断：在训练供体内部，供体身份本身是否可从表达谱预测。
这个数与 held-out donor AUROC 含义不同，不能混为一谈。

输出：exp/results/e05b_shortcut.csv、e05b_summary.json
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
os.makedirs(RES, exist_ok=True)

t0 = time.time()
print("=" * 64)
print("E05b 供体捷径决定性检验")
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

Z = PCA(n_components=50, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
DONORS = sorted(pd.unique(donor))
print(f"细胞 {len(y)}，PC {Z.shape[1]}，供体 {DONORS}")

rows = []
for fold, held in enumerate(DONORS):
    te = donor == held
    tr = ~te

    # 基线：只用 PC
    p0 = dccar.train_mlp(Z[tr], y[tr], Z[te], seed=fold, n_epoch=120)
    f0 = dccar.macro_f1(y[te], p0.argmax(1))

    # 加供体 one-hot（理论上这是「捷径上界」）
    oh = pd.get_dummies(pd.Series(donor)).to_numpy().astype(np.float32)[:, :3]
    Ztr2 = np.hstack([Z[tr], oh[tr]])
    Zte2 = np.hstack([Z[te], np.zeros((te.sum(), 3), dtype=np.float32)])
    p1 = dccar.train_mlp(Ztr2, y[tr], Zte2, seed=fold, n_epoch=120)
    f1_ = dccar.macro_f1(y[te], p1.argmax(1))

    # 诊断：训练供体内供体身份可分性（2 类，5 折 CV AUROC）
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    dtr = donor[tr]
    lab = (dtr == np.unique(dtr)[1]).astype(int)
    pr = cross_val_predict(LogisticRegression(max_iter=400), Z[tr], lab, cv=5,
                           method="predict_proba")[:, 1]
    sep = dccar.auroc_binary(pr, lab)

    rows.append({"fold": held, "f1_no_donor": f0, "f1_with_donor": f1_,
                 "delta_f1": f1_ - f0, "donor_separability_in_train": sep})
    print(f"  fold {held}: F1 {f0:.4f} → {f1_:.4f} (Δ={f1_-f0:+.4f}) | "
          f"训练供体可分性 AUROC={sep:.3f}")

d = pd.DataFrame(rows)
d.to_csv(os.path.join(RES, "e05b_shortcut.csv"), index=False)
print()
print(d.round(4).to_string(index=False))

summary = {
    "delta_f1_mean": float(d["delta_f1"].mean()),
    "delta_f1_per_donor": {r.fold: float(r.delta_f1) for r in d.itertuples()},
    "donor_separability_mean": float(d["donor_separability_in_train"].mean()),
    "verdict": ("捷径不存在（加入供体身份无增益）" if d["delta_f1"].mean() < 0.01
                else "捷径存在（加入供体身份有增益）"),
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e05b_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n结论：{summary['verdict']}")
print(f"用时 {summary['runtime_sec']} s")
