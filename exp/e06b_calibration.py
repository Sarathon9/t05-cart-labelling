# -*- coding: utf-8 -*-
"""E06b 温度缩放校准（§6 降级动作：ECE 超标时必做）

E06 实测 ECE ≈0.15，远超 0.05。原因是 MLP 在 39k 细胞上训练到过拟合后概率过度自信。
标准补救是温度缩放：在独立校准集上拟合单参数 T，把 logits 除以 T 再 softmax。

注意纪律：T 只在标定集上拟合，测试集只评一次，不能拿测试集调 T。

输出：exp/results/e06b_calibration.csv、e06b_summary.json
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
print("E06b 温度缩放校准")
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


def logits_of(model, Xa, bs=4096):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), bs):
            outs.append(model(torch.tensor(Xa[i:i + bs])).numpy())
    return np.vstack(outs)


def fit_temperature(logits, labels):
    """一维搜索 T：最小化标定集上的 NLL（标准做法，避免梯度不稳）。"""
    best_t, best_nll = 1.0, np.inf
    for t in np.linspace(0.5, 6.0, 56):
        p = np.exp((logits / t) - (logits / t).max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        nll = -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_t, best_nll = t, nll
    return float(best_t)


def softmax(logits, t=1.0):
    z = logits / t
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


rows = []
for fold, held in enumerate(DONORS):
    te = donor == held
    tr = ~te
    idx = np.where(tr)[0]
    rng = np.random.default_rng(dccar.RNG + fold)
    rng.shuffle(idx)
    half = len(idx) // 2
    fit_idx, cal_idx = idx[:half], idx[half:]

    _, model = dccar.train_mlp(Z[fit_idx], y[fit_idx], Z[cal_idx], seed=fold,
                               n_epoch=100, return_model=True)
    lg_cal = logits_of(model, Z[cal_idx])
    lg_te = logits_of(model, Z[te])

    p0 = softmax(lg_te, 1.0)
    ece0 = dccar.ece_score(p0, y[te])

    T = fit_temperature(lg_cal, y[cal_idx])
    p1 = softmax(lg_te, T)
    ece1 = dccar.ece_score(p1, y[te])

    rows.append({"fold": held, "T": T,
                 "ece_before": ece0, "ece_after": ece1,
                 "acc": float((p1.argmax(1) == y[te]).mean()),
                 "conf_before": float(p0.max(1).mean()),
                 "conf_after": float(p1.max(1).mean())})
    print(f"  fold {held}: T={T:.2f}  ECE {ece0:.3f} → {ece1:.3f}  "
          f"conf {p0.max(1).mean():.3f} → {p1.max(1).mean():.3f}")

d = pd.DataFrame(rows)
d.to_csv(os.path.join(RES, "e06b_calibration.csv"), index=False)
summary = {
    "ece_before_mean": float(d["ece_before"].mean()),
    "ece_after_mean": float(d["ece_after"].mean()),
    "T_mean": float(d["T"].mean()),
    "meets_target": bool(d["ece_after"].mean() <= 0.05),
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e06b_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\nECE 均值 {summary['ece_before_mean']:.3f} → {summary['ece_after_mean']:.3f}"
      f"（目标 ≤0.05，{'达标' if summary['meets_target'] else '仍未达标'}）")
print(f"用时 {summary['runtime_sec']} s")
