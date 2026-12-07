# -*- coding: utf-8 -*-
"""E12 外部队列单次迁移（GSE290061，3 个 IP 样本，不重训）

背景
----
§2.7 / §3.1 已经把话说死：held-out donor 只是 mild shift，OOD AUROC 0.747
未达标，真正的检验需要外部队列。GSE290061 提供 3 个独立患者的 BCMA CAR-T
输注产品（p1/p2/p3_IP），但没有逐细胞三状态金标准。

因此本脚本做的是「可靠性迁移」而不是「准确率验证」：
  1. 用 GSE145809 全部产品细胞训练一个部署模型（conf 清洗后），冻结；
  2. 把该模型原样搬到 GSE290061 的三个 IP 样本（同一基因、同一 scaler、
     同一 PCA 变换），不重训；
  3. 在外部样本上同时用规则式三源打分（W1/W2/W3，无需训练），得到
     「融合标签 + margin + indeterminate」这一套无需金标准的内部参照；
  4. 报告：预测分布、置信度、indeterminate 比例、与三源融合的一致率、
     以及 Mahalanobis OOD 分数（到内部训练分布）。

输出
----
exp/results/e12_external.csv    逐细胞预测与三源标签
exp/results/e12_summary.json    汇总
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import anndata as ad
import scanpy as sc
import scipy.sparse as sp
import dccar
from sklearn.decomposition import PCA

import torch
import torch.nn as nn

torch.set_num_threads(4)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
CACHE = os.path.join(ROOT, "exp", "cache")
os.makedirs(CACHE, exist_ok=True)

N_HVG = 2000
N_EPOCH = 100
TAU = 0.05

t0 = time.time()
print("=" * 72)
print("E12 外部队列单次迁移（GSE290061）")
print("=" * 72)

# ---------------------------------------------------------------- 内部：训练部署模型
adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()
y = npz["hard"][mask].astype(np.int64)
donor = adata.obs["donor"].to_numpy()

sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat", layer="lognorm")
hvg = adata.var_names[adata.var["highly_variable"].to_numpy()].to_numpy()
Xi = adata[:, hvg].layers["lognorm"]
Xi = Xi.toarray() if hasattr(Xi, "toarray") else np.asarray(Xi)
mu, sd = Xi.mean(0), Xi.std(0) + 1e-8
Xi = np.clip((Xi - mu) / sd, -10, 10).astype(np.float32)
pca = PCA(n_components=50, random_state=dccar.RNG).fit(Xi)
Zi = pca.transform(Xi).astype(np.float32)
zmu, zsd = Zi.mean(0), Zi.std(0) + 1e-8
Zi = (Zi - zmu) / zsd

print(f"[inner] {Zi.shape[0]} cells, {len(hvg)} HVG, PC50")

# conf 清洗：在全量上做 leave-one-donor-out 的 OOF（e03d 缓存是折内训练集 OOF，不能直接回填）
print("[inner] computing full leave-one-donor-out OOF for confidence cleaning…")
est, cld, oof_all = dccar.cl_estimate(Zi, y, donor, n_epoch=N_EPOCH)
has_oof = True
if has_oof:
    conf = oof_all[np.arange(len(y)), y]
    keep = conf >= np.quantile(conf, 0.20)
    soft = oof_all[keep] / oof_all[keep].sum(1, keepdims=True)
    Ztr, ytr = Zi[keep], y[keep]
    prob_dep, model = dccar.train_mlp(Ztr, ytr, Zi[:8], seed=0, soft=soft,
                                      label_smooth=0.05, n_epoch=N_EPOCH, return_model=True)
else:
    Ztr, ytr, soft = Zi, y, None
    prob_dep, model = dccar.train_mlp(Ztr, ytr, Zi[:8], seed=0, n_epoch=N_EPOCH, return_model=True)
print(f"[inner] deploy model trained on {len(ytr)} cells (conf-cleaned={has_oof})")

# 内部训练分布（Mahalanobis 参考）
mu_z = Zi.mean(0)
cov_z = np.cov(Zi.T) + 1e-4 * np.eye(Zi.shape[1])
inv_cov = np.linalg.pinv(cov_z)

# ---------------------------------------------------------------- 外部：读 + QC
ext_path = os.path.join(ROOT, "data", "interim", "gse290061_raw.h5ad")
ext = ad.read_h5ad(ext_path)
print(f"[external] raw {ext.n_obs} cells x {ext.n_vars} genes")

ext, st = dccar.qc(ext, doublet=False, verbose=True)
print(f"[external] QC -> {ext.n_obs} cells")

# 只保留 IP 样本（3 个患者的输注产品）
ext = ext[ext.obs["tissue"] == "Infusion Product"].copy()
print(f"[external] IP samples: {sorted(ext.obs['patient'].unique())} / {ext.n_obs} cells")

sc.pp.normalize_total(ext, target_sum=1e4)
sc.pp.log1p(ext)
ext.layers["lognorm"] = ext.X.copy()

# 基因对齐
common = [g for g in hvg if g in ext.var_names]
print(f"[external] common HVG {len(common)} / {len(hvg)}")
ext = ext[:, common].copy()
# 内部 hvg 顺序重排
order = [list(hvg).index(g) for g in common]
mu_c, sd_c = mu[order], sd[order]
pca_c = pca.components_[:, order]  # PCA 输入维度对齐
zmu_c = zmu  # PCA 输出维度未变

Xe = ext.layers["lognorm"]
Xe = Xe.toarray() if hasattr(Xe, "toarray") else np.asarray(Xe)
Xe = np.clip((Xe - mu_c) / sd_c, -10, 10).astype(np.float32)
Ze = ((Xe - pca.mean_[order]) @ pca_c.T).astype(np.float32)
Ze = (Ze - zmu_c) / zsd
print(f"[external] latent {Ze.shape}")

# 部署模型预测
with torch.no_grad():
    p_ext = torch.softmax(model(torch.tensor(Ze)), 1).numpy()
pred_ext = p_ext.argmax(1)
conf_ext = p_ext.max(1)
# margin = top1 - top2
part = np.partition(p_ext, -2, axis=1)
margin_ext = part[:, -1] - part[:, -2]
indet_ext = margin_ext < TAU

# 三源规则打分（无需训练）
src = dccar.three_scores(ext)
P_f, hard_f, margin_f = dccar.combine_sources(src)
indet_f = margin_f < TAU

# OOD：Mahalanobis
d2 = np.einsum("ij,jk,ik->i", Ze - mu_z, inv_cov, Ze - mu_z)
maha = np.sqrt(np.maximum(d2, 0))

# 内部参照分布（供 Fig. 8d 与 S6 对照）
d2i = np.einsum("ij,jk,ik->i", Zi - mu_z, inv_cov, Zi - mu_z)
np.save(os.path.join(RES, "e12_internal_maha.npy"),
        np.sqrt(np.maximum(d2i, 0)).astype(np.float32))

# ---------------------------------------------------------------- 汇总
df = pd.DataFrame({
    "cell": ext.obs_names.to_numpy(),
    "patient": ext.obs["patient"].to_numpy(),
    "pred": pred_ext,
    "conf": conf_ext,
    "margin": margin_ext,
    "indet": indet_ext,
    "fused": hard_f,
    "fused_margin": margin_f,
    "fused_indet": indet_f,
    "maha": maha,
})
df.to_csv(os.path.join(RES, "e12_external.csv"), index=False)

rows = []
for p in sorted(df["patient"].unique()):
    g = df[df["patient"] == p]
    rows.append({
        "patient": p, "n": len(g),
        "frac_Eff": float((g.pred == 0).mean()),
        "frac_Ex": float((g.pred == 1).mean()),
        "frac_Mem": float((g.pred == 2).mean()),
        "mean_conf": float(g.conf.mean()),
        "indet_frac": float(g.indet.mean()),
        "agree_with_fused": float((g.pred == g.fused).mean()),
        "fused_indet_frac": float(g.fused_indet.mean()),
        "maha_median": float(g.maha.median()),
    })
tab = pd.DataFrame(rows)
print("\n" + "=" * 72)
print(tab.round(4).to_string(index=False))

summary = {
    "n_internal": int(len(y)),
    "n_external_ip": int(len(df)),
    "common_hvg": len(common),
    "per_patient": tab.to_dict("records"),
    "overall": {
        "agree_with_fused": float((df.pred == df.fused).mean()),
        "indet_frac_model": float(df.indet.mean()),
        "indet_frac_fused": float(df.fused_indet.mean()),
        "maha_median": float(df.maha.median()),
        "maha_p90": float(df.maha.quantile(0.9)),
    },
    "notes": [
        "外部队列无逐细胞三状态金标准，本表检验的是『迁移可靠性』，不是准确率",
        "三源规则打分不需要训练，因此可在外部队列直接构造内部参照",
        "特征标准化/PCA 用内部参数，外部只做 transform，符合『不重训』",
    ],
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e12_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n用时 {summary['runtime_sec']} s")
