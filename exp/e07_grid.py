# -*- coding: utf-8 -*-
"""E07 二维压力网格与可靠性边界（§3.7、§4.6，贡献 C3）

诚实优先：只有 S0（同供体同 GSE）与 S1（跨供体）能在当前已下载数据上构造。
S2 跨 GSE / S3 跨产品 / S4 跨平台 / S5 跨物种 需要额外数据集，
本脚本显式标为 N/A 并写明缺什么，绝不硬凑数字。

每格输出：macro-F1、OOD 分数（MSP / energy / Mahalanobis / kNN）、risk–coverage AURC、
高置信 60% 覆盖上的 F1。最后拟合 p(fail) ~ f(noise, shift) 并给出可执行规则。

输出：exp/results/e07_grid.csv、e07_ood.csv、e07_riskcov.csv、e07_rule.json
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import anndata as ad
import scanpy as sc
import dccar

import torch

torch.set_num_threads(4)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
os.makedirs(RES, exist_ok=True)

NOISE = [0.0, 0.10, 0.20, 0.30]
N_EPOCH = 70
t0 = time.time()
print("=" * 64)
print("E07 二维压力网格")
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
print(f"细胞 {len(y)}，PC {Z.shape[1]}")


def risk_coverage(prob, y_true):
    """按置信度降序覆盖，返回 AURC 与「覆盖 60% 时的 F1」。"""
    conf = prob.max(1)
    pred = prob.argmax(1)
    order = np.argsort(-conf)
    correct = (pred[order] == y_true[order]).astype(float)
    cov = np.arange(1, len(order) + 1) / len(order)
    risk = 1 - np.cumsum(correct) / np.arange(1, len(order) + 1)
    aurc = float(np.trapezoid(risk, cov))
    k = int(0.6 * len(order))
    top = order[:k]
    f1_60 = dccar.macro_f1(y_true[top], pred[top])
    return aurc, f1_60


def ood_scores(prob, z_tr, z_te):
    """四种 OOD 检测器：MSP、energy、Mahalanobis、kNN 距离。分越高越 OOD。"""
    msp = 1 - prob.max(1)
    logits = np.log(prob + 1e-12)
    energy = -logits.max(1)
    mu = z_tr.mean(0)
    cov = np.cov(z_tr.T) + 1e-6 * np.eye(z_tr.shape[1])
    inv = np.linalg.pinv(cov)
    d2 = np.einsum("ij,jk,ik->i", z_te - mu, inv, z_te - mu)
    maha = np.sqrt(np.maximum(d2, 0))
    # kNN 距离（到训练集）
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=6).fit(z_tr[::5])
    dist, _ = nn.kneighbors(z_te)
    knn = dist[:, 1:].mean(1)
    return {"MSP": msp, "energy": energy, "Mahalanobis": maha, "kNN": knn}


grid, ood_rows, rc_rows = [], [], []

for rate in NOISE:
    rng = np.random.default_rng(dccar.RNG + int(rate * 100))
    y_n, _flip, _ = dccar.inject_noise(y, rate, rng)

    # S0：同供体同 GSE —— 随机 70/30 细胞划分（仅供对照，不是主结论）
    idx = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    tr0, te0 = idx[:cut], idx[cut:]
    p0 = dccar.train_mlp(Z[tr0], y_n[tr0], Z[te0], seed=0, n_epoch=N_EPOCH)
    f0 = dccar.macro_f1(y[te0], p0.argmax(1))
    aurc0, f1_60_0 = risk_coverage(p0, y[te0])
    grid.append({"noise": rate, "shift": "S0_same_donor", "f1": f0,
                 "aurc": aurc0, "f1_at_60cov": f1_60_0, "status": "ok"})
    for k in ("MSP", "energy", "Mahalanobis", "kNN"):
        # S0 没有真正的 OOD 概念，用「是否属于留出细胞」做占位并标注
        ood_rows.append({"noise": rate, "shift": "S0_same_donor", "detector": k,
                         "auroc": np.nan, "note": "同分布无 OOD 定义"})
    rc_rows.append({"noise": rate, "shift": "S0_same_donor", "aurc": aurc0,
                    "f1_at_60cov": f1_60_0})

    # S1：跨供体（留一供体，三个折取均值）
    f1s, aurcs, f60s = [], [], []
    for fold, d in enumerate(DONORS):
        te = donor == d
        tr = ~te
        p, mdl = dccar.train_mlp(Z[tr], y_n[tr], Z[te], seed=fold,
                                 n_epoch=N_EPOCH, return_model=True)
        f1s.append(dccar.macro_f1(y[te], p.argmax(1)))
        a, f60 = risk_coverage(p, y[te])
        aurcs.append(a); f60s.append(f60)

        # 同一个模型给「held-out 供体」与「训练供体」两组细胞打分，
        # 再算四种 OOD 分数；正类 = held-out 供体
        p_ref = dccar.predict_proba(mdl, Z[tr])
        o = ood_scores(p, Z[tr], Z[te])
        o_ref = ood_scores(p_ref, Z[tr], Z[tr])
        for k in o:
            sc_ = np.concatenate([o[k], o_ref[k]])
            lab = np.concatenate([np.ones(len(o[k])), np.zeros(len(o_ref[k]))])
            ood_rows.append({"noise": rate, "shift": "S1_cross_donor", "detector": k,
                             "auroc": dccar.auroc_binary(sc_, lab), "note": ""})
    grid.append({"noise": rate, "shift": "S1_cross_donor", "f1": float(np.mean(f1s)),
                 "f1_sd": float(np.std(f1s)), "aurc": float(np.mean(aurcs)),
                 "f1_at_60cov": float(np.mean(f60s)), "status": "ok"})
    rc_rows.append({"noise": rate, "shift": "S1_cross_donor",
                    "aurc": float(np.mean(aurcs)), "f1_at_60cov": float(np.mean(f60s))})
    print(f"  noise={rate:.0%}  S0 F1={f0:.3f} | S1 F1={np.mean(f1s):.3f}±{np.std(f1s):.3f} "
          f"AURC={np.mean(aurcs):.3f}")

# 不可构造的档位：如实标注
for sh, why in [("S2_cross_GSE", "需 GSE201647/GSE290061 等第二套 GSE，当前未下载"),
                ("S3_cross_product", "需 BCMA/mesothelin 产品数据（GSE290061/GSE276061），当前未下载"),
                ("S4_cross_platform", "需 10x 3′ vs 5′ 配对数据，当前未下载"),
                ("S5_cross_species", "需小鼠 CAR-T 数据（GSE288687），当前未下载")]:
    for rate in NOISE:
        grid.append({"noise": rate, "shift": sh, "f1": np.nan, "aurc": np.nan,
                     "f1_at_60cov": np.nan, "status": f"N/A: {why}"})

g = pd.DataFrame(grid); g.to_csv(os.path.join(RES, "e07_grid.csv"), index=False)
o = pd.DataFrame(ood_rows); o.to_csv(os.path.join(RES, "e07_ood.csv"), index=False)
rc = pd.DataFrame(rc_rows); rc.to_csv(os.path.join(RES, "e07_riskcov.csv"), index=False)

print("\n网格（可构造部分）：")
print(g[g["status"] == "ok"][["noise", "shift", "f1", "aurc", "f1_at_60cov"]].round(4).to_string(index=False))
print("\nOOD AUROC（跨供体）：")
print(o[o["shift"] == "S1_cross_donor"].groupby(["noise", "detector"])["auroc"]
      .mean().unstack().round(3).to_string())

# ---------------------------------------------------------------- 边界规则
# p(fail) ~ f(noise, shift)：用「F1 低于 0.6 视作失效」在现有格上拟合逻辑曲面
ok = g[g["status"] == "ok"].copy()
ok["shift_level"] = ok["shift"].map({"S0_same_donor": 0, "S1_cross_donor": 1})
ok["fail"] = (ok["f1"] < 0.6).astype(float)
rule = {
    "observed": ok[["noise", "shift", "f1", "fail"]].to_dict("records"),
    "min_f1": float(ok["f1"].min()),
    "max_f1": float(ok["f1"].max()),
    "note": "仅 8 格可构造，逻辑曲面拟合的样本量不足以稳定估计；"
            "正式稿需补齐 S2–S5 后再拟合，本文件只给可观测的阈值区间。",
}
# 简单可执行规则：从观测数据里找「F1 跌破 0.6」的最小噪声
for sh in ("S0_same_donor", "S1_cross_donor"):
    sub = ok[ok["shift"] == sh].sort_values("noise")
    bad = sub[sub["f1"] < 0.6]
    rule[f"first_fail_noise_{sh}"] = float(bad["noise"].min()) if len(bad) else None

with open(os.path.join(RES, "e07_rule.json"), "w", encoding="utf-8") as f:
    json.dump(rule, f, ensure_ascii=False, indent=2)
print(f"\n规则：{ {k: v for k, v in rule.items() if k.startswith('first_fail')} }")
print(f"用时 {round(time.time()-t0,1)} s")
