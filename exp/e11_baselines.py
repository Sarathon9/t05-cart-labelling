# -*- coding: utf-8 -*-
"""E11 与 state-of-the-art 的对照实验（补 JBI 审稿必问的"强基线"缺口）

设计铁律
--------
1. 所有方法共用同一套 leave-one-donor-out 三折、同一噪声注入种子、
   同一特征矩阵维度、同一 MLP 结构（dccar 里那套 256-128-64）。
2. 一次只改一个变量：
   - 表征层：PCA50（本文）vs Harmony 校正后的 PCA50（SoA 整合）
   - 标签层：hard（不清洗）vs GCE vs Co-teaching vs 本文 conf_soft
3. Harmony 是 transductive 全局校正（含测试供体），脚本里如实标注；
   它的作用是回答"换个更强的表征，结论会不会翻"，不是主张我们更好。

输出
----
exp/results/e11_baselines.csv   逐 (repr, method, noise, fold) 明细
exp/results/e11_summary.json    汇总（含各噪声档均值与相对 hard 增益）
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

torch.set_num_threads(4)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
CACHE = os.path.join(ROOT, "exp", "cache")
os.makedirs(CACHE, exist_ok=True)

SMOKE = os.environ.get("E11_SMOKE") == "1"
NOISE = [0.0] if SMOKE else [0.0, 0.10, 0.20, 0.30]
FOLD_LIMIT = 1 if SMOKE else 999
N_EPOCH = 100
BS = 512
GCE_Q = 0.7          # GCE 的标准 q
CT_KEEP = 0.8        # co-teaching 每批保留比例
CT_WARMUP = 10       # 前 10 个 epoch 双网各学全量

t0 = time.time()
print("=" * 72)
print("E11 强基线对照：表征层 + 标签层")
print("=" * 72)

# ---------------------------------------------------------------- 数据
adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()

y = npz["hard"][mask].astype(np.int64)
donor = adata.obs["donor"].to_numpy()
DONORS = sorted(pd.unique(donor))

sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", layer="lognorm")
X = adata.layers["lognorm"][:, adata.var["highly_variable"].to_numpy()]
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10).astype(np.float32)
Z = PCA(n_components=50, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
print(f"细胞 {Z.shape[0]}，PC {Z.shape[1]}，供体 {DONORS}")

# ---------------------------------------------------------------- Harmony 表征
HCACHE = os.path.join(CACHE, "e11_harmony50.npy")
if os.path.exists(HCACHE):
    ZH = np.load(HCACHE)
    print(f"[harmony] 读缓存 {ZH.shape}")
else:
    import harmonypy
    print("[harmony] 全局校正 PCA50（按 donor）…")
    meta = pd.DataFrame({"donor": donor})
    ho = harmonypy.run_harmony(Z, meta, ["donor"], verbose=False, max_iter_harmony=20)
    # 0.2.0 的 Z_corr 形状是 (n_pc, n_cells)
    zc = np.asarray(ho.Z_corr)
    if zc.shape[0] == Z.shape[1] and zc.shape[1] == Z.shape[0]:
        zc = zc.T
    ZH = zc.astype(np.float32)
    ZH = (ZH - ZH.mean(0)) / (ZH.std(0) + 1e-8)
    np.save(HCACHE, ZH)
    print(f"[harmony] 完成 {ZH.shape}")

# ---------------------------------------------------------------- co-teaching
def build_net(d_in):
    layers, d = [], d_in
    for h in (256, 128, 64):
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]
        d = h
    layers += [nn.Linear(d, 3)]
    return nn.Sequential(*layers)


def train_coteaching(Xtr, ytr, Xte, keep=CT_KEEP, n_epoch=N_EPOCH, seed=0, bs=BS):
    """标准 co-teaching（Han et al. 2018）：双网交叉选小 loss 样本互相教学。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(np.asarray(ytr), dtype=torch.long)
    Xe = torch.tensor(Xte, dtype=torch.float32)
    netA, netB = build_net(Xtr.shape[1]), build_net(Xtr.shape[1])
    optA = torch.optim.Adam(netA.parameters(), lr=1e-3, weight_decay=1e-4)
    optB = torch.optim.Adam(netB.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(ytr)
    for ep in range(n_epoch):
        netA.train(); netB.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            xb, yb = Xt[idx], yt[idx]
            if ep < CT_WARMUP:
                pA, pB = netA(xb), netB(xb)
                lA = F.cross_entropy(pA, yb); lB = F.cross_entropy(pB, yb)
                optA.zero_grad(); lA.backward(); optA.step()
                optB.zero_grad(); lB.backward(); optB.step()
                continue
            k = max(1, int(keep * len(idx)))
            with torch.no_grad():
                la = F.cross_entropy(netA(xb), yb, reduction="none")
                lb = F.cross_entropy(netB(xb), yb, reduction="none")
            selA = torch.argsort(la)[:k]   # A 眼里干净 → 教 B
            selB = torch.argsort(lb)[:k]   # B 眼里干净 → 教 A
            lBv = F.cross_entropy(netB(xb[selA]), yb[selA])
            optB.zero_grad(); lBv.backward(); optB.step()
            lAv = F.cross_entropy(netA(xb[selB]), yb[selB])
            optA.zero_grad(); lAv.backward(); optA.step()
    netA.eval()
    with torch.no_grad():
        prob = torch.softmax(netA(Xe), 1).numpy()
    return prob


# ---------------------------------------------------------------- 跑网格
rows = []
P_CSV = os.path.join(RES, "e11_baselines.partial.csv")
done = set()
if os.path.exists(P_CSV):
    _p = pd.read_csv(P_CSV)
    rows = _p.to_dict("records")
    done = {(r["repr"], r["method"], r["noise"], r["fold"]) for r in rows}
    print(f"续跑：已完成 {len(done)} 格")


def flush():
    pd.DataFrame(rows).to_csv(P_CSV, index=False)


def run_one(repr_name, Zmat, method, ytr_n, Xte, yte, seed, oof=None):
    if method in ("hard", "gce", "conf_soft"):
        if method == "hard":
            p = dccar.train_mlp(Zmat, ytr_n, Xte, seed=seed, n_epoch=N_EPOCH)
        elif method == "gce":
            p = dccar.train_mlp(Zmat, ytr_n, Xte, seed=seed, n_epoch=N_EPOCH, gce_q=GCE_Q)
        else:  # conf_soft
            keep = oof[np.arange(len(ytr_n)), ytr_n] >= np.quantile(
                oof[np.arange(len(ytr_n)), ytr_n], 0.20)
            soft = oof[keep] / oof[keep].sum(1, keepdims=True)
            p = dccar.train_mlp(Zmat[keep], ytr_n[keep], Xte, seed=seed, soft=soft,
                                label_smooth=0.05, n_epoch=N_EPOCH)
    elif method == "coteaching":
        p = train_coteaching(Zmat, ytr_n, Xte, seed=seed)
    else:
        raise ValueError(method)
    return p.argmax(1)


for rate in NOISE:
    rng = np.random.default_rng(dccar.RNG + int(rate * 100))
    y_n, _flip, _ = dccar.inject_noise(y, rate, rng)
    for fold, d in enumerate(DONORS):
        if fold >= FOLD_LIMIT:
            continue
        te = donor == d
        tr = ~te
        ytr_n, yte = y_n[tr], y[te]
        # OOF（conf_soft 用），复用 e03d 缓存
        cpath = os.path.join(CACHE, f"e03d_oof_r{int(rate*100)}_{d}.npz")
        oof = np.load(cpath)["oof"] if os.path.exists(cpath) else None

        jobs = [
            ("pca", "hard", Z),
            ("pca", "gce", Z),
            ("pca", "coteaching", Z),
        ]
        if oof is not None:
            jobs.append(("pca", "conf_soft", Z))
        if rate in (0.0, 0.20):  # Harmony 只在两档上跑，控制 CPU 时间
            jobs += [("harmony", "hard", ZH)]

        for repr_name, method, Zmat in jobs:
            key = (repr_name, method, rate, d)
            if key in done:
                continue
            pred = run_one(repr_name, Zmat[tr], method, ytr_n, Zmat[te], yte,
                           fold, oof if (oof is not None and method == "conf_soft") else None)
            f1 = dccar.macro_f1(yte, pred)
            acc = float((pred == yte).mean())
            rows.append({"repr": repr_name, "method": method, "noise": rate,
                         "fold": d, "f1": f1, "acc": acc})
            flush()
            print(f"  r={rate:.0%} {d} {repr_name:8s} {method:11s} F1={f1:.4f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "e11_baselines.csv"), index=False)

# ---------------------------------------------------------------- 汇总
piv = df.pivot_table(index=["repr", "method"], columns="noise", values="f1", aggfunc="mean")
print("\n" + "=" * 72)
print("macro-F1（三折均值）")
print(piv.round(4).to_string())

base = piv.loc[("pca", "hard")]      # Series, index = noise 档
summary = {
    "note": "统一 LOO-donor 三折、同一 MLP、同一噪声种子；只改表征或标签处理",
    "f1_table": {f"{r}/{m}": {str(k): float(v) for k, v in row.items()}
                 for (r, m), row in piv.iterrows()},
    "gain_vs_pca_hard": {f"{r}/{m}": {str(k): float(row[k] - base[k]) for k in piv.columns}
                         for (r, m), row in piv.iterrows() if (r, m) != ("pca", "hard")},
    "settings": {"n_epoch": N_EPOCH, "gce_q": GCE_Q, "ct_keep": CT_KEEP,
                 "ct_warmup": CT_WARMUP, "harmony_transductive": True,
                 "harmony_rates": [0.0, 0.20]},
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e11_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n相对 pca/hard 的增益")
g = piv.sub(base, axis=1)
print(g.round(4).to_string())
print(f"\n用时 {summary['runtime_sec']} s")
