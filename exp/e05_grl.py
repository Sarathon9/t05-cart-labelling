# -*- coding: utf-8 -*-
"""E05 供体不变表示与负对照（§3.5、§4.4，贡献 C2）

三个必报量，各自防一种审稿攻击：
1. donor 可识别性 AUROC —— 只在 held-out donor 上评（防「重代入过拟合」）：
   在冻结的 z 上训一个供体探针（仅用训练供体的 2 类），
   再算「held-out 细胞 vs 训练细胞」的可区分度。若表示真的去掉了供体，
   held-out 细胞在探针眼里应和训练细胞一样「面熟」→ AUROC≈0.5。
2. state F1/AUROC —— 状态判别力保留（防「把真信号洗掉了」）。
3. 谱系保留探针 —— CD4/CD8 谱系在 z 上仍可预测（同一攻击的第二道证据）。

输出：exp/results/e05_grl.csv、e05_lineage.csv、e05_summary.json
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import anndata as ad
import scanpy as sc
import dccar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
os.makedirs(RES, exist_ok=True)
torch.set_num_threads(4)

LAMBDAS = [0.0, 0.2, 1.0]
N_EPOCH = 120
Z_DIM = 64

t0 = time.time()
print("=" * 64)
print("E05 供体不变表示（GRL）+ 负对照")
print("=" * 64)

adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
assert list(npz["obs_names"]) == list(adata.obs_names)

mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()
y = npz["hard"][mask].astype(np.int64)
donor = adata.obs["donor"].to_numpy()

sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", layer="lognorm")
hv = adata.var["highly_variable"].to_numpy()
X = adata.layers["lognorm"][:, hv]
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10).astype(np.float32)
# 降到 50 PC 再进 encoder：CPU 上 2000 维会慢一个量级，且四个实验共用同一特征空间
from sklearn.decomposition import PCA
X = PCA(n_components=50, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
DONORS = sorted(pd.unique(donor))
print(f"细胞 {X.shape[0]}，特征 {X.shape[1]}，供体 {DONORS}")

# 谱系标签（CD4/CD8）：用 marker 模块打分取大者，作为「生物学是否被洗掉」的探针靶
cd8, _ = dccar.module_score(adata, dccar.LINEAGE["CD8"], "CD8")
cd4, _ = dccar.module_score(adata, dccar.LINEAGE["CD4"], "CD4")
lineage = (cd8 > cd4).astype(int)
print(f"谱系: CD8+ {lineage.mean():.2f} / CD4+ {1-lineage.mean():.2f}")


class _RevGrad(torch.autograd.Function):
    """真·梯度反转：前向恒等，反向把梯度乘以 −λ。

    之前写成 x*λ 只有前向缩放、没有反转，等价于「帮模型保留供体信息」，
    结果 donor AUROC 不降反升——这是 GRL 实现里最经典的错误。
    """

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class GRL(nn.Module):
    def __init__(self):
        super().__init__()
        self.lam = 0.0

    def forward(self, x):
        return _RevGrad.apply(x, self.lam)


class Net(nn.Module):
    def __init__(self, d_in, n_donor, z_dim=Z_DIM, hid=(256, 128)):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, hid[0]), nn.BatchNorm1d(hid[0]), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hid[0], hid[1]), nn.BatchNorm1d(hid[1]), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hid[1], z_dim),
        )
        self.grl = GRL()
        self.state_head = nn.Linear(z_dim, 3)
        self.donor_head = nn.Sequential(nn.Linear(z_dim, 32), nn.ReLU(), nn.Linear(32, n_donor))

    def forward(self, x):
        z = self.enc(x)
        return z, self.state_head(z), self.donor_head(self.grl(z))


def train_net(Xtr, ytr, dtr, lam_max, seed=0, n_epoch=N_EPOCH):
    torch.manual_seed(seed); np.random.seed(seed)
    uni_d = np.unique(dtr)
    d_map = {d: i for i, d in enumerate(uni_d)}
    dt_idx = np.array([d_map[d] for d in dtr])
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr, dtype=torch.long)
    dt = torch.tensor(dt_idx, dtype=torch.long)
    model = Net(Xtr.shape[1], len(uni_d))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    n, bs = len(Xtr), 256
    for ep in range(n_epoch):
        frac = ep / max(1, n_epoch - 1)
        model.grl.lam = lam_max * (1 / (1 + np.exp(-10 * (frac - 0.5))))
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            _z, out_s, out_d = model(Xt[idx])
            loss = ce(out_s, yt[idx])
            if lam_max > 0:
                loss = loss + 0.3 * ce(out_d, dt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def embed(model, Xa, bs=2048):
    model.eval()
    zs, ps, pds = [], [], []
    with torch.no_grad():
        for i in range(0, len(Xa), bs):
            z, ls, ld = model(torch.tensor(Xa[i:i + bs]))
            zs.append(z.numpy()); ps.append(torch.softmax(ls, 1).numpy())
            pds.append(torch.softmax(ld, 1).numpy())
    return np.vstack(zs), np.vstack(ps), np.vstack(pds)


def donor_probe_auroc(z_tr, dtr, z_te):
    """冻结表示上的供体探针：训练供体 2 类 logistic，看 held-out 细胞有多「陌生」。
    score = 1 - max prob；AUROC 正类 = held-out 细胞。表示若供体不变，AUROC≈0.5。"""
    from sklearn.linear_model import LogisticRegression

    uni = np.unique(dtr)
    if len(uni) != 2:
        return np.nan
    lab = (dtr == uni[1]).astype(int)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(z_tr, lab)
    p_tr = clf.predict_proba(z_tr)
    p_te = clf.predict_proba(z_te)
    fam = np.concatenate([1 - p_tr.max(1), 1 - p_te.max(1)])
    is_te = np.concatenate([np.zeros(len(z_tr)), np.ones(len(z_te))])
    return dccar.auroc_binary(fam, is_te)


def lineage_probe_auroc(z, lab):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    clf = LogisticRegression(max_iter=300)
    p = cross_val_predict(clf, z, lab, cv=3, method="predict_proba")[:, 1]
    return dccar.auroc_binary(p, lab)


def hsic_donor(z, dcat, max_n=2500, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(z), size=min(max_n, len(z)), replace=False)
    a, b = z[idx], dcat[idx]
    d2 = ((a[:, None, :] - a[None, :, :]) ** 2).sum(-1)
    sig = np.median(np.sqrt(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    K = np.exp(-d2 / (2 * sig ** 2))
    L = (b[:, None] == b[None, :]).astype(float)
    m = len(idx)
    H = np.eye(m) - 1.0 / m
    Kc, Lc = H @ K @ H, H @ L @ H
    return float((Kc * Lc).sum() / (m - 1) ** 2)


rows, lin_rows = [], []
for fold, held in enumerate(DONORS):
    te = donor == held
    tr = ~te
    Xtr, ytr, dtr = X[tr], y[tr], donor[tr]
    Xte, yte, dte = X[te], y[te], donor[te]

    # 基线 1：无校正（同 backbone 的 MLP）
    p_raw = dccar.train_mlp(Xtr, ytr, Xte, seed=fold, n_epoch=N_EPOCH)
    rows.append({"fold": held, "lam": 0.0, "method": "baseline_MLP",
                 "f1_state": dccar.macro_f1(yte, p_raw.argmax(1)),
                 "state_acc": float((p_raw.argmax(1) == yte).mean()),
                 "donor_auroc": np.nan, "hsic": np.nan})

    # 基线 2：按供体均值中心化（组件等价基线，无对抗）
    mu = {d: Xtr[dtr == d].mean(0) for d in np.unique(dtr)}
    Xtr_c = Xtr.copy()
    for d in np.unique(dtr):
        Xtr_c[dtr == d] -= mu[d]
    Xte_c = Xte - np.mean([mu[d] for d in mu], axis=0)
    p_ctr = dccar.train_mlp(Xtr_c, ytr, Xte_c, seed=fold, n_epoch=N_EPOCH)
    rows.append({"fold": held, "lam": np.nan, "method": "baseline_center",
                 "f1_state": dccar.macro_f1(yte, p_ctr.argmax(1)),
                 "state_acc": float((p_ctr.argmax(1) == yte).mean()),
                 "donor_auroc": np.nan, "hsic": np.nan})

    for lam in LAMBDAS:
        model = train_net(Xtr, ytr, dtr, lam, seed=fold)
        z_tr, _, _ = embed(model, Xtr)
        z_te, p_te, _ = embed(model, Xte)
        f1 = dccar.macro_f1(yte, p_te.argmax(1))
        d_auc = donor_probe_auroc(z_tr, dtr, z_te)
        h = hsic_donor(np.vstack([z_tr, z_te]),
                       np.concatenate([dtr, dte]))
        rows.append({"fold": held, "lam": lam,
                     "method": "no_GRL" if lam == 0 else "GRL",
                     "f1_state": f1,
                     "state_acc": float((p_te.argmax(1) == yte).mean()),
                     "donor_auroc": d_auc, "hsic": h})
        # 谱系保留（在 z 上能否预测 CD4/CD8）
        lin = lineage_probe_auroc(np.vstack([z_tr, z_te]),
                                  np.concatenate([lineage[tr], lineage[te]]))
        lin_rows.append({"fold": held, "lam": lam, "lineage_auroc": lin})
        print(f"  fold {held} λ={lam:<4} F1={f1:.4f} donorAUROC={d_auc:.4f} "
              f"HSIC={h:.3f} lineageAUROC={lin:.3f}")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "e05_grl.csv"), index=False)
pd.DataFrame(lin_rows).to_csv(os.path.join(RES, "e05_lineage.csv"), index=False)

print("\n按方法汇总：")
agg = df.groupby("method").agg(
    f1_mean=("f1_state", "mean"), f1_min=("f1_state", "min"),
    donor_auroc_mean=("donor_auroc", "mean"), hsic_mean=("hsic", "mean"),
).round(4)
print(agg.to_string())

grl_only = df[df["method"].isin(["no_GRL", "GRL"])]
by_lam = grl_only.groupby("lam").agg(f1=("f1_state", "mean"),
                                     donor_auroc=("donor_auroc", "mean"),
                                     hsic=("hsic", "mean")).round(4)
print("\nλ 扫描（Pareto 前沿）：")
print(by_lam.to_string())
by_lam.to_csv(os.path.join(RES, "e05_pareto.csv"))

summary = {
    "agg": agg.to_dict(),
    "by_lambda": by_lam.to_dict(),
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e05_summary.json"), "w", encoding="utf-8") as f:
    json.dump({k: str(v) for k, v in summary.items()}, f, ensure_ascii=False, indent=2)
print(f"\n用时 {summary['runtime_sec']} s")
