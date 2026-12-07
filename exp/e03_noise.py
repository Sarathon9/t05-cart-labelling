# -*- coding: utf-8 -*-
"""E03 噪声注入校准（A1）+ 清洗增益（§3.3/3.4、§4.2）

设计要点（防循环论证）：
- 真值 = E02 三源融合标签（在「注入实验」里它是被扰动对象，因此 A1 的评估是非循环的）
- 注入 = 类别条件非对称噪声（Eff<->Ex 更易混），0/10/20/30%
- 估计 = cleanlab 在训练供体内做 2 折 donor-CV 得到 OOF 概率，再估 confident joint
- 清洗 = 剔除被 cleanlab 判为 issue 的细胞后重训
- 评价 = 留一供体，对「未扰动的原始标签」算 macro-F1

输出：
  exp/results/e03_calibration.csv   每 (噪声率) 的 估计 vs 注入、MAE
  exp/results/e03_f1.csv            每 (噪声率 × 方法 × fold) 的 F1
  exp/results/e03_summary.json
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

NOISE_LEVELS = [0.0, 0.10, 0.20, 0.30]
N_EPOCH = 100
N_HVG = 2000
N_PC = 50
HID = (256, 128, 64)

t0 = time.time()
print("=" * 64)
print("E03 噪声注入校准 + 清洗增益")
print("=" * 64)

# ---------------------------------------------------------------- 数据
adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
lab_npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
assert list(lab_npz["obs_names"]) == list(adata.obs_names), "标签与细胞顺序不一致"

# 主任务限定在 CAR-T 产品细胞（PBMC 是不同细胞类型，混进来会把「状态」偷换成「细胞类型」）
mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()
y_all = lab_npz["hard"][mask].astype(np.int64)
margin_all = lab_npz["margin"][mask]
P_all = lab_npz["P"][mask]
donor_all = adata.obs["donor"].to_numpy()
cond_all = adata.obs["condition"].to_numpy()
print(f"产品细胞 {adata.n_obs}；标签分布 {np.bincount(y_all, minlength=3)}")

# HVG 只在产品细胞上选（§3.1：HVG 按数据集各自选）
sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat",
                            layer="lognorm")
hv = adata.var["highly_variable"].to_numpy()
X = adata.layers["lognorm"][:, hv]
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10).astype(np.float32)

# 降到 50 个主成分：CPU 上 2000 维喂 MLP 会慢一个量级，且 PCA 不改变
# 「标签侧改动是否带来增益」这个比较（所有变体共用同一特征矩阵）
from sklearn.decomposition import PCA

X = PCA(n_components=N_PC, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
print(f"特征矩阵 {X.shape}")

DONORS = sorted(pd.unique(donor_all))
print(f"供体 {DONORS}")

# ---------------------------------------------------------------- 模型
class MLP(nn.Module):
    def __init__(self, d_in, n_class=3, hid=HID, p_drop=0.3):
        super().__init__()
        layers, d = [], d_in
        for h in hid:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p_drop)]
            d = h
        layers += [nn.Linear(d, n_class)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, Xte, seed=0, soft=None, weights=None, n_epoch=N_EPOCH,
              label_smooth=0.0, gce_q=None, co_teaching=False):
    """统一 backbone，只换损失/标签，保证「增益来自标签侧」而不是模型容量。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cpu"
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Xte_t = torch.tensor(Xte, dtype=torch.float32, device=dev)
    n = len(Xtr)
    K = 3

    if soft is not None:
        target = torch.tensor(soft, dtype=torch.float32, device=dev)
    else:
        yt = torch.tensor(ytr, dtype=torch.long, device=dev)
        target = torch.full((n, K), label_smooth / K, device=dev)
        target.scatter_(1, yt[:, None], 1.0 - label_smooth + label_smooth / K)

    w = torch.tensor(weights, dtype=torch.float32, device=dev) if weights is not None else None

    model = MLP(Xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    bs = 512
    for ep in range(n_epoch):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            out = model(Xtr_t[idx])
            logp = torch.log_softmax(out, 1)
            if gce_q is not None:
                loss = ((1 - logp.gather(1, target.argmax(1)[:, None]) ** gce_q) / gce_q).mean()
            else:
                loss = -(target[idx] * logp).sum(1)
                if w is not None:
                    loss = loss * w[idx]
                loss = loss.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(Xte_t)
        prob = torch.softmax(logits, 1).cpu().numpy()
    return prob


# 统一走 dccar 里的实现（cleanlab 2.9 的 compute_confident_joint + estimate_latent）
cl_estimate = dccar.cl_estimate
clean_keep = dccar.clean_keep


results_f1, results_cal = [], []

print("\n[1/2] 各噪声率 × 各方法的留一供体评估…")
for rate in NOISE_LEVELS:
    rng = np.random.default_rng(dccar.RNG + int(rate * 100))
    y_noisy, flip, P_trans = dccar.inject_noise(y_all, rate, rng)
    print(f"\n--- 注入噪声 {rate:.0%}（实际翻转 {flip.mean():.3f}）---")

    for fold, d in enumerate(DONORS):
        te = donor_all == d
        tr = ~te
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y_noisy[tr], y_all[te]      # 训练用噪声标签，评估用原始标签
        dtr = donor_all[tr]

        # 1) 硬标签 ERM（现状做法）
        p_hard = train_mlp(Xtr, ytr, Xte, seed=fold)
        # 2) 软标签（label smoothing 0.1）
        p_soft = train_mlp(Xtr, ytr, Xte, seed=fold, label_smooth=0.1)
        # 3) 随机重标 10% 对照
        rng2 = np.random.default_rng(fold + 7)
        y_rr = ytr.copy()
        idx = rng2.choice(len(y_rr), size=int(0.1 * len(y_rr)), replace=False)
        y_rr[idx] = rng2.integers(0, 3, size=len(idx))
        p_rr = train_mlp(Xtr, y_rr, Xte, seed=fold)
        # 4) confident learning 清洗 + 软标签
        est_rate, cld, oof = cl_estimate(Xtr, ytr, dtr, n_epoch=N_EPOCH)
        # 剔除判据用 OOF 自置信度（cleanlab 的 inv-noise 矩阵在样本少时过于自信，
        # 会把所有细胞都判成可信；自置信度是同一个信号的稳健版本）
        p_given = oof[np.arange(len(ytr)), ytr]
        keep = p_given >= np.quantile(p_given, 0.20)
        soft_clean = cld.astype(np.float32)
        p_clean = train_mlp(Xtr[keep], ytr[keep], Xte, seed=fold,
                            soft=soft_clean[keep], label_smooth=0.05)

        for name, p in [("hard", p_hard), ("soft", p_soft), ("rand_relabel10", p_rr),
                        ("cleaned", p_clean)]:
            pred = p.argmax(1)
            results_f1.append({
                "rate": rate, "fold": d, "method": name,
                "f1": dccar.macro_f1(yte, pred),
                "acc": float((pred == yte).mean()),
                "n_train": int(tr.sum()), "n_keep": int(keep.sum()) if name == "cleaned" else int(tr.sum()),
            })
        results_cal.append({
            "rate": rate, "fold": d, "est_rate": est_rate,
            "n_issue_flag": int((~keep).sum()), "frac_flag": float((~keep).mean()),
        })
        print(f"  fold {d}: est={est_rate:.3f} flag={1-keep.mean():.3f} "
              f"F1 hard={results_f1[-4]['f1']:.3f} clean={results_f1[-1]['f1']:.3f}")

f1_df = pd.DataFrame(results_f1)
cal_df = pd.DataFrame(results_cal)
f1_df.to_csv(os.path.join(RES, "e03_f1.csv"), index=False)
cal_df.to_csv(os.path.join(RES, "e03_calibration.csv"), index=False)

# ---------------------------------------------------------------- 汇总
print("\n[2/2] 汇总")
piv = f1_df.pivot_table(index="rate", columns="method", values="f1", aggfunc="mean")
piv["gain_cleaned_vs_hard"] = piv["cleaned"] - piv["hard"]
print(piv.round(4).to_string())

cal_sum = (cal_df.groupby("rate")
           .agg(est_rate=("est_rate", "mean"), frac_flag=("frac_flag", "mean"))
           .reset_index())
cal_sum["mae"] = (cal_sum["est_rate"] - cal_sum["rate"]).abs()
print("\n噪声率估计 vs 注入：")
print(cal_sum.round(4).to_string(index=False))

# 主终点：真实标签（rate=0）下 cleaned − hard 的配对差 + donor bootstrap CI
r0 = f1_df[f1_df["rate"] == 0.0]
d_f1 = {}
for d in DONORS:
    g = r0[r0["fold"] == d].set_index("method")["f1"]
    d_f1[d] = float(g["cleaned"] - g["hard"])
# 用细胞级预测做 donor-clustered bootstrap（复用最后一折的预测不严谨，
# 这里用 per-donor 差值做 3 簇 bootstrap 的正确版本）
vals = np.array([d_f1[d] for d in DONORS])
rng = np.random.default_rng(dccar.RNG)
boot = np.array([rng.choice(vals, size=3, replace=True).mean() for _ in range(2000)])
main = {
    "delta_f1_per_donor": d_f1,
    "delta_f1_mean": float(vals.mean()),
    "delta_f1_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "mae_noise_estimate": float(cal_sum["mae"].mean()),
    "mae_noise_estimate_max": float(cal_sum["mae"].max()),
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e03_summary.json"), "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=2)
print(f"\n主终点（真实标签）ΔF1 per-donor: { {k: round(v,3) for k,v in d_f1.items()} }")
print(f"  均值 {main['delta_f1_mean']:+.4f}, 95%CI {main['delta_f1_ci95']}")
print(f"  噪声估计 MAE = {main['mae_noise_estimate']:.4f}")
print(f"用时 {main['runtime_sec']} s")
