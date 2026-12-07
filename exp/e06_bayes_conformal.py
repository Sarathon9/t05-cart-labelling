# -*- coding: utf-8 -*-
"""E06 层次贝叶斯 + 共形预测 + 校准（§3.6、§4.5，贡献 C3）

三件事：
1) 层次贝叶斯（numpyro VI）：logit = z·W + α + u_donor，u~N(0,σ_u²)；
   报 VPC = σ_u²/(σ_u²+π²/3)，这是「供体效应到底有多大」的定量答案。
2) 不确定性分解：MC 采样得 epistemic（均值概率的熵）与 aleatoric（各样本熵的均值）。
3) Mondrian 共形：按供体分层标定，α=0.1，报覆盖率偏差与平均预测集大小。

输出：exp/results/e06_vpc.json、e06_conformal.csv、e06_calibration.csv、e06_summary.json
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

ALPHA = 0.1
N_PC = 50
t0 = time.time()
print("=" * 64)
print("E06 层次贝叶斯 + 共形预测")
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

Z = PCA(n_components=N_PC, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
DONORS = sorted(pd.unique(donor))
DIDX = np.array([DONORS.index(d) for d in donor])
print(f"细胞 {len(y)}，PC {Z.shape[1]}，供体 {DONORS}")

# ---------------------------------------------------------------- 1) 层次贝叶斯
print("\n[1/3] 层次贝叶斯 SVI…")
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
import jax
import jax.numpy as jnp
from jax import random

numpyro.set_host_device_count(1)
K, D, ND = 3, Z.shape[1], len(DONORS)

Zt = jnp.asarray(Z)
yt = jnp.asarray(y)
dt = jnp.asarray(DIDX)


def model(Z, y=None, d=None):
    W = numpyro.sample("W", dist.Normal(0.0, 0.3).expand([D, K]).to_event(2))
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 1.0).expand([K]).to_event(1))
    sigma_u = numpyro.sample("sigma_u", dist.HalfNormal(1.0))
    u = numpyro.sample("u", dist.Normal(0.0, sigma_u).expand([ND, K]).to_event(1))
    logits = Z @ W + alpha + u[d]
    numpyro.sample("obs", dist.Categorical(logits=logits), obs=y)


guide = AutoNormal(model)
svi = SVI(model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
rng = random.PRNGKey(dccar.RNG)
N_STEP = 2500
losses = []
# numpyro 0.22：必须先 svi.init 得到 state，再逐步 update（旧接口把 rng 当 state，会报 rng_key 属性错）
svi_state = svi.init(rng, Zt, yt, dt)
for i in range(N_STEP):
    svi_state, loss = svi.update(svi_state, Zt, yt, dt)
    losses.append(float(loss))
    if (i + 1) % 500 == 0:
        print(f"  step {i+1}: ELBO {loss:.1f}")

params = svi.get_params(svi_state)
post = guide.sample_posterior(random.PRNGKey(7), params, sample_shape=(300,))
sig = np.asarray(post["sigma_u"])            # (300,)
vpc = sig ** 2 / (sig ** 2 + np.pi ** 2 / 3)
vpc_mean, vpc_lo, vpc_hi = (float(vpc.mean()), float(np.percentile(vpc, 2.5)),
                           float(np.percentile(vpc, 97.5)))
print(f"  σ_u = {sig.mean():.3f} → VPC = {vpc_mean:.3f} [{vpc_lo:.3f}, {vpc_hi:.3f}]")

# 预测分布（取 200 个后验样本算 epistemic/aleatoric）
W_s = np.asarray(post["W"])                  # (S, D, K)
a_s = np.asarray(post["alpha"])              # (S, K)
u_s = np.asarray(post["u"])                  # (S, ND, K)
S = 200
logits_s = np.einsum("nd,sdk->snk", Z, W_s[:S])      # (S, N, 3)
logits_s = logits_s + a_s[:S][:, None, :]            # (S, 1, 3)
logits_s = logits_s + u_s[:S][:, dt, :]              # (S, N, 3)
logits_s -= logits_s.max(-1, keepdims=True)
p_s = np.exp(logits_s); p_s /= p_s.sum(-1, keepdims=True)   # (S,N,K)
p_mean = p_s.mean(0)
eps_ent = -(p_mean * np.log(p_mean + 1e-12)).sum(1)
ale_ent = (-(p_s * np.log(p_s + 1e-12)).sum(-1)).mean(0)
print(f"  epistemic 熵均值 {eps_ent.mean():.3f}，aleatoric 熵均值 {ale_ent.mean():.3f}")

# ---------------------------------------------------------------- 2) 共形
print("\n[2/3] Mondrian 共形（按供体分层）…")
conf_rows, cal_rows = [], []
for fold, held in enumerate(DONORS):
    te = donor == held
    tr = ~te
    # 在训练供体内再切一半做标定集（保证与拟合集不相交）
    rngb = np.random.default_rng(dccar.RNG + fold)
    tr_idx = np.where(tr)[0]
    rngb.shuffle(tr_idx)
    half = len(tr_idx) // 2
    fit_idx, cal_idx = tr_idx[:half], tr_idx[half:]

    p_cal = dccar.train_mlp(Z[fit_idx], y[fit_idx], Z[cal_idx], seed=fold, n_epoch=100)
    p_te = dccar.train_mlp(Z[fit_idx], y[fit_idx], Z[te], seed=fold, n_epoch=100)

    # Mondrian：按标定集里的供体分组各自求分位数，取最保守（最大）的那个
    qs = []
    for d in np.unique(donor[cal_idx]):
        m = donor[cal_idx] == d
        s = 1 - p_cal[m, y[cal_idx][m]]        # 非一致性分数
        n = m.sum()
        q = np.ceil((n + 1) * (1 - ALPHA)) / n
        qs.append(float(np.quantile(s, min(q, 1.0))))
    q_hat = max(qs)
    p_glob = dccar.train_mlp(Z[fit_idx], y[fit_idx], Z[cal_idx], seed=fold, n_epoch=100)
    s_all = 1 - p_glob[np.arange(len(cal_idx)), y[cal_idx]]
    n_all = len(cal_idx)
    q_glob = float(np.quantile(s_all, min(np.ceil((n_all + 1) * (1 - ALPHA)) / n_all, 1.0)))

    for tag, q in (("Mondrian", q_hat), ("global", q_glob)):
        sets = (1 - p_te) <= q                     # 预测集
        cover = sets[np.arange(len(y[te])), y[te]]
        conf_rows.append({
            "fold": held, "method": tag, "alpha": ALPHA,
            "coverage": float(cover.mean()),
            "coverage_dev": float(cover.mean() - (1 - ALPHA)),
            "mean_set_size": float(sets.sum(1).mean()),
            "q_hat": q,
        })
    cal_rows.append({"fold": held,
                     "ece": dccar.ece_score(p_te, y[te]),
                     "acc": float((p_te.argmax(1) == y[te]).mean()),
                     "mean_conf": float(p_te.max(1).mean())})
    print(f"  fold {held}: coverage(M)={conf_rows[-2]['coverage']:.3f} "
          f"set={conf_rows[-2]['mean_set_size']:.2f} | ECE={cal_rows[-1]['ece']:.3f}")

cf = pd.DataFrame(conf_rows); cf.to_csv(os.path.join(RES, "e06_conformal.csv"), index=False)
ca = pd.DataFrame(cal_rows); ca.to_csv(os.path.join(RES, "e06_calibration.csv"), index=False)
print("\n共形汇总：")
print(cf.groupby("method")[["coverage", "coverage_dev", "mean_set_size"]].mean().round(4).to_string())
print("\n校准：")
print(ca[["fold", "ece", "acc", "mean_conf"]].round(4).to_string(index=False))

# ---------------------------------------------------------------- 3) 保存
np.savez_compressed(os.path.join(ROOT, "data", "interim", "bayes_preds.npz"),
                    p_mean=p_mean.astype(np.float32),
                    epistemic=eps_ent.astype(np.float32),
                    aleatoric=ale_ent.astype(np.float32),
                    y=y, donor=donor)

summary = {
    "vpc": {"mean": vpc_mean, "ci95": [vpc_lo, vpc_hi], "sigma_u": float(sig.mean())},
    "entropy": {"epistemic": float(eps_ent.mean()), "aleatoric": float(ale_ent.mean())},
    "conformal": cf.groupby("method")[["coverage", "coverage_dev", "mean_set_size"]].mean().round(4).to_dict(),
    "ece_mean": float(ca["ece"].mean()),
    "final_elbo": losses[-1],
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e06_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n用时 {summary['runtime_sec']} s")
