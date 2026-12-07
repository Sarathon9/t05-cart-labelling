# -*- coding: utf-8 -*-
"""E03d 清洗臂的「按什么剔」对照：模型自置信度 vs 标注阶段票数

背景
----
E03c 的清洗臂按「OOF 自置信度最低 20%」剔除，跨供体 ΔF1 = +0.012。
A3 人评发现真正的错标集中在 n_votes==1（三源里只有一个支持融合标签）那一层，
该层占总体 14.2%，而在人判确定的子集里错误率 57.7%。若属实，则「按模型自信剔 20%」
是在错误的维度上筛，剔除的错误比例不会高。

本脚本做一个 2×2 因子对照（剔除规则 × 目标类型），外加一个预算对齐臂：

    规则                预算        目标
    hard                —          硬标签（不清洗，基线）
    conf_hard           剔 20%     硬标签
    conf_soft           剔 20%     OOF 软标签      ← 已发表口径（E03c）
    vote_hard           剔 14.2%   硬标签          n_votes==1 全剔
    vote_soft           剔 14.2%   OOF 软标签
    vote20_hard         剔 20%     硬标签          票数优先、margin 次序，预算对齐 conf

同时记录「错误清除」的 precision / recall —— 注入噪声后真值已知，可直接算：
    recall    = 被剔除的错标 / 全部错标
    precision = 被剔除的错标 / 全部被剔除
这是回答「方法没用 vs 方法用错了」的直接证据。

口径
----
- 数据、特征、折划分、噪声注入种子、backbone、轮数全部与 E03c 一致（N_EPOCH=100）。
- 票数在**融合标签**上计算（分析师在现实中拿到的就是融合标签 + 三源），
  与注入噪声无关，因此不存在用真值作弊。
- margin 是标注阶段的融合间隔（dccar.combine_sources），不是训练出来的模型置信度。

输出
----
exp/results/e03d_arms.csv      逐 (rate, fold, arm) 明细
exp/results/e03d_diag.csv      逐 (rate, fold, arm) 的剔除诊断
exp/results/e03d_summary.json  汇总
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
from sklearn.decomposition import PCA

torch.set_num_threads(4)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
CACHE = os.path.join(ROOT, "exp", "cache")
os.makedirs(CACHE, exist_ok=True)

NOISE = [0.0, 0.10, 0.20, 0.30]
N_EPOCH = 100
CONF_Q = 0.20          # 置信度臂的剔除预算（与 E03c 一致）
VOTE20_Q = 0.20        # 预算对齐臂
RATES = ["0.0", "0.1", "0.2", "0.3"]

t0 = time.time()
print("=" * 72)
print("E03d 清洗臂对照：置信度 vs 票数")
print("=" * 72)

# ---------------- 数据（与 E03c 完全一致） ----------------
adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
mask = (adata.obs["cell_type"] == "CART").to_numpy()
adata = adata[mask].copy()

y = npz["hard"][mask].astype(np.int64)
margin = npz["margin"][mask].astype(np.float32)
donor = adata.obs["donor"].to_numpy()

srcs = np.stack([npz[f"P_W{i}"][mask].argmax(1) for i in (1, 2, 3)], axis=1)
votes = (srcs == y[:, None]).sum(1)
vc = np.bincount(votes, minlength=4)
print(f"票数分布 1/2/3 = {vc[1]} / {vc[2]} / {vc[3]} "
      f"({vc[1]/vc[1:].sum():.3f} / {vc[2]/vc[1:].sum():.3f} / {vc[3]/vc[1:].sum():.3f})")

sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", layer="lognorm")
X = adata.layers["lognorm"][:, adata.var["highly_variable"].to_numpy()]
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10).astype(np.float32)
X = PCA(n_components=50, random_state=dccar.RNG).fit_transform(X).astype(np.float32)
X = (X - X.mean(0)) / (X.std(0) + 1e-8)
DONORS = sorted(pd.unique(donor))
print(f"细胞 {X.shape[0]}，特征 {X.shape[1]}，供体 {DONORS}")

# 预算对齐臂的优先级在每折训练集内单独排（全局排会让各折保留比例漂移）


def diag(keep, y_noisy, y_true, v_sub):
    removed = ~keep
    err = y_noisy != y_true
    n_err = int(err.sum())
    hit = int((removed & err).sum())
    return {
        "n_train": int(len(keep)),
        "n_keep": int(keep.sum()),
        "keep_frac": float(keep.mean()),
        "n_err": n_err,
        "err_rate_before": float(n_err / len(keep)),
        "n_removed": int(removed.sum()),
        "removed_err": hit,
        "removal_precision": float(hit / removed.sum()) if removed.sum() else float("nan"),
        "removal_recall": float(hit / n_err) if n_err else float("nan"),
        "err_rate_after": float((err & keep).sum() / keep.sum()),
        "removed_vote1": int((removed & (v_sub == 1)).sum()),
        "vote1_frac_removed": float(((removed & (v_sub == 1)).sum() / max((v_sub == 1).sum(), 1))),
    }


rows, diags = [], []

# 断点续跑：每个臂算完立刻落盘，重跑时跳过已完成的 (rate, fold, arm)
P_ARMS = os.path.join(RES, "e03d_arms.partial.csv")
P_DIAG = os.path.join(RES, "e03d_diag.partial.csv")
done = set()
if os.path.exists(P_ARMS):
    _prev = pd.read_csv(P_ARMS)
    rows = _prev.to_dict("records")
    done = {(r["rate"], r["fold"], r["arm"]) for r in rows}
    if os.path.exists(P_DIAG):
        diags = pd.read_csv(P_DIAG).to_dict("records")
    print(f"续跑：已有 {len(done)} 个臂完成")


def _flush():
    pd.DataFrame(rows).to_csv(P_ARMS, index=False)
    pd.DataFrame(diags).to_csv(P_DIAG, index=False)


for rate in NOISE:
    rng = np.random.default_rng(dccar.RNG + int(rate * 100))
    y_n, _flip, _ = dccar.inject_noise(y, rate, rng)
    for fold, d in enumerate(DONORS):
        te = donor == d
        tr = ~te
        Xtr, Xte = X[tr], X[te]
        ytr_n, ytr_t = y_n[tr], y[tr]
        vtr, mtr = votes[tr], margin[tr]
        # 本折内的剔除优先级：票数升序 → margin 升序（0 = 最该剔）
        _ord = np.lexsort((mtr, vtr))
        loc_rank = np.empty_like(_ord)
        loc_rank[_ord] = np.arange(len(_ord))

        # OOF 概率（软标签 + 置信度臂共用），按 (rate,fold) 缓存
        cpath = os.path.join(CACHE, f"e03d_oof_r{int(rate*100)}_{d}.npz")
        if os.path.exists(cpath):
            z = np.load(cpath)
            est, oof = float(z["est"]), z["oof"]
        else:
            est, _cld, oof = dccar.cl_estimate(Xtr, ytr_n, donor[tr], n_epoch=N_EPOCH)
            np.savez_compressed(cpath, est=est, oof=oof)
        p_given = oof[np.arange(len(ytr_n)), ytr_n]

        arms = {}
        # 1) 置信度剔 20%，硬目标
        arms["conf_hard"] = (p_given >= np.quantile(p_given, CONF_Q), False)
        # 2) 置信度剔 20%，OOF 软目标（= E03c 已发表口径）
        arms["conf_soft"] = (p_given >= np.quantile(p_given, CONF_Q), True)
        # 3) 票数剔 n_votes==1，硬目标
        arms["vote_hard"] = (vtr >= 2, False)
        # 4) 票数剔 n_votes==1，OOF 软目标
        arms["vote_soft"] = (vtr >= 2, True)
        # 5) 票数优先剔到 20%，硬目标（预算对齐）
        arms["vote20_hard"] = (loc_rank >= int(len(loc_rank) * VOTE20_Q), False)

        for name, (keep, use_soft) in arms.items():
            if (rate, d, name) in done:
                continue
            soft = None
            if use_soft:
                soft = oof[keep] / oof[keep].sum(1, keepdims=True)
            p = dccar.train_mlp(Xtr[keep], ytr_n[keep], Xte, seed=fold, soft=soft,
                                label_smooth=0.05, n_epoch=N_EPOCH)
            pred = p.argmax(1)
            f1 = dccar.macro_f1(y[te], pred)
            rows.append({"rate": rate, "fold": d, "arm": name, "f1": f1,
                         "acc": float((pred == y[te]).mean()),
                         "n_keep": int(keep.sum())})
            dg = diag(keep, ytr_n, ytr_t, vtr)
            dg.update({"rate": rate, "fold": d, "arm": name})
            diags.append(dg)
            _flush()
            print(f"  r={rate:.0%} {d} {name:12s} keep={dg['keep_frac']:.3f} "
                  f"recall={dg['removal_recall']:.3f} prec={dg['removal_precision']:.3f} "
                  f"F1={f1:.4f}", flush=True)

new = pd.DataFrame(rows)
dg = pd.DataFrame(diags)

# 基线：直接复用 e03_f1_v2.csv 里的 hard/soft 行，保证与已发表表同源
old = pd.read_csv(os.path.join(RES, "e03_f1_v2.csv"))
base = old[old["method"].isin(["hard", "soft"])].copy()
base = base.rename(columns={"method": "arm"})
base = base[["rate", "fold", "arm", "f1", "acc", "n_keep"]]
allr = pd.concat([base, new], ignore_index=True)
allr.to_csv(os.path.join(RES, "e03d_arms.csv"), index=False)
dg.to_csv(os.path.join(RES, "e03d_diag.csv"), index=False)

piv = allr.pivot_table(index="rate", columns="arm", values="f1", aggfunc="mean")
print("\n" + "=" * 72)
print("macro-F1（三折均值）")
print(piv.round(4).to_string())
gain = piv.sub(piv["hard"], axis=0)
print("\n相对 hard 的增益")
print(gain.round(4).to_string())

print("\n" + "=" * 72)
print("剔除诊断（三折均值）")
dgp = dg.pivot_table(index=["rate", "arm"],
                     values=["keep_frac", "removal_recall", "removal_precision",
                             "err_rate_before", "err_rate_after"], aggfunc="mean")
print(dgp.round(3).to_string())

# ---------------- 汇总 ----------------
per_donor = {}
for d in DONORS:
    s0 = allr[(allr.rate == 0.0) & (allr.fold == d)].set_index("arm")["f1"]
    per_donor[d] = {a: float(s0[a] - s0["hard"]) for a in piv.columns if a != "hard"}
per_donor_mean = {a: float(np.mean([per_donor[d][a] for d in DONORS])) for a in per_donor[DONORS[0]]}
per_donor_span = {a: [float(min(per_donor[d][a] for d in DONORS)),
                      float(max(per_donor[d][a] for d in DONORS))] for a in per_donor[DONORS[0]]}

summary = {
    "note": "rate=0 的 ΔF1 是主报告值；CI 不给，n=3 只能给逐折值与跨度",
    "delta_f1_per_donor_rate0": per_donor,
    "delta_f1_mean_rate0": per_donor_mean,
    "delta_f1_span_rate0": per_donor_span,
    "gain_by_rate": {a: {r: float(gain.loc[float(r), a]) for r in RATES} for a in gain.columns if a != "hard"},
    "diagnostics_rate0": {
        a: dgp.loc[(0.0, a)].round(4).to_dict() for a in piv.columns
        if a not in ("hard", "soft")
    },
    "votes_distribution": {"1": int(vc[1]), "2": int(vc[2]), "3": int(vc[3])},
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e03d_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 72)
print("ΔF1 @ rate=0（逐折 + 均值 + 跨度）")
for a in per_donor_mean:
    dv = per_donor[DONORS[0]]
    s = "  ".join(f"{d} {per_donor[d][a]:+.4f}" for d in DONORS)
    print(f"  {a:12s} {s}   mean {per_donor_mean[a]:+.4f}  "
          f"span [{per_donor_span[a][0]:+.4f}, {per_donor_span[a][1]:+.4f}]")
print(f"\n用时 {summary['runtime_sec']} s")
