# -*- coding: utf-8 -*-
"""E04 抗原刺激锚（A2）+ 泄漏代价守门实验（§3.4 A2、§4.1/4.3）

A2 锚的逻辑（这是全文唯一非合成的真值方向）：
  同一供体的产品一分为二，一半加抗原过夜刺激，一半不加。
  若标签真的捕捉到「激活」，则 刺激组 Eff 比例 − 未刺激组 Eff 比例（ΔEff）应显著 > 0。
  清洗后若 ΔEff 增大，且被剔掉的 Eff 富集在未刺激组（不该激活的地方），
  说明清洗去掉的是「假激活」，而不是把真信号洗掉。

输入：data/interim/gse145809_qc.h5ad + labels.npz
输出：exp/results/e04_anchor.csv、e04_enrichment.csv、e04_summary.json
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
os.makedirs(RES, exist_ok=True)

t0 = time.time()
print("=" * 64)
print("E04 抗原刺激锚（A2）")
print("=" * 64)

adata = ad.read_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))
npz = np.load(os.path.join(ROOT, "data", "interim", "labels.npz"), allow_pickle=True)
assert list(npz["obs_names"]) == list(adata.obs_names)

y = npz["hard"].astype(int)
margin = npz["margin"]
tau = float(npz["tau"][0])
donor = adata.obs["donor"].to_numpy()
cond = adata.obs["condition"].to_numpy()
is_prod = (adata.obs["cell_type"] == "CART").to_numpy()

# ---- 未清洗 vs 清洗后（清洗 = 剔除 confident-learning 判为可疑的细胞）
# 复用 dccar 里同一个 backbone，保证与 E03 可比
train_mlp = dccar.train_mlp
cl_estimate = dccar.cl_estimate

prod = np.where(is_prod)[0]
sub = adata[prod].copy()
sc.pp.highly_variable_genes(sub, n_top_genes=2000, flavor="seurat", layer="lognorm")
Xh = sub.layers["lognorm"][:, sub.var["highly_variable"].to_numpy()]
Xh = Xh.toarray() if hasattr(Xh, "toarray") else np.asarray(Xh)
Xh = (Xh - Xh.mean(0)) / (Xh.std(0) + 1e-8)
Xh = np.clip(Xh, -10, 10).astype(np.float32)

yd, dd = y[prod], donor[prod]
print("估计标签质量问题细胞（供体 2 折 CV + cleanlab）…")
est_rate, cld, oof = cl_estimate(Xh, yd, dd)
# 与 E03 同一判据：按 OOF 自置信度剔除最低的 20%（固定清洗预算）
p_given = oof[np.arange(len(yd)), yd]
keep = p_given >= np.quantile(p_given, 0.20)
print(f"  估计噪声率 {est_rate:.3f}，剔除 {1-keep.mean():.3f}")

# 清洗后的标签：把低后验细胞的标签替换为「剔除」，其余保留
cleaned = yd.copy()
cleaned[~keep] = -1

rows, enr = [], []
for d in sorted(pd.unique(donor[prod])):
    for tag, lab in (("raw", yd), ("cleaned", cleaned)):
        m_up = (dd == d) & (cond[prod] == "unstimulated") & (lab >= 0)
        m_st = (dd == d) & (cond[prod] == "stimulated") & (lab >= 0)
        f_up = float((lab[m_up] == 0).mean()) if m_up.sum() else np.nan
        f_st = float((lab[m_st] == 0).mean()) if m_st.sum() else np.nan
        rows.append({
            "donor": d, "version": tag,
            "n_unstim": int(m_up.sum()), "n_stim": int(m_st.sum()),
            "frac_Eff_unstim": f_up, "frac_Eff_stim": f_st, "delta_Eff": f_st - f_up,
            "frac_Ex_unstim": float((lab[m_up] == 1).mean()) if m_up.sum() else np.nan,
            "frac_Ex_stim": float((lab[m_st] == 1).mean()) if m_st.sum() else np.nan,
        })

h = pd.DataFrame(rows)
h["delta_Ex"] = h["frac_Ex_stim"] - h["frac_Ex_unstim"]
h.to_csv(os.path.join(RES, "e04_anchor.csv"), index=False)
print("\nA2 锚：ΔEff（刺激 − 未刺激）")
print(h[["donor", "version", "frac_Eff_unstim", "frac_Eff_stim", "delta_Eff",
         "delta_Ex", "n_unstim", "n_stim"]].round(4).to_string(index=False))

# ---- 被剔掉的 Eff 是否富集于未刺激组（单侧检验）
# 定义「被剔的 Eff」= 原标签为 Eff 且被清洗剔除
removed_eff = (yd == 0) & (~keep)
n_removed = int(removed_eff.sum())
if n_removed > 0:
    frac_unstim_in_removed = float((cond[prod][removed_eff] == "unstimulated").mean())
    frac_eff_cells = (yd == 0)
    base_rate = float((cond[prod][frac_eff_cells] == "unstimulated").mean())
    # 单侧二项检验：H0 p <= base_rate（用 scipy，避免 comb 溢出）
    from scipy.stats import binomtest
    k = int((cond[prod][removed_eff] == "unstimulated").sum())
    n = n_removed
    p_val = float(binomtest(k, n, base_rate, alternative="greater").pvalue)
    enr.append({
        "n_removed_eff": n_removed,
        "frac_unstim_in_removed": frac_unstim_in_removed,
        "base_rate_unstim_among_all_eff": base_rate,
        "enrichment_ratio": frac_unstim_in_removed / base_rate if base_rate else np.nan,
        "one_sided_p": float(p_val),
    })
    print(f"\n被剔 Eff：{n_removed} 个，其中未刺激组占 {frac_unstim_in_removed:.3f}，"
          f"全体 Eff 的未刺激基线 {base_rate:.3f}（富集 {frac_unstim_in_removed/base_rate:.2f}×，"
          f"单侧 p={p_val:.2e}）")
pd.DataFrame(enr).to_csv(os.path.join(RES, "e04_enrichment.csv"), index=False)

# ---- 泄漏代价守门实验：细胞级随机划分 vs 供体级划分
print("\n守门实验：细胞级 vs 供体级划分")
_leak_csv = os.path.join(RES, "e04_leakage.csv")
if os.path.exists(_leak_csv):
    lk = pd.read_csv(_leak_csv)
    print("  复用已有 e04_leakage.csv")
else:
    rng = np.random.default_rng(dccar.RNG)
    leak_rows = []
    idx = rng.permutation(len(yd))
    folds = np.array_split(idx, 5)
    for k_fold in range(5):
        te = np.zeros(len(yd), bool)
        te[folds[k_fold]] = True
        p = train_mlp(Xh[~te], yd[~te], Xh[te], seed=k_fold, n_epoch=150)
        leak_rows.append({"scheme": "cell_random_5fold", "fold": k_fold,
                          "f1": dccar.macro_f1(yd[te], p.argmax(1))})
    for k_fold, d in enumerate(sorted(pd.unique(dd))):
        te = dd == d
        p = train_mlp(Xh[~te], yd[~te], Xh[te], seed=k_fold, n_epoch=150)
        leak_rows.append({"scheme": "donor_leave_one_out", "fold": d,
                          "f1": dccar.macro_f1(yd[te], p.argmax(1))})
    lk = pd.DataFrame(leak_rows)
    lk.to_csv(_leak_csv, index=False)

summ_lk = lk.groupby("scheme")["f1"].agg(["mean", "min", "max"]).round(4)
print(summ_lk.to_string())

summary = {
    "n_removed_eff": n_removed,
    "enrichment": enr[0] if enr else None,
    "leakage_gap": float(summ_lk.loc["cell_random_5fold", "mean"]
                         - summ_lk.loc["donor_leave_one_out", "mean"]),
    "runtime_sec": round(time.time() - t0, 1),
}
with open(os.path.join(RES, "e04_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"\n用时 {summary['runtime_sec']} s")
