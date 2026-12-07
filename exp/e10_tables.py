# -*- coding: utf-8 -*-
"""生成论文 Table 2/Table 3 的机器可读版本（从已跑完的结果里汇总，不重训）。"""

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
OUT = os.path.join(ROOT, "exp", "results")


def rd(n):
    p = os.path.join(RES, n)
    return pd.read_csv(p) if os.path.exists(p) else None


def js(n):
    p = os.path.join(RES, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


f1 = rd("e03_f1_v2.csv")
grl = rd("e05_grl.csv")
cf = rd("e06_conformal.csv")
e05b = js("e05b_summary.json")
e06b = js("e06b_summary.json")

rows = []

# L0 现状做法：硬标签
if f1 is not None:
    for m, name in [("hard", "L0 硬标签 ERM（现状）"),
                    ("soft", "L0+ label smoothing"),
                    ("rand_relabel10", "L0+ 随机重标 10%（对照）"),
                    ("cleaned", "L1 三源软标签 + 置信清洗")]:
        g = f1[(f1["method"] == m) & (f1["rate"] == 0.0)]
        rows.append({
            "method": name,
            "cross_donor_f1": round(float(g["f1"].mean()), 4),
            "f1_per_donor": "/".join(f"{v:.3f}" for v in g.sort_values("fold")["f1"]),
            "donor_auroc": np.nan, "ece": np.nan,
            "conformal_cov_dev": np.nan, "note": "真实标签（未注入噪声）",
        })

# L2 GRL
if grl is not None:
    for lam, name in [(0.0, "L1 + 无对抗（no-GRL）"),
                      (0.2, "L1 + GRL λ=0.2"),
                      (1.0, "L1 + GRL λ=1.0")]:
        g = grl[(grl["method"] == ("no_GRL" if lam == 0.0 else "GRL")) & (grl["lam"] == lam)]
        if len(g):
            rows.append({
                "method": name,
                "cross_donor_f1": round(float(g["f1_state"].mean()), 4),
                "f1_per_donor": "/".join(f"{v:.3f}" for v in g.sort_values("fold")["f1_state"]),
                "donor_auroc": round(float(g["donor_auroc"].mean()), 4),
                "ece": np.nan, "conformal_cov_dev": np.nan,
                "note": f"HSIC={g['hsic'].mean():.4f}",
            })

# L3 共形 + 校准
if cf is not None:
    dev_m = float(cf[cf["method"] == "Mondrian"]["coverage_dev"].mean())
    dev_g = float(cf[cf["method"] == "global"]["coverage_dev"].mean())
    rows.append({
        "method": "L1+L2 + Mondrian 共形",
        "cross_donor_f1": np.nan, "f1_per_donor": "",
        "donor_auroc": np.nan,
        "ece": round(float(e06b.get("ece_after_mean", np.nan)), 4),
        "conformal_cov_dev": round(dev_m, 4),
        "note": f"集大小 {cf[cf['method']=='Mondrian']['mean_set_size'].mean():.2f}",
    })
    rows.append({
        "method": "  同上但全局共形（对照）",
        "cross_donor_f1": np.nan, "f1_per_donor": "",
        "donor_auroc": np.nan, "ece": np.nan,
        "conformal_cov_dev": round(dev_g, 4),
        "note": f"集大小 {cf[cf['method']=='global']['mean_set_size'].mean():.2f}",
    })

t2 = pd.DataFrame(rows)
t2.to_csv(os.path.join(OUT, "table2_main.csv"), index=False)
print("Table 2（主结果）")
print(t2.to_string(index=False))

# Table 3 消融
abl = []
if f1 is not None:
    piv = f1.pivot_table(index="rate", columns="method", values="f1", aggfunc="mean")
    for r in piv.index:
        abl.append({"factor": "注入噪声", "level": f"{r:.0%}",
                    "f1_hard": round(float(piv.loc[r, "hard"]), 4),
                    "f1_cleaned": round(float(piv.loc[r, "cleaned"]), 4),
                    "delta": round(float(piv.loc[r, "cleaned"] - piv.loc[r, "hard"]), 4)})
if grl is not None:
    for lam in sorted(grl["lam"].dropna().unique()):
        g = grl[grl["lam"] == lam]
        abl.append({"factor": "GRL λ", "level": f"{lam}",
                    "f1_hard": round(float(g["f1_state"].mean()), 4),
                    "f1_cleaned": np.nan,
                    "delta": round(float(g["donor_auroc"].mean()), 4)})
if e05b:
    abl.append({"factor": "供体 one-hot", "level": "加入 vs 不加",
                "f1_hard": np.nan, "f1_cleaned": np.nan,
                "delta": round(float(e05b.get("delta_f1_mean", np.nan)), 4)})
t3 = pd.DataFrame(abl)
t3.to_csv(os.path.join(OUT, "table3_ablation.csv"), index=False)
print("\nTable 3（消融）")
print(t3.to_string(index=False))
