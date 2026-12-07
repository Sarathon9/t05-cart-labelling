# -*- coding: utf-8 -*-
"""E03b A1 校准的正确口径（后验分析，不重跑模型）

问题：估计器测的是「总标签噪声」＝基线分歧（真实数据本来就有）+ 注入噪声。
      拿它直接和「注入率」比 MAE，等于要求估计器把基线噪声也报成 0，逻辑上错误。
正确口径：
      增量 = est(rate) − est(0)，应与注入率近似相等（斜率≈1）；
      MAE_increment = mean|增量 − 注入率|，这才是 A1 该报的数。
另外报绝对口径 MAE_total（est vs 基线+注入），作为次要指标。

输入：exp/results/e03_calibration.csv
输出：exp/results/e03_calib.json
"""

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")

cal = pd.read_csv(os.path.join(RES, "e03_calibration.csv"))
g = cal.groupby("rate")["est_rate"].agg(["mean", "std", "count"]).reset_index()
base = float(g.loc[g["rate"] == 0.0, "mean"].iloc[0])

rows = []
for r in g.itertuples():
    inc = r.mean - base
    rows.append({
        "rate": r.rate,
        "est_mean": r.mean,
        "est_sd": r.std,
        "increment": inc,
        "abs_err_increment": abs(inc - r.rate),
        "total_expected": base + r.rate,
        "abs_err_total": abs(r.mean - (base + r.rate)),
    })
d = pd.DataFrame(rows)

# 斜率（增量 vs 注入率）
x, yv = d["rate"].values, d["increment"].values
if len(x) >= 2 and np.ptp(x) > 0:
    slope, intercept = np.polyfit(x, yv, 1)
    pred = slope * x + intercept
    ss_res = ((yv - pred) ** 2).sum()
    ss_tot = ((yv - yv.mean()) ** 2).sum()
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
else:
    slope = intercept = r2 = float("nan")

out = {
    "baseline_noise_est": base,
    "mae_increment": float(d["abs_err_increment"].mean()),
    "mae_increment_max": float(d["abs_err_increment"].max()),
    "mae_total": float(d["abs_err_total"].mean()),
    "slope": float(slope),
    "slope_ci_note": "3 个供体 × 4 档，斜率的不确定性见 per-fold 散点",
    "intercept": float(intercept),
    "r2": r2,
    "table": d.round(4).to_dict("records"),
    "note": "基线噪声不是误差，是真实数据的三源分歧；A1 只能验证「增量能否被复原」。"
            "报告里必须区分这两个口径，否则 MAE 会被自己算出来的基线噪声撑大。",
}
d.to_csv(os.path.join(RES, "e03_calib_table.csv"), index=False)
with open(os.path.join(RES, "e03_calib.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(d.round(4).to_string(index=False))
print(f"\n基线噪声估计（rate=0）: {base:.3f}")
print(f"增量口径 MAE: {out['mae_increment']:.4f}（上限 {out['mae_increment_max']:.4f}）")
print(f"斜率 {slope:.3f}, 截距 {intercept:.3f}, R² {r2:.3f}")
print(f"绝对口径 MAE（est vs 基线+注入）: {out['mae_total']:.4f}")
