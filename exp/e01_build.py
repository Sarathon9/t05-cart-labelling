# -*- coding: utf-8 -*-
"""E01 数据画像：读取 9 个 Cell Ranger h5 → 统一 QC → 细胞数对账 → 存 h5ad。

对应论文 §3.1 与 §4.1(a)。
输出：
  data/interim/gse145809_qc.h5ad
  exp/results/e01_counts.csv    每个样本各阶段细胞数
  exp/results/e01_summary.json  总体对账结果（与原文 57676 / 37898 / 8534 对比）
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import dccar

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw", "GSE145809")
OUT = os.path.join(ROOT, "exp", "results")
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
print("=" * 64)
print("E01 数据读取与统一 QC")
print("=" * 64)

h5 = dccar.find_h5(RAW)
print(f"找到 {len(h5)} / 9 个 h5 文件")

adata = dccar.load_raw(h5)
total_raw = int(adata.n_obs)
print(f"\n合并后总细胞（QC 前）: {total_raw}")

adata, qc_stats = dccar.qc(adata, doublet=True)

# 每样本统计
rows = []
for (gsm, donor, cond, ctype, title) in dccar.SAMPLES:
    m = (adata.obs["gsm"] == gsm).to_numpy()
    rows.append({
        "gsm": gsm, "donor": donor, "condition": cond, "cell_type": ctype,
        "n_cells_qc": int(m.sum()),
        "median_genes": float(np.median(adata.obs.loc[m, "n_genes"].values)) if m.sum() else 0,
        "median_umi": float(np.median(adata.obs.loc[m, "total_counts"].values)) if m.sum() else 0,
        "median_mito": float(np.median(adata.obs.loc[m, "pct_mito"].values)) if m.sum() else 0,
    })
counts = pd.DataFrame(rows)
counts.to_csv(os.path.join(OUT, "e01_counts.csv"), index=False)

by_cond = adata.obs.groupby("condition", observed=True).size().to_dict()
by_type = adata.obs.groupby("cell_type", observed=True).size().to_dict()

summary = {
    "n_cells_raw": total_raw,
    "n_cells_qc": int(adata.n_obs),
    "n_genes": int(adata.n_vars),
    "qc_stats": qc_stats,
    "cells_by_condition": {k: int(v) for k, v in by_cond.items()},
    "cells_by_cell_type": {k: int(v) for k, v in by_type.items()},
    "paper_total_cells": 57676,
    "runtime_sec": None,
}

# 保留 raw counts 与 lognorm，供后续实验复用
if "lognorm" not in adata.layers:
    import scanpy as sc

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

adata.write_h5ad(os.path.join(ROOT, "data", "interim", "gse145809_qc.h5ad"))

summary["runtime_sec"] = round(time.time() - t0, 1)
with open(os.path.join(OUT, "e01_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print("\n各样本细胞数（QC 后）")
print(counts.to_string(index=False))
print(f"\n按条件: {by_cond}")
print(f"按类型: {by_type}")
print(f"\n与原文 57,676 的差值: {total_raw - 57676} ({(total_raw/57676-1)*100:+.1f}%)")
print(f"用时 {summary['runtime_sec']} s")
print("已写 data/interim/gse145809_qc.h5ad")
