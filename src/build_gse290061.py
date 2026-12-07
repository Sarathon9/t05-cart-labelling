# -*- coding: utf-8 -*-
"""把 GSE290061_RAW.tar 解成单个 AnnData（raw counts）。

不依赖 scanpy 的 read_10x_mtx 命名约定（GEO 文件名带 GSM 前缀），
直接 mmread + barcodes/features 手工拼。

输出: data/interim/gse290061_raw.h5ad
"""
import gzip
import os
import shutil
import tarfile

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import anndata as ad

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw", "GSE290061")
TAR = os.path.join(RAW, "GSE290061_RAW.tar")
EXDIR = os.path.join(RAW, "extracted")
OUT = os.path.join(ROOT, "data", "interim", "gse290061_raw.h5ad")

os.makedirs(EXDIR, exist_ok=True)

# 只解 Count 相关文件，跳过 VDJ
if not os.path.exists(os.path.join(EXDIR, ".done")):
    print("[extract] 解压 RAW.tar（仅 Count 矩阵/条码/特征）…")
    with tarfile.open(TAR) as tf:
        members = [m for m in tf.getmembers()
                   if m.isfile() and ("Count_matrix" in m.name
                                      or "Count_barcodes" in m.name
                                      or "Count_features" in m.name)]
        tf.extractall(EXDIR, members=members)
    open(os.path.join(EXDIR, ".done"), "w").close()
    print(f"[extract] {len(members)} 个文件")

sheet = pd.read_csv(os.path.join(RAW, "sample_sheet.csv"))
parts, obs_rows = [], []
for _, row in sheet.iterrows():
    gsm = row["gsm"]
    pat = os.path.join(EXDIR, f"{gsm}_*_Count_matrix.mtx.gz")
    import glob
    hits = glob.glob(pat)
    if not hits:
        print(f"  [skip] {gsm} 无矩阵")
        continue
    mtx = hits[0]
    pre = mtx.replace("_matrix.mtx.gz", "")
    with gzip.open(pre + "_barcodes.tsv.gz", "rt") as f:
        barcodes = [l.strip() for l in f if l.strip()]
    with gzip.open(pre + "_features.tsv.gz", "rt") as f:
        feats = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    genes = [x[1] if len(x) > 1 else x[0] for x in feats]

    M = sio.mmread(mtx)          # genes × cells
    M = sp.csr_matrix(M.T)       # cells × genes
    if M.shape[0] != len(barcodes) or M.shape[1] != len(genes):
        print(f"  [warn] {gsm} 维度不符 {M.shape} vs {len(barcodes)}x{len(genes)}")
        continue

    a = ad.AnnData(X=M)
    a.obs_names = [f"{gsm}_{b}" for b in barcodes]
    a.var_names = genes
    a.var_names_make_unique()
    a.obs["gsm"] = gsm
    a.obs["patient"] = str(row["patient"])
    a.obs["sample_label"] = str(row["sample_label"])
    a.obs["tissue"] = str(row["tissue"])
    a.obs["timepoint"] = str(row["timepoint"])
    a.obs["use_in_study"] = str(row["use_in_study"])
    parts.append(a)
    print(f"  {gsm} {row['patient']} {row['tissue']:16s} {a.n_obs:6d} cells x {a.n_vars} genes")

adata = ad.concat(parts, join="outer", fill_value=0, index_unique=None)
adata.obs_names_make_unique()
adata.X = sp.csr_matrix(adata.X)
adata.write_h5ad(OUT, compression="gzip")
print(f"[done] {adata.n_obs} cells x {adata.n_vars} genes -> {OUT}")
