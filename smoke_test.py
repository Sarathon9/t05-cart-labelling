# -*- coding: utf-8 -*-
"""冒烟测试：实际跑一遍计算链路，确认不只是能 import。"""

import numpy as np
import anndata as ad
import scanpy as sc

np.random.seed(0)
X = np.random.negative_binomial(5, 0.3, (800, 1500)).astype("float32")
a = ad.AnnData(X)
a.obs_names = [f"c{i}" for i in range(a.n_obs)]
a.var_names = [f"g{j}" for j in range(a.n_vars)]
a.obs["donor"] = [f"D{i % 3}" for i in range(a.n_obs)]
a.layers["counts"] = a.X.copy()

sc.pp.filter_genes(a, min_cells=10)
sc.pp.normalize_total(a, target_sum=1e4)
sc.pp.log1p(a)

# 【关键顺序】doublet 检测必须在 log 归一化之后、scale 之前。
# scrublet 内部要算基因均值分箱，喂进 z-score 后的负值会得到 NaN。
sc.pp.scrublet(a, batch_key="donor")
print("scrublet : 预测 doublet 数 =", int(a.obs["predicted_doublet"].sum()))

sc.pp.highly_variable_genes(a, n_top_genes=500)
a = a[:, a.var.highly_variable].copy()
sc.pp.scale(a, max_value=10)
sc.tl.pca(a, n_comps=30)
sc.pp.neighbors(a, n_neighbors=15)
sc.tl.umap(a)
print("scanpy   : PCA", a.obsm["X_pca"].shape, "UMAP", a.obsm["X_umap"].shape)

import cleanlab

print("cleanlab :", cleanlab.__version__)

import decoupler as dc

print("decoupler:", dc.__version__, "| run_ulm =", hasattr(dc, "run_ulm"))

import pydeseq2

print("pydeseq2 :", pydeseq2.__version__)

import numpyro

print("numpyro  :", numpyro.__version__)

try:
    import torch

    print("torch    :", torch.__version__)
except ImportError:
    print("torch    : 还没装好")

print("\n计算链路全部通过。")
