"""生成可复现的数据划分索引，写入 data/splits/。

为什么单独成脚本：划分是「结果能否复现」的唯一硬依赖。审稿人不需要 1.8 GB 的
h5ad，只需要知道哪个细胞在哪一折；给他冻好的 cell_id 列表，他就能在下载同一份
GEO 原始数据后重建出与我们完全一致的训练/测试集。

三个划分：
  1. loo_donor.csv          留一供体，3 折。fold 列 = 该细胞作为「测试集」的那一折
  2. cell_5fold_product.csv 细胞级随机五折，仅产品侧。**这是反例**，用来量化
                            泄漏导致的虚高（E04），不是任何主结果使用的划分
  3. 产品侧子集可由 loo_donor.csv 的 cell_type == "CART" 直接筛出

cell_5fold 的随机数发生器与 exp/e04_anchor.py 完全一致（dccar.RNG + permutation
+ array_split），所以这两个文件互为校验：若有人重跑本脚本得到不同的五折，
说明 dccar.RNG 或产品侧的定义被改动过。

用法：
    python src/make_splits.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
import dccar  # noqa: E402

H5AD = os.path.join(HERE, "data", "interim", "gse145809_qc.h5ad")
OUT = os.path.join(HERE, "data", "splits")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    a = ad.read_h5ad(H5AD)
    obs = a.obs

    cell_id = np.asarray(obs.index, dtype=str)
    donor = np.asarray(obs["donor"], dtype=str)
    cond = np.asarray(obs["condition"], dtype=str)
    ctype = np.asarray(obs["cell_type"], dtype=str)
    sample = np.asarray(obs["sample"], dtype=str)

    # ---- 1. 留一供体 ----
    donors = sorted(pd.unique(donor))
    loo = pd.DataFrame(
        {
            "cell_id": cell_id,
            "donor": donor,
            "sample": sample,
            "condition": cond,
            "cell_type": ctype,
            # fold 列 = 该细胞属于哪一折的测试集；测试集 = fold == X，训练集 = 其余
            "fold": donor,
        }
    )
    loo_path = os.path.join(OUT, "loo_donor.csv")
    loo.to_csv(loo_path, index=False)

    # ---- 2. 细胞级随机五折（仅产品侧，复现 E04 的反例划分）----
    prod = ctype == "CART"
    prod_ids = cell_id[prod]
    rng = np.random.default_rng(dccar.RNG)
    perm = rng.permutation(len(prod_ids))
    chunks = np.array_split(perm, 5)

    fold_of = np.empty(len(prod_ids), dtype=int)
    for k, chunk in enumerate(chunks):
        fold_of[chunk] = k
    c5 = pd.DataFrame({"cell_id": prod_ids, "fold": fold_of})
    c5_path = os.path.join(OUT, "cell_5fold_product.csv")
    c5.to_csv(c5_path, index=False)

    # ---- 3. 清单 ----
    manifest = {
        "source_h5ad": os.path.relpath(H5AD, HERE).replace("\\", "/"),
        "n_cells": int(a.n_obs),
        "n_genes": int(a.n_vars),
        "rng": int(dccar.RNG),
        "scheme_loo_donor": {
            "file": "loo_donor.csv",
            "donors": donors,
            "cells_per_fold_test": {d: int((donor == d).sum()) for d in donors},
            "cells_per_fold_train": {d: int((donor != d).sum()) for d in donors},
            "rule": "for fold X: test = rows with fold == X; train = all others. "
                    "No cell appears in both. Product-side subset = cell_type == 'CART'.",
            "sha256": sha256(loo_path),
        },
        "scheme_cell_5fold_product": {
            "file": "cell_5fold_product.csv",
            "n_cells": int(prod.sum()),
            "cells_per_fold": {str(k): int((fold_of == k).sum()) for k in range(5)},
            "rule": "reference ONLY, reproduces the leakage contrast in E04. "
                    "Not used by any reported result.",
            "sha256": sha256(c5_path),
        },
        "subset_product": {
            "n_cells": int(prod.sum()),
            "definition": "cell_type == 'CART' in the h5ad obs",
            "note": "paper-side analysis uses 39,424 product cells; the remaining "
                    "cells are PBMC / leukapheresis and serve the lineage contrast only.",
        },
    }
    man_path = os.path.join(OUT, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"cells {a.n_obs}  genes {a.n_vars}  product {prod.sum()}")
    print("LOO:", {d: int((donor == d).sum()) for d in donors})
    print("cell 5-fold:", {k: int((fold_of == k).sum()) for k in range(5)})
    print("written:", loo_path)
    print("written:", c5_path)
    print("written:", man_path)


if __name__ == "__main__":
    main()
