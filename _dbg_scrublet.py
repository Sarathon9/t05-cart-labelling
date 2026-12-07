# -*- coding: utf-8 -*-
import traceback
import anndata as ad
import scanpy as sc

a = ad.read_h5ad(r"D:\t05\data\interim\gse145809_qc.h5ad")
print("X type:", type(a.X), "| scipy版本:", __import__("scipy").__version__)
a = a[:3000].copy()
for k in list(a.layers):
    print("layer", k, type(a.layers[k]))
try:
    sc.pp.scrublet(a, batch_key="gsm", random_state=0)
    print("ok", a.obs["predicted_doublet"].sum())
except Exception:
    traceback.print_exc()
