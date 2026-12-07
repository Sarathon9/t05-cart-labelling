"""生成 Supplementary Tables S1–S4。

这些表只做「合表与整形」，不重算任何指标。若某张表与正文不一致，说明结果文件变了，
需要连带重跑 e08_figures_en.py 与正文，而不是只改这张表。

用法：
    python supp/make_supplementary.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "src"))
import dccar  # noqa: E402

RES = os.path.join(HERE, "exp", "results")
SUP = os.path.join(HERE, "supp")
AUD = os.path.join(HERE, "audit")


def s1_per_fold_arms() -> None:
    arms = pd.read_csv(os.path.join(RES, "e03d_arms.csv"))
    base = pd.read_csv(os.path.join(RES, "e03_f1_v2.csv"))
    b = (base[base["method"].isin(["hard", "soft"])]
         .rename(columns={"method": "arm"})[["rate", "fold", "arm", "f1", "acc", "n_keep"]])
    cols = ["rate", "fold", "arm", "f1", "acc", "n_keep"]
    allarms = pd.concat([b[cols], arms[cols]], ignore_index=True)

    piv = allarms.pivot_table(index=["rate", "arm"], columns="fold", values="f1")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    piv["max"] = piv.max(axis=1)
    piv.round(4).to_csv(os.path.join(SUP, "Table_S1_per_fold_arms.csv"), encoding="utf-8-sig")
    print(f"S1  rows={len(piv)}  arms={len(allarms['arm'].unique())}"
          f"  cells={len(allarms)}")


def s2_marker_panel() -> None:
    rows = [{"state": st, "gene": g, "layer": "protein", "scored_by": "W1, W2"}
            for st, genes in dccar.MARKERS.items() for g in genes]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SUP, "Table_S2_marker_panel.csv"), index=False, encoding="utf-8-sig")
    print(f"S2  rows={len(df)}  unique_genes={df['gene'].nunique()}")


def s3_audit_items() -> None:
    key = pd.read_csv(os.path.join(AUD, "a3_key.csv"), encoding="utf-8-sig")
    a = pd.read_csv(os.path.join(AUD, "A3_A.csv"), encoding="utf-8-sig")
    b = pd.read_csv(os.path.join(AUD, "A3_B.csv"), encoding="utf-8-sig")
    mp = pd.read_csv(os.path.join(AUD, "a3_map_B.csv"), encoding="utf-8-sig")
    for d in (a, b):
        d["label"] = d["label"].astype(str).str.strip()
    # B 表是打乱的：必须按 order 回接，不能按 audit_id（见 a3_agreement.py 注释）
    b = b.drop(columns=["audit_id"], errors="ignore").merge(mp, on="order", how="left")

    au = (key
          .merge(a[["audit_id", "label"]].rename(columns={"label": "annotator_A"}), on="audit_id")
          .merge(b[["audit_id", "label"]].rename(columns={"label": "annotator_B"}), on="audit_id"))
    au["agree"] = np.where(au["annotator_A"] == au["annotator_B"], "yes", "no")
    au["both_indeterminate"] = (au["annotator_A"] == "Uncertain") & (au["annotator_B"] == "Uncertain")

    keep = ["audit_id", "cell_id", "is_repeat", "n_votes", "condition", "donor",
            "fused", "margin", "annotator_A", "annotator_B", "agree", "both_indeterminate"]
    au[keep].sort_values("audit_id").to_csv(
        os.path.join(SUP, "Table_S3_audit_items.csv"), index=False, encoding="utf-8-sig")
    print(f"S3  rows={len(au)}  repeats={int(au['is_repeat'].sum())}"
          f"  disagreements={int((au['agree'] == 'no').sum())}")


def s4_tau_grid() -> None:
    tau = pd.read_csv(os.path.join(RES, "e02_tau.csv"))
    tau.round(4).to_csv(os.path.join(SUP, "Table_S4_tau_grid.csv"), index=False)
    inband = tau[(tau["uncertain_frac"] >= 0.15) & (tau["uncertain_frac"] <= 0.25)]
    print(f"S4  rows={len(tau)}  in_band={list(inband['tau'])}")


def s5_baselines() -> None:
    df = pd.read_csv(os.path.join(RES, "e11_baselines.csv"))
    piv = df.pivot_table(index=["repr", "method", "noise"], columns="fold", values="f1")
    piv["mean"] = piv.mean(axis=1)
    piv["min"] = piv.min(axis=1)
    piv["max"] = piv.max(axis=1)
    piv.round(4).to_csv(os.path.join(SUP, "Table_S5_baselines_per_fold.csv"), encoding="utf-8-sig")
    print(f"S5  rows={len(piv)}  methods={df['method'].nunique()}  cells={len(df)}")


def s6_external() -> None:
    df = pd.read_csv(os.path.join(RES, "e12_external.csv"))
    rows = []
    for p, g in df.groupby("patient"):
        rows.append({
            "patient": p, "n_cells": len(g),
            "frac_Eff": round(float((g.pred == 0).mean()), 4),
            "frac_Ex": round(float((g.pred == 1).mean()), 4),
            "frac_Mem": round(float((g.pred == 2).mean()), 4),
            "mean_conf": round(float(g.conf.mean()), 4),
            "indet_frac_model": round(float(g.indet.mean()), 4),
            "agree_with_fused": round(float((g.pred == g.fused).mean()), 4),
            "fused_indet_frac": round(float(g.fused_indet.mean()), 4),
            "maha_median": round(float(g.maha.median()), 3),
            "maha_p90": round(float(g.maha.quantile(0.9)), 3),
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(SUP, "Table_S6_external_transfer.csv"), index=False, encoding="utf-8-sig")
    print(f"S6  patients={len(rows)}  cells={len(df)}")


if __name__ == "__main__":
    os.makedirs(SUP, exist_ok=True)
    s1_per_fold_arms()
    s2_marker_panel()
    s3_audit_items()
    s4_tau_grid()
    s5_baselines()
    s6_external()
    print(f"done -> {SUP}")
