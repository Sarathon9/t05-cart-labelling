# -*- coding: utf-8 -*-
"""A3 公正口径：只在「两人都下判断且一致」的子集上比融合标签。

a3_agreement.py 的 0.581 是一致率的下界，因为融合标签是三分类、
永远不会输出 Uncertain，而双人均判 Uncertain 的细胞全都被记成不一致。
这个脚本把这部分剔掉，给出可写入论文的数字。

输出：audit/a3_fair.md、audit/a3_fair.csv
"""

import os

import numpy as np
import pandas as pd

AUD = os.path.dirname(os.path.abspath(__file__))
STATES = ["Eff", "Ex", "Mem"]


def kappa(a, b, labels=STATES):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    po = (a == b).mean()
    pa = np.array([(a == s).mean() for s in labels])
    pb = np.array([(b == s).mean() for s in labels])
    pe = float((pa * pb).sum())
    return (po - pe) / (1 - pe)


def load_b():
    df = pd.read_csv(os.path.join(AUD, "A3_B.csv"), encoding="utf-8-sig")
    df["label"] = df["label"].astype(str).str.strip()
    mp = pd.read_csv(os.path.join(AUD, "a3_map_B.csv"), encoding="utf-8-sig")
    return df.drop(columns=["audit_id"], errors="ignore").merge(mp, on="order", how="left")


key = pd.read_csv(os.path.join(AUD, "a3_key.csv"), encoding="utf-8-sig")
A = pd.read_csv(os.path.join(AUD, "A3_A.csv"), encoding="utf-8-sig")
A["label"] = A["label"].astype(str).str.strip()
B = load_b()
B["label"] = B["label"].astype(str).str.strip()

m = key.merge(A[["audit_id", "label"]].rename(columns={"label": "labA"}), on="audit_id") \
       .merge(B[["audit_id", "label"]].rename(columns={"label": "labB"}), on="audit_id")

rows = []
n_all = len(m)

# 1) 人判 Uncertain 的份额（对照算法的 15.7%）
rows.append(("人判 Uncertain 占比 · A", (m.labA == "Uncertain").mean(), "对照算法 15.7%"))
rows.append(("人判 Uncertain 占比 · B", (m.labB == "Uncertain").mean(), "对照算法 15.7%"))
rows.append(("双人都判 Uncertain 占比", ((m.labA == "Uncertain") & (m.labB == "Uncertain")).mean(),
             "融合标签在这些细胞上必然「错」"))

# 2) 公正子集：两人一致且都不是 Uncertain
sub = m[(m.labA == m.labB) & (m.labA != "Uncertain")].copy()
n_sub = len(sub)

for src in ["W1", "W2", "W3", "fused"]:
    agree = (sub[src] == sub.labA).mean()
    rows.append((f"{src} vs 人判（公正子集 n={n_sub}）一致率", agree, ""))
rows.append(("fused vs 人判 三分类 κ（公正子集）", kappa(sub.fused, sub.labA), ""))

# 3) 融合标签在人判 Uncertain 的细胞上有多大比例硬给了判断
unc = m[(m.labA == "Uncertain") & (m.labB == "Uncertain")]
rows.append(("双人 Uncertain 细胞中融合标签仍硬判的比例", 1.0 - (unc.margin < 0.05).mean(),
             "margin<0.05 会被算法标为不确定"))

# 4) 按票层看错误率（公正子集内）
by_vote = []
for v in sorted(m.n_votes.unique()):
    s = sub[sub.n_votes == v]
    if len(s) >= 10:
        by_vote.append({"n_votes": int(v), "n": len(s),
                        "fused_err": float((s[src_key := "fused"] != s.labA).mean()),
                        "W3_err": float((s.W3 != s.labA).mean())})

# 5) 若剔除 1 票层，总体错误率降到多少（用双人一致子集近似）
out = pd.DataFrame(rows, columns=["metric", "value", "note"])
out.to_csv(os.path.join(AUD, "a3_fair.csv"), index=False, encoding="utf-8-sig")
bv = pd.DataFrame(by_vote)

lines = ["# A3 公正口径（可写入论文）", "",
         f"样本 {n_all}；两人一致且均下判断的子集 n={n_sub}。", "",
         "| 指标 | 值 | 备注 |", "|---|---|---|"]
for _, r in out.iterrows():
    v = r.value
    v = f"{v:.3f}" if isinstance(v, (int, float, np.floating)) else v
    lines.append(f"| {r.metric} | {v} | {r.note} |")

if len(bv):
    lines += ["", "## 按票层拆（公正子集内）", "", "| 票层 | n | 融合标签错误率 | W3 错误率 |", "|---|---|---|---|"]
    for _, r in bv.iterrows():
        lines.append(f"| {r.n_votes} | {r.n} | {r.fused_err:.3f} | {r.W3_err:.3f} |")

# ---------------- 按总体票层权重重算（抽样是分层的，样本率≠人群率）----------------
POP = {1: 0.1422, 2: 0.5357, 3: 0.3221}   # 来自 data/interim/labels.npz 全量 56,450
m["alg_unc"] = m.margin < 0.05
m["both_unc"] = (m.labA == "Uncertain") & (m.labB == "Uncertain")
m["both_com"] = (m.labA == m.labB) & (m.labA != "Uncertain")

lines += ["", "## 弃答规则 vs 人判模糊（总体加权）", "",
          f"抽样为分层抽样（1/2/3 票层 200/420/180），总体为 322/536/142，故样本率不能直接当人群率。"
          "下表按总体票层权重折算。", "",
          "| 票层 | n | 人判模糊率 | 弃答敏感度 | 弃答误报率 | 人判确定中融合正确 |",
          "|---|---|---|---|---|---|"]
w = {"hu": 0.0, "se": 0.0, "fp": 0.0, "ok": 0.0}
for v in (1, 2, 3):
    s = m[m.n_votes == v]
    if not len(s):
        continue
    hu = s.both_unc.mean()
    se = s.loc[s.both_unc, "alg_unc"].mean() if s.both_unc.any() else float("nan")
    fp = s.loc[s.both_com, "alg_unc"].mean() if s.both_com.any() else float("nan")
    ok = (s.loc[s.both_com, "fused"] == s.loc[s.both_com, "labA"]).mean() if s.both_com.any() else float("nan")
    wt = POP[v]
    w["hu"] += wt * hu; w["se"] += wt * se; w["fp"] += wt * fp; w["ok"] += wt * ok
    lines.append(f"| {v} | {len(s)} | {hu:.3f} | {se:.3f} | {fp:.3f} | {ok:.3f} |")
lines.append(f"| **加权** | — | **{w['hu']:.3f}** | **{w['se']:.3f}** | **{w['fp']:.3f}** | **{w['ok']:.3f}** |")
lines += ["", f"即：算法弃答只捕捉到 **{w['se']*100:.0f}%** 的「两名标记者共同判为模糊」的细胞"
              f"（特异度 {1-w['fp']:.3f}），而人判确定的细胞上融合标签正确率 {w['ok']:.3f}。",
          "", "> 注意：`a3_agreement.py` 报的「加权弱标签错误率 0.428」不可引用 —— "
          "它把「双人都判 Uncertain」记为错，而融合标签是三分类、永远不会输出 Uncertain，"
          "该口径系统性压低，且权重用的是抽样比例而非总体比例。"]

txt = "\n".join(lines)
with open(os.path.join(AUD, "a3_fair.md"), "w", encoding="utf-8") as f:
    f.write(txt + "\n")
print(txt)
print("\n→ audit/a3_fair.md、audit/a3_fair.csv")
