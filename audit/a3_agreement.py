# -*- coding: utf-8 -*-
"""A3 双人盲评：一致性计算与噪声率估计

两个必须处理的坑
----------------
1) κ 悖论：三类严重不平衡（Mem 占 47.6%）时，即使两人判得几乎一样，κ 也会被压得很低，
   因为 κ 用边际分布校正偶然一致，而主导类让「偶然一致」的期望值很高。
   所以必须同时报 PABAK = 2p_o − 1 和 Gwet's AC1，三者一起看才不会被审稿人抓。
2) 一个人用 A 表、一个人用 B 表，B 的样本编号是独立随机生成的（防止两人对号串通），
   所以 B 的结果要靠 a3_map_B.csv 的 order 列回接，不能直接按 audit_id 关联。

用法
----
    python audit/a3_agreement.py --a A3_A.csv --b A3_B.csv
    python audit/a3_agreement.py --a A3_A.csv --b A3_B.csv --adj a3_adjudicated.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AUD = os.path.join(ROOT, "audit")
LABELS = ["Eff", "Ex", "Mem", "Uncertain"]


# ---------------------------------------------------------------- κ 系列
def cohen_kappa(a, b, labels=LABELS):
    keep = (a != "") & (b != "")
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return np.nan, np.nan
    n = len(a)
    po = float((a == b).mean())
    ca = pd.Series(a).value_counts().reindex(labels, fill_value=0) / n
    cb = pd.Series(b).value_counts().reindex(labels, fill_value=0) / n
    pe = float((ca * cb).sum())
    k = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return k, po


def pabak(a, b):
    keep = (a != "") & (b != "")
    return 2 * float((a[keep] == b[keep]).mean()) - 1


def gwet_ac1(a, b, labels=LABELS):
    """AC1：对边际不平衡不敏感的一致性系数，作为 κ 的稳健替代。"""
    keep = (a != "") & (b != "")
    a, b = a[keep], b[keep]
    n = len(a)
    q = len(labels)
    po = float((a == b).mean())
    cnt = (pd.Series(a).value_counts().reindex(labels, fill_value=0) +
           pd.Series(b).value_counts().reindex(labels, fill_value=0)) / (2 * n)
    pe = float((cnt * (1 - cnt)).sum()) / (q - 1)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def boot_ci(a, b, fn, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    keep = (a != "") & (b != "")
    a, b = a[keep], b[keep]
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(a[idx], b[idx])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [2.5, 97.5]))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(AUD, "A3_A.csv"))
    ap.add_argument("--b", default=os.path.join(AUD, "A3_B.csv"))
    ap.add_argument("--adj", default=None, help="裁决表：audit_id,label（可选）")
    ap.add_argument("--key", default=os.path.join(AUD, "a3_key.csv"))
    args = ap.parse_args()

    key = pd.read_csv(args.key, encoding="utf-8-sig")

    def load(path, rater):
        if not os.path.exists(path):
            raise SystemExit(f"找不到 {path}")
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["label"] = df["label"].astype(str).str.strip()
        if rater == "B":
            mp = pd.read_csv(os.path.join(AUD, "a3_map_B.csv"), encoding="utf-8-sig")
            if "order" not in df.columns:
                raise SystemExit(
                    "B 表缺 order 列：B 的样本编号是独立随机生成的，必须用 order 回接。\n"
                    "请用标注器页面上的「下载 CSV」导出，不要手工改表头。")
            df = df.drop(columns=["audit_id"], errors="ignore").merge(mp, on="order", how="left")
        return df[["audit_id", "label", "order"]]

    A, B = load(args.a, "A"), load(args.b, "B")
    m = key.merge(A.rename(columns={"label": "labA"}), on="audit_id", how="left") \
           .merge(B.rename(columns={"label": "labB"}), on="audit_id", how="left")
    m["labA"] = m["labA"].fillna("")
    m["labB"] = m["labB"].fillna("")

    n = len(m)
    done = int(((m.labA != "") & (m.labB != "")).sum())
    print(f"样本 {n}，两人都标完 {done}（缺 {n - done}）")
    if done == 0:
        raise SystemExit("还没有可用的标注结果")

    out = []
    k, po = cohen_kappa(m.labA.values, m.labB.values)
    lo, hi = boot_ci(m.labA.values, m.labB.values, lambda x, y: cohen_kappa(x, y)[0])
    out.append(("Cohen's κ（四类，含 Uncertain）", k, f"[{lo:.3f}, {hi:.3f}]",
                "主报告值；<0.4 差，0.4–0.6 中，0.6–0.8 好"))
    out.append(("观察一致率 p_o", po, "—", "最直观，但没扣掉偶然一致"))
    out.append(("PABAK", pabak(m.labA.values, m.labB.values), "—",
                "2p_o−1，不受类别不平衡影响"))
    out.append(("Gwet's AC1", gwet_ac1(m.labA.values, m.labB.values), "—",
                "边际严重不平衡时的稳健值"))

    # 去掉 Uncertain 再算一遍：区分「判不准」和「标准不同」
    sub = m[(m.labA.isin(["Eff", "Ex", "Mem"])) & (m.labB.isin(["Eff", "Ex", "Mem"]))]
    if len(sub) > 10:
        k2, _ = cohen_kappa(sub.labA.values, sub.labB.values, ["Eff", "Ex", "Mem"])
        out.append((f"Cohen's κ（剔除 Uncertain，n={len(sub)}）", k2, "—",
                    "若明显高于上行，说明分歧主要是「谁敢下判断」而不是「判成什么」"))

    # 重测一致性：重复样本自身
    rep = m[m.is_repeat == 1]
    if len(rep) >= 10:
        ra, rb = [], []
        for _, r in rep.iterrows():
            same_donor = m[(m.row == r.row) & (m.is_repeat == 0)]
            if len(same_donor):
                ra.append(r.labA)
                rb.append(same_donor.iloc[0].labA)
        if ra:
            ki, _ = cohen_kappa(np.array(ra), np.array(rb))
            out.append((f"标记者 A 重测 κ（n={len(ra)}）", ki, "—",
                        "内部一致性；低于总体 κ 说明判定标准本身不稳，先改规则卡"))

    print("\n=== 一致性 ===")
    for name, v, ci, note in out:
        print(f"{name:38s} {v:6.3f} {ci:16s} {note}")

    # ---------------------------------------------------------- 真值口径
    if args.adj and os.path.exists(args.adj):
        adj = pd.read_csv(args.adj, encoding="utf-8-sig").rename(columns={"label": "truth"})
        m = m.merge(adj[["audit_id", "truth"]], on="audit_id", how="left")
        # 裁决表只覆盖分歧样本；两人一致的样本直接用一致值当真值，否则 NaN 会被当成"非空"
        m["truth"] = m["truth"].fillna(
            pd.Series(np.where(m.labA == m.labB, m.labA, ""), index=m.index))
        src = "裁决后全样本（一致样本取共识 + 分歧样本取裁决）"
    else:
        # 临时口径：两人一致时视为真值，分歧留空
        m["truth"] = np.where(m.labA == m.labB, m.labA, "")
        src = "临时口径（仅双人一致子集 → 偏乐观，仅供流程自检，不可引用）"
    print(f"\n=== 噪声率与清洗效果 · {src} ===")

    t = m[m.truth != ""]
    if len(t) == 0:
        print("没有可用的真值，跳过")
        return

    # 三源各自的准确率：谁最接近人判
    rows = []
    for w in ["W1", "W2", "W3", "fused"]:
        acc = float((t[w] == t.truth).mean())
        rows.append((w, acc, len(t)))
    print("各标签源与人判一致率：")
    for w, acc, nn in rows:
        print(f"  {w:6s} {acc:.3f}  (n={nn})")

    # 分层加权噪声率：用抽样的层权重反推总体
    key_pop = key[key.is_repeat == 0].copy()
    w_h = key_pop.groupby("n_votes").size() / len(key_pop)
    sub_t = t[t.is_repeat == 0]
    est = 0.0
    detail = []
    for v in [1, 2, 3]:
        s = sub_t[sub_t.n_votes == v]
        if len(s) == 0:
            continue
        rate = float((s.fused != s.truth).mean())
        est += w_h.get(v, 0) * rate
        detail.append((v, len(s), rate, w_h.get(v, 0)))
    print(f"\n加权估计总体弱标签错误率 = {est:.3f}")
    for v, nn, rate, ww in detail:
        print(f"  {v} 票层：n={nn}, 错误率 {rate:.3f}, 总体权重 {ww:.3f}")

    # 清洗的 precision / recall：被剔的细胞里有多少是真错
    tp = int(((t.removed_by_cleaning == 1) & (t.fused != t.truth)).sum())
    fp = int(((t.removed_by_cleaning == 1) & (t.fused == t.truth)).sum())
    fn = int(((t.removed_by_cleaning == 0) & (t.fused != t.truth)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    print(f"\n清洗（剔除自置信度最低 20%）：precision {prec:.3f}，recall {rec:.3f}")
    print(f"  真错被剔 {tp}，好细胞被误剔 {fp}，真错被留下 {fn}")

    # 落盘
    res = pd.DataFrame({
        "metric": [r[0] for r in out] + ["weighted_noise_rate", "clean_precision", "clean_recall"],
        "value": [r[1] for r in out] + [est, prec, rec],
        "ci": [r[2] for r in out] + ["", "", ""],
        "note": [r[3] for r in out] + [src, src, src],
    })
    res.to_csv(os.path.join(AUD, "a3_results.csv"), index=False, encoding="utf-8-sig")
    print(f"\n→ {os.path.join(AUD, 'a3_results.csv')}")

    with open(os.path.join(AUD, "a3_results.md"), "w", encoding="utf-8") as fh:
        fh.write("# A3 盲评结果\n\n")
        fh.write(f"- 样本 {n}，双人完成 {done}\n- 口径：{src}\n\n")
        fh.write("| 指标 | 值 | 95% CI | 说明 |\n|---|---|---|---|\n")
        for name, v, ci, note in out:
            fh.write(f"| {name} | {v:.3f} | {ci} | {note} |\n")
        fh.write(f"\n| 加权弱标签错误率 | {est:.3f} | — | 分层加权，反推总体 |\n")
        fh.write(f"| 清洗 precision | {prec:.3f} | — | 被剔细胞中真错的比例 |\n")
        fh.write(f"| 清洗 recall | {rec:.3f} | — | 真错细胞中被剔的比例 |\n")
    print(f"→ {os.path.join(AUD, 'a3_results.md')}")


if __name__ == "__main__":
    main()
