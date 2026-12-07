# -*- coding: utf-8 -*-
"""
A3 第三步：从两人结果里挑出分歧样本，生成给第三人的裁决页。

用法：
    D:\\anaconda\\envs\\t05\\python.exe audit\\a3_adjudicate.py
    D:\\anaconda\\envs\\t05\\python.exe audit\\a3_adjudicate.py --a audit\\A3_A.csv --b audit\\A3_B.csv

产物：
    audit\\A3_裁决表.html         只含分歧细胞，界面与 A/B 表完全一致
    audit\\a3_disagree_list.csv   分歧清单（含两人各自给了什么，供你自己核对，不要给裁决人）

裁决人判完导出 A3_ADJ.csv，直接作为 a3_agreement.py 的 --adj 参数使用。
"""
import argparse
import json
import os
import re

import pandas as pd

AUD = os.path.dirname(os.path.abspath(__file__))


def load_rater(path, rater, key):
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
    return df[["audit_id", "label"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(AUD, "A3_A.csv"))
    ap.add_argument("--b", default=os.path.join(AUD, "A3_B.csv"))
    ap.add_argument("--out", default=os.path.join(AUD, "A3_裁决表.html"))
    args = ap.parse_args()

    key = pd.read_csv(os.path.join(AUD, "a3_key.csv"), encoding="utf-8-sig")
    A = load_rater(args.a, "A", key).rename(columns={"label": "labA"})
    B = load_rater(args.b, "B", key).rename(columns={"label": "labB"})

    m = key[["audit_id", "is_repeat", "n_votes", "fused", "donor", "condition"]] \
        .merge(A, on="audit_id", how="left").merge(B, on="audit_id", how="left")
    m["labA"] = m["labA"].fillna("")
    m["labB"] = m["labB"].fillna("")

    done = int(((m.labA != "") & (m.labB != "")).sum())
    print(f"两个人共同标完 {done} / {len(m)} 个样本")
    if done == 0:
        raise SystemExit("两份结果都还是空的，先让人标完再来。")

    dis = m[(m.labA != "") & (m.labB != "") & (m.labA != m.labB)].copy()
    print(f"分歧 {len(dis)} 个（占双方都标过的 {len(dis)/done:.1%}）")
    if len(dis) == 0:
        raise SystemExit("两人零分歧，不需要裁决。直接跑 a3_agreement.py。")

    # 分歧清单：给人看，含双方意见，不给裁决人
    lst = dis[["audit_id", "labA", "labB", "n_votes", "fused", "donor", "condition"]] \
        .rename(columns={"labA": "标记者A", "labB": "标记者B"})
    lp = os.path.join(AUD, "a3_disagree_list.csv")
    lst.to_csv(lp, index=False, encoding="utf-8-sig")
    print(f"分歧清单 -> {lp}（含两人意见，别给裁决人）")

    # 从 A 的 payload 里取这些细胞的表达数据，保持与标注器一致的画法
    payload = json.load(open(os.path.join(AUD, "a3_payload_A.json"), encoding="utf-8"))
    by_id = {c["id"]: c for c in payload["cells"]}
    missing = [x for x in dis.audit_id if x not in by_id]
    if missing:
        raise SystemExit(f"payload 里缺 {len(missing)} 个细胞，抽样与结果表不匹配：{missing[:5]}")

    # 裁决顺序再打乱一次，避免沿用 A 表的排列（A 表顺序本身已是随机的，这里再洗一遍更保险）
    rng = __import__("random").Random(20261123)
    order = list(dis.audit_id)
    rng.shuffle(order)
    cells = [{"id": cid, "z": by_id[cid]["z"], "qc": by_id[cid]["qc"]} for cid in order]

    data = {
        "genes": payload["genes"],
        "panel": payload["panel"],
        "n": len(cells),
        "rater": "ADJ",
        "cells": cells,
    }
    tpl = open(os.path.join(AUD, "A3_标注表_A.html"), encoding="utf-8").read()
    new = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    out, n = re.subn(r"const DATA = \{.*?\};\n", "const DATA = " + new + ";\n", tpl, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("模板替换失败：找不到 const DATA 行")

    out = out.replace("<title>A3 细胞类型盲评</title>", "<title>A3 分歧裁决</title>")
    out = out.replace("<h1>A3 细胞类型盲评</h1>", "<h1>A3 分歧裁决</h1>")
    out = out.replace('<span class="pill">标记者 A</span>', '<span class="pill">裁决人</span>')
    out = out.replace(
        "判定只依据下面的 marker 表达。信息不足时选「无法判断」，不要猜——猜出来的高一致性是假的。",
        "下面每个细胞都是两位标记者给出了<strong>不同判断</strong>的。你看不到他们各自选了什么——"
        "这是故意的，请完全独立地按同一张规则卡重判一遍，不要试图猜他们的意思。")
    open(args.out, "w", encoding="utf-8").write(out)

    print(f"裁决页 -> {args.out}（{len(cells)} 个分歧细胞，含 {int(dis.is_repeat.sum())} 个重复样本）")
    print("\n下一步：把 A3_裁决表.html 发给裁决人，判完导出 A3_ADJ.csv，然后跑：")
    print("  D:\\anaconda\\envs\\t05\\python.exe audit\\a3_agreement.py "
          "--a audit\\A3_A.csv --b audit\\A3_B.csv --adj audit\\A3_ADJ.csv")


if __name__ == "__main__":
    main()
