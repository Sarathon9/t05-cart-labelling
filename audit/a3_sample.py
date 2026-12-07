# -*- coding: utf-8 -*-
"""A3 双人盲评：抽样 + 生成盲表

为什么要分层抽样
----------------
纯随机抽 800 个细胞，其中约 2/3 是三源一致的细胞，分歧细胞只占少数，
估出来的「噪声率」精度很差，而且无法回答「三源分歧到底谁对」。
所以按三源一致程度分层，每层固定配额，事后用层权重（N_h/n_h）反推总体。

盲法设计
--------
盲表里不出现：模型预测、三源标签、供体、刺激条件、UMAP/簇编号。
只出现：随机 ID + 18 个 marker 的 z 值 + 三个质控数（基因数/UMI/线粒体%）。
理由：一旦给出供体或刺激条件，标记者会「预期刺激组更多 Eff」，判读就被污染；
给出 UMAP 位置等于把聚类标签间接递过去，属于循环论证。

重复样本
--------
5% 的细胞以新 ID 再出现一次，用来算标记者自身的重测一致性（intra-rater κ）。
如果 intra-rater κ 本身就低，说明判定规则写得不够死，先去改规则卡，别急着怪数据。

用法
----
    python audit/a3_sample.py                 # 默认 800 个 + 40 个重复
    python audit/a3_sample.py --n 1000 --repeats 60
"""

import argparse
import json
import os
import string
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INTERIM = os.path.join(ROOT, "data", "interim")
OUT = os.path.join(ROOT, "audit")

CLASSES = ["Eff", "Ex", "Mem"]
PANEL = {
    "Effector": ["GZMB", "PRF1", "IFNG", "GNLY", "NKG7", "CCL5"],
    "Exhaustion": ["PDCD1", "LAG3", "HAVCR2", "TOX", "TIGIT", "ENTPD1"],
    "Memory": ["IL7R", "TCF7", "CCR7", "SELL", "LTB", "CD27"],
}
# 每层配额比例：全一致 / 两源一致 / 三源全不同
ALLOC = {3: 0.25, 2: 0.525, 1: 0.225}


def rid(rng, n=6):
    return "".join(rng.choice(list(string.ascii_uppercase + "23456789"), n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--skip-html", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---------- 1. 读标签，算三源一致程度 ----------
    d = np.load(os.path.join(INTERIM, "labels.npz"), allow_pickle=True)
    obs_names = d["obs_names"].astype(str)
    P = d["P"]
    hard = d["hard"].astype(int)
    margin = d["margin"]
    srcs = np.stack([d["P_W1"].argmax(1), d["P_W2"].argmax(1), d["P_W3"].argmax(1)], axis=1)
    # 三源里有几票支持融合标签（3 = 全一致）
    votes = (srcs == hard[:, None]).sum(1)

    # 清洗判据（近似 e03c：保留自置信度前 80%）
    p_given = P[np.arange(len(P)), hard]
    q20 = np.quantile(p_given, 0.20)
    removed = (p_given < q20).astype(int)

    # 供体 / 条件
    import anndata as ad
    adata = ad.read_h5ad(os.path.join(INTERIM, "gse145809_qc.h5ad"), backed="r")
    obs = adata.obs.loc[obs_names]
    donor = obs["donor"].astype(str).values
    cond = obs["condition"].astype(str).values
    n_genes = obs["n_genes"].values.astype(int)
    n_umi = obs["total_counts"].values.astype(int)
    pct_mt = obs["pct_mito"].values.astype(float)

    # ---------- 2. 按 votes 分层抽样 ----------
    picked = []
    for v, frac in ALLOC.items():
        n_h = int(round(args.n * frac))
        pool = np.where(votes == v)[0] if v < 3 else np.where(votes == 3)[0]
        # votes==3 表示三源都和融合标签一致
        take = rng.choice(pool, size=min(n_h, len(pool)), replace=False)
        picked.append(take)
    pick = np.sort(np.concatenate(picked))

    # ---------- 3. 加重复样本 ----------
    rep_src = rng.choice(pick, size=args.repeats, replace=False)

    # ---------- 4. 读 marker 表达（只读需要的 18 列 + 抽中的行）----------
    genes = [g for grp in PANEL.values() for g in grp]
    missing = [g for g in genes if g not in adata.var_names]
    if missing:
        print(f"[warn] 缺基因 {missing}，已跳过")
    genes = [g for g in genes if g in adata.var_names]
    rows = np.concatenate([pick, rep_src])
    sub = adata[rows, genes]
    X = np.asarray(sub.layers["lognorm"].todense(), dtype=np.float32)

    # z 值在整个抽中样本内标准化（同一把尺子，跨标记者可比）
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd

    # ---------- 5. 造记录 ----------
    records = []
    for i, r in enumerate(rows):
        n_repeat = i >= len(pick)
        if n_repeat:
            orig = rep_src[i - len(pick)]
            hid = f"R{rid(rng)}"
        else:
            orig = r
            hid = rid(rng)
        records.append({
            "audit_id": hid,
            "row": int(orig),
            "is_repeat": int(n_repeat),
            "z": [round(float(v), 2) for v in Z[i]],
            "n_genes": int(n_genes[orig]),
            "n_umi": int(n_umi[orig]),
            "pct_mt": round(float(pct_mt[orig]), 2),
        })

    key = pd.DataFrame({
        "audit_id": [r["audit_id"] for r in records],
        "cell_id": [obs_names[r["row"]] for r in records],
        "row": [r["row"] for r in records],
        "is_repeat": [r["is_repeat"] for r in records],
        "n_votes": [int(votes[r["row"]]) for r in records],
        "W1": [CLASSES[srcs[r["row"], 0]] for r in records],
        "W2": [CLASSES[srcs[r["row"], 1]] for r in records],
        "W3": [CLASSES[srcs[r["row"], 2]] for r in records],
        "fused": [CLASSES[hard[r["row"]]] for r in records],
        "margin": [round(float(margin[r["row"]]), 4) for r in records],
        "p_given": [round(float(p_given[r["row"]]), 4) for r in records],
        "removed_by_cleaning": [int(removed[r["row"]]) for r in records],
        "donor": [donor[r["row"]] for r in records],
        "condition": [cond[r["row"]] for r in records],
    })
    key.to_csv(os.path.join(OUT, "a3_key.csv"), index=False, encoding="utf-8-sig")

    # ---------- 6. 两份盲表（顺序不同、ID 不同）----------
    meta = {"genes": genes, "panel": PANEL, "n": len(records)}
    for rater in ("A", "B"):
        idx = rng.permutation(len(records))
        payload = []
        for j in idx:
            r = records[j]
            payload.append({
                "id": rid(rng) if rater == "B" else r["audit_id"],
                "z": r["z"],
                "qc": [r["n_genes"], r["n_umi"], r["pct_mt"]],
            })
        blob = dict(meta)
        blob["cells"] = payload
        blob["rater"] = rater
        # 映射表：B 用独立 ID，事后靠顺序号对齐
        pd.DataFrame({"order": range(len(payload)),
                      "audit_id": [records[j]["audit_id"] for j in idx]}).to_csv(
            os.path.join(OUT, f"a3_map_{rater}.csv"), index=False, encoding="utf-8-sig")
        with open(os.path.join(OUT, f"a3_payload_{rater}.json"), "w", encoding="utf-8") as fh:
            json.dump(blob, fh, ensure_ascii=False, separators=(",", ":"))
        if not args.skip_html:
            write_html(rater, blob, os.path.join(OUT, f"A3_标注表_{rater}.html"))

    # ---------- 7. 汇报 ----------
    print(f"抽中 {len(pick)} 个细胞 + {args.repeats} 个重复 = {len(records)} 条")
    base = key[key["is_repeat"] == 0]
    print("按三源一致程度：" + ", ".join(
        f"{k}票 {int((base.n_votes == k).sum())}" for k in (3, 2, 1)))
    print("按供体：" + ", ".join(f"{k} {v}" for k, v in base.donor.value_counts().items()))
    print("按条件：" + ", ".join(f"{k} {v}" for k, v in base.condition.value_counts().items()))
    expect = base.condition.value_counts(normalize=True)
    print(f"条件分布（抽样）: {dict(expect.round(3))}")
    print(f"\n→ 盲表：{OUT}\\A3_标注表_A.html / _B.html")
    print(f"→ 机密对照：{OUT}\\a3_key.csv（**不要给标记者**）")
    print("→ 两人标完后跑：python audit/a3_agreement.py --a A3_A.csv --b A3_B.csv")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A3 盲评 · 标记者 __RATER__</title>
<style>
:root{--ink:#1d2129;--sub:#5c6470;--line:#e5e7eb;--bg:#f7f7f8;--card:#fff;
--eff:#d55e00;--ex:#cc79a7;--mem:#0072b2;--unk:#8c8c8c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:820px;margin:0 auto;padding:20px 20px 60px}
header{display:flex;align-items:center;gap:16px;padding:10px 0 14px;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0;font-weight:600}
.pill{font-size:12px;color:var(--sub);background:var(--card);border:1px solid var(--line);
border-radius:999px;padding:3px 10px}
.bar{height:4px;background:var(--line);border-radius:2px;margin:14px 0 20px;overflow:hidden}
.bar>i{display:block;height:100%;background:#0f6e56;width:0;transition:width .2s}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.cid{font:13px/1 monospace;color:var(--sub);letter-spacing:1px}
.qc{font-size:12px;color:var(--sub);margin:6px 0 16px}
.qc b{color:var(--ink);font-weight:500}
.grp{margin:12px 0 4px;font-size:12px;color:var(--sub);letter-spacing:.5px}
.row{display:grid;grid-template-columns:64px 1fr 44px;align-items:center;gap:8px;margin:3px 0}
.row .g{font:12px/1.2 monospace;color:var(--sub)}
.track{height:10px;background:#f0f1f3;border-radius:5px;position:relative;overflow:hidden}
.track>i{position:absolute;left:50%;top:0;height:100%;border-radius:5px}
.row .v{font:11px/1 monospace;color:var(--sub);text-align:right}
.btns{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:22px}
button{font:15px/1.2 inherit;padding:14px 8px;border-radius:10px;border:1px solid var(--line);
background:var(--card);cursor:pointer;transition:.12s;color:var(--ink)}
button:hover{border-color:#b4b2a9;transform:translateY(-1px)}
button.eff{border-color:var(--eff)}button.ex{border-color:var(--ex)}
button.mem{border-color:var(--mem)}button.unk{border-color:var(--unk)}
kbd{display:inline-block;font:11px/1 monospace;color:var(--sub);border:1px solid var(--line);
border-radius:4px;padding:2px 5px;margin-left:6px;vertical-align:1px}
.foot{display:flex;justify-content:space-between;align-items:center;margin-top:18px;font-size:13px;color:var(--sub)}
.warn{background:#fdf6e3;border-left:3px solid #b45309;padding:10px 14px;border-radius:0 6px 6px 0;
font-size:13px;color:#5b4a1f;margin-bottom:16px}
.done{display:none;text-align:center;padding:40px 0}
.done h2{font-size:18px}
textarea{width:100%;height:120px;font:12px/1.5 monospace;border:1px solid var(--line);border-radius:8px;padding:8px}
a.dl{display:inline-block;margin-top:12px;padding:10px 18px;border:1px solid var(--line);
border-radius:8px;text-decoration:none;color:var(--ink);background:var(--card)}
</style></head><body><div class="wrap">
<header><h1>A3 细胞类型盲评</h1>
<span class="pill">标记者 __RATER__</span>
<span class="pill" id="prog">0 / 0</span>
<span class="pill" id="clock">00:00</span></header>
<div class="bar"><i id="pb"></i></div>

<div id="warn" class="warn">
判定只依据下面的 marker 表达。信息不足时选「无法判断」，不要猜——猜出来的高一致性是假的。
</div>

<div class="card" id="card">
  <div class="cid" id="cid">—</div>
  <div class="qc" id="qc"></div>
  <div id="bars"></div>
  <div class="btns">
    <button class="eff" data-k="Eff">Effector<kbd>1</kbd></button>
    <button class="ex"  data-k="Ex">Exhausted<kbd>2</kbd></button>
    <button class="mem" data-k="Mem">Memory<kbd>3</kbd></button>
    <button class="unk" data-k="Uncertain">无法判断<kbd>4</kbd></button>
  </div>
  <div class="foot"><span id="last">—</span><span><kbd>←</kbd> 回退一题</span></div>
</div>

<div class="done" id="done">
  <h2>全部标完了</h2>
  <p style="color:var(--sub)">把下面这段文本发回，或点按钮下载 CSV。</p>
  <button onclick="exportCSV()">下载 CSV</button>
  <div style="margin-top:16px"><textarea id="dump" readonly></textarea></div>
</div>

<script>
const DATA = __DATA__;
const KEY = "a3_" + DATA.rater;
const LAB = {};
let i = 0, t0 = Date.now();
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");

function draw(d){
  document.getElementById("cid").textContent = "样本 " + d.id;
  const q = d.qc;
  document.getElementById("qc").innerHTML =
    "检出基因 <b>" + q[0] + "</b> · UMI <b>" + q[1] + "</b> · 线粒体 <b>" + q[2] + "%</b>";
  let h = "";
  const groups = Object.keys(DATA.panel);
  groups.forEach(function(gname, gi){
    h += '<div class="grp">' + gname + '</div>';
    DATA.panel[gname].forEach(function(g){
      const gi2 = DATA.genes.indexOf(g);
      if (gi2 < 0) return;
      const z = d.z[gi2];
      const w = Math.min(50, Math.max(0, Math.abs(z) / 4 * 50));
      const color = z >= 0 ? (gi === 0 ? "#d55e00" : gi === 1 ? "#cc79a7" : "#0072b2") : "#d9d9d9";
      const left = z >= 0 ? 50 : 50 - w;
      h += '<div class="row"><span class="g">' + g + '</span>' +
           '<span class="track"><i style="left:' + left + '%;width:' + w +
           '%;background:' + color + '"></i></span>' +
           '<span class="v">' + z.toFixed(1) + '</span></div>';
    });
  });
  document.getElementById("bars").innerHTML = h;
}

function update(){
  const n = DATA.cells.length, k = Object.keys(LAB).length;
  document.getElementById("prog").textContent = k + " / " + n;
  document.getElementById("pb").style.width = (k / n * 100) + "%";
}

function pick(label){
  if (i >= DATA.cells.length) return;
  LAB[DATA.cells[i].id] = label;
  localStorage.setItem(KEY, JSON.stringify(LAB));
  document.getElementById("last").textContent = "上一题：" + label;
  i++; next();
}

function next(){
  update();
  if (i >= DATA.cells.length){
    document.getElementById("card").style.display = "none";
    document.getElementById("warn").style.display = "none";
    document.getElementById("done").style.display = "block";
    document.getElementById("dump").value = JSON.stringify(LAB);
    return;
  }
  draw(DATA.cells[i]);
}

function back(){
  if (i === 0) return;
  i--;
  delete LAB[DATA.cells[i].id];
  localStorage.setItem(KEY, JSON.stringify(LAB));
  document.getElementById("done").style.display = "none";
  document.getElementById("card").style.display = "block";
  document.getElementById("warn").style.display = "block";
  next();
}

function exportCSV(){
  let s = "order,audit_id,label\n";
  DATA.cells.forEach(function(c, n){
    s += n + "," + c.id + "," + (LAB[c.id] || "") + "\n";
  });
  const b = new Blob(["\ufeff" + s], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(b);
  a.download = "A3_" + DATA.rater + ".csv";
  a.click();
}

document.querySelectorAll("button[data-k]").forEach(function(b){
  b.onclick = function(){ pick(b.dataset.k); };
});
document.addEventListener("keydown", function(e){
  const m = {"1":"Eff","2":"Ex","3":"Mem","4":"Uncertain"};
  if (m[e.key]) { pick(m[e.key]); e.preventDefault(); }
  if (e.key === "ArrowLeft") { back(); e.preventDefault(); }
});
setInterval(function(){
  const s = Math.floor((Date.now() - t0) / 1000);
  document.getElementById("clock").textContent =
    String(Math.floor(s/60)).padStart(2,"0") + ":" + String(s%60).padStart(2,"0");
}, 1000);

// 续标：已标过的跳过
while (i < DATA.cells.length && LAB[DATA.cells[i].id]) i++;
t0 = Date.now();
next();
</script></div></body></html>
"""


def write_html(rater, blob, path):
    s = TEMPLATE.replace("__DATA__", json.dumps(blob, ensure_ascii=False, separators=(",", ":")))
    s = s.replace("__RATER__", rater)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(s)
    print(f"  html -> {os.path.basename(path)} ({len(s)//1024} KB)")


if __name__ == "__main__":
    main()
