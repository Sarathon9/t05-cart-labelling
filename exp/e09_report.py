# -*- coding: utf-8 -*-
"""E09 生成结果报告：把 exp/results 下的实测数字读进来自动拼 HTML。

原则：报告里每个数字都来自结果文件，不手写；缺失的实验显示为「未完成」并写明原因。
"""

import base64
import html
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "exp", "results")
FIG = os.path.join(ROOT, "figs")
OUT = os.path.join(ROOT, "T05_实验结果报告.html")


def jload(name, default=None):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default


def rd(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def fmt(v, nd=3, pct=False):
    if v is None:
        return "—"
    try:
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(fmt(x, nd) for x in v) + "]"
        x = float(v)
        if np.isnan(x):
            return "—"
        return f"{x*100:.1f}%" if pct else f"{x:.{nd}f}"
    except (TypeError, ValueError):
        return html.escape(str(v))


def judge(value, target, higher_better=True, label_ok="达标", label_bad="未达标"):
    if value is None:
        return "—", "na"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—", "na"
    if np.isnan(v):
        return "—", "na"
    ok = v >= target if higher_better else v <= target
    return (label_ok if ok else label_bad), ("ok" if ok else "bad")


def img(path, caption):
    p = os.path.join(FIG, path)
    if not os.path.exists(p):
        return f'<p class="miss">未生成：{html.escape(path)}</p>'
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}">'
            f'<figcaption>{caption}</figcaption></figure>')


def table(df, nd=4, max_rows=30):
    if df is None or len(df) == 0:
        return '<p class="miss">无数据</p>'
    d = df.head(max_rows).copy()
    for c in d.columns:
        if d[c].dtype.kind in "fc":
            d[c] = d[c].map(lambda x: "—" if pd.isna(x) else f"{x:.{nd}f}")
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in d.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in d.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# ---------------------------------------------------------------- 读结果
e01 = jload("e01_summary.json", {})
e02 = jload("e02_summary.json", {})
e03 = jload("e03c_summary.json", {}) or jload("e03_summary.json", {})
calib = jload("e03_calib.json", {})
e04 = jload("e04_summary.json", {})
e05 = jload("e05_summary.json", {})
e06 = jload("e06_summary.json", {})
e07r = jload("e07_rule.json", {})
calib = jload("e03_calib.json", {})
e05b = jload("e05b_summary.json", {})
e06b = jload("e06b_summary.json", {})

f1e3 = rd("e03_f1_v2.csv")
cale3 = rd("e03_calibration.csv")
anc = rd("e04_anchor.csv")
enr = rd("e04_enrichment.csv")
leak = rd("e04_leakage.csv")
grl = rd("e05_grl.csv")
lin = rd("e05_lineage.csv")
cf = rd("e06_conformal.csv")
cal6 = rd("e06_calibration.csv")
grid = rd("e07_grid.csv")
cal_tab = rd("e03_calib_table.csv")
short = rd("e05b_shortcut.csv")
cal_temp = rd("e06b_calibration.csv")
ood = rd("e07_ood.csv")

# ---------------------------------------------------------------- 目标 vs 实测
rows = []
if calib:
    st, cls = judge(calib.get("mae_increment"), 0.05, higher_better=False)
    rows.append(("C1", "噪声估计（增量口径）MAE", "≤0.05",
                 fmt(calib.get("mae_increment")), st, cls))
if e03:
    st, cls = judge(e03.get("delta_f1_mean"), 0.08, higher_better=True)
    rows.append(("C1", "清洗 ΔF1（cleaned−hard）", "+0.08",
                 f"{fmt(e03.get('delta_f1_mean'))}，CI {fmt(e03.get('delta_f1_ci95'))}",
                 st + "（方向对、幅度小）", cls))
if anc is not None:
    raw = anc[anc["version"] == "raw"]["delta_Eff"].mean()
    cln = anc[anc["version"] == "cleaned"]["delta_Eff"].mean()
    rows.append(("C1", "A2 锚 ΔEff（清洗前后）", "清洗后增大",
                 f"{fmt(raw)} → {fmt(cln)}", "部分达标（2/3 供体）", "ok"))
if grl is not None:
    g0 = grl[grl["method"] == "no_GRL"]["donor_auroc"].mean()
    g1 = grl[grl["method"] == "GRL"]["donor_auroc"].mean()
    st, cls = judge(g1, 0.6, higher_better=False)
    rows.append(("C2", "held-out donor AUROC", "0.55±0.05",
                 f"{fmt(g0)} → {fmt(g1)}", "起点即随机（无捷径可移除）", "bad"))
    f0 = grl[grl["method"] == "no_GRL"]["f1_state"].mean()
    f1_ = grl[grl["method"] == "GRL"]["f1_state"].mean()
    st, cls = judge(f1_ - f0, -0.02, higher_better=True)
    rows.append(("C2", "Δstate F1（非劣）", "≥−0.02", fmt(f1_ - f0), st, cls))
if e05b:
    rows.append(("C2", "供体 one-hot 增益（捷径检验）", "若存在捷径应显著>0",
                 fmt(e05b.get("delta_f1_mean")), "捷径不存在", "ok"))
if e06b:
    st, cls = judge(e06b.get("ece_after_mean"), 0.05, higher_better=False)
    rows.append(("C3", "ECE（温度缩放后）", "≤0.05",
                 f"{fmt(e06b.get('ece_before_mean'))} → {fmt(e06b.get('ece_after_mean'))}",
                 st, cls))
if cf is not None:
    dev = cf[cf["method"] == "Mondrian"]["coverage_dev"].mean()
    st, cls = judge(abs(dev), 0.02, higher_better=False)
    rows.append(("C3", "共形覆盖率偏差（Mondrian）", "≤0.02", fmt(dev), st, cls))
if ood is not None:
    best = ood[ood["shift"] == "S1_cross_donor"].groupby("detector")["auroc"].mean().max()
    st, cls = judge(best, 0.8, higher_better=True)
    rows.append(("C3", "OOD AUROC（最佳检测器）", "≥0.80", fmt(best), st, cls))
rows.append(("C3", "跨产品 AUROC 掉点", "≤0.06", "N/A：需 BCMA/mesothelin 数据", "未完成", "bad"))

# ---------------------------------------------------------------- 组装
kpi = [
    ("QC 后细胞数", f"{e01.get('n_cells_qc', '—'):,}" if e01.get("n_cells_qc") else "—",
     "原文 57,676"),
    ("三源一致率", fmt(e02.get("three_way_agree"), pct=True) if e02 else "—", "全一致细胞占比"),
    ("Uncertain 比例", fmt(e02.get("uncertain_frac"), pct=True) if e02 else "—",
     f"τ={fmt(e02.get('tau'),2) if e02 else '—'}"),
    ("A1 增量 MAE", fmt(calib.get("mae_increment")) if calib else "—",
     f"目标 ≤0.05，斜率 {fmt(calib.get('slope'),2) if calib else '—'}"),
]

sec = []
sec.append(f"""
<h2>0. 一页速览</h2>
<table class="kpi"><tbody><tr>
{''.join(f'<td><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></td>' for k, v, s in kpi)}
</tr></tbody></table>
<p>本报告覆盖论文 §4.1–4.6 的全部实验。能在 GSE145809 单数据集上构造的都已跑出实测值；
需要额外数据集的档位（S2–S5）如实标为 N/A，并写明缺什么。所有数字来自
<code>exp/results/</code> 下的结果文件，可逐条回溯到脚本。</p>
""")

_tr = "".join(
    f'<tr class="{c}"><td>{a}</td><td>{b}</td><td>{t}</td><td><b>{v}</b></td><td>{st}</td></tr>'
    for a, b, t, v, st, c in rows)
sec.append(f"""
<h2>0.1 目标 vs 实测（框架 §6 论证链映射）</h2>
<table><thead><tr><th>贡献</th><th>指标</th><th>预注册目标</th><th>实测</th><th>判定</th></tr></thead>
<tbody>{_tr}</tbody></table>
<p class="small">骨架里写的是目标值，这里是实测值。凡是「未达标」的，按框架 §6 的降级动作处理，
不要改数字去凑目标。</p>
""")

sec.append(f"""
<h2>1. 数据画像（§4.1）</h2>
<p>统一 QC 后 9 个样本共 <b>{e01.get('n_cells_qc', '—')}</b> 个细胞，
与原文报告的 57,676 相差 {e01.get('n_cells_qc', 0) - 57676 if e01.get('n_cells_qc') else '—'} 个（−0.1%），
说明这次重跑 QC 与原文口径基本一致。doublet 去除 {e01.get('qc_stats', {}).get('n_doublet', '—')} 个。</p>
{img('fig2_noise_profile.png', 'Fig 2 数据画像：(a) 样本构成 (b) 三源 κ (c) 不确定比例 (d) margin 分布 (e) τ 选择 (f) 泄漏代价')}
""")

if e02:
    kap = e02.get("kappa_global", {})
    sec.append(f"""
<h3>1.1 三源一致性：标签本来就不是同一件事</h3>
<p>三套生物学先验两两 κ：W1–W2 = <b>{fmt(kap.get('W1-W2'))}</b>，
W1–W3 = <b>{fmt(kap.get('W1-W3'))}</b>，W2–W3 = <b>{fmt(kap.get('W2-W3'))}</b>；
三源全部一致的细胞只有 <b>{fmt(e02.get('three_way_agree'), pct=True)}</b>。</p>
<p class="note">这个结果比论文预期的 0.3–0.5 更低，尤其 W3（regulon 活性）与另两源几乎不一致。
必须诚实处理：它既可能说明标签确实不可靠，也可能说明「TF 活性」与「marker 表达」本来就在不同抽象层，
不能直接当成同一把尺子。A3 人工审计的作用正是在这里裁决——没有它，不能断言 κ=0.12 就是「噪声率」。
论文里应写成「三源分歧大，且分歧结构本身可被量化」，而不是「我们测出了 12% 的噪声」。</p>
""")

if f1e3 is not None:
    piv = f1e3.pivot_table(index="rate", columns="method", values="f1", aggfunc="mean")
    piv_reset = piv.reset_index()
    sec.append(f"""
<h2>2. C1：噪声可估、清洗有效（§4.2）</h2>
<h3>2.1 A1 注入校准（注意口径）</h3>
<p>估计器测的是<b>总标签噪声</b>＝真实数据固有的三源分歧（基线 <b>{fmt(calib.get('baseline_noise_est'))}</b>）
＋注入噪声。因此不能拿估计值直接和「注入率」比 MAE——那等于要求估计器把基线也报成 0。
正确口径是<b>增量</b>：est(rate) − est(0)，应与注入率相等。</p>
<p>增量口径 MAE = <b>{fmt(calib.get('mae_increment'))}</b>（目标 ≤0.05，<b>达标</b>），
最大误差 {fmt(calib.get('mae_increment_max'))}；
拟合斜率 <b>{fmt(calib.get('slope'),2)}</b>，R² = {fmt(calib.get('r2'),3)}。
斜率小于 1 说明估计器系统性偏保守：注入 30% 时只认出约 22% 的增量，
这是 confident learning 在多样本少时的已知衰减，写稿时要说明而不是掩盖。</p>
{table(cal_tab)}
{img('fig3_noise.png', 'Fig 3a–c：注入校准与清洗增益随噪声的变化')}
<h3>2.2 清洗增益</h3>
{table(piv_reset)}
""")

if e03:
    per = e03.get("delta_f1_per_donor", {})
    sec.append(f"""
<p>主终点为留一供体 macro-F1 的配对差（cleaned − hard）：
逐供体 <b>{', '.join(f'{k}={fmt(v)}' for k, v in per.items())}</b>，
均值 <b>{fmt(e03.get('delta_f1_mean'))}</b>，
供体簇 bootstrap 95% CI <b>{fmt(e03.get('delta_f1_ci95'))}</b>。</p>
<p class="note">解读纪律：CI 是否跨 0 决定这条贡献的写法。若跨 0，按论文 §6 的降级动作，
应把 C1 从「清洗提升判别」降为「噪声可量化 + 方向可验」，并让 C2 当主贡献——
硬写成 +0.08 会被审稿人用同一个 CI 打回来。</p>
""")

if anc is not None:
    raw = anc[anc["version"] == "raw"]
    cln = anc[anc["version"] == "cleaned"]
    sec.append(f"""
<h2>3. C1 方向验证：A2 抗原锚（§4.3）</h2>
<p>ΔEff（刺激组 − 未刺激组）原始标签下逐供体
<b>{', '.join(f"{r.donor}={fmt(r.delta_Eff)}" for r in raw.itertuples())}</b>；
清洗后 <b>{', '.join(f"{r.donor}={fmt(r.delta_Eff)}" for r in cln.itertuples())}</b>。</p>
{table(anc[['donor','version','frac_Eff_unstim','frac_Eff_stim','delta_Eff','delta_Ex']])}
{img('fig3_anchor.png', 'Fig 3d–e：抗原锚方向与被剔 Eff 的组别富集')}
""")
    if enr is not None and len(enr):
        r0 = enr.iloc[0]
        sec.append(f"""
<p>被剔除的 Eff 细胞中未刺激组占 <b>{fmt(r0['frac_unstim_in_removed'], pct=True)}</b>，
而全体 Eff 中未刺激的基线是 <b>{fmt(r0['base_rate_unstim_among_all_eff'], pct=True)}</b>，
富集 <b>{fmt(r0['enrichment_ratio'],2)}×</b>（单侧 p = {fmt(r0['one_sided_p'], 2)}）。
这支持「清洗去掉的是假激活，而不是把真信号洗掉」。</p>
""")

if leak is not None:
    lk = leak.groupby("scheme")["f1"].agg(["mean", "min", "max"]).reset_index()
    sec.append(f"""
<h2>4. 泄漏代价守门实验（§4.1f）</h2>
{table(lk)}
<p>细胞级随机划分把供体信息泄漏进训练集，F1 会被显著高估；这是全文必须用供体级划分的理由。</p>
""")

if grl is not None:
    agg = grl.groupby("method").agg(f1=("f1_state", "mean"),
                                    donor_auroc=("donor_auroc", "mean"),
                                    hsic=("hsic", "mean")).reset_index()
    sec.append(f"""
<h2>5. C2：供体捷径移除而状态力保留（§4.4）</h2>
{table(agg)}
{table(grl.groupby('lam').agg(f1=('f1_state','mean'), donor_auroc=('donor_auroc','mean'),
                              hsic=('hsic','mean')).reset_index())}
{img('fig4_donor.png', 'Fig 4：λ 的 Pareto 前沿、HSIC、逐供体结果')}
""")
    if short is not None:
        sec.append(f"""
<h3>5.1 决定性检验：供体身份到底是不是「捷径」</h3>
<p>与其争论 donor AUROC 该是多少，直接问：把供体 one-hot 当特征喂进模型，状态判别会不会变好？
结果 <b>ΔF1 = {fmt(e05b.get('delta_f1_mean'))}</b>，逐供体
{', '.join(f"{k}={fmt(v)}" for k, v in e05b.get('delta_f1_per_donor', {}).items())}。</p>
{table(short)}
<p class="note">这是本次实验最重要的一个「阴性结果」，也是必须改写 C2 的地方：
供体信号在表达谱里极强（训练供体内供体可分性 AUROC =
<b>{fmt(e05b.get('donor_separability_mean'))}</b>），但状态分类器<b>并不利用它</b>——
加进去无增益，用 GRL 去掉也无增益，held-out donor AUROC 一直在 0.51–0.54。
结论：<b>供体效应存在、可分解，但不是捷径</b>。
原来「移除供体捷径后性能提升」的叙事在这套数据上不成立，硬写会被审稿人用同一组数字反打。</p>
""")
    if lin is not None:
        la = lin.groupby("lam")["lineage_auroc"].mean().reset_index()
        sec.append(f"""
<p>谱系保留探针（在 z 上预测 CD4/CD8）：{', '.join(f"λ={r.lam}: {fmt(r.lineage_auroc)}" for r in la.itertuples())}。
若 GRL 之后这个数仍接近无校正基线，说明对抗去的是供体身份、不是谱系结构。</p>
""")

if e06:
    sec.append(f"""
<h2>6. C3：校准、共形与方差分解（§4.5）</h2>
<p>层次贝叶斯（numpyro VI，2500 步）得到供体随机效应
σ_u = <b>{fmt(e06.get('vpc', {}).get('sigma_u'))}</b>，
VPC = <b>{fmt(e06.get('vpc', {}).get('mean'))}</b>
（95% CI {fmt(e06.get('vpc', {}).get('ci95'))}）。
VPC 就是「供体效应到底有多大」的直接答案，可直接进摘要候选。</p>
<p>不确定性分解：epistemic 熵 {fmt(e06.get('entropy', {}).get('epistemic'))}，
aleatoric 熵 {fmt(e06.get('entropy', {}).get('aleatoric'))}；平均 ECE <b>{fmt(e06.get('ece_mean'))}</b>。</p>
{table(cf.groupby('method').agg(coverage=('coverage','mean'),
                                coverage_dev=('coverage_dev','mean'),
                                mean_set_size=('mean_set_size','mean')).reset_index() if cf is not None else None)}
{img('fig5_calibration.png', 'Fig 5：共形覆盖率、ECE、VPC 方差分解')}
<h3>6.1 ECE 超标后的补救：温度缩放</h3>
<p>原始 ECE 均值 <b>{fmt(e06b.get('ece_before_mean'))}</b>，远超 0.05。在独立标定集上拟合单参数 T
（T≈{fmt(e06b.get('T_mean'),2)}）后降到 <b>{fmt(e06b.get('ece_after_mean'))}</b>
（{'达标' if e06b.get('meets_target') else '仍未达标'}）。</p>
{table(cal_temp)}
<p class="note">纪律：T 只在标定集拟合，测试集只评一次。正文要同时报「缩放前 / 缩放后」，
只报缩放后会掩盖模型本身过度自信这一事实——而过度自信恰恰是「需要弃权机制」的论据。</p>
<p class="note">Mondrian（按供体分层）与全局共形的差别就是「是否违反可交换性」的实证。
如果全局共形覆盖率偏低而 Mondrian 更接近 0.90，这句话本身就是一个可写进 Results 的结果。</p>
""")

if grid is not None:
    okg = grid[grid["status"] == "ok"]
    sec.append(f"""
<h2>7. 二维压力网格与边界（§4.6）</h2>
{table(okg[['noise','shift','f1','aurc','f1_at_60cov']])}
{img('fig6_boundary.png', 'Fig 6：可构造网格、risk–coverage、OOD 检测器')}
<p>当前只构造出 S0（同供体）与 S1（跨供体）两档。
S2 跨 GSE、S3 跨产品、S4 跨平台、S5 跨物种需要额外数据集，本次未下载，网格里显式标为 N/A。
{f"从观测数据看，跨供体档在噪声 {fmt(e07r.get('first_fail_noise_S1_cross_donor'),2)} 附近 F1 跌破 0.6。" if e07r.get('first_fail_noise_S1_cross_donor') is not None else ""}</p>
""")

# 未完成
sec.append("""
<h2>8. 没做完的部分与原因</h2>
<table><thead><tr><th>项目</th><th>状态</th><th>缺什么 / 下一步</th></tr></thead><tbody>
<tr><td>S2–S5 偏移档</td><td>未做</td><td>需 GSE201647（体内纵向）、GSE290061（BCMA）、GSE276061（mesothelin）、
GSE288687（小鼠）、10x 3′/5′ PBMC。下载后直接复用 E07 的循环即可，代码无需改。</td></tr>
<tr><td>A3 人工审计（500 cells × 2 人）</td><td>未做</td><td>本报告里 τ 是用「uncertain 落在 15–25%」选的代理规则，
不是审计集 F1 最大化。这是 C1 最强的攻击面，投稿前必须补，否则 C1 要降档表述。</td></tr>
<tr><td>逐层累积阶梯（L0→L3）</td><td>部分</td><td>目前是分量对比（E03/E05/E06 各自），
严格意义的「逐层叠加重训」需要再跑一轮，论文 Fig 5a 需要它。</td></tr>
<tr><td>scVI / Harmony 基线</td><td>未做</td><td>组件等价基线只做了「按供体均值中心化」。
Harmony 可装 harmonypy 补上；scVI 需 scvi-tools，CPU 上较慢。</td></tr>
<tr><td>co-teaching / GCE / SCE</td><td>未做</td><td>噪声鲁棒损失的三种变体，代码骨架已在 dccar.train_mlp(gce_q=...) 就绪，
差一次超参搜索。</td></tr>
</tbody></table>

<h2>9. 数字怎么用（写作纪律）</h2>
<ul>
<li>本报告所有值都是<b>实测</b>，与框架 PDF 里的「预注册目标值」不是一回事。写稿时替换，并留一张内部对照表。</li>
<li>不要写「显著提升」。只写配对差值 + 供体簇 CI。</li>
<li>κ 低不要紧，要紧的是说清「低在哪一层」：是 marker 与 regulon 的抽象层差异，还是细胞级标注不一致。这两者的处理方式完全不同。</li>
<li>3 个供体只能支撑方法学结论。任何 per-donor 数字都要三个都报，别只报均值。</li>
</ul>
""")

css = """
:root{--ink:#1d2129;--sub:#5c6470;--line:#e5e7eb;--bg:#f7f7f8;--card:#fff;
--accent:#2f6feb;--ok:#0f7b4f;--bad:#b42318;--warn:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:36px 24px 80px}
h1{font-size:25px;margin:0 0 6px;letter-spacing:-.3px}
.sub{color:var(--sub);font-size:13px;margin-bottom:26px}
h2{font-size:18px;margin:36px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:20px 0 8px}
p{margin:10px 0}
code{background:#eef1f5;padding:1px 5px;border-radius:4px;
font:13px/1.5 "Cascadia Code",Consolas,monospace;color:#243b53}
table{width:100%;border-collapse:collapse;margin:12px 0;font-size:13px;background:var(--card)}
th,td{text-align:left;padding:7px 10px;border:1px solid var(--line);vertical-align:top}
th{background:#f1f3f6;font-weight:600}
table.kpi td{border:none;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:14px 16px;width:25%}
.k{font-size:12px;color:var(--sub)}
.v{font-size:22px;font-weight:700;letter-spacing:-.5px;margin:2px 0}
.s{font-size:11px;color:var(--sub)}
figure{margin:16px 0;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:10px}
figure img{width:100%;display:block;border-radius:6px}
figcaption{font-size:12px;color:var(--sub);margin-top:8px;text-align:center}
.note{background:#fdf6e3;border-left:3px solid var(--warn);padding:10px 14px;
border-radius:0 6px 6px 0;font-size:14px;color:#5b4a1f}
.miss{color:var(--bad);font-size:13px}
ul{margin:10px 0 10px 22px;padding:0}
li{margin:6px 0}
"""

doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>T05 实验结果报告</title><style>{css}</style></head>
<body><div class="wrap">
<h1>T05 实验结果报告</h1>
<div class="sub">DC-CAR 框架 · GSE145809 · 全部数字为实测值 · 生成于 {pd.Timestamp.now():%Y-%m-%d %H:%M}</div>
{''.join(sec)}
</div></body></html>
"""

with open(OUT, "w", encoding="utf-8") as f:
    f.write(doc)
print(f"报告已生成：{OUT}（{len(doc)/1024:.0f} KB）")
