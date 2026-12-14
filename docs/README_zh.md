# T05 项目目录

CAR-T 产品标签质量 / 供体去混杂 / 可靠性边界。

## 目录约定

| 目录 | 放什么 | 规则 |
|---|---|---|
| `data/raw/` | 从 GEO 下载的原始文件 | **只读，永不修改**。改了就再也说不清哪份是原版 |
| `data/interim/` | QC 后的 h5ad | 可随时删除重建，能用脚本从头生成 |
| `data/splits/` | 划分索引（donor GroupKFold、留一供体折号） | **必须进 git**。这是复现结果的关键，丢了实验就不可复现 |
| `src/` | 可复用函数（读数据、标签生成、指标） | 被 exp 里的脚本 import |
| `exp/` | E1–E12，每个实验一个脚本 | 一个脚本跑出论文里一个数字 |
| `figs/` | 出图脚本 + 输出 | 图从脚本生成，不手工改 |
| `protocol/` | 标签协议、决策记录 | 每个「为什么这么定阈值」都写在这里 |

## 环境

conda 环境名：`t05`（Python 3.11.18，位于 `D:\anaconda\envs\t05`）

激活：`conda activate t05`

验证：

```
python check_env.py    # 应输出 15 / 15
python smoke_test.py   # 应输出「计算链路全部通过」
```

已装关键版本：scanpy 1.11.5 / anndata 0.12.19 / decoupler 2.2.0 / cleanlab 2.9.0 /
pydeseq2 0.5.4 / numpyro 0.22.0 / jax 0.10.2 / torch 2.15.0+cpu

三个已踩过的坑（写在 `步骤1-2_环境与目录.html` 里，别重复踩）：

1. 不装独立 `scrublet` 包（依赖 annoy，Windows 编不过），用 `sc.pp.scrublet`，
   且必须在 `sc.pp.scale` **之前**调用。
2. decoupler 2.x 没有 `dc.run_ulm`，改 `dc.mt.ulm(adata, net)`，结果在
   `adata.obsm["score_ulm"]`，无返回值。
3. 装 torch 用清华源，官方源在国内拉不动。

## 数据

GSE145809 / GSE201647 / GSE290061 等，下载到 `data/raw/<GSE编号>/`，不要平铺。

## 出图

| 脚本 | 输出 | 用途 |
|---|---|---|
| `exp/e08_figures.py` | `figs/*.png`（中文标签） | 内部报告 `T05_实验结果报告.html` |
| `exp/e08_figures_en.py` | `figs/en/*.pdf/.png/.tif`（英文，300 dpi） | 投稿，配套 `figs/en/CAPTIONS.md` |

英文版用 t05 环境跑：

```
D:\anaconda\envs\t05\python.exe exp\e08_figures_en.py
```

投稿版与中文版的差异：Arial 全文嵌入（`pdf.fonttype=42`）、无图内大标题、分面字母 a/b/c、
κ 与网格热图用 viridis（不用红绿）、双栏 180 mm、最小字号 5.5–6 pt。
两套脚本读同一批 `exp/results/`，只改排版不改数字；改了结果文件要两套都重跑。

## A3 人工盲评

C1 的地基。三源 κ=0.12 到底是"噪声"还是"不同抽象层"，只有人工判读能裁决。

```
audit/
  a3_sample.py        分层抽样 800 + 40 重复，生成盲表与机密对照
  a3_annotator 模板   内嵌在 a3_sample.py 里，产出单文件离线标注器
  a3_adjudicate.py    从两人结果里挑分歧 → 生成 A3_裁决表.html（裁决人对两人标签盲）
  a3_agreement.py     一致性（κ/PABAK/AC1/重测κ）、加权噪声率、清洗 precision/recall
  a3_key.csv          **机密**：三源标签/融合标签/供体/条件/清洗标记，不给标记者
  A3_标注表_A.html     给 A
  A3_标注表_B.html     给 B（顺序与编号独立随机）
```

跑法：**`A3_操作流程.html`**（逐步操作）＋ `A3_盲评操作手册.html`（原理与规则卡）。要点：

- 判定规则必须**开标前冻结**（记日期），否则失去预注册性质。
- 规则卡是「组内 top-2 z 平均 + 领先 0.2」，不是「z>1 算阳性」——后者实测会让 52% 细胞
  判成 Uncertain，盲评直接作废。
- 两人独立标完后，分歧样本由第三人裁决，**裁决时不能看两人标签、也不能看模型预测**
  （`a3_adjudicate.py` 生成的裁决页已把这些信息都藏掉）。
- 拿"两人一致子集"当真值会系统性偏乐观，必须裁决后重跑（`--adj` 走"一致取共识 + 分歧取裁决"的全样本口径）。

## 数据划分（复现的关键）

`data/splits/` **必须进 git**，其余数据都在 `.gitignore` 里。由 `src/make_splits.py` 生成：

```
python src/make_splits.py
```

- `loo_donor.csv` — 56,450 细胞，`fold` 列表示「该细胞在哪一折当测试集」（D1/D2/D3）
- `cell_5fold_product.csv` — 产品侧随机五折，**仅作泄漏反例**，不支撑任何报告结果
- `manifest.json` — 计数、种子（`dccar.RNG = 20261116`）、sha256

详见 `data/splits/README.md`。

## 协议记录（审稿人要看的那部分）

`protocol/` 三份文档，与手稿 §4.8 / §4.9 对应：

| 文件 | 内容 |
|---|---|
| `01_prespecified_targets.md` | 每个指标的目标值、依据（derived / judgement）、实测、判定 |
| `02_threshold_selection.md` | τ、清洗预算、α、噪声网格、marker 面板各自的来历，含 τ=0.05 的真实弱点 |
| `03_deviation_log.md` | D-01…D-15：执行与分析书不一致的每一处，及对数字的影响 |

**注意**：这三份是事后从结果文件与规划笔记重建的，不是带时间戳的预注册。`protocol/README.md`
第一段已如实写明这一点，不要改得更好看——那是这三份文件唯一的价值。

## 手稿

`manuscript/manuscript_v0.md` — 英文首版，Sections 1–4 + 表 + 参考文献，10,500 词。
末尾 `# — Author notes` 一节是给内部看的清单（投前删除），里面记录了对中文稿与图件的
每一处更正，以及仍未完成的事项。图表在 `figs/en/`，图注在 `figs/en/CAPTIONS.md`。

中文说明 `output/20261123_t05_keti/stage3/T05课题说明.docx` 已于 2026-12-07 与代码对齐
（共形按供体分层、+0.010 而非 0.012、撤销"保证"措辞、补入人工盲评结果）。
