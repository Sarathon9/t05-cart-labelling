# 数据划分索引

**这个目录必须进 git。** 其余数据（`data/raw/`、`data/interim/`）都在 `.gitignore` 里，
只有这里冻着的 cell_id 列表是「结果能不能复现」的硬依赖。

由 `src/make_splits.py` 生成，不要手工编辑。

## 文件

| 文件 | 内容 | 用途 |
|---|---|---|
| `loo_donor.csv` | 56,450 行，每细胞一行：`cell_id, donor, sample, condition, cell_type, fold` | **主划分**。所有报告的结果都基于它 |
| `cell_5fold_product.csv` | 39,424 行，产品侧细胞的随机五折 | **仅作反例**，量化泄漏虚高（E04），不支撑任何报告结果 |
| `manifest.json` | 计数、随机种子、两文件的 sha256 | 校验用 |

## 怎么用

```python
import pandas as pd
loo = pd.read_csv("data/splits/loo_donor.csv")

for fold in ["D1", "D2", "D3"]:
    te = loo.fold == fold          # 测试集 = 该供体的全部细胞
    tr = ~te                       # 训练集 = 其余两个供体
    assert not set(loo.cell_id[te]) & set(loo.cell_id[tr])
```

- `fold` 列的含义是**「这个细胞在哪一折里当测试集」**，不是「它属于哪个训练折」。
- 产品侧子集：`loo[loo.cell_type == "CART"]`（39,424 个细胞）。
- 标签不在这个目录里，在 `data/interim/labels.npz`（可删可重建，由 `exp/e02_labels.py` 生成）。

## 为什么五折要单独标成「反例」

细胞级随机划分会让同一供体的细胞同时出现在训练和测试两侧，macro-F1 从 0.780 虚高到 0.796。
这个划分留在仓里是为了让审稿人能自己复现那 1.6 个百分点的差距，**不是**为了给任何主结果背书。
凡引用本目录的脚本，若读的是 `cell_5fold_product.csv`，必须在输出里注明 `scheme=cell_random_5fold`。

## 校验

```bash
python src/make_splits.py     # 重跑后 sha256 应与 manifest.json 一致
```

若不一致，先查 `src/dccar.py` 的 `RNG` 是否被改过，再查产品侧定义（`cell_type == "CART"`）是否变过。
两者的任一变动都会同时改变五折划分与论文里的数字，属于需要记录到
`protocol/03_deviation_log.md` 的变更。
