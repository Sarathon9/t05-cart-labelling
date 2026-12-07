# -*- coding: utf-8 -*-
"""
DC-CAR 公共模块：数据读取、QC、三源弱标签、评价指标、小 MLP。

设计纪律（对应论文 §3）：
- 一律从 raw counts 重跑 QC，不使用任何已注释/已归一化矩阵
- 标签只由 marker 与通路先验生成，不看任何下游性能
- 划分一律 donor GroupKFold，细胞级随机划分只作为反例
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

RNG = 20261116


# ---------------------------------------------------------------- 兼容补丁
def _patch_scipy_sparse():
    """scipy>=1.14 的稀疏运算返回 csr_array，缺 getnnz()，而 scanpy 的
    neighbors 模块仍在调用它（clean_modules / scrublet 路径都会踩到）。
    这里补上等价实现，避免整套 pipeline 挂掉。"""
    if hasattr(sp.csr_array, "getnnz"):
        return

    def _getnnz(self, axis=None):
        if axis is None:
            return int(self.nnz)
        if self.format == "csr":
            if axis == 1:
                return np.diff(self.indptr)
            return np.asarray((self != 0).sum(axis=0)).ravel()
        if self.format == "csc":
            if axis == 0:
                return np.diff(self.indptr)
            return np.asarray((self != 0).sum(axis=1)).ravel()
        return np.asarray((self != 0).sum(axis=axis)).ravel()

    sp.csr_array.getnnz = _getnnz
    if hasattr(sp, "csc_array"):
        sp.csc_array.getnnz = _getnnz
    if hasattr(sp, "coo_array"):
        sp.coo_array.getnnz = lambda self, axis=None: int(self.nnz) if axis is None else _getnnz(self.tocsr(), axis)


_patch_scipy_sparse()


# ---------------------------------------------------------------- 样本表
# 由 GSE145809 series matrix 的 !Sample_title / !Sample_characteristics_ch1 直接抄录，
# 不手工推断：GSM4333345-353 顺序固定。
SAMPLES = [
    # gsm,       donor,   condition,      cell_type, title
    ("GSM4333345", "D1", "leukapheresis", "PBMC", "Leukapheresis_Donor_1"),
    ("GSM4333346", "D2", "leukapheresis", "PBMC", "Leukapheresis_Donor_2"),
    ("GSM4333347", "D3", "leukapheresis", "PBMC", "Leukapheresis_Donor_3"),
    ("GSM4333348", "D1", "unstimulated", "CART", "Product_Donor_1"),
    ("GSM4333349", "D2", "unstimulated", "CART", "Product_Donor_2"),
    ("GSM4333350", "D3", "unstimulated", "CART", "Product_Donor_3"),
    ("GSM4333351", "D1", "stimulated", "CART", "Stimulated_product_Donor_1"),
    ("GSM4333352", "D2", "stimulated", "CART", "Stimulated_product_Donor_2"),
    ("GSM4333353", "D3", "stimulated", "CART", "Stimulated_product_Donor_3"),
]

# ---------------------------------------------------------------- 标记基因
# 三状态 + 两个谱系锚。基因清单入补充 S2（本文档顶部即来源）。
MARKERS = {
    "Eff": ["GZMB", "GZMA", "PRF1", "IFNG", "NKG7", "GNLY", "CCL5",
            "CD69", "IL2RA", "HLA-DRA", "CD38", "TNF"],
    "Ex":  ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX",
            "PRDM1", "ENTPD1", "CXCL13", "CD160"],
    "Mem": ["TCF7", "LEF1", "SELL", "CCR7", "IL7R", "CD27", "CD28",
            "ID3", "BACH2", "KLF2"],
}

# 谱系锚：用于「生物学保留检查」（CD4/CD8 不被抹掉）
LINEAGE = {
    "CD8": ["CD8A", "CD8B", "GZMK"],
    "CD4": ["CD4", "IL7R", "CD40LG"],
    "Tcell": ["CD3D", "CD3E", "CD2", "TRAC", "TRBC2", "CD3G"],
}

# TF -> 状态映射（W3 用；只收 CollecTRI 里确实存在的 TF）
TF_STATE = {
    "Eff": ["IRF1", "JUN", "JUNB", "FOS", "FOSB", "NFKB1", "REL", "STAT1",
            "STAT4", "ATF3", "EGR1", "MYC"],
    "Ex":  ["TOX", "PRDM1", "TBX21", "IRF4", "BATF", "ID2", "NR4A1", "NR4A2"],
    "Mem": ["TCF7", "LEF1", "FOXO1", "ID3", "KLF2", "BACH2", "MYB", "ETS1"],
}

STATE_ORDER = ["Eff", "Ex", "Mem"]


# ================================================================ 读取
def find_h5(pattern_dir: str) -> dict[str, str]:
    """返回 {GSM: h5 路径}。文件名形如 GSM4333345_RBG9802_..._h5.h5。"""
    out = {}
    for gsm, *_ in SAMPLES:
        hits = []
        for root, _dirs, files in os.walk(pattern_dir):
            for f in files:
                if f.startswith(gsm) and f.endswith(".h5"):
                    hits.append(os.path.join(root, f))
        if hits:
            out[gsm] = sorted(hits)[0]
    return out


def load_raw(h5_map: dict[str, str]) -> "ad.AnnData":
    """逐样本读 Cell Ranger h5，concat 成单个 AnnData（raw counts）。"""
    import anndata as ad
    import scanpy as sc

    parts, obs_rows = [], []
    for gsm, donor, cond, ctype, title in SAMPLES:
        if gsm not in h5_map:
            print(f"  [skip] {gsm} 无文件")
            continue
        a = sc.read_10x_h5(h5_map[gsm])
        a.var_names_make_unique()
        a.obs_names = [f"{gsm}_{b}" for b in a.obs_names]
        a.obs["gsm"] = gsm
        a.obs["donor"] = donor
        a.obs["condition"] = cond
        a.obs["cell_type"] = ctype
        a.obs["title"] = title
        a.obs["sample"] = f"{donor}_{cond}"
        print(f"  {gsm} {donor:2s} {cond:13s} -> {a.n_obs:6d} cells, {a.n_vars:5d} genes")
        parts.append(a)
        obs_rows.append((gsm, donor, cond, ctype, a.n_obs))

    adata = ad.concat(parts, join="outer", label=None, index_unique=None, fill_value=0)
    adata.obs_names_make_unique()
    # anndata 0.12 会返回 scipy 的 csr_array，而 scanpy 部分函数仍要求 csr_matrix
    if sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    # concat 后部分列可能变成 category，统一转字符串 + 保留 numpy 备份
    for c in ("gsm", "donor", "condition", "cell_type", "title", "sample"):
        adata.obs[c] = adata.obs[c].astype(str)
    adata.obs["n_counts_raw"] = np.asarray(adata.X.sum(1)).ravel()
    adata.obs["n_genes_raw"] = np.asarray((adata.X > 0).sum(1)).ravel()
    return adata


# ================================================================ QC
MITO_PREFIX = ("MT-", "MT.")

def qc(adata, min_genes=200, max_genes=5000, max_mito=15.0, min_cells=3,
       doublet=True, verbose=True):
    """统一 QC（§3.1）。返回 (adata, 统计 dict)。"""
    import scanpy as sc

    st = {}
    st["n_cells_raw"] = int(adata.n_obs)
    st["n_genes_raw"] = int(adata.n_vars)

    adata.var["mt"] = adata.var_names.str.upper().str.startswith(MITO_PREFIX)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None,
                               log1p=False)
    adata.obs["pct_mito"] = adata.obs["pct_counts_mt"].astype(float)

    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_cells(adata, max_genes=max_genes)
    adata = adata[adata.obs["pct_mito"] < max_mito].copy()
    st["n_cells_after_gene_mito"] = int(adata.n_obs)

    sc.pp.filter_genes(adata, min_cells=min_cells)
    st["n_genes_after_filter"] = int(adata.n_vars)

    # doublet：按样本各自检测（§3.1「scrublet 按样本去 doublet」）
    if doublet:
        adata.layers["counts"] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        # normalize 之后可能又变回 csr_array，scrublet 只吃 csr_matrix
        if sp.issparse(adata.X):
            adata.X = sp.csr_matrix(adata.X)
        try:
            sc.pp.scrublet(adata, batch_key="gsm", random_state=RNG)
            keep = ~adata.obs["predicted_doublet"].astype(bool)
            st["n_doublet"] = int((~keep).sum())
            adata = adata[keep].copy()
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] scrublet 失败：{type(exc).__name__}: {exc}")
            st["n_doublet"] = 0
        st["n_cells_after_doublet"] = int(adata.n_obs)
        adata.X = adata.layers["counts"].copy()
        del adata.layers["counts"]

    if verbose:
        print(f"  QC: {st['n_cells_raw']} -> {st['n_cells_after_gene_mito']} "
              f"(gene/mito) -> {st.get('n_cells_after_doublet', st['n_cells_after_gene_mito'])} (doublet)")
    return adata, st


def normalize(adata, n_hvg=2000, verbose=True):
    """CPM(1e4)→log1p→HVG→z-score，保留 raw counts 于 layers['counts']。"""
    import scanpy as sc

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.layers["lognorm"] = adata.X.copy()

    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat")
    if verbose:
        print(f"  HVG: {int(adata.var['highly_variable'].sum())} / {adata.n_vars}")

    hv = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(hv, max_value=10)
    adata.obsm["X_pca_input"] = hv.X
    adata.uns["hvg_names"] = list(hv.var_names)
    return adata, hv


# ================================================================ 打分
def module_score(adata, genes, name):
    """平均 z-score 式模块打分（基因缺席自动跳过，返回命中的基因数）。"""
    present = [g for g in genes if g in adata.var_names]
    if len(present) < 2:
        return np.zeros(adata.n_obs), 0
    sub = adata[:, present].X
    sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
    z = (sub - sub.mean(0)) / (sub.std(0) + 1e-8)
    return z.mean(1), len(present)


def three_scores(adata):
    """三状态 × 三源 的连续打分。

    W1 W_signature：marker 平均 z-score（对应「已发表 CAR 激活 signature 打分」的位置）
    W2 W_rule     ：marker 二元检出率加权（对 dropout 更稳的规则式版本）
    W3 W_regulon  ：CollecTRI regulon 活性（ULM），按 TF->状态映射平均
    """
    import scanpy as sc

    scores = {s: {} for s in ("W1", "W2", "W3")}

    for st in STATE_ORDER:
        s1, n1 = module_score(adata, MARKERS[st], st)
        scores["W1"][st] = s1
        # W2：检出率（不做 z-score），模拟「marker 规则集」
        present = [g for g in MARKERS[st] if g in adata.var_names]
        sub = adata[:, present].X
        sub = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
        scores["W2"][st] = (sub > 0).mean(1)

    # W3：decoupler 2.x（用 log 归一化矩阵，ULM 的标准输入）
    try:
        import decoupler as dc
        import anndata as ad

        X = adata.layers["lognorm"].copy() if "lognorm" in adata.layers else adata.X.copy()
        tmp = ad.AnnData(X, obs=adata.obs[[]].copy(), var=adata.var[[]].copy())
        tmp.obs_names, tmp.var_names = adata.obs_names, adata.var_names
        net = dc.op.collectri(organism="human")
        dc.mt.ulm(tmp, net)
        acts = tmp.obsm["score_ulm"]
        for st in STATE_ORDER:
            tfs = [t for t in TF_STATE[st] if t in acts.columns]
            if len(tfs) < 2:
                scores["W3"][st] = np.zeros(adata.n_obs)
            else:
                v = acts[tfs].to_numpy()
                z = (v - v.mean(0)) / (v.std(0) + 1e-8)
                scores["W3"][st] = z.mean(1)
        print(f"  W3 CollecTRI: {acts.shape[0]} cells x {acts.shape[1]} TFs")
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] W3 失败（{type(exc).__name__}: {exc}），退化为 W1 的噪声扰动版")
        rng = np.random.default_rng(RNG)
        for st in STATE_ORDER:
            scores["W3"][st] = scores["W1"][st] + rng.normal(0, 0.3, adata.n_obs)

    out = {}
    for src in ("W1", "W2", "W3"):
        m = np.vstack([scores[src][st] for st in STATE_ORDER]).T
        # 按供体做 z-score 内的稳健缩放 + softmax，得到每源的状态后验
        p = _softmax_rows(m / (m.std(0) + 1e-8))
        out[src] = p
    return out


def _softmax_rows(m):
    m = m - m.max(1, keepdims=True)
    e = np.exp(m)
    return e / e.sum(1, keepdims=True)


def combine_sources(source_probs: dict[str, np.ndarray], weights=None):
    """三源概率融合（等权或指定权重）→ (posterior, hard_label, margin)。"""
    keys = list(source_probs)
    w = weights or {k: 1.0 / len(keys) for k in keys}
    P = sum(w[k] * source_probs[k] for k in keys)
    P = P / P.sum(1, keepdims=True)
    order = np.argsort(-P, axis=1)
    hard = order[:, 0]
    margin = P[np.arange(len(P)), order[:, 0]] - P[np.arange(len(P)), order[:, 1]]
    return P, hard, margin


def per_source_labels(source_probs: dict[str, np.ndarray]):
    """每源各自的硬标签（用于算 κ）。"""
    out = {}
    for k, P in source_probs.items():
        out[k] = P.argmax(1)
    return out


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pa = np.array([(a == k).mean() for k in range(3)])
    pb = np.array([(b == k).mean() for k in range(3)])
    pe = float((pa * pb).sum())
    return (po - pe) / (1 - pe + 1e-12)


# ================================================================ 噪声注入
def inject_noise(labels, rate, rng, mode="asym", n_class=3):
    """类别条件非对称噪声注入：只在「相邻状态」之间翻转，模拟真实混淆方向。

    Eff<->Ex 最易混（都在活化谱上），Mem 与二者距离远 → 翻转概率低。
    返回 (noisy_labels, flip_mask, true_transition_matrix)
    """
    labels = np.asarray(labels)
    y = labels.copy()
    n = len(y)
    flip = np.zeros(n, dtype=bool)
    if rate <= 0:
        return y, flip, np.eye(n_class)

    n_flip = int(round(rate * n))
    idx = rng.choice(n, size=n_flip, replace=False)

    if mode == "asym":
        # 转移：Eff->Ex 0.45, Eff->Mem 0.10, Ex->Eff 0.30, Ex->Mem 0.10,
        #       Mem->Eff 0.15, Mem->Ex 0.05（行归一化）
        T = np.array([[0.0, 0.45, 0.10],
                      [0.30, 0.0, 0.10],
                      [0.15, 0.05, 0.0]])
    else:
        T = np.ones((n_class, n_class)) - np.eye(n_class)
        T = T / T.sum(1, keepdims=True)
    P = T / T.sum(1, keepdims=True)

    for i in idx:
        y[i] = rng.choice(n_class, p=P[labels[i]])
        flip[i] = y[i] != labels[i]
    return y, flip, P


# ================================================================ 指标
def macro_f1(y_true, y_pred, n_class=3):
    f1s = []
    for c in range(n_class):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def acc(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def donor_bootstrap_ci(y_true, y_pred_a, y_pred_b, donors, n_boot=1000, seed=RNG):
    """按供体整簇重抽样的配对差值 CI（§3.9 主终点）。"""
    rng = np.random.default_rng(seed)
    donors = np.asarray(donors)
    uniq = np.unique(donors)
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ma, mb, yt = [], [], []
        for d in pick:
            m = donors == d
            ma.append(y_pred_a[m]); mb.append(y_pred_b[m]); yt.append(y_true[m])
        yt = np.concatenate(yt)
        d = macro_f1(yt, np.concatenate(ma)) - macro_f1(yt, np.concatenate(mb))
        deltas.append(d)
    deltas = np.array(deltas)
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def ece_score(probs, y_true, n_bins=15):
    """期望校准误差。"""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def auroc_binary(scores, labels):
    """无 sklearn 依赖的 AUROC（Mann-Whitney）。"""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # 处理并列
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# ================================================================ 小 MLP 与 CL
HID = (256, 128, 64)


class MLP:
    """占位：真正的实现见 _build_mlp / train_mlp（torch 延迟导入，避免无用依赖）。"""


def train_mlp(Xtr, ytr, Xte, seed=0, soft=None, weights=None, n_epoch=220,
              label_smooth=0.0, gce_q=None, hid=HID, p_drop=0.3, bs=512,
              return_model=False):
    """统一 backbone 的 3 层 MLP。所有标签侧变体共用它，
    保证「清洗带来增益」不会被模型容量差异污染（§3.3 公平性铁律）。"""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cpu"
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Xte_t = torch.tensor(Xte, dtype=torch.float32, device=dev)
    n, K = len(Xtr), 3

    if soft is not None:
        target = torch.tensor(np.asarray(soft), dtype=torch.float32, device=dev)
    else:
        yt = torch.tensor(ytr, dtype=torch.long, device=dev)
        target = torch.full((n, K), label_smooth / K, device=dev)
        target.scatter_(1, yt[:, None], 1.0 - label_smooth + label_smooth / K)

    w = torch.tensor(weights, dtype=torch.float32, device=dev) if weights is not None else None

    layers, d = [], Xtr.shape[1]
    for h in hid:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p_drop)]
        d = h
    layers += [nn.Linear(d, K)]
    model = nn.Sequential(*layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    bs = bs
    for _ep in range(n_epoch):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            out = model(Xtr_t[idx])
            logp = torch.log_softmax(out, 1)
            if gce_q is not None:
                tgt = target[idx].argmax(1)
                py = logp.gather(1, tgt[:, None]).exp()   # 正确类概率，不是 log 概率
                loss = ((1 - py ** gce_q) / gce_q).mean()
            else:
                loss = -(target[idx] * logp).sum(1)
                if w is not None:
                    loss = loss * w[idx]
                loss = loss.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(Xte_t), 1).cpu().numpy()
    return (prob, model) if return_model else prob


def predict_proba(model, Xa, bs=4096):
    """用已训练模型对任意矩阵打分（OOD 分析要用同一模型给两组细胞打分）。"""
    import torch

    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xa), bs):
            outs.append(torch.softmax(model(torch.tensor(Xa[i:i + bs])), 1).numpy())
    return np.vstack(outs)


def cl_estimate(Xtr, ytr, donor_tr, n_epoch=220):
    """供体级留一 CV 的 OOF 概率 → cleanlab confident joint → (估计噪声率, 逐细胞后验, OOF)

    cleanlab 2.9 接口：compute_confident_joint + estimate_latent。
    逐细胞后验取逆噪声矩阵：cld[i, j] = P(true=j | observed=y_i) = inv[j, y_i]。
    """
    from cleanlab.count import compute_confident_joint, estimate_latent

    ytr = np.asarray(ytr)
    donor_tr = np.asarray(donor_tr)
    oof = np.zeros((len(ytr), 3), dtype=np.float32)
    for d in np.unique(donor_tr):
        te = donor_tr == d
        tr = ~te
        if te.sum() == 0 or tr.sum() < 50:
            continue
        oof[te] = train_mlp(Xtr[tr], ytr[tr], Xtr[te],
                            seed=abs(hash(str(d))) % 10000,
                            n_epoch=max(60, n_epoch // 2))
    bad = oof.sum(1) == 0
    if bad.any():
        oof[bad] = np.bincount(ytr, minlength=3) / len(ytr)

    cj = compute_confident_joint(labels=ytr, pred_probs=oof, calibrate=True)
    est = float(1.0 - np.trace(cj) / cj.sum())

    try:
        py, _noise, inv = estimate_latent(confident_joint=cj, labels=ytr, py_method="cnt")
        inv = np.asarray(inv, dtype=np.float64)
        # inv[true, observed] → 逐细胞按观测标签取列
        cld = inv[:, ytr].T
        cld = cld / (cld.sum(1, keepdims=True) + 1e-12)
    except Exception:  # noqa: BLE001
        # 极端情况下（部分类别缺失）退化为用 OOF 概率本身当后验
        cld = oof / oof.sum(1, keepdims=True)
    return est, cld.astype(np.float32), oof


def clean_keep(cld, ytr, thresh=0.5):
    """保留「给定标签的后验 >= thresh」的细胞。"""
    ytr = np.asarray(ytr)
    return cld[np.arange(len(ytr)), ytr] >= thresh
