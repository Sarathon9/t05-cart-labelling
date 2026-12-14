# -*- coding: utf-8 -*-
"""E13b — JBI 图形摘要（Graphical Abstract）

JBI 要求：必需，≥1328 px 宽，13 cm 宽下可读。这里出 180 mm 宽、300 dpi（≈2126 px）。
内容只放一条链：标签是估计 → 不确定性可测 → 清洗增益有限 → 可靠性可界 → 迁移失效。
所有数字读结果文件或与正文一致的常量，不新造。
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "figs", "jbi")
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

INK = "#1A1A1A"
MUTED = "#5A5A5A"
ACC = "#0072B2"
WARN = "#D55E00"
OK = "#009E73"
BG = "#F2F4F7"


def box(ax, x, y, w, h, title, lines, edge, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
                                linewidth=1.0, edgecolor=edge, facecolor=fill, zorder=2))
    ax.text(x + 0.010, y + h - 0.030, title, fontsize=7.4, fontweight="bold",
            color=edge, va="top", ha="left", zorder=3)
    for i, ln in enumerate(lines):
        ax.text(x + 0.010, y + h - 0.098 - i * 0.070, ln, fontsize=6.0, color=INK,
                va="top", ha="left", zorder=3)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7,
                                 linewidth=0.9, color=MUTED, shrinkA=0, shrinkB=0, zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(180 * MM, 62 * MM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.0, 0.975, "Cell-state labels in CAR-T single-cell data are estimates, not observations",
            fontsize=9.0, fontweight="bold", color=INK, va="top", ha="left")

    w, gap = 0.174, 0.027
    xs = [0.004 + i * (w + gap) for i in range(5)]
    y, h = 0.395, 0.415
    box(ax, xs[0], y, w, h, "1 · Label layer", [
        "3 views, 2 layers",
        "κ 0.596 within panel",
        "κ 0.11 across layers",
        "15.7% indeterminate",
    ], ACC)
    box(ax, xs[1], y, w, h, "2 · Human audit", [
        "800 cells, 2 readers",
        "κ 0.666 (0.870)",
        "fused 77.8% consensus",
        "20% of hesitation",
    ], ACC)
    box(ax, xs[2], y, w, h, "3 · Cleaning", [
        "target +0.08 → +0.010",
        "saturates at ≈ +0.02",
        "worse rule, same gain",
        "→ regularisation",
    ], WARN)
    box(ax, xs[3], y, w, h, "4 · Reliability", [
        "ECE 0.152 → 0.022",
        "coverage 89.4%",
        "donor VPC 9.7%",
        "OOD AUROC 0.747",
    ], OK)
    box(ax, xs[4], y, w, h, "5 · Transfer", [
        "labels travel 68–76%",
        "Ex 19.3 → 1.2–2.6%",
        "abstain 15.7→3.5–5.5%",
        "the alarm quiets",
    ], WARN)

    for i in range(4):
        arrow(ax, xs[i] + w + 0.005, xs[i + 1] - 0.005, y + h / 2)

    ax.text(0.004, 0.285, "Reliability is a property of the training distribution: calibrate and re-derive it on the target cohort.",
            fontsize=7.0, color=MUTED, va="top", ha="left")
    ax.text(0.004, 0.190, "Report the label construct, its measured uncertainty, and the coverage at which the claim holds.",
            fontsize=7.0, color=MUTED, va="top", ha="left")

    for ext, kw in (("pdf", {}), ("png", {"dpi": 300}),
                    ("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(os.path.join(OUT, f"GraphicalAbstract.{ext}"), **kw)
    plt.close(fig)
    print("GraphicalAbstract: pdf + png300 + tif300")


if __name__ == "__main__":
    main()
