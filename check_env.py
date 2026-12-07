# -*- coding: utf-8 -*-
"""
环境自检脚本 / Environment check
用途：确认 t05 环境里的包都装齐了，且用的是对的 Python。

在 VS Code 里打开本文件，点右上角的三角运行按钮，或在终端里敲：
    python check_env.py
"""

import importlib
import platform
import sys

# 包名 -> 用来读取版本号的属性所属模块
TARGETS = [
    ("scanpy", "scanpy"),
    ("anndata", "anndata"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("decoupler", "decoupler"),
    ("cleanlab", "cleanlab"),
    ("pydeseq2", "pydeseq2"),
    ("torch", "torch"),
    ("numpyro", "numpyro"),
    ("jax", "jax"),
]

# 导入名和 pip 包名不一致的几个，修复提示里用 pip 名
PIP_NAME = {"sklearn": "scikit-learn", "pydeseq2": "pydeseq2", "torch": "torch"}


def main() -> int:
    print("=" * 58)
    print(" 环境自检 / environment check")
    print("=" * 58)
    print(f" Python      : {sys.version.split()[0]}")
    print(f" 解释器路径  : {sys.executable}")
    print(f" 操作系统    : {platform.system()} {platform.release()}")
    print("-" * 58)

    in_conda = "envs" in sys.executable.replace("\\", "/")
    env_name = sys.executable.replace("\\", "/").split("/envs/")[-1].split("/")[0] if in_conda else "(base 或系统 python)"

    if in_conda and env_name == "t05":
        print(" 环境检查    : [OK] 当前用的是 t05 环境")
    elif in_conda:
        print(f" 环境检查    : [!] 当前是 {env_name} 环境，不是 t05")
    else:
        print(" 环境检查    : [!] 看起来不是 conda 环境，检查是否选错解释器")

    print("-" * 58)
    ok, missing = 0, []
    for label, mod_name in TARGETS:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "未知版本")
            print(f" [OK] {label:<12} {ver}")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f" [--] {label:<12} 缺失 ({type(exc).__name__})")
            missing.append(label)

    print("-" * 58)
    # scanpy 自带的 doublet 检测（等价于 scrublet，不需要单独装 scrublet 包）
    try:
        import scanpy as sc

        has_db = callable(getattr(sc.pp, "scrublet", None))
        print(f" [OK] {'scrublet(内置)':<12} {'sc.pp.scrublet 可用' if has_db else '缺失'}")
        if has_db:
            ok += 1
        else:
            missing.append("sc.pp.scrublet")
    except Exception:  # noqa: BLE001
        print(f" [--] {'scrublet(内置)':<12} 缺失")
        missing.append("scanpy")

    print("-" * 58)
    print(f" 结果：{ok} / {len(TARGETS) + 1} 个包可用")
    if missing:
        print(f" 缺失：{', '.join(missing)}")
        pkgs = " ".join(PIP_NAME.get(m, m) for m in missing)
        print(" 修复：pip install -i https://pypi.tuna.tsinghua.edu.cn/simple " + pkgs)
        return 1

    print(" 全部装好了，可以开始第 3 步（下载 GSE145809）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
