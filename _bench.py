# -*- coding: utf-8 -*-
"""测速：确定 PCA 维度与 epoch 数，让整轮实验能在可接受时间内跑完。"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

torch.set_num_threads(int(os.environ.get("NT", "8")))

n, d = 26000, int(os.environ.get("DIM", "50"))
X = np.random.randn(n, d).astype(np.float32)
y = np.random.randint(0, 3, n)

import dccar

for ep in (100, 150):
    t = time.time()
    dccar.train_mlp(X, y, X[:2000], n_epoch=ep)
    print(f"dim={d} epoch={ep} -> {time.time()-t:.1f}s", flush=True)
