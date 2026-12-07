# -*- coding: utf-8 -*-
import os
import torch

print("cpu_count:", os.cpu_count())
print("torch threads (default):", torch.get_num_threads())
