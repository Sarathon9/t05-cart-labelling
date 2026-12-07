# -*- coding: utf-8 -*-
import cleanlab
import cleanlab.count as c

print("cleanlab", cleanlab.__version__)
names = [n for n in dir(c) if not n.startswith("_")]
print("cleanlab.count:", names)
for n in ("estimate_confident_joint_and_cld_posterior", "compute_confident_joint",
          "estimate_latent", "get_confident_thresholds"):
    print(n, hasattr(c, n))
