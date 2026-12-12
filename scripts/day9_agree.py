import time

import numpy as np
import torch

from nwt.cavity_torch import cavity

device = "cuda" if torch.cuda.is_available() else "cpu"

t0 = time.perf_counter()
x, u, v, p, changes, steps = cavity(device=device, dtype=torch.float32)
print(f"steady after {steps} steps in {time.perf_counter() - t0:.1f} s, last change {changes[-1]:.1e}")

ref = np.load("notes/cavity_re100.npz")     # your NumPy float64 run from Day 8
du = np.abs(u - ref["u"]).max()
dv = np.abs(v - ref["v"]).max()
print(f"largest difference from NumPy: u {du:.1e}, v {dv:.1e}   (target: below 1e-4)")
mid = len(x) // 2
k = np.argmin(u[:, mid])
print(f"minimum u = {u[k, mid]:.4f} at y = {x[k]:.4f}")