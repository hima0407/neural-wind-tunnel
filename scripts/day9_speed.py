import time

import numpy as np
import matplotlib.pyplot as plt
import torch

from nwt.cavity import cavity as cavity_numpy
from nwt.cavity_torch import cavity as cavity_gpu

STEPS = 200
sizes = [65, 129, 257, 513, 1025]
cpu_ms, gpu_ms = [], []

cavity_gpu(n=65, nt=10, tol=0)          # warm-up: the first GPU call pays one-off start-up costs

for n in sizes:
    dt = 0.1 * (1 / (n - 1))**2 / 0.01   # keeps the diffusion number at 0.1, so every grid stays stable

    t0 = time.perf_counter()
    cavity_numpy(n=n, dt=dt, nt=STEPS, tol=0)
    cpu_ms.append((time.perf_counter() - t0) / STEPS * 1000)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cavity_gpu(n=n, dt=dt, nt=STEPS, tol=0)
    torch.cuda.synchronize()             # wait until the GPU has really finished before reading the clock
    gpu_ms.append((time.perf_counter() - t0) / STEPS * 1000)

    print(f"{n:>4} x {n:<4}  CPU {cpu_ms[-1]:7.1f} ms/step   GPU {gpu_ms[-1]:6.1f} ms/step   "
          f"GPU is {cpu_ms[-1] / gpu_ms[-1]:5.2f}x as fast")

points = np.array(sizes) ** 2
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(points, cpu_ms, "o-", label="NumPy on the CPU")
ax.loglog(points, gpu_ms, "s-", label="PyTorch on the RTX 5080")
wins = [n for n, c, g in zip(sizes, cpu_ms, gpu_ms) if g < c]
if wins:
    ax.axvline(wins[0] ** 2, color="gray", linestyle=":", linewidth=1)
    ax.annotate(f"GPU wins from {wins[0]}²", (wins[0] ** 2, max(cpu_ms)), textcoords="offset points",
                xytext=(-6, -4), ha="right", va="top", fontsize=8)
    print(f"the GPU starts winning at {wins[0]} x {wins[0]}")
ax.set_xlabel("grid points")
ax.set_ylabel("time per step (ms)")
ax.set_title(f"Cavity solver, {STEPS} steps per grid")
ax.legend(loc="lower right", fontsize=8)
fig.savefig("notes/day9_speed.png", dpi=150, bbox_inches="tight")
print("saved notes/day9_speed.png")