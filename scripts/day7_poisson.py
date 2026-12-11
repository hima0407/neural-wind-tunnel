import time

import numpy as np
import matplotlib.pyplot as plt

from nwt.fd import poisson_2d

# Manufactured solution: p = sin(pi x) sin(pi y) on the unit square, p = 0 on the walls

# 1. Solve on four grids, each with half the spacing of the one before
hs, errs, iters = [], [], []
for n in [17, 33, 65, 129]:
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
    b = -2 * np.pi**2 * exact
    t0 = time.perf_counter()
    p, it = poisson_2d(b, h, h)
    err = np.abs(p - exact).max()
    hs.append(h)
    errs.append(err)
    iters.append(it)
    print(f"{n:>3} x {n:<3}  dx = {h:.5f}  max error = {err:.3e}  iterations = {it:>6}  ({time.perf_counter() - t0:.1f} s)")

# 2. Fit a straight line to log(error) against log(dx): its slope is the order
slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
print(f"convergence slope = {slope:.3f}  (target: about 2)")

# 3. Plot error against dx on log-log axes, with a slope-2 line to compare
fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(hs, errs, "o-", label="your Poisson solver")
ax.loglog(hs, errs[0] * (np.array(hs) / hs[0]) ** 2, "k--", label="slope 2")
for h, e, it in zip(hs, errs, iters):
    ax.annotate(f"{it} iterations", (h, e), textcoords="offset points", xytext=(8, -4), fontsize=8)
ax.set_xticks(hs)
ax.set_xticklabels([f"1/{round(1 / h)}" for h in hs])
ax.minorticks_off()
ax.margins(x=0.35, y=0.1)
ax.set_xlabel("Δx")
ax.set_ylabel("maximum error")
ax.legend(loc="upper left")
fig.savefig("notes/day7_poisson.png", dpi=150, bbox_inches="tight")
print("saved notes/day7_poisson.png")