import time

import numpy as np
from matplotlib import pyplot as plt

from nwt.fd import convect_1d, convect_1d_loop


#1. square wave at three courant numbers, all run to the same time

x = np.linspace(0, 2, 101)
dx = x[1] - x[0]
c, T = 1, 0.5
u0 = np.ones_like(x)
u0[(x >= 0.5) & (x <= 1)] = 2  # square wave



fig, ax = plt.subplots(figsize=(8, 3.5))

ax.plot(x, u0, "k--", label = "start")
for sigma in [0.5, 1.0, 1.1]:
    dt = sigma * dx / c
    nt = int(T / dt)
    u = convect_1d(u0, c, dx, dt, nt, check=False)
    ax.plot(x, u, label=f"σ = {sigma}")

ax.set_ylim(0, 3)
ax.set_xlabel("x")
ax.set_ylabel("u")
ax.legend()
fig.savefig("notes/day5_convection.png", dpi=150, bbox_inches="tight")
print("saved notes/day5_convection.png")


# 2. Slices against a Python loop, on a big grid

xb = np.linspace(1, 2, 100_001)
ub = np.ones_like(xb)
dxb = xb[1]- xb[0]
t0 = time.perf_counter(); convect_1d(ub, 1.0, dxb, 0.5*dxb, 20)
t1 = time.perf_counter(); convect_1d_loop(ub, 1.0, dxb, 0.5*dxb, 20)
t2 = time.perf_counter()

print(f"slices are {(t2-t1)/(t1-t0):.0f}x faster than the loop")