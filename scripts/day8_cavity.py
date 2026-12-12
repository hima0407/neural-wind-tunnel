import time

import numpy as np
import matplotlib.pyplot as plt

from nwt.cavity import cavity

# 1. Run until steady, and save the result so part 2 doesn't have to rerun it
t0 = time.perf_counter()
x, u, v, p, changes = cavity()
print(f"steady after {len(changes)} steps in {time.perf_counter() - t0:.1f} s")
print(f"last change in u per step = {changes[-1]:.1e}")
np.savez("notes/cavity_re100.npz", x=x, u=u, v=v, p=p, changes=changes)

# 2. Plot: speed with streamlines, and how the change per step fell
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
speed = np.sqrt(u**2 + v**2)
im = ax1.contourf(x, x, speed, levels=20, cmap="viridis")
ax1.streamplot(x, x, u, v, color="white", density=1.2, linewidth=0.6, arrowsize=0.7)
fig.colorbar(im, ax=ax1, label="speed")
ax1.set_aspect("equal")
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("Lid-driven cavity, Re = 100")
ax2.semilogy(changes)
ax2.axhline(1e-6, color="k", linestyle="--", linewidth=0.8)
ax2.set_xlabel("time step")
ax2.set_ylabel("largest change in u per step")
fig.savefig("notes/day8_cavity.png", dpi=150, bbox_inches="tight")
print("saved notes/day8_cavity.png and notes/cavity_re100.npz")