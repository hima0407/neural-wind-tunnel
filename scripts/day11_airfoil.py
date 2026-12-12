import time

import numpy as np
import matplotlib.pyplot as plt
import torch

from nwt.airfoil import Airfoil
from nwt.lbm import lattice, equilibrium, macroscopic, links, step_force, airfoil_mask

# 1. Set-up: NACA 0012 at three angles of attack, run together as one batch
device = "cuda" if torch.cuda.is_available() else "cpu"
nx, ny, chord = 512, 256, 64              # tunnel and chord, in cells
U, Re = 0.1, 200
tau = 3 * U * chord / Re + 0.5            # 0.596
alphas = [0, 4, 8]                        # degrees
steps = 20_000
print(f"Re = {Re}, tau = {tau:.3f}, {len(alphas)} angles in one batch, on {device}")

af = Airfoil.naca4("0012")
x, y = af.x, af.y                         # the outline in chord units (use your class's names if they differ)
masks = [airfoil_mask(x, y, a, chord, nx // 4, ny // 2, nx, ny) for a in alphas]
solid = torch.tensor(np.stack(masks), device=device)       # shape (3, ny, nx)
lk = links(solid)
cx, cy, w = lattice(device)

ones = torch.ones((len(alphas), ny, nx), device=device)
f = equilibrium(ones, U * ones, 0 * ones, cx, cy, w)       # shape (3, 9, ny, nx)
col = torch.ones((ny, 1), device=device)
f_in = equilibrium(col, U * col, 0 * col, cx, cy, w)[..., 0]

# 2. Run, keeping the force on each airfoil at every step
FX = torch.zeros((steps, len(alphas)), device=device)
FY = torch.zeros((steps, len(alphas)), device=device)
t0 = time.perf_counter()
for s in range(steps):
    f, FX[s], FY[s] = step_force(f, solid, lk, tau, f_in, cx, cy, w)
    if (s + 1) % 5000 == 0:
        if not torch.isfinite(f).all():
            raise RuntimeError(f"NaN after {s + 1} steps")
        print(f"step {s + 1}: {time.perf_counter() - t0:.0f} s")

# 3. Lift and drag coefficients: force / (1/2 rho U^2 chord), with rho = 1
q = 0.5 * U**2 * chord
CD = (FX / q).cpu().numpy()
CL = (FY / q).cpu().numpy()
last = slice(-steps // 4, None)           # average over the last quarter
for k, a in enumerate(alphas):
    print(f"alpha = {a}°:  CL = {CL[last, k].mean():.3f}   CD = {CD[last, k].mean():.3f}")

# 4. Plots: CL(t) and CD(t) for each angle, and the flow around the last airfoil
rho, u, v = macroscopic(f, cx, cy)
speed = torch.sqrt(u**2 + v**2)[-1].masked_fill(solid[-1], float("nan")).cpu().numpy()
fig = plt.figure(figsize=(10, 6.5), layout="constrained")
gs = fig.add_gridspec(2, 2)
ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, :])
for k, a in enumerate(alphas):
    ax1.plot(CL[:, k], label=f"α = {a}°")
    ax2.plot(CD[:, k], label=f"α = {a}°")
ax1.set_ylabel("CL")
ax2.set_ylabel("CD")
ax1.set_ylim(-0.2, 0.8)
ax2.set_ylim(0, 1)
for ax in (ax1, ax2):
    ax.set_xlabel("time step")
    ax.legend()
ax3.imshow(speed, origin="lower", cmap="viridis")
ax3.set_title(f"Speed around NACA 0012 at α = {alphas[-1]}°, Re = {Re}")
ax3.set_axis_off()
fig.savefig("notes/day11_airfoil.png", dpi=150)
print("saved notes/day11_airfoil.png")