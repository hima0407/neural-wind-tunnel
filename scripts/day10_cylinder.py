import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from nwt.lbm import lattice, equilibrium, macroscopic, step, vorticity

# 1. Set-up: an 800 x 200 tunnel with a cylinder, everything in lattice units
device = "cuda" if torch.cuda.is_available() else "cpu"
nx, ny = 800, 200                    # tunnel size in cells
D, x0, y0 = 20, 150, ny // 2         # cylinder diameter and centre
U, Re = 0.1, 100                     # inflow speed and Reynolds number
nu = U * D / Re                      # the viscosity that gives this Re
tau = 3 * nu + 0.5                   # relaxation time, from nu = (tau - 1/2) / 3
steps = 30_000
print(f"Re = {Re}, nu = {nu:.3f}, tau = {tau:.3f}, running on {device}")

cx, cy, w = lattice(device)
Y, X = torch.meshgrid(torch.arange(ny, device=device), torch.arange(nx, device=device), indexing="ij")
solid = (X - x0) ** 2 + (Y - y0) ** 2 < (D / 2) ** 2

ones = torch.ones((ny, nx), device=device)
f = equilibrium(ones, U * ones, 0 * ones, cx, cy, w)     # uniform flow at speed U everywhere
torch.manual_seed(0)
f = f * (1 + 1e-3 * torch.randn_like(f))                  # a tiny random kick, so the wake can break symmetry
col = ones[:, :1]
f_in = equilibrium(col, U * col, 0 * col, cx, cy, w)[..., 0]   # the inlet column, shape (9, ny)



# 2. Run, recording v at a probe 5 diameters behind the cylinder
xp, yp = x0 + 5 * D, y0
probe = torch.zeros(steps, device=device)
frames = []
t0 = time.perf_counter()

for s in range(steps):
    f = step(f, solid, tau, f_in, cx, cy, w)
    rho, u, v = macroscopic(f, cx, cy)
    probe[s] = v[yp, xp]
    if s >= steps - 2400 and (s + 1) % 100 == 0:          # the last 24 frames, for the GIF
        frames.append(vorticity(u, v).masked_fill(solid, 0).cpu().numpy())
    if (s + 1) % 1000 == 0 and not torch.isfinite(f).all():
        raise RuntimeError(f"NaN after {s + 1} steps")
    if (s + 1) % 5000 == 0:
        print(f"step {s + 1}: {time.perf_counter() - t0:.0f} s")



# 3. Shedding frequency from the probe: count the upward zero crossings in the last 10,000 steps
p = probe.cpu().numpy()
sig = p[-10_000:] - p[-10_000:].mean()                # the last 10,000 steps: shedding has settled
ups = np.where((sig[:-1] < 0) & (sig[1:] >= 0))[0]
period = np.diff(ups).mean()                              # steps per shedding cycle
print(f"probe amplitude {np.abs(sig).max():.4f}, period {period:.0f} steps, Strouhal number St = {D / (U * period):.3f}")



# 4. Plots: the vortex street and the probe signal, then a GIF of the last two cycles
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), layout="constrained")
ax1.imshow(frames[-1], origin="lower", cmap="RdBu_r", vmin=-0.02, vmax=0.02)
ax1.contour(solid.cpu().numpy(), levels=[0.5], colors="k", linewidths=1)
ax1.set_title(f"Vorticity behind a cylinder, Re = {Re}")
ax1.set_axis_off()
ax2.plot(p, linewidth=0.6)
ax2.set_xlabel("time step")
ax2.set_ylabel("v at the probe")
fig.savefig("notes/day10_cylinder.png", dpi=150)

fig2, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
img = ax.imshow(frames[0], origin="lower", cmap="RdBu_r", vmin=-0.02, vmax=0.02)
ax.set_axis_off()
FuncAnimation(fig2, lambda k: img.set_data(frames[k]), frames=len(frames)).save(
    "notes/day10_vortex_street.gif", writer=PillowWriter(fps=10))
print("saved notes/day10_cylinder.png and notes/day10_vortex_street.gif")
