import time

import numpy as np
import matplotlib.pyplot as plt

from nwt.fd import diffuse_2d

#grid: arrays are [row, coloum] = [y,x]

n = 81
x = np.linspace(-1, 1, n)
y = np.linspace(-1, 1, n)
dx, dy = x[1] - x[0], y[1] - y[0]
X, Y = np.meshgrid(x, y)

# gaussian bump in the middle of a large box
nu,s0 = 0.1, 0.1
u0 = np.exp(-(X**2 + Y**2) / (2 * s0**2))
r= 0.2
dt = r * dx**2/nu
nt = 120
T = nt*dt

def total(u):
    return u.sum()*dx*dy

def var_x(u):
    w = u / u.sum()
    xm = (w * X).sum()
    return (w * (X - xm) ** 2).sum()



# Check 1 and Check 2
u = diffuse_2d(u0, nu, dx, dy, dt, nt)
tot_err = 100 * (total(u) - total(u0)) / total(u0)
grow = var_x(u) - var_x(u0)
var_err = 100 * (grow - 2 * nu * T) / (2 * nu * T)
print(f"Check 1: total changed by {tot_err:+.4f}%  (target: within 1%)")
print(f"Check 2: variance grew by {grow:.5f}, exact 2*nu*t = {2 * nu * T:.5f}, error {var_err:+.3f}%  (target: within 5%)")

# Images of u at 4 times
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, k in zip(axes, [0, 40, 80, 120]):
    im = ax.imshow(diffuse_2d(u0, nu, dx, dy, dt, k), origin="lower", extent=[-1, 1, -1, 1], vmin=0, vmax=1)
    ax.set_title(f"t = {k * dt:.3f}")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.savefig("notes/day6_diffusion.png", dpi=150, bbox_inches="tight")

# Timing table: 500 steps on three grids
print("grid    time for 500 steps")
for m in [41, 81, 161]:
    h = 2 / (m - 1)
    g = np.zeros((m, m))
    t0 = time.perf_counter()
    diffuse_2d(g, nu, h, h, 0.2 * h**2 / nu, 500)
    print(f"{m}x{m}  {time.perf_counter() - t0:.3f} s")