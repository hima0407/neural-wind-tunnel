import numpy as np
import matplotlib.pyplot as plt

from nwt.fd import burgers_2d

# CFD Python Step 8's hat: u = v = 2 in the square 0.5 to 1, 1 elsewhere
m = 41
x = np.linspace(0, 2, m)
h = x[1] - x[0]
X, Y = np.meshgrid(x, x)
u0 = np.ones((m, m))
u0[(X >= 0.5) & (X <= 1) & (Y >= 0.5) & (Y <= 1)] = 2
v0 = u0.copy()

u, v = burgers_2d(u0, v0, nu=0.01, dx=h, dy=h, dt=0.001, nt=300)
print(f"u stays between {u.min():.3f} and {u.max():.3f} (should stay within 1 to 2)")

fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(u, origin="lower", extent=[0, 2, 0, 2])
fig.colorbar(im, ax=ax)
ax.set_title("2-D Burgers: u after 300 steps")
fig.savefig("notes/day6_burgers.png", dpi=150, bbox_inches="tight")
print("saved notes/day6_burgers.png")