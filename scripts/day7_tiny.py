import numpy as np

from nwt.fd import poisson_2d

n = 5
x = np.linspace(0, 1, n)        # 0, 0.25, 0.5, 0.75, 1
h = x[1] - x[0]                 # grid spacing: 0.25
X, Y = np.meshgrid(x, x)        # x and y of every grid point
exact = np.sin(np.pi * X) * np.sin(np.pi * Y)
b = -2 * np.pi**2 * exact       # step 5 explains this line

for tol in [1e-1, 1e-2, 1e-4, 1e-6, 1e-10]:
    p, it = poisson_2d(b, h, h, tol=tol)
    print(f"tol = {tol:.0e}:  stopped after {it:>2} passes,  centre = {p[2, 2]:.6f}")

print("exact centre = 1")
print(np.round(p, 3))