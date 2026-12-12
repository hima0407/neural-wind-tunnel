import time
import numpy as np
import torch

from nwt.airfoil import Airfoil

from nwt.lbm import lattice, equilibrium, links, step, step_force, airfoil_mask

device = "cuda" if torch.cuda.is_available() else "cpu"

cx , cy, w = lattice(device)

nx, ny, chord, U, tau = 512, 256, 64, 0.1, 0.596
af = Airfoil.naca4("0012")
col = torch.ones((ny, 1), device=device)
f_in = equilibrium(col, U * col, 0 * col, cx, cy, w)[..., 0]


def ms_per_step(B, steps=300):
    alphas = np.linspace(-8, 8, B)
    masks = [airfoil_mask(af.x, af.y, a, chord, nx // 4, ny // 2, nx, ny) for a in alphas]
    solid = torch.tensor(np.stack(masks), device=device)
    ones = torch.ones((B, ny, nx), device=device)
    f = equilibrium(ones, U * ones, 0 * ones, cx, cy, w)
    for i in range(20):
        f = step(f, solid, tau, f_in, cx, cy, w)     # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(steps):
        f = step(f, solid, tau, f_in, cx, cy, w)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / steps

Bs = [1, 2, 4, 8, 16, 32, 64]
times = [ms_per_step(B) for B in Bs]          # ms per step for each batch size
for B, t in zip(Bs, times):
    print(f"B = {B:>2}: {t:6.2f} ms per step, {t / B:5.2f} ms per airfoil")
print(f"64 runs cost {times[-1] / times[0]:.1f}x one run: {64 * times[0] / times[-1]:.1f}x faster than one by one")

nx, ny, D, U, Re = 800, 200, 20 , 0.1, 100

tau = 3*D*U /Re +0.5

steps = 30_000

Y,X = torch.meshgrid(torch.arange(ny, device = device), torch.arange(nx, device = device), indexing="ij")
solid = (X - 150) ** 2 + (Y - ny // 2) ** 2 < (D / 2) ** 2

lk = links(solid)
ones = torch.ones((ny, nx), device= device)
torch.manual_seed(0)
f = equilibrium(ones, U * ones, 0 * ones, cx, cy, w) * (1 + 1e-3 * torch.randn(9, ny, nx, device=device))
col = ones[:, :1]
f_in = equilibrium(col, U * col, 0 * col, cx, cy, w)[..., 0]
FX = torch.zeros(steps, device=device)
FY = torch.zeros(steps, device=device)
for i in range(steps):
    f, FX[i], FY[i] = step_force(f, solid, lk, tau, f_in, cx, cy, w)

q = 0.5 * U**2 * D
cd, cl = (FX / q).cpu().numpy(), (FY / q).cpu().numpy()

sig = cl[-10_000:] - cl[-10_000:].mean()
ups = np.where((sig[:-1] < 0) & (sig[1:] >= 0))[0]
St = D / (U * np.diff(ups).mean())

print(f"cylinder at Re = 100: mean CD = {cd[-10_000:].mean():.3f}, CL swings ±{np.abs(sig).max():.3f}, St = {St:.3f}")
print("targets: CD 1.3 to 1.6, St 0.16 to 0.19")

np.savez("notes/day11_check.npz", Bs=Bs, times=times, cd=cd, cl=cl)
print("saved notes/day11_check.npz")