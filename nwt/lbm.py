"""Lattice Boltzmann (D2Q9, BGK) with PyTorch, so it runs on the GPU.

Populations f have shape (..., 9, ny, nx): any leading dimensions are a batch of separate runs.
Arrays are [row, column] = [y, x], as in the rest of nwt. Everything is in lattice units (dx = dt = 1).
"""

import torch

# The 9 lattice directions (cx, cy): rest, the 4 sides, the 4 diagonals
C = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]

OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]               # OPP[i] is the direction opposite to i

W = [4 / 9] + [1 / 9] * 4 + [1 / 36] * 4        # weights: rest, sides, diagonals

def lattice(device="cuda", dtype = torch.float32):
    """cx, cy and w as (9, 1, 1) tensors, ready to broadcast over a (9, ny, nx) grid."""
    cx = torch.tensor([c[0] for c in C], device=device, dtype=dtype).view(9, 1, 1)
    cy = torch.tensor([c[1] for c in C], device=device, dtype=dtype).view(9, 1, 1)
    w = torch.tensor(W, device=device, dtype=dtype).view(9, 1, 1)
    return cx, cy, w


def equilibrium(rho,u, v, cx, cy, w):
    """the populations a cell would settle to, given its density and velocity"""
    cu = 3 * (cx * u.unsqueeze(-3) + cy * v.unsqueeze(-3))
    usq = 1.5 * (u**2 + v**2)
    return w * rho.unsqueeze(-3) * (1 + cu + 0.5 * cu**2 - usq.unsqueeze(-3))

def macroscopic(f, cx, cy):
    """Density and velocity of every cell, from its 9 populations."""
    rho = f.sum(dim=-3)
    u = (f * cx).sum(dim=-3) / rho
    v = (f * cy).sum(dim=-3) / rho
    return rho, u, v


def stream(f):
    """Move every population one cell along its own direction."""
    return torch.stack([torch.roll(f[..., i, :, :], shifts=(C[i][1], C[i][0]), dims=(-2, -1))
                        for i in range(9)], dim=-3)



def step(f, solid, tau, f_in, cx, cy, w):
    """One time step: stream, set the inlet and outlet, collide; solid cells bounce back."""
    f = stream(f)
    f[..., -1] = f[..., -2]              # outlet: copy the column next to it
    f[..., 0] = f_in                     # inlet: fixed equilibrium at the inflow speed
    f_bounce = f[..., OPP, :, :]         # every population reversed; used only inside solids
    rho, u, v = macroscopic(f, cx, cy)
    f_post = f - (f - equilibrium(rho, u, v, cx, cy, w)) / tau
    return torch.where(solid.unsqueeze(-3), f_bounce, f_post)


def vorticity(u, v):
    """omega = dv/dx - du/dy, by central differences."""
    return ((torch.roll(v, -1, dims=-1) - torch.roll(v, 1, dims=-1))
            - (torch.roll(u, -1, dims=-2) - torch.roll(u, 1, dims=-2))) / 2


def links(solid):
    fluid = ~solid
    return torch.stack([solid & torch.roll(fluid, shifts = (C[i][1], C[i][0]), dims=(-2, -1)) for i in range(9)], dim = -3)

def step_force(f, solid, lk, tau, f_in, cx, cy, w):
    """Like step, but also returns the force (fx, fy) of the fluid on the solid, by momentum exchange."""
    f = stream(f)
    f[..., -1] = f[..., -2]
    f[..., 0] = f_in
    f_hit = f * lk                                    # populations arriving at the body from the fluid
    fx = 2 * (f_hit * cx).sum(dim=(-3, -2, -1))       # each bounces straight back: twice its momentum
    fy = 2 * (f_hit * cy).sum(dim=(-3, -2, -1))
    f_bounce = f[..., OPP, :, :]
    rho, u, v = macroscopic(f, cx, cy)
    f_post = f - (f - equilibrium(rho, u, v, cx, cy, w)) / tau
    return torch.where(solid.unsqueeze(-3), f_bounce, f_post), fx, fy


def airfoil_mask(x, y, alpha_deg, chord, x_le, y_c, nx, ny):
    """True inside an airfoil outline, as a NumPy (ny, nx) array.

    x, y: the outline in chord units with the leading edge at x = 0 (from Airfoil.naca4).
    The airfoil is pitched nose-up by alpha about its quarter chord, scaled to `chord` cells,
    and placed with its leading edge near (x_le, y_c).
    """
    import numpy as np
    from matplotlib.path import Path
    a = np.radians(alpha_deg)
    xs, ys = np.asarray(x) - 0.25, np.asarray(y)
    xr = xs * np.cos(a) + ys * np.sin(a) + 0.25
    yr = -xs * np.sin(a) + ys * np.cos(a)
    outline = np.column_stack([x_le + chord * xr, y_c + chord * yr])
    Y, X = np.mgrid[0:ny, 0:nx]
    inside = Path(outline).contains_points(np.column_stack([X.ravel(), Y.ravel()]))
    return inside.reshape(ny, nx)