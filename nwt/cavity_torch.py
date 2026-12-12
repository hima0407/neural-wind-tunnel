"""Lid-driven cavity with PyTorch, so it can run on the GPU. Same method as cavity.py."""

import torch


def pressure_source(u, v, dx, dy, dt, rho=1.0):
    """Right-hand side b of the pressure Poisson equation, worked out from the velocity."""
    ux = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    uy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)
    vx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)
    vy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    b = torch.zeros_like(u)
    b[1:-1, 1:-1] = rho * ((ux + vy) / dt - ux**2 - 2 * uy * vx - vy**2)
    return b


def pressure_step(p, b, dx, dy, nit=50):
    """nit Jacobi passes on p_xx + p_yy = b from the last step's p; walls dp/dn = 0, average of p kept at 0."""
    p = p.clone()
    for _ in range(nit):
        pn = p.clone()
        pR, pL, pU, pD = pn[1:-1, 2:], pn[1:-1, :-2], pn[2:, 1:-1], pn[:-2, 1:-1]
        p[1:-1, 1:-1] = ((pR + pL) * dy**2 + (pU + pD) * dx**2
                         - b[1:-1, 1:-1] * dx**2 * dy**2) / (2 * (dx**2 + dy**2))
        p[:, 0] = p[:, 1]
        p[:, -1] = p[:, -2]
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p -= p.mean()
    return p

def cavity(n=65, nu=0.01, dt=0.001, nt=20_000, nit=50, tol=1e-6, rho=1.0, lid=1.0,
           device="cuda", dtype=torch.float32, check_every=100):
    """Same as nwt.cavity.cavity, on any device. Checks for steady flow every check_every steps.

    Returns x, u, v, p as NumPy arrays, the changes it checked, and the number of steps run.
    """
    x = torch.linspace(0, 1, n, device=device, dtype=dtype)
    dx = dy = 1.0 / (n - 1)
    u = torch.zeros((n, n), device=device, dtype=dtype)
    v = torch.zeros_like(u)
    p = torch.zeros_like(u)
    u[-1, :] = lid
    changes = []
    steps = 0
    for step in range(nt):
        un, vn = u.clone(), v.clone()
        b = pressure_source(un, vn, dx, dy, dt, rho)
        p = pressure_step(p, b, dx, dy, nit)

        uc, vc = un[1:-1, 1:-1], vn[1:-1, 1:-1]
        uL, uR, uD, uU = un[1:-1, :-2], un[1:-1, 2:], un[:-2, 1:-1], un[2:, 1:-1]
        vL, vR, vD, vU = vn[1:-1, :-2], vn[1:-1, 2:], vn[:-2, 1:-1], vn[2:, 1:-1]
        pL, pR, pD, pU = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]

        u[1:-1, 1:-1] = (uc
                         - dt * (uc * (uR - uL) / (2 * dx) + vc * (uU - uD) / (2 * dy))
                         - dt / rho * (pR - pL) / (2 * dx)
                         + nu * dt * ((uR - 2 * uc + uL) / dx**2 + (uU - 2 * uc + uD) / dy**2))
        v[1:-1, 1:-1] = (vc
                         - dt * (uc * (vR - vL) / (2 * dx) + vc * (vU - vD) / (2 * dy))
                         - dt / rho * (pU - pD) / (2 * dy)
                         + nu * dt * ((vR - 2 * vc + vL) / dx**2 + (vU - 2 * vc + vD) / dy**2))

        u[0, :] = 0
        u[:, 0] = 0
        u[:, -1] = 0
        u[-1, :] = lid
        v[0, :] = 0
        v[-1, :] = 0
        v[:, 0] = 0
        v[:, -1] = 0

        steps = step + 1
        if steps % check_every == 0:
            changes.append((u - un).abs().max().item())   # .item() makes the CPU wait for the GPU
            if changes[-1] < tol:
                break
    return x.cpu().numpy(), u.cpu().numpy(), v.cpu().numpy(), p.cpu().numpy(), changes, steps


