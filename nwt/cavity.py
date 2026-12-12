"""Lid driven cavity: incompressivle navier stokes on the unit square, CFD python step 11 method """

import numpy as np

def pressure_source(u, v, dx, dy, dt, rho=1):
    """right habd side b of the pressure poisson equation, worked out from the velocity"""

    ux = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)    # du/dx at every interior point
    uy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)    # du/dy
    vx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)    # dv/dx
    vy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)    # dv/dy

    b = np.zeros_like(u)

    b[1:-1, 1: -1] =  rho * ((ux + vy) / dt - ux**2 - 2 * uy * vx - vy**2)

    return b

def pressure_step(p, b, dx, dy, nit=50):
    """nit Jacobi passes on p_xx + p_yy = b, starting from the last time step's p.

    Walls: dp/dn = 0 (no push through a wall). The level of p is fixed by keeping its average at 0.
    """

    p = p.copy()

    for i in range(nit):
        pn = p.copy()
        pR, pL, pU, pD = pn[1:-1, 2:], pn[1:-1, :-2], pn[2:, 1:-1], pn[:-2, 1:-1]
        p[1:-1, 1:-1] = ((pR + pL) * dy**2 + (pU + pD) * dx**2
                         - b[1:-1, 1:-1] * dx**2 * dy**2) / (2 * (dx**2 + dy**2))


        #dp/dn = 0 for walls
        p[:, 0] = p[:, 1]      # left wall
        p[:, -1] = p[:, -2]    # right wall
        p[0, :] = p[1, :]      # bottom wall
        p[-1, :] = p[-2, :]    # lid


        # seting avg = 0
        p -= p.mean()


    return p


def cavity(n=65, nu=0.01, dt=0.001, nt=20_000, nit=50, tol=1e-6, rho=1.0, lid=1.0):
    """Lid-driven cavity on the unit square: run until the change in u per step is below tol, or nt steps.

    Arrays are [row, column] = [y, x]; the lid is the top row and moves right at speed lid.
    Returns x (the same as y), u, v, p and the change in u at every step.
    """
    x = np.linspace(0, 1, n)
    dx = dy = x[1] - x[0]
    u = np.zeros((n, n))
    v = np.zeros((n, n))
    p = np.zeros((n, n))
    u[-1, :] = lid
    changes = []

    for step in range(nt):
        un, vn = u.copy(), v.copy()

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

        u[0, :] = 0        # bottom wall
        u[:, 0] = 0        # left wall
        u[:, -1] = 0       # right wall
        u[-1, :] = lid     # lid, set last so it wins at the top corners
        v[0, :] = 0
        v[-1, :] = 0
        v[:, 0] = 0
        v[:, -1] = 0

        changes.append(np.abs(u-un).max())
        if changes[-1]<tol:
            break

    return x, u, v, p, np.array(changes)
    