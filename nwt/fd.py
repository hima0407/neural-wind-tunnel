import numpy as np


def convect_1d(u0, c, dx, dt, nt, check=True):
    """Linear convection u_t + c u_x = 0: first-order upwind, nt time steps."""
    sigma = c * dt / dx                      # Courant number
    if check and sigma > 1:
        raise ValueError(f"Courant number {sigma:.2f} is above 1: unstable")
    u = u0.copy()                            # never change the caller's array
    for n in range(nt):                      # a loop over time is fine; none over x
        un = u.copy()                        # old values, before this step changes u
        u[1:] = un[1:] - sigma * (un[1:] - un[:-1])  # upwind scheme
    return u

def convect_1d_loop(u0, c, dx, dt, nt):
    """Linear convection u_t + c u_x = 0: first-order upwind, nt time steps."""
    sigma = c * dt / dx                      # Courant number
    if sigma > 1:
        raise ValueError(f"Courant number {sigma:.2f} is above 1: unstable")
    u = u0.copy()                            # never change the caller's array
    for n in range(nt):                      # a loop over time is fine; none over x
        un = u.copy()                        # old values, before this step changes u

        for i in range(1, len(u)):
            u[i] = un[i] - sigma * (un[i] - un[i - 1])  # upwind scheme
    return u


def diffuse_2d(u0, nu, dx, dy, dt, nt, check=True):
    """2-D diffusion u_t = nu(u_xx + u_yy): explicit, nt time steps.
    
    Arrays are [row, colomn] = [y, x] : u[j, i] is the calye at (x_i, y_j).
    Only the interior is updated so the edges keep their staring values
    """

    rx, ry = nu* dt/dx**2, nu*dt/dy**2
    if check and rx + ry > 0.5:
        raise ValueError(f"rx + ry= {rx+ry:.3f} is above 1/2: unstable")

    u = u0.copy()
    for n in range(nt):
        un = u.copy()
        u[1:-1, 1:-1] = (un[1:-1,1:-1] + 
                        nu * dt / dx**2 * 
                        (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, 0:-2]) +
                        nu * dt / dy**2 * 
                        (un[2:,1: -1] - 2 * un[1:-1, 1:-1] + un[0:-2, 1:-1]))
    return u


def burgers_2d(u0, v0, nu, dx, dy, dt, nt):
    """2-D Burgers: convection by (u, v) plus diffusion, nt time steps.

    Backward differences for convection (fine while u, v > 0), central for diffusion.
    Only the interior is updated, so the edges keep their starting values.
    """
    u, v = u0.copy(), v0.copy()
    for n in range(nt):
        un, vn = u.copy(), v.copy()
        uc, vc = un[1:-1, 1:-1], vn[1:-1, 1:-1]     # "here" for u and v
        uL, uR, uD, uU = un[1:-1, :-2], un[1:-1, 2:], un[:-2, 1:-1], un[2:, 1:-1]   # left, right, down, up
        vL, vR, vD, vU = vn[1:-1, :-2], vn[1:-1, 2:], vn[:-2, 1:-1], vn[2:, 1:-1]
        cx, cy = dt / dx, dt / dy                    # convection factors
        rx, ry = nu * dt / dx**2, nu * dt / dy**2    # diffusion numbers

        u[1:-1, 1:-1] = (uc - cx * uc * (uc - uL) - cy * vc * (uc - uD)
                         + rx * (uR - 2 * uc + uL) + ry * (uU - 2 * uc + uD))
        v[1:-1, 1:-1] = (vc - cx * uc * (vc - vL) - cy * vc * (vc - vD)
                         + rx * (vR - 2 * vc + vL) + ry * (vU - 2 * vc + vD))
    return u, v



def poisson_2d(b, dx, dy, tol= 1e-10, max_iter=200_000):
    """Solve p_xx + p_yy = b with p = 0 on the edges, by Jacobi iteration.

    Returns (p, iterations). Stops when one sweep changes p by less than tol, relative to p.
    """
    p = np.zeros_like(b)
    for it in range(1, max_iter+1):
        pn = p.copy()

        #naming the four neighbours
        pR = pn[1:-1, 2:]     # right neighbour of every interior point
        pL = pn[1:-1, :-2]    # left
        pU = pn[2:, 1:-1]     # up
        pD = pn[:-2, 1:-1]    # down


        p[1:-1, 1:-1] = ((pR + pL) * dy**2 + (pU + pD) * dx**2 - b[1:-1, 1:-1] * dx**2 * dy**2) / (2 * (dx**2 + dy**2))

        change = np.abs(p - pn).max() / max(np.abs(p).max(), 1e-30)
        if change < tol:
            return p, it

    raise RuntimeError(f"no convergence after {max_iter} iterations")


