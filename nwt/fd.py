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