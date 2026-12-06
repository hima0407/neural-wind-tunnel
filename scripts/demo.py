"""Day 1 demo: air properties and Reynolds number at sea level."""
from nwt.aero import isa, mach, reynolds, viscosity

V = 30.0  # m/s, airspeed
c = 1.0   # m, chord
h = 0.0   # m, altitude (sea level)

T, p, rho = isa(h)
mu = viscosity(T)
Re = reynolds(V, c, h=h)
M = mach(V, h=h)

print(f"Sea level, chord {c:.0f} m, {V:.0f} m/s")
print(f"T    = {T:.2f} K")
print(f"p    = {p:.0f} Pa")
print(f"rho  = {rho:.3f} kg/m^3")
print(f"mu   = {mu:.3e} Pa·s")
print(f"Re   = {Re:.2e}")
print(f"Mach = {M:.3f}")

# Bad input: altitude above the troposphere
try:
    reynolds(V, c, h=20000)
except ValueError as e:
    print(f"Bad input: {e}")