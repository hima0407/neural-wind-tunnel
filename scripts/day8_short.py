from nwt.cavity import cavity

x, u, v, p, changes = cavity(nt=500)
print(f"{len(changes)} steps, last change in u = {changes[-1]:.2e}")
print(f"u from {u.min():.3f} to {u.max():.3f},  v from {v.min():.3f} to {v.max():.3f}")