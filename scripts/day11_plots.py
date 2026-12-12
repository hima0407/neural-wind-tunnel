import numpy as np
import matplotlib.pyplot as plt

d = np.load("notes/day11_check.npz")
cd, cl = d["cd"], d["cl"]
Bs, times = d["Bs"], d["times"]

# 1. Forces on the cylinder over time
fig, (a, b, c) = plt.subplots(3, 1, figsize=(9, 7.5), layout="constrained")
a.plot(cl, linewidth=0.6)
a.set_ylim(-0.5, 0.5)
a.set_ylabel("CL (lift)")
a.set_title("Cylinder at Re = 100: forces over time")
mean_cd = cd[-10_000:].mean()
b.plot(cd, linewidth=0.6, color="tab:red")
b.axhline(mean_cd, color="k", linestyle="--", linewidth=0.8, label=f"mean of the last 10,000 steps: {mean_cd:.3f}")
b.set_ylim(1.2, 1.6)
b.set_ylabel("CD (drag)")
b.set_xlabel("time step")
b.legend(loc="lower right")
t = np.arange(len(cl))[-3000:]
c.plot(t, cl[-3000:], linewidth=1)
c.set_ylabel("CL (blue)")
c.set_xlabel("time step")
right = c.twinx()                                   # a second y-axis, sharing the same x
right.plot(t, cd[-3000:], color="tab:red", linewidth=1)
right.set_ylabel("CD (red)", color="tab:red")
c.set_title("The last 3,000 steps: lift and drag together")
fig.savefig("notes/day11_cylinder_forces.png", dpi=150)

# 2. Cost per airfoil as the batch grows
fig2, ax = plt.subplots(figsize=(5.5, 4), layout="constrained")
ax.plot(Bs, times / Bs, "o-")
ax.set_xscale("log", base=2)
ax.minorticks_off()
ax.set_xticks(Bs)
ax.set_xticklabels([str(B) for B in Bs])
ax.set_ylim(0, None)
ax.set_xlabel("airfoils per batch, B")
ax.set_ylabel("ms per airfoil per step")
ax.set_title("Cost per airfoil as the batch grows")
for B, tB in zip(Bs, times):
    ax.annotate(f"{tB:.1f} ms", (B, tB / B), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
fig2.savefig("notes/day11_batch.png", dpi=150)
print("saved notes/day11_cylinder_forces.png and notes/day11_batch.png")