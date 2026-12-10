import matplotlib.pyplot as plt
from nwt.airfoil import Airfoil

fig, ax = plt.subplots(figsize=(8, 3))
for code in ["0012", "2412"]:
    af = Airfoil.naca4(code)
    af.plot(ax, label=af.name)
    print(f"{af.name}: max thickness {af.max_thickness:.4f}, area {af.area:.4f}")

ax.set_title("NACA 0012 and 2412")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=2, frameon=False)
fig.savefig("notes/day2_airfoils.png", dpi=150, bbox_inches="tight")
print("saved notes/day2_airfoils.png")