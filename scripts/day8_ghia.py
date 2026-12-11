import numpy as np
import matplotlib.pyplot as plt

# Ghia, Ghia & Shin (1982), Table I, Re = 100: u on the vertical centre line x = 0.5
y_ghia = np.array([1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000])
u_ghia = np.array([1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000])



# Your steady result from part 1
d = np.load("notes/cavity_re100.npz")
x, u = d["x"], d["u"]
mid = len(x) // 2          # column 32, where x = 0.5
u_line = u[:, mid]         # u up the vertical centre line, from y = 0 (bottom) to y = 1 (lid)



# The numbers
k = np.argmin(u_line)
print(f"your minimum u = {u_line[k]:.4f} at y = {x[k]:.4f}   (Ghia: -0.2109 at y = 0.4531)")
print(f"difference from Ghia = {u_line[k] + 0.21090:+.4f}")
u_at_ghia = np.interp(y_ghia, x, u_line)     # your u at Ghia's 17 heights
print(f"largest gap at Ghia's 17 points = {np.abs(u_at_ghia - u_ghia).max():.4f}")


# The plot
fig, ax = plt.subplots(figsize=(4.5, 5))
ax.plot(u_line, x, "-", label="your solver, 65 × 65")
ax.plot(u_ghia, y_ghia, "o", mfc="none", label="Ghia et al. (1982)")
ax.set_xlabel("u along x = 0.5")
ax.set_ylabel("y")
ax.set_title("Lid-driven cavity, Re = 100")
ax.legend(loc="lower right")
fig.savefig("notes/day8_cavity_ghia.png", dpi=150, bbox_inches="tight")
print("saved notes/day8_cavity_ghia.png")

