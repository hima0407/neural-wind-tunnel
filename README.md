# Neural Wind Tunnel

**A wind tunnel that runs on a laptop.** Flow solvers written from scratch and checked against exact solutions and published benchmarks. They will generate the data for a neural network that predicts airfoil flows in milliseconds and knows when it's guessing.

![Vortex street behind a cylinder](notes/day10_vortex_street.gif)

<sub>Re = 100 cylinder wake. 800 × 200 cells, 30,000 lattice Boltzmann steps on a laptop RTX 5080.</sub>

**Cavity within 0.01 of Ghia et al.** · **second-order convergence, slope 2.004** · **cylinder St = 0.175** · **GPU 17.8× faster than CPU at 1025²**

---

## Where it stands

| Solver | Solves | Checked against | Result |
|---|---|---|---|
| Finite differences, [`fd.py`](nwt/fd.py) | convection, diffusion, Burgers, Poisson | a manufactured exact solution | Poisson error slope **2.004** |
| Navier–Stokes, [`cavity.py`](nwt/cavity.py) | lid-driven cavity, Re = 100 | Ghia, Ghia & Shin (1982) | min *u* **−0.2030** vs −0.2109; all 17 points within 0.01 |
| GPU port, [`cavity_torch.py`](nwt/cavity_torch.py) | the same cavity, in PyTorch | the NumPy solver | max difference **2.2 × 10⁻⁵** |
| Lattice Boltzmann, [`lbm.py`](nwt/lbm.py) | cylinder at Re = 100, airfoils at Re = 200 | Liu, Zheng & Sung (1998) | C<sub>D</sub> **1.440** vs 1.35 · lift ±**0.323** vs ±0.339 · St **0.175** vs 0.165 |

Drag and shedding frequency read high, as expected in a tunnel only ten diameters tall.

## The wind tunnel

A D2Q9 lattice Boltzmann solver. Nine populations per cell collide and stream, and Navier–Stokes falls out with no pressure solve, so every update is local and the whole thing maps straight onto a GPU. Walls are bounce-back; summing the momentum they reflect gives lift and drag.

![NACA 0012 lift, drag and flow field](notes/day11_airfoil.png)

NACA 0012 at Re = 200, three angles in one GPU batch. C<sub>L</sub> = 0, 0.18 and 0.35 at 0°, 4° and 8°, with C<sub>D</sub> around 0.30–0.33. That is about 40% of thin-airfoil theory's 2πα; at Re = 200, viscosity dominates.

![Cylinder lift and drag over time](notes/day11_cylinder_forces.png)

Lift grows from zero into a ±0.32 swing once the wake goes unstable. Drag climbs from 1.27 to 1.44 and ripples at twice the lift frequency: two vortices per cycle, each a tug backward.

## The cavity

<p align="center">
  <img src="notes/day8_cavity.png" width="64%" alt="Cavity flow">
  <img src="notes/day8_cavity_ghia.png" width="32%" alt="Centre-line velocity against Ghia et al.">
</p>

Re = 100 on a 65 × 65 grid, with the pressure from 50 warm-started Jacobi sweeps per step. One main vortex and a corner eddy. Peak backflow is 20% of the lid speed; Ghia et al. found 21%.

## Convergence

<p align="center"><img src="notes/day7_poisson.png" width="55%" alt="Poisson error against grid spacing"></p>

The pressure solver against p = sin(πx)·sin(πy): error drops 4× per grid halving, slope 2.004. Iterations grow 3.7× per halving, near the 4× you'd expect, since Jacobi is just diffusion in pseudo-time. Loosen the stop tolerance to 10⁻⁴ and the slope flips to −2.33. Converged is not the same as correct.

## Speed

<p align="center">
  <img src="notes/day9_speed.png" width="52%" alt="Cavity time per step, CPU and GPU">
  <img src="notes/day11_batch.png" width="44%" alt="GPU cost per airfoil against batch size">
</p>

A 65² cavity step takes 26.6 ms on the GPU and 3.4 ms on the CPU. They tie at 257², and at 1025² the GPU is 17.8× faster. GPU time stays near 25 ms across a 250× range of grid sizes: it is waiting on kernel launches, not computing. Batching 64 airfoils buys only 1.5× (1.09 ms each against 1.63 ms alone), because one run already keeps the GPU two-thirds busy.

## Run it

Needs NumPy, Matplotlib and PyTorch; the lattice Boltzmann scripts want a CUDA GPU.

```bash
git clone https://github.com/hima0407/neural-wind-tunnel
cd neural-wind-tunnel
pip install numpy matplotlib torch

python -m scripts.day7_poisson      # convergence
python -m scripts.day8_cavity       # cavity, ~10 s on a laptop CPU
python -m scripts.day8_ghia         # vs Ghia et al.
python -m scripts.day10_cylinder    # vortex street + GIF
python -m scripts.day11_airfoil     # NACA 0012 at 0°, 4°, 8°
```

## Layout

```
nwt/         solvers: airfoil geometry, finite differences, cavity (NumPy, PyTorch), lattice Boltzmann
scripts/     one script per experiment, named by build day
notes/       figures and the build log
notebooks/   LBM dojo: build the lattice Boltzmann solver yourself, with a checker
```

## Limits

Laminar, two-dimensional, Re = 100–200, staircase walls. Nothing here speaks to flight Reynolds numbers, 3-D wings or turbulence, and it does not replace production CFD.

## Where it's going

```mermaid
flowchart LR
    G["Airfoil geometry"] --> T["GPU lattice Boltzmann tunnel"]
    T --> D[("Flow dataset")]
    D --> N["Neural surrogate"]
    N --> C{"Sure?"}
    C -- yes --> A["Answer in milliseconds"]
    C -- no --> T
    classDef planned stroke-dasharray: 5 5
    class D,N,C,A planned
```

<sub>Dashed boxes are not built yet.</sub>

- [x] Solvers from scratch, validated (Dec 2026)
- [ ] v0: the solvers in a public web app (Dec 2026)
- [ ] Flow dataset from the tunnel, and a neural surrogate trained on it (Jan 2027)
- [ ] Inverse design, checked in the tunnel (Jan 2027)
- [ ] Benchmark against real CFD data and modern architectures, with a model card (Feb 2027)
- [ ] Launch, with uncertainty flags (Feb 2027)

## How this was built

December 2026, the first two weeks of a 67-day plan alongside my first year of aerospace engineering at IISc. Claude was my tutor and reviewer: it explained the methods, checked my code, wrote parts of it and drafted this page. Every result is from a run on my laptop.

## References

- U. Ghia, K. N. Ghia and C. T. Shin. High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method. *Journal of Computational Physics* 48, 387–411 (1982).
- C. Liu, X. Zheng and C. H. Sung. Preconditioned multigrid methods for unsteady incompressible flows. *Journal of Computational Physics* 139, 35–57 (1998).
- L. A. Barba and G. F. Forsyth. CFD Python: the 12 steps to Navier–Stokes equations. *Journal of Open Source Education* 1(9), 21 (2018).
- D. V. Schroeder. Lattice-Boltzmann fluid dynamics. Course notes, Weber State University.
- T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva and E. M. Viggen. *The Lattice Boltzmann Method: Principles and Practice*. Springer (2017).
