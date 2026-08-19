"""
Build ``caustic_design_tutorial.ipynb`` from a list of cells.

Run with:  python make_notebook.py
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


# --------------------------------------------------------------------------- #
md(r"""# Caustic Lens Design Algorithm — Python Implementation Tutorial

This tutorial provides a complete Python implementation (NumPy / SciPy / Pillow)
of the core algorithms from the `fast_caustic_design` project, transforming a
target image (e.g., `ring.png`) into a **freeform surface lens** 3D model (`.obj`)
that focuses parallel light into the target pattern.

Corresponding C++ source:
- Optimal Transport solver: `otlib/otsolver_2dgrid.cpp`
- Normal integration: `apps/normal_integration/normal_integration.cpp`
- Main pipeline: `apps/caustic_design.cpp`

> All dependencies use locally installed `numpy / scipy / Pillow / matplotlib`.""")
# --------------------------------------------------------------------------- #
md(r"""## Algorithm Overview

Creating a lens that projects the target pattern involves two steps:

1. **Optimal Transport (OT)**
   Determines how light should travel from the lens surface to the target pattern.
   Uses the OTMap method to solve the transport map $T : u \rightarrow 1$ (moving
   target density $u$ to uniform), then uses its inverse $T(1 \rightarrow u)$
   to map each lens vertex to the corresponding point on the target plane.

2. **Fresnel Mapping + Normal Integration**
   For each vertex, computes the **target normal** using the inverse Snell's law
   that would refract the incoming light to the target point; then solves a
   sparse least-squares problem to reconstruct a height field whose normals
   match these target normals.

   Since the lens deformation changes the target normals, the entire process
   is iterated 10 times (outer iterations).""")
# --------------------------------------------------------------------------- #
md(r"""## 0. Environment & Imports

Add the current directory to `sys.path` to enable imports of local modules.""")
code(r"""import os, sys
sys.path.insert(0, os.getcwd())  # Allow importing otmap.py / mesh.py / caustic_design.py

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from otmap import OTMapSolver, TransportMap, apply_inverse_map
from mesh import Mesh
from caustic_design import (
    load_density, rotate90_cw_flip_x, scale_and_translate,
    scale_and_translate_points, fresnel_mapping, NormalIntegration, run_caustic,
)

print("numpy", np.__version__)
import scipy
print("scipy", scipy.__version__)

# Tunable resolution parameters (higher = finer but slower)
RES   = 64     # Lens mesh resolution (res x res vertices)
OT_RES = 128   # Optimal transport grid resolution (image scaled to ot_res x ot_res)
FOCAL_L = 1.5  # Focal length
THICKNESS = 0.2
REFRACTIVE_INDEX = 1.55

DATA_DIR = os.path.join("..", "caustic_python/data")     # Directory containing ring.png
IMG = os.path.join(DATA_DIR, "ring.png")""")
# --------------------------------------------------------------------------- #
md(r"""## 1. Load Target Image

Read the grayscale image and normalize to $[0,1]$. The target must be a **square** image.""")
code(r"""density = load_density(IMG)
print("Original image shape:", density.shape, "range:", density.min(), density.max())

plt.figure(figsize=(4, 4))
plt.imshow(density, cmap="gray")
plt.title("Target pattern: ring.png")
plt.axis("off")
plt.show()""")
# --------------------------------------------------------------------------- #
md(r"""## 2. Optimal Transport (OT) Solver

Matching the C++ implementation: first apply `rotate90_cw_flip_x` (orientation alignment)
and normalize to $[0,1]$, then call `OTMapSolver.solve()` to solve the transport map
$T(u \rightarrow 1)$.

Internally, the solver:
- Assembles the Laplacian on an $n \times n$ face grid and pre-factorizes it;
- Uses **conjugate-Jacobian** iteration + **exact quartic line search** to solve
  the convex potential $\psi$;
- The transport map is $T = \mathrm{id} + \nabla\psi$ (moving each vertex by $\nabla\psi$).""")
code(r"""from PIL import Image
# Resize image to OT resolution
if density.shape[0] != OT_RES:
    density = np.asarray(Image.fromarray((density * 255).astype(np.uint8))
                         .resize((OT_RES, OT_RES), Image.LANCZOS), float) / 255.0

rotated = scale_and_translate(rotate90_cw_flip_x(density), 0.0, 1.0)

solver = OTMapSolver(verbose=1)
solver.init(OT_RES)
tmap = solver.solve(rotated)

# Visualize: left = target density, right = transport map displacement field (\nabla\psi) on coarse grid
disp = (tmap.fwd - tmap.origin).reshape(OT_RES + 1, OT_RES + 1, 2)
step = max(1, OT_RES // 20)
ii = np.arange(0, OT_RES + 1, step)   # x indices
jj = np.arange(0, OT_RES + 1, step)   # y indices
I, J = np.meshgrid(ii, jj, indexing="ij")
g = disp[np.ix_(ii, jj)]

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(rotated, cmap="gray")
ax[0].set_title("Normalized target density")
ax[0].axis("off")
ax[1].quiver(I / OT_RES, J / OT_RES, g[..., 0], g[..., 1],
             angles="xy", scale_units="xy", scale=2.0, color="r", width=0.003)
ax[1].set_title("Transport map displacement field $\\nabla\\psi$")
ax[1].axis("equal")
ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
plt.show()""")
# --------------------------------------------------------------------------- #
md(r"""## 3. Lens Mesh + Inverse Mapping

The lens surface is a regular triangular mesh of `res x res` vertices
(vertex index `id = y*res + x`). First scale the vertices to `[margin, 1-margin]`
(add a border), then apply the **inverse map** $T^{-1}$ to map each vertex to
the corresponding position on the target plane — these positions are where the
refracted rays from that vertex will land.""")
code(r"""mesh = Mesh(1.0, 1.0, RES, RES)
margin = 1.0 / RES
mesh.points[:, :2] = scale_and_translate_points(mesh.points[:, :2], 1.0, 1.0, margin)

vertex_positions = apply_inverse_map(tmap, mesh.points[:, :2].copy())

# Target point scatter plot: should concentrate on the ring
plt.figure(figsize=(5, 5))
plt.scatter(vertex_positions[:, 0], vertex_positions[:, 1], s=2, c="k")
plt.title("Vertex target positions after $T^{-1}$ mapping (ring pattern)")
plt.axis("equal")
plt.show()""")
# --------------------------------------------------------------------------- #
md(r"""## 4. Fresnel Mapping + Normal Integration

- **Fresnel mapping**: Incoming light is uniform $(0,0,-1)$; outgoing direction points
  to the target point; inverse Snell's law gives the target normal
  $\mathbf n = -(\mathbf t - \mathbf i \cdot \eta)$ (refractive index $\eta=1.55$).

- **Normal integration**: Solves a sparse least-squares problem to reconstruct the
  height field $z(x,y)$. Each vertex has three residual blocks:
  - `EDir`: pins $x,y$ to their original positions (very high boundary weight);
  - `EReg`: cotangent Laplacian smoothing (only on $z$);
  - `EInt`: vertex normals match target normals (interior vertices only).

  This implementation matches the C++ version using **Ceres Solver** (via `pyceres`
  bindings): trust-region Levenberg-Marquardt + Schur complement + ITERATIVE_SCHUR
  linear solver, with **analytic Jacobians** (no finite differences), achieving
  machine precision accuracy.""")
code(r"""trg_pts = np.concatenate([vertex_positions, np.zeros((len(vertex_positions), 1))], axis=1)
trg_pts[:, 2] -= FOCAL_L

# First outer iteration target normals
normals = fresnel_mapping(mesh.points, trg_pts, REFRACTIVE_INDEX)
print("Target normal x,y component std:", normals[:, :2].std(axis=0))

mesh.calculate_vertex_laplacians()
ni = NormalIntegration()
ni.initialize(mesh)

summary = ni.perform(mesh, normals)
print(f"Normal integration #1: cost={summary.final_cost:.3e}, Ceres iterations {summary.num_successful_steps}")
print(f"Lens surface z range: [{mesh.points[:,2].min():.4f}, {mesh.points[:,2].max():.4f}]")""")
# --------------------------------------------------------------------------- #
md(r"""## 5. Complete Pipeline (10 Outer Iterations)

Chain the above steps together and iterate: each iteration "clamps" the surface
(shift max height to zero), recomputes target normals, and re-integrates.""")
code(r"""mesh = run_caustic(
    IMG,
    res=RES, ot_res=OT_RES,
    focal_l=FOCAL_L, thickness=THICKNESS,
    refractive_index=REFRACTIVE_INDEX,
    outer_iterations=10,
    output="ring_caustic_py.obj",
    verbose=1,
)

# Visualize final height field
z = mesh.points[:, 2].reshape(RES, RES)
plt.figure(figsize=(6, 5))
plt.imshow(z, cmap="viridis", origin="upper")
plt.colorbar(label="z (height)")
plt.title("Lens surface height field (x=columns, y=rows)")
plt.show()

# Radial profile: verify the ring structure
x = mesh.points[:, 0].reshape(RES, RES)
y = mesh.points[:, 1].reshape(RES, RES)
r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
rr = r.ravel(); zz = z.ravel()
order = np.argsort(rr)
plt.figure(figsize=(6, 3))
plt.scatter(rr[order], zz[order], s=1, alpha=0.3)
plt.xlabel("Radius r"); plt.ylabel("Height z"); plt.title("Height-radius profile (ring focusing)")
plt.show()""")
# --------------------------------------------------------------------------- #
md(r"""## 6. Export 3D Model

`run_caustic` exports a **watertight** `.obj` lens:
- Top surface: curved freeform surface (`-(z)` as height)
- Bottom surface: flat base (`-thickness - min_z`)
- Side walls: connecting top and bottom surfaces

Can be opened in Blender / Meshmixer / Windows 3D Viewer, or directly 3D printed.

View file info:""")
code(r"""import os
p = "ring_caustic_py.obj"
print(p, os.path.getsize(p) / 1e6, "MB")
print(open(p, encoding="utf-8").read(400))""")
# --------------------------------------------------------------------------- #
md(r"""## 7. Parameter Reference

| Parameter | Description | Default |
|-----------|-------------|---------|
| `res` | Lens mesh resolution (vertices = res×res) | 64 |
| `ot_res` | Optimal transport grid resolution (image scale) | 128 |
| `focal_l` | Focal length (lens to projection plane) | 1.5 |
| `thickness` | Lens thickness | 0.2 |
| `mesh_width` | Lens physical size | 1.0 |
| `refractive_index` | Refractive index (typical glass/plastic 1.55) | 1.55 |
| `outer_iterations` | Number of outer iterations | 10 |

> **Performance note**: The Python version is slower than C++. `res=64, ot_res=128`
> takes ~1 minute; `res=48` takes ~30 seconds; for finer results try `res=96/128`
> (several minutes). The C++ version handles `res=512` with Ceres+SuiteSparse
> multi-threaded solving.

## 8. Summary

This tutorial provides a complete implementation of the full pipeline:
**Image → Optimal Transport → Target positions → Fresnel target normals → Normal integration → OBJ lens**.

References:
- Nader & Guennebaud, *Instant Transport Maps on 2D Grids*, SIGGRAPH Asia 2018.
- Yue et al., *Poisson-Based Continuous Surface Generation for Goal-Based Caustics*, 2014.""",)
# --------------------------------------------------------------------------- #

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open("caustic_design_tutorial_EG.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("wrote caustic_design_tutorial_EG.ipynb with", len(cells), "cells")