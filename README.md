```markdown
# Caustic Lens Design — Pure Python Implementation

This is a pure Python reimplementation of [`fast_caustic_design` (C++)](https://github.com/dylanmsu/fast_caustic_design.git), following the exact same algorithmic pipeline:

```
Target Image → Optimal Transport OT → Target Landing Points → Fresnel Target Normals → Normal Integration → OBJ Lens
```

## Files

| File | Description |
|------|-------------|
| `otmap.py` | Optimal transport solver (OTMap / Instant Transport Maps) + inverse mapping |
| `mesh.py` | Regular triangular mesh + cotangent Laplacian + OBJ export |
| `caustic_design.py` | Main pipeline: Fresnel mapping, normal integration, `run_caustic()` |
| `run.py` | Command-line entry point |
| `caustic_design_tutorial.ipynb` | Jupyter tutorial notebook (step-by-step explanation) |
| `make_notebook.py` | Script to regenerate the above notebook |

## Dependencies (prefer locally installed packages)

- `numpy`, `scipy` (sparse matrices / SuperLU / Delaunay), `Pillow`
- `numba` (Just-In-Time compilation, used to accelerate numerical computations)
- `pyceres` (Python bindings for Ceres Solver, used for normal integration)

## Usage

```bash
cd caustic_python
python run.py --in_trg ../data/ring.png --res 64 --ot_res 128 --output ring_caustic.obj
```

Common parameters: `--res` (lens mesh resolution), `--ot_res` (OT resolution), `--focal_l`, `--thickness`,
`--mesh_width`, `--refractive_index`, `--outer_iterations`.

## Relationship to the C++ Version

- The algorithm, formulas, and weights (`EINT_WEIGHT=0.01 / EDIR_WEIGHT=5.0 / EREG_WEIGHT=1.0`) correspond exactly to the C++ source code.
- Normal integration: uses **Ceres Solver** (via `pyceres`) just like the C++ version — trust-region Levenberg–Marquardt with
  Schur complement + ITERATIVE_SCHUR linear solver, **analytical Jacobians** (no finite differences, no damped Gauss–Newton, no
  explicit storage of the full matrix), achieving machine precision and supporting resolutions of 512 and above.
- Inverse mapping: the C++ version uses BVH2D with bilinear quadrilateral lookup; this implementation uses piecewise linear lookup via Delaunay triangulation.
  For smooth mappings, the difference between the two is $O(1/n^2)$, which is negligible.

## Performance

Normal integration is solved by Ceres (C++), with cost functions compiled using **Numba JIT** (analytical Jacobians + single-block aggregation),
achieving accuracy consistent with the C++ version. Benchmarks: `res=64, ot_res=128` takes about 21 seconds (compared to ~1.6 minutes for the original finite-difference version, a ~4.6× speedup);
`res=256, ot_res=512` takes about 5–6 minutes; `res=512` takes about 20–25 minutes (still limited by interpreter overhead from Python callbacks per vertex; the pure C++ version takes about 6 minutes).
```
