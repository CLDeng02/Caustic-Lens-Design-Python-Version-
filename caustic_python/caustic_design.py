"""
Caustic lens design pipeline (Python port of ``apps/caustic_design.cpp``).

Steps
-----
1. Load a square target image and normalise it to a density in [0, 1].
2. Compute the optimal-transport map T(u -> 1) from the image to the uniform
   square (see :mod:`otmap`).
3. Build a regular triangular mesh (the lens surface) and transport every
   vertex through the *inverse* map T(1 -> u); the transported point is where
   the light ray of that vertex must land on the projection plane.
4. Use inverse Snell's law (Fresnel mapping) to obtain a target normal per
   vertex.
5. Reconstruct the surface height field whose normals match the target normals
   (normal integration) with Ceres Solver (via ``pyceres``), iterated several
   times because the target normals depend on the surface itself.
6. Export a solid (watertight) .obj lens.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

import numba as nb
import pyceres

try:  # package import
    from .otmap import OTMapSolver, apply_inverse_map
    from .mesh import Mesh
except ImportError:  # run as a plain script from this directory
    from otmap import OTMapSolver, apply_inverse_map
    from mesh import Mesh

# cost weights (mirrors apps/normal_integration/costFunctor.h)
EINT_WEIGHT = 0.01
EBAR_WEIGHT = 0.0
EDIR_WEIGHT = 5.0
EREG_WEIGHT = 1.0


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #
def load_density(filename: str) -> np.ndarray:
    """Load a grayscale image as a float array in [0, 1] (rows = y, cols = x)."""
    img = Image.open(filename).convert("L")
    return np.asarray(img, dtype=np.float64) / 255.0


def rotate90_cw_flip_x(mat: np.ndarray) -> np.ndarray:
    """``rotated[j, rows-1-i] = mat[i, j]`` (C++ ``rotate90ClockwiseAndFlipX``)."""
    return np.flip(mat.T, axis=1)


def scale_and_translate(mat: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear re-map of ``mat`` to [lo, hi]."""
    mn, mx = float(mat.min()), float(mat.max())
    if mn == mx:
        return np.full_like(mat, lo)
    return (mat - mn) * (hi - lo) / (mx - mn) + lo


def scale_and_translate_points(points: np.ndarray, max_x: float, max_y: float,
                               margin: float) -> np.ndarray:
    """Scale the (N,2) points so they lie in [margin, max - margin]^2."""
    out = points.copy()
    sx = (max_x - 2 * margin) / max_x
    sy = (max_y - 2 * margin) / max_y
    out[:, 0] = out[:, 0] * sx + margin
    out[:, 1] = out[:, 1] * sy + margin
    return out


# --------------------------------------------------------------------------- #
# Fresnel mapping (inverse Snell's law)
# --------------------------------------------------------------------------- #
def fresnel_mapping(vertices: np.ndarray, target_pts: np.ndarray,
                    refractive_index: float) -> np.ndarray:
    """Target surface normals steering a uniform (0,0,-1) beam to ``target_pts``.

    ``normal = -(transmitted - incident * n)`` with ``incident = (0,0,-1)``.
    """
    d = target_pts - vertices
    t = d / np.linalg.norm(d, axis=1, keepdims=True)
    nrm = -t
    nrm[:, 2] = -(t[:, 2] + refractive_index)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm


# --------------------------------------------------------------------------- #
# normal integration (Ceres Solver via pyceres)
# --------------------------------------------------------------------------- #
@nb.njit(cache=True)
def _vertex_core(pts, weights, nmap, source, desired, wm, residuals, jac, need_jac, has_eint):
    """Combined per-vertex cost: EDir + EReg (+ EInt for interior vertices).

    Residual layout: [EDir(3), EReg(3), EInt(3)]; ``jac`` is (K+1, NR, 3) with
    ``jac[wi, r, c] = d(residual r) / d(param block wi, coord c)``.
    """
    K = pts.shape[0] - 1
    scale = EDIR_WEIGHT * wm
    if need_jac:
        jac.fill(0.0)

    # EDir
    residuals[0] = scale * (pts[0, 0] - source[0])
    residuals[1] = scale * (pts[0, 1] - source[1])
    residuals[2] = 0.0

    # EReg
    s = 0.0
    for k in range(K):
        s += weights[k]
    r = -s * pts[0, 2]
    for k in range(K):
        r += weights[k] * pts[1 + k, 2]
    residuals[3] = 0.0
    residuals[4] = 0.0
    residuals[5] = EREG_WEIGHT * r

    # EInt
    if has_eint:
        N = np.zeros(3)
        dN = np.zeros((K + 1, 3, 3))
        for t in range(K):
            ia = nmap[2 * t]
            ib = nmap[2 * t + 1]
            u = pts[1 + ia] - pts[0]
            w = pts[1 + ib] - pts[0]
            lu = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
            lw = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
            e1 = u / lu
            e2 = w / lw
            c = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]
            if c > 1.0:
                c = 1.0
            if c < -1.0:
                c = -1.0
            ss = math.sqrt(max(1.0 - c * c, 1e-16))
            theta = math.acos(c)
            f0 = e1[1] * e2[2] - e1[2] * e2[1]
            f1 = e1[2] * e2[0] - e1[0] * e2[2]
            f2 = e1[0] * e2[1] - e1[1] * e2[0]
            N[0] -= theta * f0
            N[1] -= theta * f1
            N[2] -= theta * f2
            if need_jac:
                f = np.empty(3)
                f[0], f[1], f[2] = f0, f1, f2
                A1 = (np.eye(3) - np.outer(e1, e1)) / lu
                A2 = (np.eye(3) - np.outer(e2, e2)) / lw
                Se2 = np.array([[0., -e2[2], e2[1]], [e2[2], 0., -e2[0]], [-e2[1], e2[0], 0.]])
                Se1 = np.array([[0., -e1[2], e1[1]], [e1[2], 0., -e1[0]], [-e1[1], e1[0], 0.]])
                dg_du = theta * (Se2 @ A1) + (1.0 / ss) * np.outer(f, e2 - c * e1) / lu
                dg_dw = -theta * (Se1 @ A2) + (1.0 / ss) * np.outer(f, e1 - c * e2) / lw
                dN[0] -= dg_du + dg_dw
                dN[1 + ia] += dg_du
                dN[1 + ib] += dg_dw
        L = math.sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2])
        n = N / L
        residuals[6] = EINT_WEIGHT * (n[0] - desired[0])
        residuals[7] = EINT_WEIGHT * (n[1] - desired[1])
        residuals[8] = EINT_WEIGHT * (n[2] - desired[2])
        if need_jac:
            P = np.eye(3) - np.outer(n, n)
            for wi in range(K + 1):
                for rr in range(3):
                    for cc in range(3):
                        acc = 0.0
                        for kk in range(3):
                            acc += P[rr, kk] * dN[wi, kk, cc]
                        jac[wi, 6 + rr, cc] = EINT_WEIGHT * acc / L

    if need_jac:
        # EDir jacobian
        jac[0, 0, 0] = scale
        jac[0, 1, 1] = scale
        # EReg jacobian
        jac[0, 5, 2] = -EREG_WEIGHT * s
        for k in range(K):
            jac[1 + k, 5, 2] = EREG_WEIGHT * weights[k]


class VertexCost(pyceres.CostFunction):
    """Combined per-vertex cost function (EDir + EReg + EInt) with Numba JIT.

    One residual block per vertex instead of three, cutting the number of
    Python callback invocations by ~3x.
    """

    def __init__(self, source, weight_mult, weights, neighbor_map, desired, num_neighbors):
        pyceres.CostFunction.__init__(self)
        self.has_eint = desired is not None
        self.nr = 9 if self.has_eint else 6
        self.set_num_residuals(self.nr)
        self.set_parameter_block_sizes([3] * (num_neighbors + 1))
        self.source = np.asarray(source, float)
        self.wm = float(weight_mult)
        self.weights = np.asarray(weights, float)
        self.nmap = (np.asarray(list(neighbor_map), dtype=np.int64)
                     if self.has_eint else np.zeros(0, dtype=np.int64))
        self.desired = np.asarray(desired, float) if self.has_eint else np.zeros(3)
        self.K = num_neighbors
        self._pts = np.empty((num_neighbors + 1, 3))
        self._jac = np.empty((num_neighbors + 1, self.nr, 3))

    def Evaluate(self, parameters, residuals, jacobians):
        for i in range(self.K + 1):
            self._pts[i] = parameters[i]
        need_jac = jacobians is not None
        _vertex_core(self._pts, self.weights, self.nmap, self.source, self.desired,
                     self.wm, residuals, self._jac, need_jac, self.has_eint)
        if need_jac:
            for wi in range(self.K + 1):
                jacobians[wi][:] = self._jac[wi].ravel()
        return True


class NormalIntegration:
    """Normal integration using Ceres Solver via ``pyceres``.

    Mirrors ``normal_integration.cpp``: one 3-parameter block per vertex and
    three residual blocks per vertex (EDir / EReg / EInt), solved with a
    trust-region Levenberg-Marquardt minimiser + Schur complement
    (ITERATIVE_SCHUR) -- the same machinery the C++ version uses, giving
    machine precision and support for 512+ grids.
    """

    def __init__(self):
        self.N = 0
        self.source = None
        self.border = None
        self.int_vtx = None
        self.neighbors = None
        self.neighbor_maps = None
        self.laplacians = None

    def initialize(self, mesh: Mesh):
        self.N = len(mesh.points)
        self.source = np.asarray(mesh.points, float).copy()
        self.border = np.array([mesh.is_border(v) for v in range(self.N)])
        self.int_vtx = np.where(~self.border)[0]
        self.neighbors = []
        self.neighbor_maps = []
        for v in range(self.N):
            nb, nmap = mesh.get_neighbors(v)
            self.neighbors.append(nb)
            self.neighbor_maps.append(nmap)
        self.laplacians = [np.asarray(mesh.laplacians[v], float)
                           for v in range(self.N)]

    def perform(self, mesh: Mesh, desired_normals: np.ndarray,
                max_iter: int = 200, num_threads: int = 12,
                verbose: bool = False) -> pyceres.SolverSummary:
        desired = np.asarray(desired_normals, float)

        problem = pyceres.Problem()
        params = [np.asarray(mesh.points[i], float).copy() for i in range(self.N)]
        for i in range(self.N):
            wm = 10000.0 if self.border[i] else 1.0
            nb = self.neighbors[i]
            if self.border[i]:
                cost = VertexCost(self.source[i], wm, self.laplacians[i],
                                  [], None, len(nb))
            else:
                cost = VertexCost(self.source[i], wm, self.laplacians[i],
                                  self.neighbor_maps[i], desired[i], len(nb))
            problem.add_residual_block(cost, None,
                                       [params[i]] + [params[k] for k in nb])

        options = pyceres.SolverOptions()
        options.linear_solver_type = pyceres.LinearSolverType.ITERATIVE_SCHUR
        options.num_threads = num_threads
        options.max_num_iterations = max_iter
        options.minimizer_progress_to_stdout = verbose
        options.function_tolerance = 1e-8
        options.gradient_tolerance = 1e-10
        options.parameter_tolerance = 1e-8

        summary = pyceres.SolverSummary()
        pyceres.solve(options, problem, summary)

        for i in range(self.N):
            mesh.points[i] = params[i]
        return summary


# --------------------------------------------------------------------------- #
# top-level pipeline
# --------------------------------------------------------------------------- #
def run_caustic(target_image: str, res: int = 128, ot_res: int = 256,
                focal_l: float = 1.5, thickness: float = 0.2,
                mesh_width: float = 1.0, refractive_index: float = 1.55,
                outer_iterations: int = 10, output: str = "ring_caustic.obj",
                verbose: int = 1) -> Mesh:
    """Run the full caustic-design pipeline and return the final mesh."""
    # 1) target density
    density = load_density(target_image)
    if density.shape[0] != density.shape[1]:
        raise ValueError("target image must be square")
    if density.shape[0] != ot_res:
        density = np.asarray(Image.fromarray((density * 255).astype(np.uint8))
                             .resize((ot_res, ot_res), Image.LANCZOS), float) / 255.0

    # 2) orientation + normalisation (matches C++ main)
    rotated = rotate90_cw_flip_x(density)
    rotated = scale_and_translate(rotated, 0.0, 1.0)

    # 3) optimal transport map T(u -> 1)
    if verbose >= 1:
        print("Generate transport map...")
    solver = OTMapSolver(verbose=max(0, verbose - 1))
    solver.init(ot_res)
    tmap = solver.solve(rotated)

    # 4) lens mesh
    mesh = Mesh(mesh_width, mesh_width, res, res)
    margin = mesh_width / res
    mesh.points[:, :2] = scale_and_translate_points(
        mesh.points[:, :2], mesh_width, mesh_width, margin)

    vertex_positions = mesh.points[:, :2].copy()

    # 5) move vertices through T(1 -> u)
    vertex_positions = apply_inverse_map(tmap, vertex_positions)

    # 6) target points on the focal plane
    trg_pts = np.concatenate([vertex_positions, np.zeros((len(vertex_positions), 1))],
                             axis=1)
    trg_pts[:, 2] -= focal_l

    # 7) normal integration, iterated
    mesh.calculate_vertex_laplacians()
    ni = NormalIntegration()
    ni.initialize(mesh)

    for it in range(outer_iterations):
        # snap surface so its maximum z is 0
        max_z = float(mesh.points[:, 2].max())
        mesh.points[:, 2] -= max_z
        normals = fresnel_mapping(mesh.points, trg_pts, refractive_index)
        summary = ni.perform(mesh, normals, verbose=(verbose >= 2))
        if verbose >= 1:
            print(f"outer iteration {it + 1}/{outer_iterations}: "
                  f"cost={summary.final_cost:.6e} "
                  f"iters={summary.num_successful_steps} "
                  f"term={summary.termination_type}")

    # 8) export
    mesh.save_solid_obj(thickness, output)
    if verbose >= 1:
        print(f"Exported 3d model as {output}")
    return mesh
