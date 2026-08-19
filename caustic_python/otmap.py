"""
Optimal-transport solver: "Instant Transport Maps on 2D Grids".

This is a pure-Python (NumPy/SciPy) port of the C++ ``otlib`` solver from the
``fast_caustic_design`` project (Nader & Guennebaud, SIGGRAPH Asia 2018).

The solver computes the optimal transport map T : u -> 1 from a target density
``u`` (an image normalised to unit integral) to the uniform density on the unit
square.  The map is the gradient of a convex potential ``psi`` defined on the
``n x n`` grid *faces*; the gradient is evaluated on the ``(n+1) x (n+1)``
vertices.  The solver is a nonlinear conjugate-gradient ("conjugate-Jacobian")
iteration with an exact quartic line search.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay


class OTMapSolver:
    """Grid-based optimal transport solver (T: density -> uniform).

    Parameters
    ----------
    verbose : int
        0 = silent, >=1 prints progress.
    """

    def __init__(self, verbose: int = 1):
        self.verbose = verbose
        self.n = 0
        self.element_area = 1.0
        self.L = None            # sparse Laplacian (nf x nf)
        self._factor = None      # reusable SuperLU factorisation
        self.density = None      # face density (nf,)
        self._g0 = None          # cached vertex gradients of current xk

    # ------------------------------------------------------------------ #
    # indexing helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fid(i, j, n):
        return j + i * n

    @staticmethod
    def _vid(i, j, n):
        return j + i * (n + 1)

    # ------------------------------------------------------------------ #
    # setup
    # ------------------------------------------------------------------ #
    def init(self, n: int) -> None:
        """Build the (n x n)-face grid and pre-factorise its Laplacian."""
        self.n = n
        self.element_area = 1.0 / (n * n)
        self._build_laplacian()
        # Laplacian is SPD after the weak pinning, but SuperLU (LU) is fine
        # for any nonsingular matrix and is reused at every iteration.
        self._factor = splu(self.L.tocsc())
        self._g0 = np.zeros(((n + 1) * (n + 1), 2))
        if self.verbose >= 1:
            print(f"Init solver (n={n}) done.")

    def _build_laplacian(self) -> None:
        """Assemble the pseudo-Laplacian of the dual grid (faces).

        Stencil (times 1/4)::

            [ 2  0  2 ]
            [ 0 -8  0 ]
            [ 2  0  2 ]

        The C++ code forms -L directly with weight w = -0.5 on the four
        diagonal neighbours and 2.0 on the diagonal; boundary faces reflect
        (their clamped neighbour is the face itself, whose entry then lands on
        the diagonal as well).  We reproduce that exactly via duplicate COO
        entries which SciPy sums.
        """
        n = self.n
        nf = n * n
        rows, cols, vals = [], [], []
        w = -0.5
        for i in range(n):
            for j in range(n):
                id_ = self._fid(i, j, n)
                r1 = i - 1 if i > 0 else i
                c1 = j - 1 if j > 0 else j
                r2 = i + 1 if i < n - 1 else i
                c2 = j + 1 if j < n - 1 else j
                for (rr, cc) in ((r1, c1), (r1, c2), (r2, c1), (r2, c2)):
                    rows.append(id_)
                    cols.append(self._fid(rr, cc, n))
                    vals.append(w)
                rows.append(id_)
                cols.append(id_)
                vals.append(-4.0 * w)  # -4*w == 2.0  (diagonal)
        L = sparse.coo_matrix((vals, (rows, cols)), shape=(nf, nf)).tocsc()
        # weakly enforce psi(0,0) = 0 (breaks the constant null-space)
        L[0, 0] += abs(L[0, 0]) * 1e4
        self.L = L

    # ------------------------------------------------------------------ #
    # potential -> vertex gradients / face areas / residual
    # ------------------------------------------------------------------ #
    def compute_vertex_gradients(self, psi: np.ndarray) -> np.ndarray:
        """Return vertex gradients ``g`` of shape ((n+1)*(n+1), 2)."""
        n = self.n
        P = psi.reshape(n, n)          # P[i, j] = psi at face (i, j)
        g = np.zeros((n + 1, n + 1, 2))
        w = float(n)
        # interior vertices (i,j), 1 <= i,j <= n-1
        g[1:n, 1:n, 0] = 0.5 * w * (P[1:n, 0:n - 1] + P[1:n, 1:n]
                                    - P[0:n - 1, 0:n - 1] - P[0:n - 1, 1:n])
        g[1:n, 1:n, 1] = 0.5 * w * (P[0:n - 1, 1:n] + P[1:n, 1:n]
                                    - P[0:n - 1, 0:n - 1] - P[1:n, 0:n - 1])
        # boundary edges
        k = np.arange(1, n)
        g[k, 0, 0] = w * (P[k, 0] - P[k - 1, 0])
        g[k, n, 0] = w * (P[k, n - 1] - P[k - 1, n - 1])
        g[0, k, 1] = w * (P[0, k] - P[0, k - 1])
        g[n, k, 1] = w * (P[n - 1, k] - P[n - 1, k - 1])
        # corners stay zero
        return g.reshape(-1, 2)

    def _compute_face_area(self, g: np.ndarray) -> np.ndarray:
        """Forward quad areas (nf,) from vertex gradients."""
        n = self.n
        e = 1.0 / n
        g = g.reshape(n + 1, n + 1, 2)
        g00 = g[0:n, 0:n]
        g10 = g[1:n + 1, 0:n]
        g01 = g[0:n, 1:n + 1]
        g11 = g[1:n + 1, 1:n + 1]
        area = 0.5 * ((g11[..., 0] - g00[..., 0] + e) * (g01[..., 1] - g10[..., 1] + e)
                      - (g11[..., 1] - g00[..., 1] + e) * (g01[..., 0] - g10[..., 0] - e))
        return area.reshape(-1)   # face id = i*n + j (C order)

    def _compute_residual(self, psi: np.ndarray):
        """Return (residual_vector, squared_L2 / element_area)."""
        g = self.compute_vertex_gradients(psi)
        area = self._compute_face_area(g)
        out = area - self.element_area * self.density
        return out, float(np.dot(out, out)) / self.element_area

    def _adjust_density(self, density: np.ndarray, max_ratio: float) -> np.ndarray:
        density = density.astype(float).copy()
        I = density.sum() * self.element_area
        density /= I
        dmin, dmax = float(density.min()), float(density.max())
        # If the density has zero pixels, max/min is infinite and the C++
        # formula gives beta = 0, i.e. no ratio adjustment at all.
        if dmin <= 0.0:
            return density
        ratio = min(max_ratio, dmax / dmin)
        beta = max(0.0, (ratio * dmin - dmax) / (1.0 - ratio))
        density = (density + beta) / (1.0 + beta)
        return density

    # ------------------------------------------------------------------ #
    # conjugate-jacobian helpers
    # ------------------------------------------------------------------ #
    def _compute_1d_params(self, psi: np.ndarray, d: np.ndarray):
        """Coefficients a,b such that residual(psi + t*d) = r + a t^2 + b t."""
        n = self.n
        e = 1.0 / n
        g0 = self._g0.reshape(n + 1, n + 1, 2)          # gradients of psi
        gd = self.compute_vertex_gradients(d).reshape(n + 1, n + 1, 2)

        g00 = g0[0:n, 0:n]; g10 = g0[1:n + 1, 0:n]
        g01 = g0[0:n, 1:n + 1]; g11 = g0[1:n + 1, 1:n + 1]
        d00 = gd[0:n, 0:n]; d10 = gd[1:n + 1, 0:n]
        d01 = gd[0:n, 1:n + 1]; d11 = gd[1:n + 1, 1:n + 1]

        da_x = g11[..., 0] - g00[..., 0] + e
        da_y = g11[..., 1] - g00[..., 1] + e
        db_x = g01[..., 0] - g10[..., 0] - e
        db_y = g01[..., 1] - g10[..., 1] + e

        dda_x = d11[..., 0] - d00[..., 0]
        dda_y = d11[..., 1] - d00[..., 1]
        ddb_x = d01[..., 0] - d10[..., 0]
        ddb_y = d01[..., 1] - d10[..., 1]

        a = 0.5 * (dda_x * ddb_y - dda_y * ddb_x)
        b = 0.5 * (dda_x * db_y - dda_y * db_x + da_x * ddb_y - da_y * ddb_x)
        return a.reshape(-1), b.reshape(-1), gd.reshape(-1, 2)

    def _solve_1d(self, xk: np.ndarray, d: np.ndarray, rk: np.ndarray, ek: float):
        """Exact quartic line search; returns (xk1, rk1, alpha, residual)."""
        a, b, gd = self._compute_1d_params(xk, d)
        ea = self.element_area
        z = np.empty(5)
        z[0] = ek * ea
        z[1] = 2.0 * float(b @ rk)
        z[2] = float(b @ b) + 2.0 * float(a @ rk)
        z[3] = 2.0 * float(a @ b)
        z[4] = float(a @ a)
        w = np.array([z[1], 2.0 * z[2], 3.0 * z[3], 4.0 * z[4]])

        # roots of the cubic de/dt = w0 + w1 t + w2 t^2 + w3 t^3
        # via the companion matrix
        C = np.zeros((3, 3))
        C[1, 0] = 1.0
        C[2, 1] = 1.0
        C[:, 2] = -w[:3] / w[3]
        roots = np.linalg.eigvals(C)

        found = False
        rmin = 0.0
        alpha = 0.0
        for root in roots:
            if abs(root.imag) == 0.0 and -10.0 <= root.real <= 10.0:
                t = float(root.real)
                r = z[0] + t * (z[1] + t * (z[2] + t * (z[3] + t * z[4])))
                if (not found) or (r < rmin):
                    found = True
                    alpha = t
                    rmin = r
        if not found:
            alpha = 0.5
            rmin = z[0] + alpha * (z[1] + alpha * (z[2] + alpha * (z[3] + alpha * z[4])))

        xk1 = xk + alpha * d
        self._g0 = self._g0 + alpha * gd      # gradients of the new xk
        rk1 = a * (alpha * alpha) + b * alpha + rk
        return xk1, rk1, alpha, rmin / ea

    def _compute_beta(self, xk, rkm1, rk, d_hat, alpha):
        eps = alpha / 2.0
        rk_eps, _ = self._compute_residual(xk - eps * d_hat)
        Jd = rk - rkm1
        denom = float(Jd @ Jd) * eps
        if denom == 0.0:
            return 0.0
        beta = float(Jd @ (rk_eps - rk)) / denom * alpha
        return max(-1.0, beta)

    # ------------------------------------------------------------------ #
    # solve
    # ------------------------------------------------------------------ #
    def solve(self, density_matrix: np.ndarray, max_iter: int = 1000,
              threshold: float = 1e-7, max_ratio: float = np.inf,
              beta_mode: str = "cj", callback=None,
              line_callback=None, line_substeps: int = 0):
        """Solve the OT problem for an ``n x n`` density matrix.

        ``density_matrix`` is flattened in *column-major* order to reproduce
        the Eigen ``vec()`` call of the original code.

        ``callback(iteration, psi, residual)``, if given, is invoked once with
        the initial state (iteration 0) and after every solver iteration.

        ``line_callback(iteration, frac, psi)``, if given together with
        ``line_substeps > 0``, is additionally invoked ``line_substeps`` times
        *within* each iteration's exact line search, at potential
        ``psi = xk_old + frac * alpha * d`` (``frac`` in (0, 1]); this exposes
        the fine-grained deformation inside a single iteration.

        Returns a :class:`TransportMap`.
        """
        n = self.n
        density = self._adjust_density(density_matrix.flatten(order="F"), max_ratio)
        self.density = density

        pb = n * n
        xk = np.zeros(pb)
        rkm1 = np.zeros(pb)
        rk = np.zeros(pb)
        rkp1 = np.zeros(pb)
        d = np.zeros(pb)

        rkp1, residual = self._compute_residual(xk)
        if self.verbose >= 1:
            print(f"  initial L2={residual:.6e}")
        if callback is not None:
            callback(0, xk.copy(), float(residual))

        want_line = line_callback is not None and line_substeps > 0
        alpha = 0.0
        it = 0
        tiny = 2 * np.finfo(float).tiny
        while it < max_iter and residual > threshold:
            rkm1, rk, rkp1 = rk, rkp1, rkm1      # swap roles (C++ semantics)

            d_hat = self._factor.solve(rk)
            d_hat = d_hat - d_hat.mean()          # orthogonal to constant vector
            if float(np.linalg.norm(d_hat)) <= tiny:
                break

            if it < 1 or beta_mode == "0":
                d = d_hat
            else:
                beta = self._compute_beta(xk, rkm1, rk, d_hat, alpha)
                d = d_hat + beta * d

            alpha = 0.0
            xk_old = xk.copy() if want_line else xk
            xk, rkp1, alpha, residual = self._solve_1d(xk, d, rk, residual)
            it += 1
            if callback is not None:
                callback(it, xk.copy(), float(residual))
            if want_line and alpha != 0.0:
                for s in range(1, line_substeps + 1):
                    frac = s / line_substeps
                    line_callback(it, frac, xk_old + (frac * alpha) * d)

        # forward mesh = origin grid + gradient of the potential
        g = self.compute_vertex_gradients(xk)
        origin = self._origin_points()
        fwd = origin + g

        if self.verbose >= 1:
            print(f"  solved in {it} iterations, L2={residual:.6e}")
        return TransportMap(origin, fwd, density, n)

    def _origin_points(self) -> np.ndarray:
        n = self.n
        pts = np.zeros(((n + 1) * (n + 1), 2))
        idx = np.arange((n + 1) * (n + 1))
        i = idx // (n + 1)   # x-index
        j = idx % (n + 1)    # y-index
        pts[:, 0] = i / n
        pts[:, 1] = j / n
        return pts


class TransportMap:
    """A transport map T defined by an origin grid and a forward grid.

    ``fwd = origin + grad(psi)``.  ``inv(p)`` evaluates the inverse map by
    locating the forward triangle containing ``p`` (via a Delaunay
    triangulation of the forward grid) and transferring its barycentric
    coordinates back to the origin triangle.  This is the piecewise-linear
    equivalent of the C++ ``BVH2D`` bilinear lookup; for a smooth map the two
    differ by O(1/n^2), which is negligible here.
    """

    def __init__(self, origin: np.ndarray, fwd: np.ndarray, density: np.ndarray, n: int):
        self.origin = origin
        self.fwd = fwd
        self.density = density
        self.n = n
        self._delaunay = None

    def _ensure_delaunay(self):
        if self._delaunay is None:
            self._delaunay = Delaunay(self.fwd)
        return self._delaunay

    @staticmethod
    def _barycentric(tri_pts: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Barycentric coordinates of ``q`` in triangles ``tri_pts`` (K,3,2)."""
        a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
        v0 = b - a
        v1 = c - a
        v2 = q - a
        d00 = (v0 * v0).sum(-1)
        d01 = (v0 * v1).sum(-1)
        d11 = (v1 * v1).sum(-1)
        d20 = (v2 * v0).sum(-1)
        d21 = (v2 * v1).sum(-1)
        denom = d00 * d11 - d01 * d01
        w1 = (d11 * d20 - d01 * d21) / denom
        w2 = (d00 * d21 - d01 * d20) / denom
        w0 = 1.0 - w1 - w2
        return np.stack([w0, w1, w2], axis=-1)

    def inv(self, points: np.ndarray) -> np.ndarray:
        """Inverse map for a set of (M, 2) points in [0,1]^2."""
        pts = np.clip(np.asarray(points, float).reshape(-1, 2), 0.0, 1.0)
        M = pts.shape[0]
        tri = self._ensure_delaunay().find_simplex(pts)
        # points exactly on the boundary can fall outside the convex hull due
        # to floating point; nudge them inward and retry once.
        bad = tri < 0
        if bad.any():
            tri[bad] = self._ensure_delaunay().find_simplex(
                np.clip(pts[bad], 1e-12, 1.0 - 1e-12))
        ok = tri >= 0
        res = np.full((M, 2), np.nan)
        idx = np.where(ok)[0]
        if idx.size:
            simplex = self._ensure_delaunay().simplices[tri[idx]]   # (K,3)
            b = self._barycentric(self.fwd[simplex], pts[idx])       # (K,3)
            res[idx] = np.einsum("kij,ki->kj", self.origin[simplex], b)
        return res


def apply_inverse_map(tmap: TransportMap, points: np.ndarray,
                      verbose: int = 0) -> np.ndarray:
    """Map points through T^{-1}, keeping points that are not invertible."""
    new_points = tmap.inv(points)
    ok = ~np.isnan(new_points).any(axis=1)
    out = points.copy()
    out[ok] = new_points[ok]
    return out
