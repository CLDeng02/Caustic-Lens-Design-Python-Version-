"""
Triangular mesh for the caustic surface + OBJ export.

Pure-Python port of ``apps/normal_integration/mesh.cpp`` from the
``fast_caustic_design`` project.
"""

from __future__ import annotations

import numpy as np


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def _polygon_area_vec(pts):
    if len(pts) < 3:
        return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i][0], pts[i][1]
        x2, y2 = pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1]
        a += x1 * y2 - x2 * y1
    return 0.5 * a


class Mesh:
    """Structured triangular mesh of ``res_x x res_y`` vertices."""

    def __init__(self, width: float, height: float, res_x: int, res_y: int):
        self.width = width
        self.height = height
        self.res_x = res_x
        self.res_y = res_y
        self.points = []       # list of [x, y, z]
        self.triangles = []    # list of (a, b, c)
        self._generate_structured_mesh(res_x, res_y, width, height)
        self.points = np.asarray(self.points, dtype=np.float64)
        self.build_vertex_to_triangles()

        # cached per-vertex connectivity (filled lazily)
        self.neighbors = [None] * len(self.points)
        self.neighbor_map = [None] * len(self.points)
        self.laplacians = [None] * len(self.points)

    # ------------------------------------------------------------------ #
    def _generate_structured_mesh(self, nx, ny, width, height):
        print(f"{nx}, {ny}, {width}, {height}")
        for i in range(ny):
            for j in range(nx):
                x = j * width / (nx - 1)
                y = i * height / (ny - 1)
                self.points.append([x, y, 0.0])
        for i in range(ny - 1):
            for j in range(nx - 1):
                idx = i * nx + j
                self.triangles.append((idx, idx + 1, idx + nx))
                self.triangles.append((idx + nx, idx + 1, idx + nx + 1))

    def build_vertex_to_triangles(self):
        self.vertex_to_triangles = [[] for _ in self.points]
        for t, tri in enumerate(self.triangles):
            for v in tri:
                self.vertex_to_triangles[v].append(t)

    # ------------------------------------------------------------------ #
    def find_vertex_connectivity(self, v):
        """Return (neighbor_list, neighbor_map) for vertex ``v``.

        ``neighbor_list`` is the set of ring neighbours (deterministic order).
        ``neighbor_map`` is a flat list of pairs of *indices into
        neighbor_list*; each pair is the other two vertices of one incident
        triangle, oriented so the triangle area is positive.
        """
        nb = sorted({w for t in self.vertex_to_triangles[v] for w in self.triangles[t] if w != v})
        index = {w: k for k, w in enumerate(nb)}
        nmap = []
        for t in self.vertex_to_triangles[v]:
            tri = self.triangles[t]
            others = [w for w in tri if w != v]
            if len(others) != 2:
                continue
            a, b = others
            area = _polygon_area_vec([self.points[v], self.points[a], self.points[b]])
            if area < 0.0:
                a, b = b, a
            nmap += [index[a], index[b]]
        return nb, nmap

    def get_neighbors(self, v):
        if self.neighbors[v] is None:
            self.neighbors[v], self.neighbor_map[v] = self.find_vertex_connectivity(v)
        return self.neighbors[v], self.neighbor_map[v]

    # ------------------------------------------------------------------ #
    def is_border(self, v):
        x = v % self.res_x
        y = v // self.res_x
        return x == 0 or y == 0 or x == self.res_x - 1 or y == self.res_y - 1

    def _compute_laplacian(self, v):
        """Cotangent Laplacian weights aligned with ``neighbors[v]`` order."""
        nb, _ = self.get_neighbors(v)
        lap = np.zeros(len(nb))
        for j_index, j in enumerate(nb):
            shared = [t for t in self.vertex_to_triangles[v] if j in self.triangles[t]]
            if len(shared) == 2:
                ks = []
                for t in shared:
                    for w in self.triangles[t]:
                        if w != v and w != j:
                            ks.append(w)
                            break
                k1, k2 = ks[0], ks[1]
                lap[j_index] += 0.5 * self._cot(k1, j, v) + 0.5 * self._cot(k2, j, v)
            elif len(shared) == 1:
                t = shared[0]
                k = next(w for w in self.triangles[t] if w != v and w != j)
                lap[j_index] += self._cot(k, j, v)
            else:
                raise RuntimeError("disconnected vertex in mesh")
        return lap

    def _cot(self, k, j, i):
        a = np.asarray(self.points[k]) - np.asarray(self.points[j])
        b = np.asarray(self.points[k]) - np.asarray(self.points[i])
        cross_mag = float(np.linalg.norm(_cross(a, b)))
        if cross_mag < 1e-12:
            cross_mag = 1e-12
        return float(np.dot(a, b)) / cross_mag

    def calculate_vertex_laplacians(self):
        for i in range(len(self.points)):
            self.laplacians[i] = self._compute_laplacian(i)

    # ------------------------------------------------------------------ #
    def save_solid_obj(self, thickness: float, filename: str):
        pts = np.asarray(self.points, dtype=float)
        n = len(pts)
        min_h = 0.0
        for p in pts:
            if min_h > p[2]:
                min_h = p[2]

        with open(filename, "w") as f:
            f.write("# Generated by the software algorithm written by Dylan Missuwe\n")
            f.write('# The algorithm used to create the lens is based on the paper '
                    '"Poisson-Based Continuous Surface Generation for Goal-Based Caustics" '
                    "by Yue et al (2014)\n")
            # top (curved) surface
            for p in pts:
                f.write(f"v {self.width - p[0]} {self.height - p[1]} {-p[2]}\n")
            # flat bottom surface
            for p in pts:
                f.write(f"v {self.width - p[0]} {self.height - p[1]} {-thickness - min_h}\n")
            # top triangles
            for tri in self.triangles:
                f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
            # bottom triangles (reversed winding)
            for tri in self.triangles:
                f.write(f"f {tri[0]+n+1} {tri[2]+n+1} {tri[1]+n+1}\n")
            # side walls
            perimeter = self._perimeter_vertices(self.res_x, self.res_y)
            m = len(perimeter)
            for i in range(m):
                top = perimeter[i]
                bot = perimeter[i] + n
                nxt_top = perimeter[(i + 1) % m]
                nxt_bot = perimeter[(i + 1) % m] + n
                f.write(f"f {top+1} {bot+1} {nxt_bot+1}\n")
                f.write(f"f {top+1} {nxt_bot+1} {nxt_top+1}\n")

    @staticmethod
    def _perimeter_vertices(nx, ny):
        p = []
        p += list(range(nx))                              # top row
        p += list(range(nx - 1, nx * ny, nx))             # right column
        p += list(range(nx * ny - 1, nx * (ny - 1) - 1, -1))  # bottom row
        p += list(range(nx * (ny - 2), nx - 1, -nx))      # left column
        return p
