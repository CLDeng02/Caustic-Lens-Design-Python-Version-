"""Pure-Python reimplementation of the fast caustic design algorithm."""

from .otmap import OTMapSolver, TransportMap, apply_inverse_map
from .mesh import Mesh
from .caustic_design import (
    run_caustic, load_density, fresnel_mapping, NormalIntegration,
    rotate90_cw_flip_x, scale_and_translate, scale_and_translate_points,
)

__all__ = [
    "OTMapSolver", "TransportMap", "apply_inverse_map",
    "Mesh", "NormalIntegration",
    "run_caustic", "load_density", "fresnel_mapping",
    "rotate90_cw_flip_x", "scale_and_translate", "scale_and_translate_points",
]
