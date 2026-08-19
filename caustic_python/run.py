"""
Command-line runner for the Python caustic design port.

Example
-------
    python run.py --in_trg ../data/ring.png --res 128 --ot_res 256 \
        --focal_l 1.5 --thickness 0.2 --output ring_caustic.obj
"""

import argparse

from caustic_design import run_caustic


def main():
    p = argparse.ArgumentParser(description="Caustic lens design (Python port)")
    p.add_argument("--in_trg", required=True, help="target square image")
    p.add_argument("--res", type=int, default=128, help="lens mesh resolution")
    p.add_argument("--ot_res", type=int, default=256, help="OT grid resolution")
    p.add_argument("--focal_l", type=float, default=1.5)
    p.add_argument("--thickness", type=float, default=0.2)
    p.add_argument("--mesh_width", type=float, default=1.0)
    p.add_argument("--refractive_index", type=float, default=1.55)
    p.add_argument("--outer_iterations", type=int, default=10)
    p.add_argument("--output", default="ring_caustic.obj")
    p.add_argument("-v", "--verbose", type=int, default=1)
    args = p.parse_args()

    run_caustic(
        args.in_trg, res=args.res, ot_res=args.ot_res,
        focal_l=args.focal_l, thickness=args.thickness,
        mesh_width=args.mesh_width, refractive_index=args.refractive_index,
        outer_iterations=args.outer_iterations, output=args.output,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
