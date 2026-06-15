"""Run the space-grade 2D Pygame visualization of the Solar System.

The renderer is 100% decoupled from the physics: every position it draws comes
from the existing engine (live integration via src.integrators / src.forces, or
a precomputed trajectory .npz). This script just wires a source to the window.

Examples
--------
  # interactive, live integration (default: leapfrog, inner-planet view)
  python -m experiments.visualize

  # replay the precomputed Milestone-2 trajectory
  python -m experiments.visualize --mode replay

  # live with a different starting integrator and the full-system framing
  python -m experiments.visualize --integrator rk4 --view full

  # HEADLESS: no display; render frames offscreen and save a PNG (+ GIF)
  python -m experiments.visualize --headless --frames 600 \
      --screenshot assets/screenshot.png --gif assets/orbits.gif

Controls (interactive)
----------------------
  SPACE  pause/resume        + / -  faster / slower time
  I      cycle integrator    V      toggle inner / full view
  T      toggle trails       L      toggle labels
  C      clear trails        R      reset simulation
  scroll zoom    drag        pan
  H      controls overlay    ESC/Q  quit
"""

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_CACHE = os.path.join(
    _REPO_ROOT, "data", "cache", "marco2_trajectory.npz"
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="N-body Solar System visualization")
    p.add_argument("--mode", choices=["live", "replay"], default="live",
                   help="live = integrate in real time; replay = play .npz")
    p.add_argument("--cache", default=DEFAULT_CACHE,
                   help="trajectory .npz for replay mode")
    p.add_argument("--integrator", default="leapfrog",
                   choices=["euler", "semi_implicit_euler", "leapfrog", "rk4"],
                   help="starting integrator for live mode")
    p.add_argument("--dt", type=float, default=1e-3, help="live time step (yr)")
    p.add_argument("--view", choices=["inner", "full"], default="inner",
                   help="initial framing")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--allow-network", action="store_true",
                   help="let the data loader query JPL Horizons (live mode)")
    # headless capture
    p.add_argument("--headless", action="store_true",
                   help="no display; render offscreen and save image(s)")
    p.add_argument("--frames", type=int, default=600,
                   help="frames to render in headless mode")
    p.add_argument("--substeps", type=int, default=20,
                   help="engine steps per frame in headless mode")
    p.add_argument("--screenshot", default=os.path.join(_REPO_ROOT, "assets",
                   "screenshot.png"), help="PNG output path (headless)")
    p.add_argument("--gif", default=None, help="optional GIF output path")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    try:
        import pygame  # noqa: F401
    except ImportError:
        print("ERROR: pygame is not installed. Install it with:\n"
              "    pip install pygame\n"
              "(it is listed in requirements.txt).", file=sys.stderr)
        return 2

    from src.render import Visualization, make_source

    source = make_source(
        args.mode, npz_path=args.cache, dt=args.dt,
        integrator=args.integrator, allow_network=args.allow_network,
    )
    print(f"[visualize] source = {source.kind}  "
          f"bodies = {len(source.names)}  "
          f"integrator = {getattr(source, 'integrator_name', 'n/a')}")

    viz = Visualization(
        source, width=args.width, height=args.height,
        headless=args.headless, start_view=args.view,
    )

    if args.headless:
        png, gif = viz.capture(
            n_frames=args.frames, substeps=args.substeps,
            out_png=args.screenshot, gif_path=args.gif, warmup=30,
        )
        print(f"[visualize] headless render complete.")
        if png:
            print(f"[visualize] screenshot: {os.path.abspath(png)}")
        if gif:
            print(f"[visualize] gif:        {os.path.abspath(gif)}")
    else:
        viz.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
