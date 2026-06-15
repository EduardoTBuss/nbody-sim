"""SIGNATURE EXPERIMENT -- energy drift of four integrators over many orbits.

Integrates the SAME initial state with the SAME time step using all four
schemes and plots the relative energy drift |dE/E0|(t) on a log-y axis. This is
the headline figure of the project: it makes the symplectic-vs-non-symplectic
distinction visible.

Expected behavior (and what the plot shows)
-------------------------------------------
    Explicit Euler        : 1st order, NON-symplectic. Energy grows secularly
                            and monotonically -- the orbit spirals out. Worst.
    Semi-implicit Euler   : 1st order, SYMPLECTIC. Energy error is bounded and
                            oscillatory (no secular growth), but the bound is
                            relatively large (1st order).
    Leapfrog / Verlet     : 2nd order, SYMPLECTIC. Bounded, oscillatory, and a
                            much smaller error band than semi-implicit Euler.
    RK4                   : 4th order, NON-symplectic. Tiny error at short times
                            (best initially), but a slow SECULAR drift creeps in
                            over many orbits -- eventually it loses to the
                            symplectic schemes for long integrations.

Scenario
--------
A mildly eccentric Sun-Earth orbit, integrated for hundreds of orbits. The
eccentricity makes the per-orbit energy oscillation visible and stresses the
integrators more than a perfect circle.

Run from the repo root:
    python -m experiments.energy_drift_comparison
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.initial_conditions import sun_earth
from src.integrators import get_integrator
from src.simulation import simulate
from src.units import G

# Order matters for the legend / z-order: worst (Euler) plotted last so it sits
# on top, best-known (RK4, leapfrog) underneath.
INTEGRATOR_STYLE = [
    ("rk4",                 "RK4 (4th, non-symplectic)",          "tab:green"),
    ("leapfrog",            "Leapfrog/Verlet (2nd, symplectic)",  "tab:blue"),
    ("semi_implicit_euler", "Semi-implicit Euler (1st, sympl.)",  "tab:orange"),
    ("euler",               "Explicit Euler (1st, non-sympl.)",   "tab:red"),
]


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Mildly eccentric Sun-Earth orbit (0.9 * v_circ at r=1 AU -> e ~ 0.19).
    state = sun_earth(r=1.0, eccentric_factor=0.9, balance_momentum=True)

    dt = 2e-3        # years
    years = 400.0    # hundreds of orbits to expose long-term behavior
    n_steps = int(round(years / dt))
    record_every = 100  # thin the series for plotting (~0.2 yr cadence)

    print("=" * 72)
    print("SIGNATURE EXPERIMENT: energy drift of four integrators")
    print("=" * 72)
    print(f"scenario          = eccentric Sun-Earth (e~0.19), CoM at rest")
    print(f"dt                = {dt} year")
    print(f"duration          = {years} years (~{int(years)} orbits, "
          f"{n_steps} steps)")
    print()

    results = {}
    for name, label, color in INTEGRATOR_STYLE:
        _, hist = simulate(
            state, get_integrator(name), dt, n_steps, G=G,
            record_positions=False, record_every=record_every,
        )
        drift = hist.energy_drift()
        results[name] = (hist.times, drift, label, color)

    # ---------------------------------------------------------------
    # Final-drift numbers.
    # ---------------------------------------------------------------
    print("FINAL RELATIVE ENERGY DRIFT |dE/E0|")
    print("-" * 72)
    print(f"{'integrator':24s} {'final |dE/E|':>14s} {'max |dE/E|':>14s}")
    for name, _, _ in INTEGRATOR_STYLE:
        _, drift, _, _ = results[name]
        print(f"{name:24s} {drift[-1]:14.3e} {np.max(drift):14.3e}")
    print()

    # ---------------------------------------------------------------
    # The signature plot.
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, label, color in INTEGRATOR_STYLE:
        times, drift, label, color = results[name]
        # Clamp zeros for the log axis (early steps can be exactly 0).
        ax.plot(times, np.maximum(drift, 1e-17), lw=1.1, color=color,
                label=label)

    ax.set_yscale("log")
    ax.set_xlabel("time [years]", fontsize=12)
    ax.set_ylabel(r"relative energy drift  $|\,\Delta E / E_0\,|$",
                  fontsize=12)
    ax.set_title("Energy conservation by integrator -- eccentric Sun-Earth orbit\n"
                 f"(same IC, dt = {dt} yr, {int(years)} orbits)",
                 fontsize=13)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.95)

    # Annotation pointing out the qualitative story.
    ax.text(
        0.02, 0.97,
        "Explicit Euler: secular growth (spirals out)\n"
        "Symplectic (semi-impl. Euler, Leapfrog): bounded\n"
        "RK4: tiny short-term error, slow secular drift",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9),
    )

    fig.tight_layout()
    png_path = os.path.join(out_dir, "energy_drift_comparison.png")
    fig.savefig(png_path, dpi=150)
    print(f"Saved signature plot: {png_path}")

    # ---------------------------------------------------------------
    # VALIDATION: the qualitative ordering must hold.
    # ---------------------------------------------------------------
    final = {name: results[name][1][-1] for name, _, _ in INTEGRATOR_STYLE}
    maxd = {name: np.max(results[name][1]) for name, _, _ in INTEGRATOR_STYLE}

    # Explicit Euler must be the worst (largest final drift) and must grow
    # secularly: its drift is essentially monotonic.
    assert final["euler"] == max(final.values()), \
        "explicit Euler should have the largest final drift"
    drift_eu = results["euler"][1]
    # Secular growth: Euler's drift grows monotonically (non-decreasing) and
    # reaches O(1) -- a full loss of energy conservation. It saturates near 1
    # before the run ends, so we don't demand a fixed growth ratio; instead we
    # check (a) it ends at order unity and (b) it never systematically recovers.
    assert drift_eu[-1] > 0.1, \
        f"explicit Euler should reach O(0.1-1) drift, got {drift_eu[-1]:.2e}"
    # Allow tiny per-orbit oscillation but require overall monotone growth: the
    # running maximum must equal the value almost everywhere.
    running_max = np.maximum.accumulate(drift_eu)
    monotone_frac = np.mean(drift_eu >= 0.999 * running_max)
    assert monotone_frac > 0.95, \
        f"explicit Euler drift not monotonically growing (secular): {monotone_frac:.2f}"

    # Symplectic schemes must stay bounded: tail ~ head (no secular growth).
    for name in ("semi_implicit_euler", "leapfrog"):
        d = results[name][1]
        head = np.mean(d[1:len(d) // 5 + 1])
        tail = np.mean(d[int(0.8 * len(d)):])
        assert tail < 5 * (head + 1e-15), \
            f"{name} should be bounded, but tail/head = {tail/(head+1e-30):.1f}"

    # Leapfrog must beat semi-implicit Euler (higher order, smaller band).
    assert maxd["leapfrog"] < maxd["semi_implicit_euler"], \
        "leapfrog (2nd order) should have a smaller error band than semi-impl. Euler"

    print()
    print("ALL VALIDATION ASSERTS PASSED.")


if __name__ == "__main__":
    main()
