"""MILESTONE 1 -- Sun-Earth two-body integration with leapfrog.

Builds the Sun-Earth system in AU/year/M_sun units, integrates for several
years with the symplectic leapfrog integrator, and validates:

  * orbital period ~ 1.0 year (1% tolerance),
  * leapfrog energy drift bounded and non-secular over many orbits,
  * total linear momentum and center of mass constant (machine precision),
  * total angular momentum conserved,
  * (contrast) explicit Euler energy grows monotonically -- confirms the
    symplectic vs non-symplectic distinction is real.

Run from the repo root:
    python -m experiments.marco1_two_body
or:
    python experiments/marco1_two_body.py
"""

import os
import sys

import numpy as np

# Allow running as a plain script (python experiments/marco1_two_body.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")  # headless backend; we only save PNGs
import matplotlib.pyplot as plt

from src.initial_conditions import sun_earth
from src.integrators import ExplicitEuler, Leapfrog
from src.simulation import simulate
from src.units import G


def measure_period(times, positions, body=1, ref_body=0):
    """Measure the orbital period from the relative orbit of `body`.

    Detects when the body crosses back through its starting angular position by
    looking at the angle of the separation vector and finding when it returns to
    its initial value after one full revolution. We use the y-component sign
    change (ascending node through +x axis) refined by linear interpolation.
    """
    rel = positions[:, body, :] - positions[:, ref_body, :]
    x = rel[:, 0]
    y = rel[:, 1]

    # Starting angle ~ 0 (body on +x axis). One period = angle returns to 0
    # going the same direction. Detect upward zero-crossings of y with x > 0.
    crossings = []
    for k in range(1, len(y)):
        if y[k - 1] < 0.0 <= y[k] and x[k] > 0.0:
            # Linear interpolation for the crossing time of y = 0.
            frac = -y[k - 1] / (y[k] - y[k - 1])
            t_cross = times[k - 1] + frac * (times[k] - times[k - 1])
            crossings.append(t_cross)
    if len(crossings) < 1:
        return np.nan
    # First full return to the +x axis going upward == one period (since we
    # start at angle 0). Period = first crossing time.
    return crossings[0]


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # --- Initial conditions: circular Sun-Earth orbit, CoM at rest. ---
    state = sun_earth(r=1.0, eccentric_factor=1.0, balance_momentum=True)

    dt = 1e-3        # years
    years = 10.0
    n_steps = int(round(years / dt))
    softening = 0.0  # Milestone 1 uses exact Newtonian gravity

    print("=" * 70)
    print("MILESTONE 1: Sun-Earth two-body, leapfrog integration")
    print("=" * 70)
    print(f"G                 = {G:.10f}  (= 4*pi^2)")
    print(f"dt                = {dt} year")
    print(f"duration          = {years} years  ({n_steps} steps)")
    print(f"initial CoM       = {np.sum(state.mass[:,None]*state.pos,axis=0)/state.mass.sum()}")
    print(f"initial P (total) = {np.sum(state.mass[:,None]*state.vel,axis=0)}")
    print()

    # --- Leapfrog run (the recommended, symplectic integrator). ---
    _, hist_lf = simulate(
        state, Leapfrog(), dt, n_steps, G=G, softening=softening,
        record_positions=True, record_every=1,
    )

    # --- Explicit Euler run (negative control, same IC/dt). ---
    _, hist_eu = simulate(
        state, ExplicitEuler(), dt, n_steps, G=G, softening=softening,
        record_positions=False, record_every=10,
    )

    # ---------------------------------------------------------------
    # Diagnostics
    # ---------------------------------------------------------------
    period = measure_period(hist_lf.times, hist_lf.positions)
    drift_lf = hist_lf.energy_drift()
    drift_eu = hist_eu.energy_drift()

    P0 = hist_lf.momentum[0]
    P_max_dev = np.max(np.linalg.norm(hist_lf.momentum - P0, axis=1))
    com0 = hist_lf.com[0]
    com_max_dev = np.max(np.linalg.norm(hist_lf.com - com0, axis=1))
    L0 = hist_lf.angular_momentum[0]
    L_rel_dev = np.max(np.linalg.norm(hist_lf.angular_momentum - L0, axis=1)
                       / np.linalg.norm(L0))

    print("RESULTS")
    print("-" * 70)
    print(f"Measured orbital period          : {period:.6f} year "
          f"(target 1.0, err {abs(period-1.0)*100:.3f}%)")
    print(f"Leapfrog max relative |dE/E|     : {np.max(drift_lf):.3e}")
    print(f"Leapfrog final relative |dE/E|   : {drift_lf[-1]:.3e}")
    print(f"  (bounded & oscillatory => symplectic, no secular growth)")
    print(f"Euler    max relative |dE/E|     : {np.max(drift_eu):.3e}")
    print(f"Euler    final relative |dE/E|   : {drift_eu[-1]:.3e}")
    print(f"  (grows monotonically => NON-symplectic, as expected)")
    print(f"Linear momentum max |P - P0|     : {P_max_dev:.3e}  (~machine eps)")
    print(f"Center of mass max |R - R0|      : {com_max_dev:.3e}  (~machine eps)")
    print(f"Angular momentum max rel. dev.   : {L_rel_dev:.3e}  (~machine eps)")
    print()

    # --- Confirm Euler energy is monotonic (secular) over the run. ---
    # Energy of a bound orbit is negative; explicit Euler injects energy,
    # so E increases monotonically (toward 0 / unbound). Check the signed
    # relative change is monotonically increasing.
    rel_signed_eu = (hist_eu.energy - hist_eu.energy[0]) / np.abs(hist_eu.energy[0])
    euler_monotonic = np.all(np.diff(rel_signed_eu) >= -1e-12)
    print(f"Euler signed dE/E monotonic increasing: {euler_monotonic} "
          f"(final {rel_signed_eu[-1]:+.3e})")
    print()

    # ---------------------------------------------------------------
    # Plot: E(t) for leapfrog (flat) vs Euler (drifting).
    # ---------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(hist_lf.times, hist_lf.energy, lw=0.8)
    ax1.set_title("Leapfrog: total energy E(t)")
    ax1.set_xlabel("time [year]")
    ax1.set_ylabel("E [M_sun * AU^2 / year^2]")
    ax1.grid(alpha=0.3)
    # Zoom y to show it is essentially flat (annotate the tiny scale).
    E0 = hist_lf.energy[0]
    span = np.max(np.abs(hist_lf.energy - E0))
    ax1.set_ylim(E0 - 5 * span - 1e-12, E0 + 5 * span + 1e-12)

    ax2.plot(hist_lf.times, drift_lf, label="leapfrog", lw=0.8)
    ax2.plot(hist_eu.times, drift_eu, label="explicit Euler", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_title("Relative energy drift |dE/E|")
    ax2.set_xlabel("time [year]")
    ax2.set_ylabel("|E(t) - E(0)| / |E(0)|")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    png_path = os.path.join(out_dir, "energia_marco1.png")
    fig.savefig(png_path, dpi=120)
    print(f"Saved plot: {png_path}")

    # ---------------------------------------------------------------
    # VALIDATION ASSERTS -- a milestone is not done until these pass.
    # ---------------------------------------------------------------
    assert abs(period - 1.0) < 0.01, f"period {period} off by >1%"
    assert np.max(drift_lf) < 1e-4, f"leapfrog drift too large: {np.max(drift_lf)}"
    # No secular growth: the last 20% of the run should not be systematically
    # larger than the first 20% (bounded oscillation).
    tail = np.mean(drift_lf[int(0.8 * len(drift_lf)):])
    head = np.mean(drift_lf[1:int(0.2 * len(drift_lf)) + 1])
    assert tail < 5 * (head + 1e-15), "leapfrog drift shows secular growth"
    assert P_max_dev < 1e-12, f"linear momentum not conserved: {P_max_dev}"
    assert com_max_dev < 1e-12, f"center of mass moved: {com_max_dev}"
    assert L_rel_dev < 1e-12, f"angular momentum not conserved: {L_rel_dev}"
    assert np.max(drift_eu) > 10 * np.max(drift_lf), \
        "explicit Euler should drift much more than leapfrog"

    print()
    print("ALL VALIDATION ASSERTS PASSED.")


if __name__ == "__main__":
    main()
