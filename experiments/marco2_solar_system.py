"""MILESTONE 2 -- real Solar System (Sun + 8 planets) from JPL Horizons.

Loads the Sun and the eight planets at epoch J2000 (cached from JPL Horizons,
with an offline approximate fallback), integrates them with the symplectic
leapfrog integrator, and validates the *real* system:

  * total energy drift bounded (symplectic, no secular growth),
  * total angular momentum conserved to ~machine precision,
  * center of mass / linear momentum without drift,
  * measured orbital periods of the inner planets vs. the real values
    (Mercury 0.2408, Venus 0.6152, Earth 1.0, Mars 1.8808 years).

The full trajectory history is saved to a `.npz` for the (later) Pygame
renderer to consume.

Run from the repo root:
    python -m experiments.marco2_solar_system
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import load_solar_system
from src.integrators import Leapfrog
from src.simulation import simulate
from src.units import G

# Real sidereal orbital periods [years], for validation of the inner planets.
REAL_PERIODS = {
    "Mercury": 0.2408,
    "Venus":   0.6152,
    "Earth":   1.0000,
    "Mars":    1.8808,
}


def measure_period(times, positions, body_idx, sun_idx=0):
    """Measure the orbital period of one body from its orbit around the Sun.

    We track the angle theta(t) of the body's position relative to the Sun and
    detect each full 2*pi revolution by unwrapping the angle and finding the
    times where it has advanced by k*2*pi. The period is the slope of (advanced
    angle) vs. time, i.e. 2*pi / mean_angular_rate, which is robust to the
    sampling cadence and to mild eccentricity.

    Returns the period in years (np.nan if fewer than ~one revolution sampled).
    """
    rel = positions[:, body_idx, :] - positions[:, sun_idx, :]
    theta = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    total_angle = theta[-1] - theta[0]
    if abs(total_angle) < 2 * np.pi:
        return np.nan  # less than one full revolution observed
    elapsed = times[-1] - times[0]
    mean_rate = total_angle / elapsed          # rad/year
    return 2 * np.pi / abs(mean_rate)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 72)
    print("MILESTONE 2: real Solar System (Sun + 8 planets), leapfrog")
    print("=" * 72)

    state, meta = load_solar_system(verbose=True)
    names = meta["names"]
    print(f"source            = {meta['source']}  "
          f"(approximate={meta['approximate']}, epoch={meta['epoch']})")

    # Mercury's ~0.24 yr orbit and high speed at perihelion set the time step.
    # dt = 1e-3 yr gives ~240 steps per Mercury orbit -> leapfrog stays accurate.
    dt = 1e-3        # years
    years = 100.0    # long enough for many inner-planet orbits
    n_steps = int(round(years / dt))
    softening = 0.0  # exact Newtonian gravity for the real system

    # Thin the recorded history so the .npz stays modest (every ~0.05 yr).
    record_every = 50

    print(f"G                 = {G:.10f}")
    print(f"dt                = {dt} year   ({n_steps} steps, {years} years)")
    print(f"record_every      = {record_every}  "
          f"(~{record_every*dt:.3f} yr cadence)")
    print()

    final, hist = simulate(
        state, Leapfrog(), dt, n_steps, G=G, softening=softening,
        record_positions=True, record_every=record_every,
    )

    # ---------------------------------------------------------------
    # Conservation diagnostics on the REAL system.
    # ---------------------------------------------------------------
    drift = hist.energy_drift()

    P0 = hist.momentum[0]
    P_max_dev = np.max(np.linalg.norm(hist.momentum - P0, axis=1))
    com0 = hist.com[0]
    com_max_dev = np.max(np.linalg.norm(hist.com - com0, axis=1))
    L0 = hist.angular_momentum[0]
    L_rel_dev = np.max(
        np.linalg.norm(hist.angular_momentum - L0, axis=1) / np.linalg.norm(L0)
    )

    print("CONSERVATION (real Solar System)")
    print("-" * 72)
    print(f"Total energy max |dE/E|          : {np.max(drift):.3e}")
    print(f"Total energy final |dE/E|        : {drift[-1]:.3e}")
    # No secular growth check (bounded oscillation).
    tail = np.mean(drift[int(0.8 * len(drift)):])
    head = np.mean(drift[1:int(0.2 * len(drift)) + 1])
    print(f"  drift head(20%)={head:.3e}  tail(20%)={tail:.3e}  "
          f"(bounded => symplectic)")
    print(f"Linear momentum max |P - P0|     : {P_max_dev:.3e}")
    print(f"Center of mass max |R - R0|      : {com_max_dev:.3e}")
    print(f"Angular momentum max rel. dev.   : {L_rel_dev:.3e}")
    print()

    # ---------------------------------------------------------------
    # Orbital periods of the inner planets vs. reality.
    # ---------------------------------------------------------------
    print("ORBITAL PERIODS (inner planets)")
    print("-" * 72)
    print(f"{'planet':8s} {'measured':>10s} {'real':>10s} {'err %':>8s}")
    period_errors = {}
    for name in ("Mercury", "Venus", "Earth", "Mars"):
        idx = names.index(name)
        T = measure_period(hist.times, hist.positions, idx)
        real = REAL_PERIODS[name]
        err = abs(T - real) / real * 100.0
        period_errors[name] = err
        print(f"{name:8s} {T:10.5f} {real:10.5f} {err:8.3f}")
    print()

    # ---------------------------------------------------------------
    # Save trajectory history for the Pygame renderer (later milestone).
    # ---------------------------------------------------------------
    os.makedirs(os.path.join(out_dir, "..", "data", "cache"), exist_ok=True)
    traj_path = os.path.abspath(
        os.path.join(out_dir, "..", "data", "cache", "marco2_trajectory.npz")
    )
    np.savez(
        traj_path,
        times=hist.times,
        positions=hist.positions,   # [T, N, 3]
        mass=final.mass,
        names=np.array(names),
        energy=hist.energy,
        dt=dt,
    )
    print(f"Saved trajectory history: {traj_path} "
          f"(positions shape {hist.positions.shape})")

    # ---------------------------------------------------------------
    # Plot: inner-planet orbits (top view) + energy drift.
    # ---------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
    for i, name in enumerate(names):
        rel = hist.positions[:, i, :] - hist.positions[:, 0, :]
        ax1.plot(rel[:, 0], rel[:, 1], lw=0.6, color=colors[i], label=name)
    ax1.scatter([0], [0], c="orange", s=80, zorder=5, label="Sun")
    ax1.set_aspect("equal")
    ax1.set_xlim(-6, 6)
    ax1.set_ylim(-6, 6)
    ax1.set_title("Solar System orbits (inner region, Sun-centered)")
    ax1.set_xlabel("x [AU]")
    ax1.set_ylabel("y [AU]")
    ax1.legend(fontsize=7, loc="upper right", ncol=2)
    ax1.grid(alpha=0.3)

    ax2.plot(hist.times, np.maximum(drift, 1e-16), lw=0.8)
    ax2.set_yscale("log")
    ax2.set_title("Total energy drift |dE/E| (leapfrog, real system)")
    ax2.set_xlabel("time [year]")
    ax2.set_ylabel("|E(t) - E(0)| / |E(0)|")
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    png_path = os.path.join(out_dir, "marco2_solar_system.png")
    fig.savefig(png_path, dpi=130)
    print(f"Saved plot: {png_path}")

    # ---------------------------------------------------------------
    # VALIDATION ASSERTS.
    # ---------------------------------------------------------------
    assert np.max(drift) < 1e-3, f"energy drift too large: {np.max(drift)}"
    assert tail < 5 * (head + 1e-15), "energy drift shows secular growth"
    assert L_rel_dev < 1e-10, f"angular momentum not conserved: {L_rel_dev}"
    assert com_max_dev < 1e-9, f"center of mass drifted: {com_max_dev}"
    # Inner-planet periods within tolerance. The fallback path is approximate,
    # so allow a looser bound there; Horizons should be within ~1%.
    tol = 5.0 if meta["approximate"] else 1.5
    for name, err in period_errors.items():
        assert err < tol, f"{name} period error {err:.2f}% exceeds {tol}%"

    print()
    print("ALL VALIDATION ASSERTS PASSED.")


if __name__ == "__main__":
    main()
