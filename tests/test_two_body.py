"""Two-body Sun-Earth orbit: period and the symplectic-vs-explicit contrast.

These tests pin down the headline physics result of Milestone 1:
  * a circular Sun-Earth orbit has period ~1 year (Kepler / definition of the
    unit system), recovered by the integrator to ~1%;
  * the qualitative difference between a symplectic integrator (leapfrog, energy
    bounded) and an explicit non-symplectic one (forward Euler, energy grows
    monotonically and unboundedly).
"""

import numpy as np

from src.initial_conditions import sun_earth
from src.integrators import get_integrator
from src.simulation import simulate
from src.units import G


def _measure_period(positions, times, body=1):
    """Orbital period from the unwrapped polar angle of `body` about the origin.

    The Earth (body 1) starts on +x moving +y; we track its angle theta(t) and
    find when it has advanced by exactly 2*pi (one full revolution), linearly
    interpolating between recorded samples for sub-step accuracy.
    """
    r = positions[:, body, :]
    ang = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
    target = ang[0] + 2 * np.pi
    idx = np.searchsorted(ang, target)
    frac = (target - ang[idx - 1]) / (ang[idx] - ang[idx - 1])
    return times[idx - 1] + frac * (times[idx] - times[idx - 1])


def test_two_body_period_is_one_year():
    """Circular Sun-Earth orbit -> period ~1 yr (leapfrog), within ~1%.

    By construction of the AU/year/M_sun unit system with G = 4*pi^2, a circular
    1 AU orbit has T = 1 year (Kepler's third law). With 2000 steps/orbit the
    measured period is ~1.00001 yr (err ~1e-3 %). We allow 1% to leave room for
    coarser sampling / interpolation while still proving the orbital mechanics.
    """
    state = sun_earth()
    dt = 1.0 / 2000
    _, hist = simulate(state, get_integrator("leapfrog"), dt=dt, n_steps=2500,
                       G=G, record_positions=True)
    period = _measure_period(hist.positions, hist.times, body=1)
    assert abs(period - 1.0) < 0.01, f"period {period:.5f} yr not within 1% of 1 yr"


def test_symplectic_vs_explicit_energy_contrast():
    """Leapfrog energy bounded; explicit Euler grows monotonically and large.

    Same circular IC, same dt, 5 orbits. This is the defining experiment for
    "why symplectic matters":

      * leapfrog: max |dE/E0| stays tiny (measured ~1e-10), bounded.
      * euler:    |dE/E0| increases at essentially every recorded step
                  (measured 100% of steps increasing) and reaches O(0.1)
                  (measured ~0.14 after 5 orbits) -- i.e. the orbit spirals out.

    We assert (a) leapfrog << euler, (b) euler's drift is monotonically
    increasing (every recorded sample is >= the previous, allowing tiny noise),
    and (c) euler reaches a macroscopic drift while leapfrog does not.
    """
    state = sun_earth()
    dt = 1.0 / 2000
    n_steps = 2000 * 5

    _, h_leap = simulate(state, get_integrator("leapfrog"), dt=dt,
                         n_steps=n_steps, G=G, record_positions=False,
                         record_every=50)
    _, h_eul = simulate(state, get_integrator("euler"), dt=dt,
                        n_steps=n_steps, G=G, record_positions=False,
                        record_every=50)

    leap_drift = h_leap.energy_drift()
    eul_drift = h_eul.energy_drift()

    # (a) leapfrog far smaller than euler at the end of the run.
    assert leap_drift.max() < 1e-6
    assert eul_drift[-1] > 1e-2, f"euler drift unexpectedly small: {eul_drift[-1]:.3e}"

    # (b) euler drift is (essentially) monotonically increasing -- a secular,
    #     energy-pumping trend, not a bounded oscillation. Allow a tiny negative
    #     tolerance for floating-point noise on the diffs.
    d = np.diff(eul_drift)
    frac_increasing = np.mean(d > -1e-12)
    assert frac_increasing > 0.99, (
        f"euler drift not monotone: only {frac_increasing:.2%} of steps increase"
    )

    # (c) leapfrog stays bounded while euler runs away: separation of >= 4 orders.
    assert eul_drift[-1] / leap_drift.max() > 1e4
