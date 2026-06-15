"""Conservation laws -- the central correctness criterion for an N-body code.

For an isolated self-gravitating system the force law is translation- and
rotation-invariant, so total linear momentum P, the center of mass R, and total
angular momentum L are conserved *exactly in the continuum*. A discrete
integrator conserves them only up to:

  * P  -- machine roundoff for ALL schemes (the per-step momentum kick is
          equal-and-opposite by construction of forces.py: Newton's 3rd law).
  * R  -- follows P. In the CoM frame (P = 0) R stays at the origin to roundoff
          for ALL schemes.
  * L  -- only SYMPLECTIC schemes (semi_implicit_euler, leapfrog) conserve L to
          roundoff. Non-symplectic schemes (euler, rk4) have a genuine
          scheme-level secular drift in L; we assert that drift is LARGE for
          them (a separate, honest test) rather than pretend they conserve it.
  * E  -- only symplectic schemes keep |dE/E| bounded with NO secular growth.

The tolerances below are calibrated to *measured* roundoff behavior of this
exact code (see the probe values quoted in each test), not guessed.
"""

import numpy as np
import pytest

from conftest import random_system

from src.diagnostics import (angular_momentum, center_of_mass,
                             linear_momentum, total_energy)
from src.initial_conditions import sun_earth
from src.integrators import get_integrator
from src.simulation import State, simulate
from src.units import G

ALL_INTEGRATORS = ["euler", "semi_implicit_euler", "leapfrog", "rk4"]
SYMPLECTIC = ["semi_implicit_euler", "leapfrog"]
NON_SYMPLECTIC = ["euler", "rk4"]


# ---------------------------------------------------------------------------
# Helper: a zero-momentum (CoM-frame) random system so that R stays at origin.
# ---------------------------------------------------------------------------
def _com_frame_system(n=4, seed=7, softening=1e-2):
    pos, vel, mass = random_system(n=n, seed=seed)
    # Shift to CoM frame: subtract R_com and V_com -> P = 0, R = 0.
    rcom = (mass[:, None] * pos).sum(0) / mass.sum()
    vcom = (mass[:, None] * vel).sum(0) / mass.sum()
    return State(pos - rcom, vel - vcom, mass)


# ===========================================================================
# 1. LINEAR MOMENTUM -- machine precision for every integrator.
# ===========================================================================
@pytest.mark.parametrize("name", ALL_INTEGRATORS)
def test_linear_momentum_conserved_all_integrators(name):
    """Total P is conserved to roundoff for EVERY scheme.

    This is a direct consequence of Newton's third law in forces.py: the sum of
    internal accelerations weighted by mass cancels, so each integrator step
    leaves sum_i m_i v_i unchanged up to floating-point roundoff. Measured drift
    over 500 steps is ~1e-13 for all schemes; atol=1e-11 leaves a safe margin
    while still catching any real symmetry-breaking bug.
    """
    state = _com_frame_system()
    _, hist = simulate(state, get_integrator(name), dt=1e-3, n_steps=500,
                       G=G, softening=1e-2, record_positions=False)
    P0 = hist.momentum[0]
    dP = np.max(np.linalg.norm(hist.momentum - P0, axis=1))
    assert dP < 1e-11, f"{name}: linear-momentum drift {dP:.3e}"


# ===========================================================================
# 2. CENTER OF MASS -- stays at origin (CoM frame) to roundoff, all schemes.
# ===========================================================================
@pytest.mark.parametrize("name", ALL_INTEGRATORS)
def test_center_of_mass_stationary_all_integrators(name):
    """In the CoM frame (P = 0) the center of mass stays put for any scheme.

    Because P = 0, R(t) = R(0) = origin exactly in the continuum; numerically it
    wanders only by roundoff. Measured |R| stays ~1e-14 over 500 steps for all
    schemes; atol=1e-11 is a comfortable, still-tight bound.
    """
    state = _com_frame_system()
    _, hist = simulate(state, get_integrator(name), dt=1e-3, n_steps=500,
                       G=G, softening=1e-2, record_positions=False)
    dR = np.max(np.linalg.norm(hist.com, axis=1))  # CoM should sit at origin
    assert dR < 1e-11, f"{name}: center-of-mass drift {dR:.3e}"


# ===========================================================================
# 3. ANGULAR MOMENTUM -- tight for symplectic; large drift for non-symplectic.
# ===========================================================================
@pytest.mark.parametrize("name", SYMPLECTIC)
def test_angular_momentum_conserved_symplectic(name):
    """Symplectic schemes conserve L to roundoff that grows ~linearly in steps.

    The previous (manual) analysis found that L accumulates pure per-step
    floating-point roundoff, growing roughly linearly with the number of steps.
    Over 500 steps the measured relative drift is ~1e-12 (semi_implicit_euler)
    to ~1e-11 (leapfrog). We therefore scale the tolerance to the step count:

        tol = 5e-14 * n_steps

    which for n_steps=500 gives 2.5e-11 -- above the measured ~1e-11 but far
    below any scheme-level drift. This is honest roundoff calibration, NOT a
    loosened tolerance hiding a bug.
    """
    n_steps = 500
    tol = 5e-14 * n_steps  # roundoff accumulates ~linearly with step count
    state = _com_frame_system()
    _, hist = simulate(state, get_integrator(name), dt=1e-3, n_steps=n_steps,
                       G=G, softening=1e-2, record_positions=False)
    L0 = hist.angular_momentum[0]
    dL_rel = np.max(np.linalg.norm(hist.angular_momentum - L0, axis=1)
                    / np.linalg.norm(L0))
    assert dL_rel < tol, f"{name}: relative angular-momentum drift {dL_rel:.3e}"


@pytest.mark.parametrize("name", NON_SYMPLECTIC)
def test_angular_momentum_drifts_non_symplectic(name):
    """Non-symplectic schemes do NOT conserve L -- assert the genuine drift.

    euler and rk4 break angular-momentum conservation at the SCHEME level (not
    roundoff). Measured relative drift over 500 steps is ~1e-1 (rk4) up to
    several (euler). We assert it is unmistakably above roundoff (> 1e-6) so the
    test documents the real physics: a non-symplectic integrator must be used
    with care. If this ever fell to roundoff it would mean the scheme silently
    changed character -- worth knowing.
    """
    state = _com_frame_system()
    _, hist = simulate(state, get_integrator(name), dt=1e-3, n_steps=500,
                       G=G, softening=1e-2, record_positions=False)
    L0 = hist.angular_momentum[0]
    dL_rel = np.max(np.linalg.norm(hist.angular_momentum - L0, axis=1)
                    / np.linalg.norm(L0))
    assert dL_rel > 1e-6, (
        f"{name}: expected scheme-level L drift but got {dL_rel:.3e} "
        "(suspiciously small for a non-symplectic scheme)"
    )


# ===========================================================================
# 4. TOTAL ENERGY -- leapfrog bounded with NO secular growth (many orbits).
# ===========================================================================
def test_leapfrog_energy_bounded_no_secular_growth():
    """Leapfrog: |dE/E0| bounded over many orbits AND no secular trend.

    Sun-Earth circular orbit, ~2000 steps/orbit, 40 orbits. Two assertions:

    (a) BOUNDED: the worst-case |dE/E0| over the whole run stays tiny. Measured
        max ~8e-11; we bound at 1e-8 (generous headroom, still 7 orders below
        the ~0.4 that non-symplectic euler reaches -- see test_two_body).

    (b) NO SECULAR DRIFT: compare the mean |dE/E0| of the first fifth of the
        series (head) to the last fifth (tail). For a symplectic scheme on a
        periodic orbit the energy error merely oscillates, so head ~ tail.
        Measured ratio ~1.00. We require tail < 5 * head: a true secular
        (monotone) drift would blow the tail far past the head over 40 orbits.
    """
    state = sun_earth()
    dt = 1.0 / 2000
    n_orbits = 40
    _, hist = simulate(state, get_integrator("leapfrog"), dt=dt,
                       n_steps=2000 * n_orbits, G=G,
                       record_positions=False, record_every=100)
    rel = hist.energy_drift()

    assert rel.max() < 1e-8, f"leapfrog energy drift too large: {rel.max():.3e}"

    q = len(rel) // 5
    head = rel[:q].mean()
    tail = rel[-q:].mean()
    # No secular growth: tail comparable to head (allow 5x slack for noise).
    assert tail < 5 * head + 1e-12, (
        f"secular energy growth detected: head_mean={head:.3e} "
        f"tail_mean={tail:.3e}"
    )
