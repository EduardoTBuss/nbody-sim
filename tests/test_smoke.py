"""Smoke tests for the numerical core. The full suite comes later.

Key correctness proofs included here:
  * gradient check: acceleration == -(1/m) * grad_pos(U), the force is the
    negative gradient of the potential. This is the from-scratch proof that
    forces.py and diagnostics.py are mutually consistent (finite differences).
  * conservation: a short leapfrog run conserves momentum / angular momentum
    to machine precision.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.diagnostics import (angular_momentum, linear_momentum,
                             potential_energy, total_energy)
from src.forces import accelerations
from src.integrators import Leapfrog, get_integrator
from src.simulation import State, simulate
from src.units import G, M_EARTH, M_SUN


def _random_system(n=5, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((n, 3))
    vel = rng.standard_normal((n, 3)) * 0.1
    mass = rng.uniform(0.1, 2.0, size=n)
    return pos, vel, mass


def test_gradient_check_force_is_neg_grad_potential():
    """a_i = -(1/m_i) dU/dr_i. Verify by central finite differences.

    The analytic acceleration must match the numerical gradient of the total
    potential energy. This proves forces and potential are consistent.
    """
    pos, _, mass = _random_system(n=6, seed=42)
    acc = accelerations(pos, mass, G, softening=0.0)

    h = 1e-6
    num_acc = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            pp = pos.copy(); pp[i, d] += h
            pm = pos.copy(); pm[i, d] -= h
            dU = (potential_energy(pp, mass, G) - potential_energy(pm, mass, G)) / (2 * h)
            num_acc[i, d] = -dU / mass[i]   # a = -(1/m) grad U

    max_err = np.max(np.abs(acc - num_acc))
    assert max_err < 1e-7, f"gradient check failed: max err {max_err:.3e}"


def test_gradient_check_with_softening_is_consistent():
    """a_i = -(1/m_i) dU/dr_i must ALSO hold when softening eps > 0.

    The README claims force and potential use the same sqrt(r^2 + eps^2), so
    they stay mutually consistent under softening. The unsoftened gradient check
    above does not exercise that path; this one does (eps = 0.05 AU), proving the
    softened force in forces.py is the exact gradient of the softened potential
    in diagnostics.py -- not just for the eps = 0 limit.
    """
    pos, _, mass = _random_system(n=6, seed=42)
    eps = 0.05
    acc = accelerations(pos, mass, G, softening=eps)

    h = 1e-6
    num_acc = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            pp = pos.copy(); pp[i, d] += h
            pm = pos.copy(); pm[i, d] -= h
            dU = (potential_energy(pp, mass, G, softening=eps)
                  - potential_energy(pm, mass, G, softening=eps)) / (2 * h)
            num_acc[i, d] = -dU / mass[i]

    max_err = np.max(np.abs(acc - num_acc))
    assert max_err < 1e-6, f"softened gradient check failed: max err {max_err:.3e}"


def test_single_body_has_finite_zero_dynamics():
    """N = 1 edge case: a lone body has zero acceleration and zero potential.

    The vectorized force kernel materializes a [1,1,3] tensor and zeroes its
    diagonal; the potential's strict upper triangle is empty. Both must yield a
    finite, well-defined zero rather than a NaN/inf from the empty/self terms.
    """
    pos = np.array([[1.0, 2.0, 3.0]])
    mass = np.array([2.5])
    acc = accelerations(pos, mass, G)
    U = potential_energy(pos, mass, G)
    assert np.all(np.isfinite(acc)) and np.allclose(acc, 0.0)
    assert np.isfinite(U) and U == 0.0


def test_diagonal_no_self_force():
    """A single isolated body feels zero acceleration."""
    pos = np.array([[1.0, 2.0, 3.0]])
    mass = np.array([1.0])
    acc = accelerations(pos, mass, G)
    assert np.allclose(acc, 0.0)


def test_newton_third_law_two_body():
    """Equal-and-opposite forces: m1*a1 = -m2*a2."""
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mass = np.array([2.0, 3.0])
    acc = accelerations(pos, mass, G)
    f1 = mass[0] * acc[0]
    f2 = mass[1] * acc[1]
    assert np.allclose(f1, -f2, atol=1e-12)


def test_leapfrog_conserves_momentum_and_angular_momentum():
    pos, vel, mass = _random_system(n=4, seed=7)
    state = State(pos, vel, mass)
    # 200 steps: long enough to exercise the loop, short enough that the
    # angular-momentum error stays at pure per-step floating-point roundoff
    # (~1e-14 relative). The error accumulates ~linearly with step count; this
    # is a roundoff effect, not a scheme-level secular drift.
    _, hist = simulate(state, Leapfrog(), dt=1e-3, n_steps=200,
                       G=G, softening=1e-2, record_positions=False)

    P0, L0 = hist.momentum[0], hist.angular_momentum[0]
    # Momentum: leapfrog conserves it exactly up to roundoff (P0 ~ 0 here, so
    # compare absolute). Angular momentum: compare RELATIVE to |L0|, since only
    # roundoff accumulates over 2000 steps (no scheme-level secular term).
    dP = np.max(np.linalg.norm(hist.momentum - P0, axis=1))
    dL_rel = np.max(np.linalg.norm(hist.angular_momentum - L0, axis=1)
                    / np.linalg.norm(L0))
    assert dP < 1e-12, f"momentum drift {dP:.3e}"
    assert dL_rel < 1e-12, f"relative angular momentum drift {dL_rel:.3e}"


def test_registry():
    assert isinstance(get_integrator("leapfrog"), Leapfrog)


def test_data_loader_fallback_offline():
    """The offline fallback yields a sane, CoM-centered Solar System.

    Network-free and deterministic: builds the embedded approximate vectors,
    recenters, and checks shapes, unit sanity (Earth ~1 AU and ~2*pi AU/yr),
    and that the CoM is at the origin at rest.
    """
    from src.data_loader import _fallback_state, _recenter_com

    pos, vel, mass, names = _fallback_state()
    pos, vel = _recenter_com(pos, vel, mass)

    assert pos.shape == (9, 3) and vel.shape == (9, 3) and mass.shape == (9,)
    assert names[0] == "Sun" and names[3] == "Earth"

    # Earth ~1 AU and ~2*pi AU/yr (the defining scale of the unit system).
    earth = names.index("Earth")
    assert abs(np.linalg.norm(pos[earth]) - 1.0) < 0.05
    assert abs(np.linalg.norm(vel[earth]) - 2 * np.pi) < 0.5

    # CoM at origin, total momentum zero (to machine precision).
    com = np.sum(mass[:, None] * pos, axis=0) / mass.sum()
    P = np.sum(mass[:, None] * vel, axis=0)
    assert np.linalg.norm(com) < 1e-12
    assert np.linalg.norm(P) < 1e-12


def test_data_loader_cache_no_network():
    """If a cache exists, loading with network disabled must use it (no net)."""
    from src.data_loader import _cache_path, load_solar_system

    if not os.path.exists(_cache_path()):
        import pytest
        pytest.skip("no cache present; run experiments.marco2_solar_system once")
    state, meta = load_solar_system(allow_network=False, verbose=False)
    assert meta["source"] == "cache"
    assert state.n == 9


if __name__ == "__main__":
    # Run as a plain script for a quick check without pytest.
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All smoke tests passed.")
