"""Property-based tests (Hypothesis) for the force law and energy.

These generalize the hand-picked examples in test_smoke.py to many randomized
configurations, checking invariants that must hold for ANY valid input:

  * Newton's third law: the mass-weighted internal forces sum to zero, so the
    center of mass feels no self-acceleration (sum_i m_i a_i ~ 0).
  * Finiteness: with softening > 0 the accelerations and the potential energy
    are always finite -- even when two bodies are placed at the SAME point, the
    Plummer kernel regularizes the 1/r singularity.

Hypothesis is an optional dev dependency; the module skips cleanly if absent so
the core suite still runs.
"""

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from src.diagnostics import potential_energy
from src.forces import accelerations
from src.units import G

# Bounded, finite coordinates: avoids absurd magnitudes that would make the
# "sum ~ 0" tolerance meaningless while still exercising a wide range.
_coords = hnp.arrays(
    dtype=np.float64,
    shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=8).filter(
        lambda s: s[1] == 3
    ),
    elements=st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False),
)


def _pos_strategy(n):
    return hnp.arrays(np.float64, (n, 3),
                      elements=st.floats(-10.0, 10.0, allow_nan=False,
                                         allow_infinity=False))


def _mass_strategy(n):
    return hnp.arrays(np.float64, (n,),
                      elements=st.floats(0.01, 5.0, allow_nan=False,
                                        allow_infinity=False))


@settings(max_examples=75, deadline=None)
@given(n=st.integers(2, 7), data=st.data())
def test_internal_forces_sum_to_zero(n, data):
    """sum_i m_i a_i ~ 0: internal gravity cannot move the center of mass.

    Newton's third law makes pairwise forces cancel. The residual scales with
    the force magnitudes involved, so we use a relative tolerance: the residual
    must be tiny compared to the sum of |m_i a_i| (or absolutely tiny when all
    forces are near zero). softening>0 keeps forces finite for close pairs.
    """
    pos = data.draw(_pos_strategy(n))
    mass = data.draw(_mass_strategy(n))
    acc = accelerations(pos, mass, G, softening=1e-3)
    forces = mass[:, None] * acc
    net = np.linalg.norm(forces.sum(axis=0))
    scale = np.sum(np.linalg.norm(forces, axis=1))
    # Relative cancellation to ~1e-9, with an absolute floor for the all-quiet case.
    assert net <= 1e-9 * scale + 1e-9, f"net internal force {net:.3e}, scale {scale:.3e}"


@settings(max_examples=75, deadline=None)
@given(n=st.integers(2, 7), data=st.data())
def test_softening_keeps_everything_finite(n, data):
    """With softening>0 accelerations and U stay finite for any configuration."""
    pos = data.draw(_pos_strategy(n))
    mass = data.draw(_mass_strategy(n))
    acc = accelerations(pos, mass, G, softening=1e-2)
    U = potential_energy(pos, mass, G, softening=1e-2)
    assert np.all(np.isfinite(acc))
    assert np.isfinite(U)


def test_softening_regularizes_coincident_bodies():
    """Two bodies at the SAME point: softening>0 -> finite force; eps=0 -> blows up.

    This is the explicit singularity-avoidance property. With Plummer softening
    the coincident-pair acceleration is finite (the pair separation is replaced
    by eps), whereas the unsoftened kernel produces a non-finite result.
    """
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # coincident
    mass = np.array([1.0, 1.0])

    acc_soft = accelerations(pos, mass, G, softening=1e-2)
    assert np.all(np.isfinite(acc_soft))
    # Coincident bodies have zero separation vector, so even softened the force
    # direction is zero -> acceleration is exactly zero (finite, well-defined).
    assert np.allclose(acc_soft, 0.0)

    # Unsoftened: 0/0 in the kernel -> NaN/inf somewhere. Document the contrast.
    with np.errstate(divide="ignore", invalid="ignore"):
        acc_hard = accelerations(pos, mass, G, softening=0.0)
    assert not np.all(np.isfinite(acc_hard))
