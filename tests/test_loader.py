"""Data loader -- offline, network-free coverage of the Solar System builder.

The smoke suite already checks the basic fallback shapes and Earth's scale. Here
we complement it with unit-correctness checks (the AU/year conversion and that
masses come from the physical-constant table, NOT from any state query), and we
verify the recentering invariants hold for the loaded State. Everything uses the
embedded offline fallback (allow_network=False / _fallback_state) so the CI never
touches the network.
"""

import numpy as np
import pytest

from src.data_loader import (SOLAR_SYSTEM_BODIES, _fallback_state,
                            _recenter_com, load_solar_system)
from src.units import DAYS_PER_YEAR, PLANET_MASSES


def test_fallback_velocity_unit_conversion_au_per_year():
    """vel must be the AU/day fallback table * DAYS_PER_YEAR (AU/year).

    The loader's single unit conversion is AU/day -> AU/year. We reconstruct the
    raw AU/day Earth velocity from the public conversion factor and check the
    fallback applied exactly that factor. (Done before recentering, which only
    subtracts a constant V_com.)
    """
    from src.data_loader import _FALLBACK_AU_AUPERDAY
    pos, vel, mass, names = _fallback_state()
    earth = names.index("Earth")
    raw_auday = np.array(_FALLBACK_AU_AUPERDAY["Earth"][1])
    np.testing.assert_allclose(vel[earth], raw_auday * DAYS_PER_YEAR, rtol=0,
                               atol=1e-12)


def test_fallback_masses_from_physical_table_not_query():
    """Masses must equal units.PLANET_MASSES in the fixed body order."""
    _, _, mass, names = _fallback_state()
    expected = np.array([PLANET_MASSES[n] for n in names])
    np.testing.assert_array_equal(mass, expected)
    # Sun is the heaviest by orders of magnitude; sanity on ordering.
    assert mass[names.index("Sun")] == 1.0
    assert np.all(mass[1:] < 1e-2)


def test_fallback_recenter_invariants():
    """After recentering: CoM at origin and total momentum zero (roundoff)."""
    pos, vel, mass, _ = _fallback_state()
    pos, vel = _recenter_com(pos, vel, mass)
    com = (mass[:, None] * pos).sum(0) / mass.sum()
    P = (mass[:, None] * vel).sum(0)
    # Recentering subtracts the exact CoM/momentum; residual is pure roundoff.
    assert np.linalg.norm(com) < 1e-12
    assert np.linalg.norm(P) < 1e-12


def test_load_solar_system_offline_returns_nine_bodies():
    """Public API with allow_network=False yields a 9-body CoM-frame State.

    Resolves to the existing cache if present, else the embedded fallback --
    either way no network. We assert the State shape/order and the recentering
    invariants regardless of which offline source served it.
    """
    state, meta = load_solar_system(allow_network=False, verbose=False)
    assert state.n == len(SOLAR_SYSTEM_BODIES) == 9
    assert meta["source"] in {"cache", "fallback"}
    assert meta["epoch"] == "J2000"
    assert meta["names"][0] == "Sun" and meta["names"][3] == "Earth"

    com = (state.mass[:, None] * state.pos).sum(0) / state.mass.sum()
    P = (state.mass[:, None] * state.vel).sum(0)
    assert np.linalg.norm(com) < 1e-12
    assert np.linalg.norm(P) < 1e-12


def test_earth_orbital_scale_offline():
    """Earth ~1 AU from origin and ~2*pi AU/yr -- the unit-system anchor."""
    state, _ = load_solar_system(allow_network=False, verbose=False)
    earth = 3  # fixed body order
    assert abs(np.linalg.norm(state.pos[earth]) - 1.0) < 0.05
    assert abs(np.linalg.norm(state.vel[earth]) - 2 * np.pi) < 0.5
