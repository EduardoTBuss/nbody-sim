"""Astronomical non-dimensional unit system for the N-body simulator.

We work in the AU / year / solar-mass system. The whole point of this choice is
that Newton's gravitational constant becomes a clean, exact number.

Derivation of G in these units
------------------------------
For a circular orbit of a test mass around a body of mass M (in solar masses),
Kepler's third law reads

    T^2 = (4*pi^2 / (G*M)) * a^3.

By definition of our units, the Earth's orbit has a = 1 AU, T = 1 year and the
Sun has M = 1 M_sun. Plugging those in (and neglecting Earth's mass):

    1 = 4*pi^2 / (G * 1)   =>   G = 4*pi^2.

So G is EXACT in this system; there is no measurement uncertainty to carry
around. Every physical constant and conversion lives here -- no magic numbers
are allowed to leak into the rest of the code.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Fundamental constant in AU / year / M_sun units (exact).
# ---------------------------------------------------------------------------
G = 4.0 * np.pi**2  # gravitational constant [AU^3 / (M_sun * year^2)]

# ---------------------------------------------------------------------------
# Reference masses (in solar masses, M_sun).
# ---------------------------------------------------------------------------
M_SUN = 1.0          # Sun, by definition of the unit system
M_EARTH = 3.003e-6   # Earth mass in solar masses (M_earth / M_sun)
M_JUPITER = 9.543e-4  # Jupiter mass in solar masses (handy for later milestones)

# ---------------------------------------------------------------------------
# Planetary masses in solar masses (M_planet / M_sun).
#
# These come from IAU / JPL planetary GM values divided by GM_sun; they are
# *physical constants*, NOT taken from the Horizons state query (which returns
# only positions/velocities). Keeping them here guarantees a single source of
# truth and that the unit system stays self-consistent.
#
# Source: JPL planetary GM (DE440) / GM_sun. Mercury and Venus have no moons
# so their GM is the bare planet; Earth/Mars/giants are the *planet barycenter*
# (planet + its moons), which is what a Horizons "barycenter" query positions.
# ---------------------------------------------------------------------------
M_MERCURY = 1.6601e-7   # 0.0553  M_earth
M_VENUS   = 2.4478e-6   # 0.8150  M_earth
M_MARS    = 3.2272e-7   # 0.1074  M_earth (Mars system barycenter)
M_JUPITER_SYS = 9.5479e-4  # Jupiter system barycenter (planet + Galilean moons)
M_SATURN  = 2.8585e-4
M_URANUS  = 4.3662e-5
M_NEPTUNE = 5.1514e-5

# Mapping name -> mass [M_sun], used by the data loader. The Sun is included
# for completeness. "Jupiter" here is the system barycenter mass.
PLANET_MASSES = {
    "Sun":     M_SUN,
    "Mercury": M_MERCURY,
    "Venus":   M_VENUS,
    "Earth":   M_EARTH,
    "Mars":    M_MARS,
    "Jupiter": M_JUPITER_SYS,
    "Saturn":  M_SATURN,
    "Uranus":  M_URANUS,
    "Neptune": M_NEPTUNE,
}

# ---------------------------------------------------------------------------
# Reference lengths / times (already the natural units, kept explicit so that
# downstream code never hard-codes a "1.0" whose meaning is implicit).
# ---------------------------------------------------------------------------
AU = 1.0    # astronomical unit [AU]
YEAR = 1.0  # year [year]

# Circular orbital speed of a massless body at 1 AU around a 1 M_sun star:
#   v_circ = sqrt(G * M / r) = sqrt(4*pi^2 * 1 / 1) = 2*pi  [AU/year].
V_EARTH_CIRC = 2.0 * np.pi  # ~6.2832 AU/year

# ---------------------------------------------------------------------------
# Convenience conversions (SI <-> simulation units). Provided for completeness;
# the core simulation never needs them, but I/O and later milestones might.
# ---------------------------------------------------------------------------
AU_IN_METERS = 1.495978707e11      # 1 AU in meters
YEAR_IN_SECONDS = 3.1557e7         # 1 Julian year in seconds (approx.)
M_SUN_IN_KG = 1.98892e30           # 1 solar mass in kg

# JPL Horizons reports velocities in AU/day; our unit system uses AU/year.
# A Julian year is exactly 365.25 days, so multiply AU/day by this to get
# AU/year. This is the single conversion the data loader needs.
DAYS_PER_YEAR = 365.25


def au_to_m(x):
    """Convert a length from AU to meters."""
    return np.asarray(x) * AU_IN_METERS


def m_to_au(x):
    """Convert a length from meters to AU."""
    return np.asarray(x) / AU_IN_METERS


def years_to_s(t):
    """Convert a time from years to seconds."""
    return np.asarray(t) * YEAR_IN_SECONDS


def msun_to_kg(m):
    """Convert a mass from solar masses to kg."""
    return np.asarray(m) * M_SUN_IN_KG
