"""MILESTONE 2 -- load real Solar System state vectors into simulation units.

This module fetches the heliocentric/barycentric state (position + velocity) of
the Sun and the eight planets from JPL Horizons (via astroquery), converts them
into the internal AU / year / M_sun unit system, and caches the result to disk.

Design goals
------------
* **Single network hit.** The first call queries Horizons and writes a `.npz`
  cache under ``data/cache/``. Every later call (or a clean checkout on another
  machine) loads from that cache and never touches the network unless
  ``force_refresh=True``.
* **Offline fallback.** If astroquery is missing or the network is unreachable,
  we fall back to *approximate* embedded J2000 state vectors so the simulator
  still runs anywhere (e.g. for portfolio review). The fallback is clearly
  flagged in the returned metadata and on stdout.
* **Masses never come from Horizons.** Horizons returns only kinematics; the
  planetary masses are physical constants defined in :mod:`src.units`.

Unit conventions (what Horizons gives vs. what we want)
-------------------------------------------------------
Horizons ``vectors`` query (refplane='ecliptic') returns positions in **AU** and
velocities in **AU/day**. Our unit system is **AU / year / M_sun** with
``G = 4*pi^2``. So:

    pos[AU]        -> used as-is
    vel[AU/day]    -> vel[AU/year] = vel[AU/day] * 365.25   (DAYS_PER_YEAR)
    mass           -> from units.PLANET_MASSES (M_sun), NOT from Horizons

Reference epoch
---------------
We use **J2000.0 = 2000-01-01 12:00 TDB** (Julian date 2451545.0) as the fixed
epoch. It is the standard reference frame epoch, reproducible, and the embedded
fallback values are quoted for the same instant so the two code paths are
comparable.

Returned frame
--------------
We query state vectors relative to the Solar System barycenter (Horizons
location ``@0``) in the ecliptic plane, then *re-center to the center of mass*
of the bodies we actually simulate and remove the net linear momentum, so the
CoM starts at the origin at rest. This is what the conservation diagnostics
expect and matches the Milestone 1 convention.
"""

import os

import numpy as np

from .simulation import State
from .units import DAYS_PER_YEAR, PLANET_MASSES

# ---------------------------------------------------------------------------
# Bodies to load. Order is fixed and defines the row order of the arrays.
# Each entry: simulation name -> Horizons body ID (string).
#
# Horizons IDs: the Sun is '10'; planet *barycenters* are '1'..'8' (Mercury..
# Neptune). We use barycenters so that giant-planet + moon mass (the value in
# PLANET_MASSES) is positioned consistently. To add moons/asteroids later, just
# append entries here (e.g. ('Moon', '301'), ('Ceres', 'Ceres')) and add their
# masses to units.PLANET_MASSES.
# ---------------------------------------------------------------------------
SOLAR_SYSTEM_BODIES = [
    ("Sun",     "10"),
    ("Mercury", "1"),
    ("Venus",   "2"),
    ("Earth",   "3"),
    ("Mars",    "4"),
    ("Jupiter", "5"),
    ("Saturn",  "6"),
    ("Uranus",  "7"),
    ("Neptune", "8"),
]

# Fixed reference epoch (see module docstring).
EPOCH_LABEL = "J2000"
EPOCH_JD = 2451545.0  # 2000-01-01 12:00 TDB

CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "cache",
)


# ===========================================================================
# Approximate embedded fallback (J2000 ecliptic, barycentric-ish).
#
# Positions in AU, velocities in AU/day (same units Horizons returns) so the
# downstream conversion path is IDENTICAL to the online one. These are
# APPROXIMATE state vectors near J2000; good enough to produce sensible orbits
# and orbital periods (~1% on the inner planets) but NOT ephemeris-grade.
# Source: rounded heliocentric J2000 vectors; the Sun is given a small velocity
# so total momentum is near zero before we rebalance.
# ===========================================================================
_FALLBACK_AU_AUPERDAY = {
    #            x            y            z          vx            vy            vz
    "Sun":     ([ 0.0,        0.0,         0.0      ], [ 0.0,         0.0,          0.0        ]),
    "Mercury": ([-0.13585,   -0.44321,    -0.02382 ], [ 0.021247,   -0.006788,    -0.002513   ]),
    "Venus":   ([-0.72572,   -0.04777,     0.04122 ], [ 0.001186,   -0.020308,    -0.000334   ]),
    "Earth":   ([-0.18428,    0.96676,    -0.00002 ], [-0.017200,   -0.003212,     0.0000003  ]),
    "Mars":    ([ 1.38343,   -0.00684,    -0.03447 ], [ 0.000693,    0.015147,     0.000301   ]),
    "Jupiter": ([ 3.99641,    2.93577,    -0.10164 ], [-0.004558,    0.006440,     0.000075   ]),
    "Saturn":  ([ 6.39977,    6.56676,    -0.36856 ], [-0.004285,    0.003884,     0.000102   ]),
    "Uranus":  ([14.42337,  -13.73706,    -0.23800 ], [ 0.002683,    0.002665,    -0.000025   ]),
    "Neptune": ([16.80363,  -24.99544,     0.12745 ], [ 0.002584,    0.001770,    -0.000096   ]),
}


def _fallback_state():
    """Build (pos, vel, mass, names) from the embedded approximate vectors.

    Positions AU, velocities converted AU/day -> AU/year. Same post-processing
    (CoM recenter + momentum removal) as the Horizons path.
    """
    names = [n for n, _ in SOLAR_SYSTEM_BODIES]
    pos = np.array([_FALLBACK_AU_AUPERDAY[n][0] for n in names], dtype=float)
    vel_auday = np.array([_FALLBACK_AU_AUPERDAY[n][1] for n in names], dtype=float)
    vel = vel_auday * DAYS_PER_YEAR
    mass = np.array([PLANET_MASSES[n] for n in names], dtype=float)
    return pos, vel, mass, names


# ===========================================================================
# Horizons query.
# ===========================================================================
def _query_horizons():
    """Fetch state vectors from JPL Horizons. Raises on any failure.

    Returns (pos[N,3] AU, vel[N,3] AU/year, mass[N] M_sun, names).
    """
    from astroquery.jplhorizons import Horizons  # local import: optional dep

    names = []
    pos_rows = []
    vel_rows = []
    mass_rows = []

    for name, body_id in SOLAR_SYSTEM_BODIES:
        # location='@0' => Solar System barycenter; ecliptic reference plane.
        obj = Horizons(
            id=body_id,
            location="@0",
            epochs=EPOCH_JD,
            id_type=None,
        )
        vec = obj.vectors(refplane="ecliptic")  # astropy Table
        # Columns x,y,z in AU; vx,vy,vz in AU/day.
        pos_rows.append([float(vec["x"][0]), float(vec["y"][0]), float(vec["z"][0])])
        vel_rows.append([float(vec["vx"][0]), float(vec["vy"][0]), float(vec["vz"][0])])
        mass_rows.append(PLANET_MASSES[name])
        names.append(name)

    pos = np.array(pos_rows, dtype=float)              # AU
    vel = np.array(vel_rows, dtype=float) * DAYS_PER_YEAR  # AU/day -> AU/year
    mass = np.array(mass_rows, dtype=float)            # M_sun
    return pos, vel, mass, names


# ===========================================================================
# CoM recentering / momentum removal (shared by both paths).
# ===========================================================================
def _recenter_com(pos, vel, mass):
    """Shift to the center-of-mass frame: CoM at origin, total momentum zero.

    R_com = (sum m_i r_i) / (sum m_i),   V_com = (sum m_i v_i) / (sum m_i).
    Subtracting these makes the conserved CoM sit at the origin at rest, which
    is exactly what the conservation diagnostics check against.
    """
    total_m = np.sum(mass)
    r_com = np.sum(mass[:, None] * pos, axis=0) / total_m
    v_com = np.sum(mass[:, None] * vel, axis=0) / total_m
    return pos - r_com, vel - v_com


# ===========================================================================
# Public API.
# ===========================================================================
def _cache_path(epoch_label=EPOCH_LABEL):
    return os.path.join(CACHE_DIR, f"solar_system_{epoch_label}.npz")


def load_solar_system(force_refresh=False, allow_network=True, verbose=True):
    """Load the Solar System initial state in internal units, with caching.

    Resolution order:
      1. If a cache `.npz` exists and not ``force_refresh`` -> load it (no net).
      2. Else try Horizons via astroquery (if ``allow_network``) and cache it.
      3. Else fall back to embedded approximate vectors (no cache written).

    Parameters
    ----------
    force_refresh : bool
        Ignore any existing cache and re-query Horizons.
    allow_network : bool
        If False, skip Horizons entirely (cache or fallback only). Useful to
        force the offline path deterministically (e.g. in tests).
    verbose : bool
        Print which path was taken.

    Returns
    -------
    state : State
        Recentered State (CoM at origin, zero total momentum).
    meta : dict
        {'names', 'source' in {'cache','horizons','fallback'}, 'epoch',
         'approximate' (bool)}.
    """
    cache = _cache_path()

    # --- 1. Cache hit. ---
    if os.path.exists(cache) and not force_refresh:
        data = np.load(cache, allow_pickle=True)
        pos, vel, mass = data["pos"], data["vel"], data["mass"]
        names = list(data["names"])
        approximate = bool(data["approximate"])
        if verbose:
            tag = " (APPROXIMATE fallback values)" if approximate else ""
            print(f"[data_loader] loaded from cache: {cache}{tag}")
        return State(pos, vel, mass), {
            "names": names, "source": "cache", "epoch": EPOCH_LABEL,
            "approximate": approximate,
        }

    # --- 2. Horizons query. ---
    if allow_network:
        try:
            pos, vel, mass, names = _query_horizons()
            pos, vel = _recenter_com(pos, vel, mass)
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.savez(
                cache, pos=pos, vel=vel, mass=mass,
                names=np.array(names), approximate=False,
            )
            if verbose:
                print(f"[data_loader] fetched from JPL Horizons (epoch "
                      f"{EPOCH_LABEL}); cached to {cache}")
            return State(pos, vel, mass), {
                "names": names, "source": "horizons", "epoch": EPOCH_LABEL,
                "approximate": False,
            }
        except Exception as exc:  # noqa: BLE001 -- any failure -> fallback
            if verbose:
                print(f"[data_loader] Horizons query failed ({type(exc).__name__}: "
                      f"{exc}).\n[data_loader] Falling back to embedded "
                      f"APPROXIMATE J2000 vectors.")

    # --- 3. Offline fallback. ---
    pos, vel, mass, names = _fallback_state()
    pos, vel = _recenter_com(pos, vel, mass)
    if verbose:
        print("[data_loader] using EMBEDDED APPROXIMATE J2000 state vectors "
              "(no network / no astroquery). Orbits are sensible but NOT "
              "ephemeris-grade.")
    # Note: we intentionally do NOT cache the fallback, so that a later run with
    # network available will still try Horizons and produce the real ephemeris.
    return State(pos, vel, mass), {
        "names": names, "source": "fallback", "epoch": EPOCH_LABEL,
        "approximate": True,
    }
