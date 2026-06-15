"""Builders for standard initial conditions.

Kept separate from the engine so experiments can compose scenarios without
duplicating the (slightly fiddly) momentum-balancing arithmetic.
"""

import numpy as np

from .simulation import State
from .units import G as G_DEFAULT
from .units import M_EARTH, M_SUN


def sun_earth(
    r=1.0,
    m_sun=M_SUN,
    m_earth=M_EARTH,
    G=G_DEFAULT,
    eccentric_factor=1.0,
    balance_momentum=True,
):
    """Two-body Sun-Earth system in the x-y plane (z = 0), 3D-ready.

    The Earth starts on the +x axis at distance r with velocity along +y. For a
    circular orbit the speed is the two-body circular speed

        v_circ = sqrt(G * (m_sun + m_earth) / r),

    which equals ~2*pi AU/year at r = 1 AU. `eccentric_factor` scales this speed
    to produce an elliptical orbit (1.0 = circular; <1 or >1 = ellipse).

    If `balance_momentum` is True, the Sun is given a small opposite momentum so
    that the total linear momentum is exactly zero and the center of mass stays
    at rest at the origin.

    Returns
    -------
    State
    """
    v_circ = np.sqrt(G * (m_sun + m_earth) / r)
    v_earth = eccentric_factor * v_circ

    pos = np.array([
        [0.0, 0.0, 0.0],   # Sun at origin
        [r,   0.0, 0.0],   # Earth on +x axis
    ], dtype=float)

    vel = np.array([
        [0.0, 0.0,      0.0],   # Sun at rest (adjusted below)
        [0.0, v_earth,  0.0],   # Earth moving +y (perpendicular to radius)
    ], dtype=float)

    mass = np.array([m_sun, m_earth], dtype=float)

    if balance_momentum:
        # Total P must vanish: m_sun * v_sun + m_earth * v_earth = 0.
        # => v_sun = -(m_earth / m_sun) * v_earth.
        vel[0] = -(m_earth / m_sun) * vel[1]
        # Also shift to the center-of-mass frame so the CoM sits at the origin.
        com = np.sum(mass[:, None] * pos, axis=0) / np.sum(mass)
        pos -= com

    return State(pos, vel, mass)
