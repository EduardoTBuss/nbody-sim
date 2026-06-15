"""Conserved quantities -- these ARE the correctness criteria.

A symplectic integrator must keep total energy bounded (no secular drift),
and ANY sensible integrator of an isolated system must conserve total linear
momentum, the center of mass motion, and total angular momentum to machine
precision (those follow from translational/rotational symmetry of the force
law, independently of time-discretization error).

All functions are vectorized.
"""

import numpy as np


def kinetic_energy(vel, mass):
    """Total kinetic energy  T = 1/2 * sum_i m_i |v_i|^2.

    vel : [N, 3], mass : [N]  ->  scalar.
    """
    vel = np.asarray(vel, dtype=float)
    mass = np.asarray(mass, dtype=float)
    v2 = np.sum(vel * vel, axis=1)          # |v_i|^2, shape [N]
    return 0.5 * np.sum(mass * v2)


def potential_energy(pos, mass, G, softening=0.0):
    """Total gravitational potential energy.

    Newtonian:  U = -G * sum_{i<j} m_i m_j / |r_i - r_j|.
    With Plummer softening eps the pair term uses sqrt(|r_ij|^2 + eps^2) in the
    denominator, consistent with the softened force in forces.py.

    Implemented with broadcasting over the [N, N] separation matrix, summing
    only the strict upper triangle (i < j) so each pair is counted once.
    """
    pos = np.asarray(pos, dtype=float)
    mass = np.asarray(mass, dtype=float)
    N = pos.shape[0]

    diff = pos[None, :, :] - pos[:, None, :]      # [N, N, 3]
    dist2 = np.sum(diff * diff, axis=-1) + softening * softening  # [N, N]
    dist = np.sqrt(dist2)

    mi_mj = mass[:, None] * mass[None, :]         # [N, N]
    # Strict upper triangle to count each pair (i < j) exactly once.
    iu = np.triu_indices(N, k=1)
    pair_terms = mi_mj[iu] / dist[iu]
    return -G * np.sum(pair_terms)


def total_energy(pos, vel, mass, G, softening=0.0):
    """Total mechanical energy  E = T + U  (scalar)."""
    return kinetic_energy(vel, mass) + potential_energy(pos, mass, G, softening)


def linear_momentum(vel, mass):
    """Total linear momentum  P = sum_i m_i v_i  ->  vector [3]."""
    vel = np.asarray(vel, dtype=float)
    mass = np.asarray(mass, dtype=float)
    return np.sum(mass[:, None] * vel, axis=0)


def center_of_mass(pos, mass):
    """Center of mass position  R = (sum m_i r_i) / (sum m_i)  ->  vector [3]."""
    pos = np.asarray(pos, dtype=float)
    mass = np.asarray(mass, dtype=float)
    return np.sum(mass[:, None] * pos, axis=0) / np.sum(mass)


def angular_momentum(pos, vel, mass):
    """Total angular momentum  L = sum_i m_i (r_i x v_i)  ->  vector [3]."""
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    mass = np.asarray(mass, dtype=float)
    cross = np.cross(pos, vel)               # [N, 3]
    return np.sum(mass[:, None] * cross, axis=0)
