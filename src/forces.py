"""Gravitational forces / accelerations, fully vectorized with NumPy.

Direct O(N^2) summation. The whole computation is expressed with broadcasting,
so there are no Python-level loops over particle pairs.

The math
--------
The acceleration of body i due to body j (with Plummer softening epsilon) is

    a_i = G * sum_{j != i} m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2).

Softening replaces the singular 1/r^2 with a regularized kernel; it caps the
force at small separations so close encounters cannot blow up the integrator.
With eps = 0 this reduces to exact Newtonian gravity.

Broadcasting layout (SoA, pos has shape [N, 3])
-----------------------------------------------
    diff[i, j, :] = pos[j] - pos[i]
We build this as

    diff = pos[None, :, :] - pos[:, None, :]     # shape [N, N, 3]

so axis 0 is "i" (the body feeling the force) and axis 1 is "j" (the source).
Then

    dist2 = sum(diff**2, axis=-1) + eps^2          # shape [N, N]
    inv_dist3 = dist2 ** -1.5                       # shape [N, N]

The self term i == j is zeroed (set the diagonal of inv_dist3 to 0) so a body
exerts no force on itself. Finally we contract over the source axis j:

    a[i] = G * sum_j m_j * inv_dist3[i, j] * diff[i, j, :].
"""

import numpy as np


def accelerations(pos, mass, G, softening=0.0):
    """Gravitational acceleration on every body (vectorized, O(N^2)).

    Parameters
    ----------
    pos : ndarray, shape [N, 3]
        Positions in AU.
    mass : ndarray, shape [N]
        Masses in solar masses.
    G : float
        Gravitational constant (4*pi^2 in AU/year/M_sun units).
    softening : float, optional
        Plummer softening length epsilon (AU). Default 0.0 (exact Newtonian).

    Returns
    -------
    acc : ndarray, shape [N, 3]
        Acceleration of each body in AU/year^2.

    Complexity
    ----------
    Time and memory O(N^2): the [N, N, 3] difference tensor is materialized.
    Fine for the two-body milestone and small N; a tree/FMM code would be a
    later milestone for large N.
    """
    pos = np.asarray(pos, dtype=float)
    mass = np.asarray(mass, dtype=float)

    # diff[i, j, :] = pos[j] - pos[i], pointing from i toward source j.
    diff = pos[None, :, :] - pos[:, None, :]          # [N, N, 3]

    dist2 = np.sum(diff * diff, axis=-1)              # [N, N]
    dist2 += softening * softening                    # Plummer regularization

    # Avoid division by zero on the diagonal (i == j). We set it to 1 here and
    # zero out the corresponding contribution right after.
    np.fill_diagonal(dist2, 1.0)

    inv_dist3 = dist2 ** -1.5                          # [N, N]
    np.fill_diagonal(inv_dist3, 0.0)                   # no self-force

    # Weight each pair by the source mass m_j and the kernel, then contract
    # over the source axis j. (mass * inv_dist3) has shape [N, N]; expand a
    # trailing axis to multiply the [N, N, 3] difference tensor.
    weight = (mass[None, :] * inv_dist3)[:, :, None]   # [N, N, 1]
    acc = G * np.sum(weight * diff, axis=1)            # [N, 3]
    return acc
