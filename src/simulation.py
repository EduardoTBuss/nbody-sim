"""Simulation engine: drives the integrator and records diagnostics.

Deliberately DECOUPLED from any rendering. The engine only knows about state
(pos, vel, mass), an integrator, and a force law. A renderer (e.g. Pygame, a
later milestone) would consume the recorded history without the engine knowing
anything about it.
"""

from dataclasses import dataclass, field

import numpy as np

from . import diagnostics
from .forces import accelerations
from .units import G as G_DEFAULT


@dataclass
class State:
    """Simulation state in SoA layout.

    pos  : [N, 3] positions (AU)
    vel  : [N, 3] velocities (AU/year)
    mass : [N]    masses (M_sun)
    """

    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        self.vel = np.asarray(self.vel, dtype=float)
        self.mass = np.asarray(self.mass, dtype=float)
        assert self.pos.shape == self.vel.shape, "pos/vel shape mismatch"
        assert self.pos.ndim == 2 and self.pos.shape[1] == 3, "expect [N, 3]"
        assert self.mass.shape == (self.pos.shape[0],), "mass must be [N]"

    @property
    def n(self):
        return self.pos.shape[0]


@dataclass
class History:
    """Recorded time series from a run. Arrays are stacked along axis 0 (time)."""

    times: np.ndarray
    positions: np.ndarray | None  # [T, N, 3] or None if not recorded
    energy: np.ndarray            # [T]
    kinetic: np.ndarray           # [T]
    potential: np.ndarray         # [T]
    momentum: np.ndarray          # [T, 3]
    com: np.ndarray               # [T, 3]
    angular_momentum: np.ndarray  # [T, 3]

    def energy_drift(self):
        """Relative energy drift |E(t) - E(0)| / |E(0)|  ->  [T]."""
        E0 = self.energy[0]
        return np.abs(self.energy - E0) / np.abs(E0)


def simulate(
    state,
    integrator,
    dt,
    n_steps,
    G=G_DEFAULT,
    softening=0.0,
    record_positions=True,
    record_every=1,
):
    """Run the N-body simulation.

    Parameters
    ----------
    state : State
        Initial state (not mutated; a copy is integrated).
    integrator : Integrator
        Any object with .step(pos, vel, mass, dt, accel_fn).
    dt : float
        Time step (years).
    n_steps : int
        Number of steps to advance.
    G : float
        Gravitational constant (default 4*pi^2).
    softening : float
        Plummer softening length (AU).
    record_positions : bool
        If True, store the full position history (memory O(T*N*3)).
    record_every : int
        Record diagnostics/positions every `record_every` steps (plus the
        initial state). Use >1 to thin long runs.

    Returns
    -------
    final_state : State
    history : History
    """
    pos = state.pos.copy()
    vel = state.vel.copy()
    mass = state.mass.copy()

    def accel_fn(p):
        return accelerations(p, mass, G, softening)

    def record(t_idx, p, v, store):
        store["times"].append(t_idx * dt)
        store["kinetic"].append(diagnostics.kinetic_energy(v, mass))
        store["potential"].append(diagnostics.potential_energy(p, mass, G, softening))
        store["momentum"].append(diagnostics.linear_momentum(v, mass))
        store["com"].append(diagnostics.center_of_mass(p, mass))
        store["angular_momentum"].append(diagnostics.angular_momentum(p, v, mass))
        if record_positions:
            store["positions"].append(p.copy())

    store = {k: [] for k in (
        "times", "kinetic", "potential", "momentum", "com",
        "angular_momentum", "positions",
    )}

    record(0, pos, vel, store)
    for step_idx in range(1, n_steps + 1):
        pos, vel = integrator.step(pos, vel, mass, dt, accel_fn)
        if step_idx % record_every == 0:
            record(step_idx, pos, vel, store)

    kinetic = np.array(store["kinetic"])
    potential = np.array(store["potential"])
    history = History(
        times=np.array(store["times"]),
        positions=np.array(store["positions"]) if record_positions else None,
        energy=kinetic + potential,
        kinetic=kinetic,
        potential=potential,
        momentum=np.array(store["momentum"]),
        com=np.array(store["com"]),
        angular_momentum=np.array(store["angular_momentum"]),
    )
    return State(pos, vel, mass), history
