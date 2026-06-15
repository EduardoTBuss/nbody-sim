"""Pluggable time integrators behind a common interface.

This is the central design decision of the project: every integrator exposes
the same `step` method, so swapping the time-stepping scheme is a one-line
change in client code. This enables the comparative energy-drift experiment
(symplectic vs non-symplectic).

Interface
---------
    Integrator.step(pos, vel, mass, dt, accel_fn) -> (pos_new, vel_new)

where `accel_fn(pos) -> acc[N, 3]` returns the accelerations for a given set of
positions. The integrator never knows about the force law; it only calls back.

Order / symplecticity summary
------------------------------
    ExplicitEuler        : 1st order, NOT symplectic. Energy grows secularly
                           (spirals out). Included on purpose as a contrast.
    SemiImplicitEuler    : 1st order, symplectic. Energy bounded (oscillates).
    Leapfrog (Verlet)    : 2nd order, symplectic, time-reversible. DEFAULT.
                           Local error O(dt^3) per step, global O(dt^2); energy
                           error bounded for all time on periodic orbits.
    RK4                  : 4th order, NOT symplectic. Tiny error short-term,
                           but energy drifts slowly (secularly) over many
                           orbits.
"""

from abc import ABC, abstractmethod

import numpy as np


class Integrator(ABC):
    """Common interface for one time step of the N-body ODE."""

    name = "base"

    @abstractmethod
    def step(self, pos, vel, mass, dt, accel_fn):
        """Advance state by dt. Returns (pos_new, vel_new) as new arrays."""
        raise NotImplementedError


class ExplicitEuler(Integrator):
    """Forward (explicit) Euler -- 1st order, NON-symplectic.

        x_{n+1} = x_n + v_n * dt
        v_{n+1} = v_n + a(x_n) * dt    (acceleration at the OLD position)

    The velocity update lags the position update, which pumps energy into a
    bound orbit: it spirals outward. Kept as the negative control.
    """

    name = "euler"

    def step(self, pos, vel, mass, dt, accel_fn):
        acc = accel_fn(pos)
        pos_new = pos + vel * dt
        vel_new = vel + acc * dt
        return pos_new, vel_new


class SemiImplicitEuler(Integrator):
    """Semi-implicit (symplectic) Euler -- 1st order, symplectic.

        v_{n+1} = v_n + a(x_n) * dt
        x_{n+1} = x_n + v_{n+1} * dt    (uses the UPDATED velocity)

    The single line change of using the new velocity for the position update
    makes the scheme symplectic, so the energy stays bounded.
    """

    name = "semi_implicit_euler"

    def step(self, pos, vel, mass, dt, accel_fn):
        acc = accel_fn(pos)
        vel_new = vel + acc * dt
        pos_new = pos + vel_new * dt
        return pos_new, vel_new


class Leapfrog(Integrator):
    """Velocity Verlet / leapfrog -- 2nd order, symplectic (DEFAULT).

    Kick-drift-kick form:

        v_{n+1/2} = v_n      + 1/2 * a(x_n)     * dt     (half kick)
        x_{n+1}   = x_n      +       v_{n+1/2}  * dt     (full drift)
        v_{n+1}   = v_{n+1/2}+ 1/2 * a(x_{n+1}) * dt     (half kick)

    Time-reversible and symplectic: the energy error is bounded and oscillatory
    for all time on a periodic orbit, with no secular growth. Costs two force
    evaluations per step, but the second can be reused as the first of the next
    step (we don't bother with that micro-optimization here for clarity).
    """

    name = "leapfrog"

    def step(self, pos, vel, mass, dt, accel_fn):
        acc = accel_fn(pos)                       # a(x_n)
        vel_half = vel + 0.5 * acc * dt           # half kick
        pos_new = pos + vel_half * dt             # full drift
        acc_new = accel_fn(pos_new)               # a(x_{n+1})
        vel_new = vel_half + 0.5 * acc_new * dt   # half kick
        return pos_new, vel_new


class RK4(Integrator):
    """Classic 4th-order Runge-Kutta over the 1st-order system, NON-symplectic.

    State y = (x, v),  y' = f(y) = (v, a(x)). Standard RK4:

        k1 = f(y)
        k2 = f(y + dt/2 * k1)
        k3 = f(y + dt/2 * k2)
        k4 = f(y + dt   * k3)
        y_{n+1} = y_n + dt/6 * (k1 + 2 k2 + 2 k3 + k4)

    Highest local accuracy here (O(dt^5) local, O(dt^4) global), excellent for
    short-time trajectories, but not symplectic: total energy drifts slowly
    (secularly) over many orbital periods.
    """

    name = "rk4"

    @staticmethod
    def _deriv(pos, vel, accel_fn):
        # y' = (dx/dt, dv/dt) = (v, a(x))
        return vel, accel_fn(pos)

    def step(self, pos, vel, mass, dt, accel_fn):
        d = self._deriv

        k1_x, k1_v = d(pos, vel, accel_fn)
        k2_x, k2_v = d(pos + 0.5 * dt * k1_x, vel + 0.5 * dt * k1_v, accel_fn)
        k3_x, k3_v = d(pos + 0.5 * dt * k2_x, vel + 0.5 * dt * k2_v, accel_fn)
        k4_x, k4_v = d(pos + dt * k3_x, vel + dt * k3_v, accel_fn)

        pos_new = pos + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
        vel_new = vel + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        return pos_new, vel_new


# Registry so client code / experiments can select by name.
INTEGRATORS = {
    ExplicitEuler.name: ExplicitEuler,
    SemiImplicitEuler.name: SemiImplicitEuler,
    Leapfrog.name: Leapfrog,
    RK4.name: RK4,
}


def get_integrator(name):
    """Return an integrator instance by registry name (e.g. 'leapfrog')."""
    if name not in INTEGRATORS:
        raise KeyError(
            f"unknown integrator {name!r}; available: {sorted(INTEGRATORS)}"
        )
    return INTEGRATORS[name]()
