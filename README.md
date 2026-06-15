# nbody-sim

N-body gravitational simulator (numerical core). Pure Python + NumPy, built
from scratch, validated by conservation laws.

## Units

Astronomical non-dimensional system: **AU / year / solar mass**, in which the
gravitational constant is exact:

```
G = 4 * pi^2
```

The Earth's circular orbit at 1 AU then has period 1 year and speed `2*pi`
AU/year. All constants live in `src/units.py` -- no magic numbers elsewhere.

## Layout

Structure of Arrays (SoA), 3D-ready (z = 0 for planar problems):

- `pos`  : `[N, 3]` positions (AU)
- `vel`  : `[N, 3]` velocities (AU/year)
- `mass` : `[N]`    masses (M_sun)

## Modules (`src/`)

| Module | Responsibility |
|---|---|
| `units.py` | unit system, constants, conversions (`G = 4*pi^2`) |
| `forces.py` | vectorized O(N^2) gravitational acceleration + Plummer softening |
| `integrators.py` | pluggable integrators: Euler, semi-implicit Euler, leapfrog (default), RK4 |
| `diagnostics.py` | conserved quantities: energy, momentum, angular momentum, CoM |
| `simulation.py` | engine + history recording (decoupled from rendering) |
| `initial_conditions.py` | scenario builders (e.g. Sun-Earth) |

### Integrator order / symplecticity

| Integrator | Order | Symplectic | Energy behavior |
|---|---|---|---|
| Explicit Euler | 1 | no | secular growth (spirals out) |
| Semi-implicit Euler | 1 | yes | bounded |
| Leapfrog / Velocity Verlet | 2 | yes | bounded, oscillatory (default) |
| RK4 | 4 | no | tiny short-term, slow secular drift |

Swapping integrators is a single line: `from src.integrators import Leapfrog`.

## Run Milestone 1

```bash
pip install -r requirements.txt
python -m experiments.marco1_two_body      # from repo root
```

Produces `experiments/energia_marco1.png` and prints the validation numbers
(measured period, leapfrog vs Euler energy drift, momentum/CoM/angular-momentum
conservation).

## Tests

```bash
python -m pytest tests/ -q          # or: python tests/test_smoke.py
```

Includes a finite-difference **gradient check** proving the acceleration equals
`-(1/m) * grad(U)`.
