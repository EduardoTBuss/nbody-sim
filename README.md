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
| `data_loader.py` | real Solar System state from JPL Horizons (cached, offline fallback) |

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

## Run Milestone 2 (real Solar System)

```bash
python -m experiments.marco2_solar_system
```

Loads the Sun + 8 planets at epoch **J2000** from **JPL Horizons** (via
`astroquery`), converts to AU/year/M_sun, and integrates 100 years with leapfrog.

- **Caching:** the first run queries Horizons and writes
  `data/cache/solar_system_J2000.npz`; subsequent runs load from that cache and
  never touch the network (`force_refresh=True` to re-query).
- **Offline fallback:** if `astroquery` or the network is unavailable, embedded
  *approximate* J2000 vectors are used so the simulation still runs anywhere
  (clearly flagged on stdout; not ephemeris-grade).
- Saves `experiments/marco2_solar_system.png` (orbits + energy drift) and the
  trajectory history `data/cache/marco2_trajectory.npz` for a future renderer.

Measured inner-planet periods (Horizons data, 100-yr leapfrog run) vs. real:

| Planet | Measured | Real | Error |
|---|---|---|---|
| Mercury | 0.24092 | 0.2408 | 0.05% |
| Venus | 0.61519 | 0.6152 | 0.002% |
| Earth | 0.99995 | 1.0000 | 0.005% |
| Mars | 1.88004 | 1.8808 | 0.04% |

Conservation: `max |dE/E| = 3.5e-7` (bounded), `|dL/L| = 3.5e-14`,
`CoM drift = 1e-14 AU`.

## Signature experiment: integrator energy drift

```bash
python -m experiments.energy_drift_comparison
```

Integrates the same eccentric Sun-Earth orbit for ~400 orbits with all four
schemes and plots `|dE/E0|(t)` (log-y). Saves the headline figure
`experiments/energy_drift_comparison.png`. Final relative drift:

| Integrator | Final \|dE/E0\| |
|---|---|
| RK4 (4th, non-sympl.) | 2.9e-7 |
| Leapfrog/Verlet (2nd, sympl.) | 7.5e-6 |
| Semi-implicit Euler (1st, sympl.) | 2.5e-3 |
| Explicit Euler (1st, non-sympl.) | **9.1e-1** (orbit spirals out) |

The symplectic schemes stay bounded; explicit Euler grows secularly to ~91%.

## Visualization (Milestone 3): space-grade 2D Pygame renderer

```bash
python -m experiments.visualize                     # live integration (default)
python -m experiments.visualize --mode replay       # play the cached trajectory
python -m experiments.visualize --view full         # full system (out to Neptune)
python -m experiments.visualize --integrator rk4    # start on a different scheme
```

![Solar System — inner view](assets/screenshot.png)

The renderer (`src/render.py`) is **100% decoupled from the physics**: it never
reimplements gravity or time-stepping. Every position it draws comes from the
existing engine — live integration calls `integrators.get_integrator(name).step`
with accelerations from `forces.accelerations`, and the live `|dE/E0|` HUD readout
comes straight from `diagnostics.total_energy`. Two modes:

- **live** — one engine step per (sub)frame from the `data_loader` initial state.
  Cycle the integrator on the fly (`I`) to *watch* symplectic vs. non-symplectic
  stability diverge in the energy readout.
- **replay** — plays back `data/cache/marco2_trajectory.npz`. Falls back to live
  automatically if the cache is absent.

### Controls

| Key | Action | Key | Action |
|---|---|---|---|
| `SPACE` | pause / resume | `T` | toggle trails |
| `+` / `-` | faster / slower time | `L` | toggle labels |
| `I` | cycle integrator (euler→symplectic→leapfrog→rk4) | `C` | clear trails |
| `V` | toggle inner / full view | `R` | reset simulation |
| scroll | zoom | drag | pan |
| `H` | controls overlay | `ESC` / `Q` | quit |

### Headless capture (no display)

Renders frames offscreen and writes a PNG (and an optional GIF via Pillow) — used
to produce the README image on a machine without a window server:

```bash
python -m experiments.visualize --headless --frames 360 --substeps 40 \
    --view full --screenshot assets/screenshot_full.png --gif assets/orbits.gif
```

Visual identity: deep blue-black void with a seeded static star field, soft
anti-aliased glowing disks (sized by `log` of mass with a clickable minimum, not
real radii), fading per-body orbit trails, and a monospace mission-control HUD.

## Tests

```bash
python -m pytest tests/ -q          # or: python tests/test_smoke.py
```

Includes a finite-difference **gradient check** proving the acceleration equals
`-(1/m) * grad(U)`.
