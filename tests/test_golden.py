"""Golden / regression test: a fixed deterministic run must not silently change.

A short, fully-specified leapfrog simulation (literal initial conditions, fixed
dt and step count, default G = 4*pi^2) is compared against a stored reference
final state. This catches *unintended* changes to the physics or integrator:
any edit that perturbs the trajectory will trip this test.

Two complementary checks
------------------------
1. np.allclose against a stored .npz (the ROBUST primary check). Floating-point
   results can differ in the last bit or two across NumPy versions / BLAS /
   platforms, so an exact bit-for-bit comparison would be brittle. We instead
   require agreement to atol=1e-9, rtol=1e-7 -- far tighter than any physically
   meaningful change, yet tolerant of last-bit platform noise.

2. A SHA-256 of the arrays rounded to 9 decimals (a fast bit-stability
   tripwire). Rounding to 9 decimals absorbs the same last-bit noise before
   hashing, so on the same NumPy/platform the hash is stable. If the hash
   changes but np.allclose still passes, that is informative (platform/rounding
   boundary), so the hash assertion is kept SEPARATE and documented rather than
   used as the sole gate.

Regenerating the golden (only when the physics changes ON PURPOSE)
------------------------------------------------------------------
Run, from the repo root:

    python -c "import numpy as np, hashlib; \
from src.simulation import State, simulate; \
from src.integrators import get_integrator; from src.units import G; \
pos=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.5,0.]]); \
vel=np.array([[0.,0.,0.],[0.,6.2831853,0.],[-5.0,0.,0.]]); \
mass=np.array([1.0,3.0e-6,1.0e-3]); \
fs,_=simulate(State(pos,vel,mass), get_integrator('leapfrog'), dt=1e-3, n_steps=1000, G=G, record_positions=False); \
np.savez('tests/golden/golden_3body_leapfrog.npz', pos=fs.pos, vel=fs.vel); \
print(hashlib.sha256(np.round(np.concatenate([fs.pos.ravel(),fs.vel.ravel()]),9).tobytes()).hexdigest())"

then paste the printed hash into GOLDEN_HASH below. Do this ONLY when a physics
change is intentional, and explain it in the commit message.
"""

import hashlib
import os

import numpy as np

from src.integrators import get_integrator
from src.simulation import State, simulate
from src.units import G

_GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "golden", "golden_3body_leapfrog.npz")

# SHA-256 of round(concat(pos, vel), 9).tobytes() for the reference run.
GOLDEN_HASH = "f6fd848655867e1a39d893eacd2dfa3c5c92c3186de38fd6b56a8169683f4679"


def _golden_run():
    """The fixed deterministic reference simulation. MUST match the docstring."""
    pos = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1.5, 0.]])
    vel = np.array([[0., 0., 0.], [0., 6.2831853, 0.], [-5.0, 0., 0.]])
    mass = np.array([1.0, 3.0e-6, 1.0e-3])
    final, _ = simulate(State(pos, vel, mass), get_integrator("leapfrog"),
                        dt=1e-3, n_steps=1000, G=G, record_positions=False)
    return final


def test_golden_final_state_matches_reference():
    """Final pos/vel match the stored .npz within atol=1e-9, rtol=1e-7."""
    assert os.path.exists(_GOLDEN), (
        f"golden reference missing: {_GOLDEN}. See module docstring to regenerate."
    )
    ref = np.load(_GOLDEN)
    final = _golden_run()
    assert np.allclose(final.pos, ref["pos"], atol=1e-9, rtol=1e-7), \
        "golden position regression"
    assert np.allclose(final.vel, ref["vel"], atol=1e-9, rtol=1e-7), \
        "golden velocity regression"


def test_golden_hash_bit_stable():
    """SHA-256 of the round-9 arrays matches (bit-stability tripwire).

    On the same NumPy/platform this is exact. If it ever fails while
    test_golden_final_state_matches_reference still passes, the change is
    last-bit platform noise, not a physics regression -- regenerate the hash.
    """
    final = _golden_run()
    arr = np.concatenate([final.pos.ravel(), final.vel.ravel()])
    digest = hashlib.sha256(np.round(arr, 9).tobytes()).hexdigest()
    assert digest == GOLDEN_HASH, (
        f"hash regression: got {digest}, expected {GOLDEN_HASH}. "
        "If a physics change was intentional, regenerate per the module docstring."
    )


def test_golden_run_is_deterministic():
    """Re-running the golden simulation is bit-identical (no hidden randomness)."""
    a = _golden_run()
    b = _golden_run()
    assert np.array_equal(a.pos, b.pos)
    assert np.array_equal(a.vel, b.vel)
