"""Shared pytest fixtures and path bootstrap for the test suite.

Putting the repo root on sys.path here means individual test modules can simply
`from src... import ...` without repeating the boilerplate that test_smoke.py
carries for standalone execution.
"""

import os
import sys

import numpy as np
import pytest

# Repo root = parent of this tests/ directory. Prepend so `import src` works.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def random_system(n=5, seed=0, vel_scale=0.1):
    """Deterministic random N-body state arrays (pos[N,3], vel[N,3], mass[N]).

    Mirrors the helper in test_smoke.py so conservation/property tests share
    one definition of "a small random system". Seeded for reproducibility.
    """
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((n, 3))
    vel = rng.standard_normal((n, 3)) * vel_scale
    mass = rng.uniform(0.1, 2.0, size=n)
    return pos, vel, mass


@pytest.fixture
def rng():
    """A fresh seeded NumPy Generator (seed 12345) for reproducible tests."""
    return np.random.default_rng(12345)
