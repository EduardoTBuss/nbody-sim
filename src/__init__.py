"""N-body gravitational simulator -- numerical core.

Modules
-------
units        : astronomical unit system (G = 4*pi^2) and constants.
forces       : vectorized O(N^2) gravitational accelerations with softening.
integrators  : pluggable time integrators (Euler, semi-implicit, leapfrog, RK4).
diagnostics  : conserved quantities (energy, momentum, angular momentum, CoM).
simulation   : simulation engine (decoupled from rendering).
initial_conditions : helpers to build standard initial states.
"""
