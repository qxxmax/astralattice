"""ASTRA: action-based stochastic transport for lattice field theory.

Modules: ``u1`` (2d compact U(1)), ``su3`` (2d SU(3)), ``exact`` (exact 2d SU(N) references),
``double_well`` (lost-mode recovery toy), ``phi4`` (2d phi^4) and ``smc`` (weights and resampling).
"""
from . import smc, u1, su3, exact, double_well, phi4  # noqa: F401

__version__ = "1.0.0"
