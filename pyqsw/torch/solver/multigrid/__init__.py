"""Torch multigrid compatibility exports (Legacy; Strict deprecated N/A)."""
from .legacy_multigrid import LegacyMultigrid as LegacyMultigrid
from .. import StrictMultigrid as StrictMultigrid

__all__ = ["LegacyMultigrid", "StrictMultigrid"]
