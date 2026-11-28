"""Superfiltering transfer: weak-model Instruction-Following Difficulty."""

from .adapter import SuperfilteringSelector
from .ifd import IFDResult, ifd_from_losses, is_eligible, rank_and_take

__all__ = ["SuperfilteringSelector", "IFDResult", "ifd_from_losses", "is_eligible", "rank_and_take"]
