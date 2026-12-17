"""Replaceable computer-vision backends."""

from .base import PerceptionBackend
from .fake import FakePerceptionBackend

__all__ = ["FakePerceptionBackend", "PerceptionBackend"]

