from __future__ import annotations

from typing import Any

__all__ = ["build_loss"]


def build_loss(*args: Any, **kwargs: Any):
    from .classification import build_loss as _build_loss

    return _build_loss(*args, **kwargs)
