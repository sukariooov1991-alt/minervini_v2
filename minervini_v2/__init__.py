"""
Minervini V2 package.

Keep package import side-effect free so server.py can load .env before the
scanner and its data/configuration modules are imported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from minervini_v2.scanner import MinerviniScanner

__all__ = ["MinerviniScanner"]


def __getattr__(name: str) -> Any:
    if name == "MinerviniScanner":
        from minervini_v2.scanner import MinerviniScanner

        return MinerviniScanner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
