"""Special functions defined by an integral, stable where the closed form is not.

`exprel` is (eˣ − 1)/x = ∫₀¹ e^{xs} ds, which the closed form loses to
cancellation near x = 0.
"""

from __future__ import annotations

from integrix._src.special._exprel import exprel


__all__ = [
    "exprel",
]
