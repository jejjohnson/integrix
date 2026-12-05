"""Green's functions: free-space kernels for −∇², κ² − ∇² and ∂_t − K∇².

`PoissonGreen`, `ScreenedPoissonGreen` and `HeatGreen` are `KernelLike`
kernels with a ``cell_average`` for coincident points; `green_operator`
builds the `integrix.operator.IntegralOperator` u(xᵢ) = ∑ⱼ G(xᵢ, sⱼ) wⱼ fⱼ
from one of them and a rule. Kernels with physics parameters (the Gaussian
plume) live with their physics, in plumax.
"""

from __future__ import annotations

from integrix._src.green._kernels import (
    HeatGreen,
    PoissonGreen,
    ScreenedPoissonGreen,
    green_operator,
)


__all__ = [
    "HeatGreen",
    "PoissonGreen",
    "ScreenedPoissonGreen",
    "green_operator",
]
