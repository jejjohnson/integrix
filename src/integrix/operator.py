"""Integral operators: a kernel summed against a rule, applied without forming K.

`IntegralOperator` is (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ f(sⱼ) for any `KernelLike`
kernel k and a functax rule (sⱼ, wⱼ), applied in blocks of targets, with its
transpose `adjoint`, its L² `weighted_adjoint` and a lineax view.
`convolution` applies a translation-invariant kernel on a regular grid by
FFT. The kernel mean of `integrix.expect` is 𝒦 applied to the constant 1.
`solve_second_kind` solves the Fredholm equation u − λ𝒦u = f by the
quadrature method and returns a `SecondKindSolution` with its Nyström
interpolant. `VolterraOperator` is the causal operator with an exponential
kernel, (𝒱f)(t) = ∫ α e^(−β(t − s)) f(s) ds up to t, as a one-state scan,
and `causal_quadrature` its dense fallback for any kernel.
"""

from __future__ import annotations

from integrix._src.operator._fredholm import SecondKindSolution, solve_second_kind
from integrix._src.operator._integral import IntegralOperator, convolution
from integrix._src.operator._volterra import VolterraOperator, causal_quadrature


__all__ = [
    "IntegralOperator",
    "SecondKindSolution",
    "VolterraOperator",
    "causal_quadrature",
    "convolution",
    "solve_second_kind",
]
