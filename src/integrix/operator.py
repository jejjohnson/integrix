"""Integral operators: a kernel summed against a rule, applied without forming K.

`IntegralOperator` is (𝒦f)(xᵢ) ≈ ∑ⱼ k(xᵢ, sⱼ) wⱼ f(sⱼ) for any `KernelLike`
kernel k and a functax rule (sⱼ, wⱼ), applied in blocks of targets, with its
transpose `adjoint`, its L² `weighted_adjoint` and a lineax view.
`convolution` applies a translation-invariant kernel on a regular grid by
FFT. The kernel mean of `integrix.expect` is 𝒦 applied to the constant 1.
`solve_second_kind` solves the Fredholm equation u − λ𝒦u = f by the
quadrature method and returns a `SecondKindSolution` with its Nyström
interpolant.
"""

from __future__ import annotations

from integrix._src.operator._fredholm import SecondKindSolution, solve_second_kind
from integrix._src.operator._integral import IntegralOperator, convolution


__all__ = [
    "IntegralOperator",
    "SecondKindSolution",
    "convolution",
    "solve_second_kind",
]
