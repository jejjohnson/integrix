# Integral operators

An integral operator with kernel $k$ and a measure $\mu$ is $(\mathcal{K} f)(\vect{x}) = \int k(\vect{x}, \vect{s}) f(\vect{s}) \mathrm{d}\mu(\vect{s})$. On a rule with nodes $\vect{s}_j$ and weights $w_j$ it becomes $(\mathcal{K} f)(\vect{x}_i) \approx \sum_j k(\vect{x}_i, \vect{s}_j) w_j f(\vect{s}_j)$, the quadrature method. `IntegralOperator` applies it at any $M$ targets for any `KernelLike` kernel and any functax rule, in blocks of `chunk` targets mapped with `jax.lax.map`, so memory is $O(\text{chunk} \times N)$ and the $M \times N$ kernel matrix is never formed. A kernel with exact features $\phi$, $k(\vect{x}, \vect{x}') = \phi(\vect{x})^\top \phi(\vect{x}')$, takes the low-rank path $\phi(\vect{x})^\top (\mat{\Phi}_s^\top (\vect{w} \odot \vect{f}))$ instead.

The adjoint has the transposed kernel $k^*(\vect{s}, \vect{x}) = k(\vect{x}, \vect{s})$. On rules the measures become diagonal weights, and the $L^2$ adjoint of $\mat{K}\mat{W}$ between a target rule with weights $\mat{V}$ and the node rule is $\mat{W}^{-1} (\mat{K}\mat{W})^\top \mat{V}$. `adjoint` returns the plain transpose $(\mat{K}\mat{W})^\top \vect{r}$, which is the reverse-mode derivative of the forward pass (each block's kernel matrix is recomputed on the backward pass, so reverse mode keeps the forward pass's memory, and forward mode and Hessians work too), and `weighted_adjoint` returns the $L^2$ one. `operator()` gives a lineax view for solves.

The kernel mean of [Expectations](expect.md) is $\mathcal{K}$ applied to the constant 1 under a probability measure. With an RBF of length 0.2 and a 32-node Gauss–Legendre rule on $[0, 1]$, `IntegralOperator(kernel, rule, targets)(ones)` matches `kernel_mean(kernel, Box(0, 1), targets)` to $10^{-12}$, which the tests check.

`convolution` applies a translation-invariant kernel (one with `is_translation_invariant = True`) on a regular grid by FFT, with the sum stopping at the grid's edge (`"constant"`) or wrapping around a periodic domain (`"wrap"`); any other kernel gets a dense `IntegralOperator` on the grid.

The operator lives in integrix rather than beside functax's kernel interpolation plans (geostack's open question GS-O1): it sums a kernel against a rule, and its relatives (the kernel means, Bayesian quadrature, and the Fredholm and Volterra operators that build on it) are here. The design is [`missing_operators.md`](https://github.com/jejjohnson/geostack/blob/main/docs/design/missing_operators.md) in geostack.

::: integrix.operator
