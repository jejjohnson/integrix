# Changelog

## [0.0.20](https://github.com/jejjohnson/integrix/compare/v0.0.19...v0.0.20) (2026-12-30)


### Features

* **march:** add order and matrix_free to imex_solver ([#175](https://github.com/jejjohnson/integrix/issues/175)) ([55aa4bb](https://github.com/jejjohnson/integrix/commit/55aa4bb16b9d0234eea94039b95e0bd71e70df52))


### Bug Fixes

* **march:** keep the ode filter's gradient finite where the residual is zero ([#172](https://github.com/jejjohnson/integrix/issues/172)) ([5c33ede](https://github.com/jejjohnson/integrix/commit/5c33edea75b9717f981d558c74d8e2c89a9769ac))
* **march:** third-order values between steps for RK3SSP ([#174](https://github.com/jejjohnson/integrix/issues/174)) ([8430983](https://github.com/jejjohnson/integrix/commit/8430983a201320f1de1ed2d7baf2da4d75770019))

## [0.0.19](https://github.com/jejjohnson/integrix/compare/v0.0.18...v0.0.19) (2026-12-24)


### Features

* **march:** stable_step takes a biharmonic diffusivity ([#170](https://github.com/jejjohnson/integrix/issues/170)) ([54825b4](https://github.com/jejjohnson/integrix/commit/54825b4f2031177be11f694021939b71e37f9b4d)), refs [#113](https://github.com/jejjohnson/integrix/issues/113)
* **special:** add exprel, the stable (eˣ − 1)/x ([#168](https://github.com/jejjohnson/integrix/issues/168)) ([7519788](https://github.com/jejjohnson/integrix/commit/7519788d5af233429a31104adf63b60c94ecf651)), refs [#111](https://github.com/jejjohnson/integrix/issues/111)

## [0.0.18](https://github.com/jejjohnson/integrix/compare/v0.0.17...v0.0.18) (2026-12-05)


### Bug Fixes

* **operator:** check a concrete VolterraOperator decay in NumPy, so it builds under jax.jit ([#145](https://github.com/jejjohnson/integrix/issues/145)) ([f3b5b40](https://github.com/jejjohnson/integrix/commit/f3b5b40252dd742cd67bd38bbcc419cb6994eafe)), closes [#144](https://github.com/jejjohnson/integrix/issues/144)

## [0.0.17](https://github.com/jejjohnson/integrix/compare/v0.0.16...v0.0.17) (2026-12-05)


### Features

* **green:** add integrix.green with free-space Poisson, screened-Poisson and heat kernels ([#140](https://github.com/jejjohnson/integrix/issues/140)) ([a3b4bba](https://github.com/jejjohnson/integrix/commit/a3b4bbac3d423ee7a520d46b8b71bef5a4b6bac2)), closes [#136](https://github.com/jejjohnson/integrix/issues/136)
* **operator:** add IntegralOperator on a functax rule and a KernelLike kernel, with convolution ([#139](https://github.com/jejjohnson/integrix/issues/139)) ([e3e03b6](https://github.com/jejjohnson/integrix/commit/e3e03b671cb6cc53f0922c3cdf29acaf8fe9f244)), closes [#135](https://github.com/jejjohnson/integrix/issues/135)
* **operator:** add solve_second_kind for Fredholm equations, with the Nyström interpolant ([#141](https://github.com/jejjohnson/integrix/issues/141)) ([14bf6a9](https://github.com/jejjohnson/integrix/commit/14bf6a990290ffd6defb5166bc42feb7aaae57f1)), closes [#137](https://github.com/jejjohnson/integrix/issues/137)
* **operator:** add VolterraOperator, a causal integral operator with an exponential kernel ([#142](https://github.com/jejjohnson/integrix/issues/142)) ([6a892c7](https://github.com/jejjohnson/integrix/commit/6a892c7d8652403c350be24df0a4014d2cb115f4)), closes [#138](https://github.com/jejjohnson/integrix/issues/138)

## [0.0.16](https://github.com/jejjohnson/integrix/compare/v0.0.15...v0.0.16) (2026-12-04)


### Features

* **expect:** resample_systematic and its siblings turn a weighted cloud into an equally weighted one ([#133](https://github.com/jejjohnson/integrix/issues/133)) ([6c21e2f](https://github.com/jejjohnson/integrix/commit/6c21e2f407cfaab6eb0a74310b268031f86814bb))

## [0.0.15](https://github.com/jejjohnson/integrix/compare/v0.0.14...v0.0.15) (2026-12-03)


### Features

* **march:** an ODE filter returns a Gaussian over the solution of an initial-value problem ([#130](https://github.com/jejjohnson/integrix/issues/130)) ([b7c68f0](https://github.com/jejjohnson/integrix/commit/b7c68f079052b923f23d46f9a2a8d8e389f456a7))
* **march:** taylor_coefficients gives an initial-value problem's first q derivatives by Taylor mode ([#128](https://github.com/jejjohnson/integrix/issues/128)) ([3039af0](https://github.com/jejjohnson/integrix/commit/3039af01941656a0d26f72898f5d7107d3cbcbdb)), closes [#123](https://github.com/jejjohnson/integrix/issues/123)

## [0.0.14](https://github.com/jejjohnson/integrix/compare/v0.0.13...v0.0.14) (2026-12-02)


### Features

* **expect:** bayes_quad returns an integral with a posterior standard deviation ([#127](https://github.com/jejjohnson/integrix/issues/127)) ([e13d871](https://github.com/jejjohnson/integrix/commit/e13d8711046c559c48f41e64b449e3b2a5914c12)), closes [#122](https://github.com/jejjohnson/integrix/issues/122)
* **expect:** the Gaussian kernel expectations move in from gaussx ([#125](https://github.com/jejjohnson/integrix/issues/125)) ([494ebed](https://github.com/jejjohnson/integrix/commit/494ebedc7d67c75883312a8536fffa59a1c28a58)), closes [#121](https://github.com/jejjohnson/integrix/issues/121)

## [0.0.13](https://github.com/jejjohnson/integrix/compare/v0.0.12...v0.0.13) (2026-11-27)


### Bug Fixes

* **deps:** functax v0.0.15, so tracerax resolves the functax it bins with ([#118](https://github.com/jejjohnson/integrix/issues/118)) ([9f74872](https://github.com/jejjohnson/integrix/commit/9f7487292231356ad7cc0714c3923177e0ce4a98))

## [0.0.12](https://github.com/jejjohnson/integrix/compare/v0.0.11...v0.0.12) (2026-11-27)


### Features

* **adjoint:** scan_for gives the scan of an adjoint, and refuses one it does not know ([#114](https://github.com/jejjohnson/integrix/issues/114)) ([8710cc8](https://github.com/jejjohnson/integrix/commit/8710cc8752db0f05ab1e95b9a35efb2a9d7f6f5b))
* **march:** count_steps and step_lengths split a span into steps without a step of zero length ([#115](https://github.com/jejjohnson/integrix/issues/115)) ([a53acc6](https://github.com/jejjohnson/integrix/commit/a53acc630bf5f3b2599aa355e0217517d78e2aff))
* **march:** erk_step takes one explicit Runge–Kutta step from any tableau, with time and a step per element ([#116](https://github.com/jejjohnson/integrix/issues/116)) ([926ee02](https://github.com/jejjohnson/integrix/commit/926ee023476e445aae86c74ad6650f3a8ec6eb58))

## [0.0.11](https://github.com/jejjohnson/integrix/compare/v0.0.10...v0.0.11) (2026-11-25)


### Features

* **march:** add DiffraxForwardModel, moved from pipekit-jax ([#104](https://github.com/jejjohnson/integrix/issues/104)) ([b0c1c5d](https://github.com/jejjohnson/integrix/commit/b0c1c5d8da170ce8eb8d5183cef3760fa9d6a530))

## [0.0.10](https://github.com/jejjohnson/integrix/compare/v0.0.9...v0.0.10) (2026-11-23)


### Features

* **march:** sampled forcings and controls are read through any functax scheme, as a diffrax path ([#99](https://github.com/jejjohnson/integrix/issues/99)) ([ed5edfd](https://github.com/jejjohnson/integrix/commit/ed5edfdb31a45418c2fc54d4744c6cf52e6c493a)), closes [#97](https://github.com/jejjohnson/integrix/issues/97)

## [0.0.9](https://github.com/jejjohnson/integrix/compare/v0.0.8...v0.0.9) (2026-11-21)


### Bug Fixes

* **march:** the semi-Lagrangian solver runs under diffeqsolve with a velocity that reads only points ([#95](https://github.com/jejjohnson/integrix/issues/95)) ([cd2c2fc](https://github.com/jejjohnson/integrix/commit/cd2c2fcd09b0a1944417d07f460018f47cb4545e))

## [0.0.8](https://github.com/jejjohnson/integrix/compare/v0.0.7...v0.0.8) (2026-11-21)


### Features

* **march:** a semi-Lagrangian step reads any functax plan at second-order departure points ([#93](https://github.com/jejjohnson/integrix/issues/93)) ([5e4a8bf](https://github.com/jejjohnson/integrix/commit/5e4a8bf1d9cfb1ee52632f144f3a962bef1ad28a)), closes [#92](https://github.com/jejjohnson/integrix/issues/92)

## [0.0.7](https://github.com/jejjohnson/integrix/compare/v0.0.6...v0.0.7) (2026-11-19)


### Features

* **plugins:** a Claude Code plugin with a skill shelf and contract cards for integrix ([#85](https://github.com/jejjohnson/integrix/issues/85)) ([d42d485](https://github.com/jejjohnson/integrix/commit/d42d4856012108a906f631e3f11b28e8b2f93c3b))

## [0.0.6](https://github.com/jejjohnson/integrix/compare/v0.0.5...v0.0.6) (2026-11-19)


### Bug Fixes

* **deps:** take cell areas from functax 0.0.11 ([#81](https://github.com/jejjohnson/integrix/issues/81)) ([1cd85df](https://github.com/jejjohnson/integrix/commit/1cd85dfbe075379aaffb91352ab3517ecade9d49))

## [0.0.5](https://github.com/jejjohnson/integrix/compare/v0.0.4...v0.0.5) (2026-11-10)


### Features

* **expect:** add the effective sample size and Pareto-smoothed log weights ([#74](https://github.com/jejjohnson/integrix/issues/74)) ([4701af4](https://github.com/jejjohnson/integrix/commit/4701af4c60fbaa2edfcfa99050effd8d2a49403d))
* **rule, expect:** add log-space integration ([#73](https://github.com/jejjohnson/integrix/issues/73)) ([7438f7b](https://github.com/jejjohnson/integrix/commit/7438f7b8b95b828793d3db10cda6d0b9166e80f1))

## [0.0.4](https://github.com/jejjohnson/integrix/compare/v0.0.3...v0.0.4) (2026-11-10)


### Features

* **rule:** accept a batch of weight functions in weighted_mean ([#62](https://github.com/jejjohnson/integrix/issues/62)) ([b3921c9](https://github.com/jejjohnson/integrix/commit/b3921c9316333f104e9aa38c8647f4aaa2ad3ceb))
* **rule:** add where= and nan_policy= to integrate and weighted_mean ([#61](https://github.com/jejjohnson/integrix/issues/61)) ([4f2e4ce](https://github.com/jejjohnson/integrix/commit/4f2e4ce4a4b3d62fd9507d4e0af4a7675fc8cb1c))

## [0.0.3](https://github.com/jejjohnson/integrix/compare/v0.0.2...v0.0.3) (2026-11-10)


### Features

* **adapt:** add adaptive Gauss–Kronrod with a static buffer and a custom JVP ([#43](https://github.com/jejjohnson/integrix/issues/43)) ([4d7773f](https://github.com/jejjohnson/integrix/commit/4d7773fdef402073092a4f5709072c5e4d39593f)), closes [#24](https://github.com/jejjohnson/integrix/issues/24)
* **adapt:** add tanh–sinh, Romberg and cumulative adaptive integrals ([#44](https://github.com/jejjohnson/integrix/issues/44)) ([1c7abf3](https://github.com/jejjohnson/integrix/commit/1c7abf35a90836a5add200b3d68c91b3af5f919d)), closes [#25](https://github.com/jejjohnson/integrix/issues/25)
* **adjoint:** add Checkpointed and checkpointed_scan, and wire adjoint= into run ([#41](https://github.com/jejjohnson/integrix/issues/41)) ([3d83215](https://github.com/jejjohnson/integrix/commit/3d83215f014a01de449a7b69ba57e4ef5e11ef5a)), closes [#23](https://github.com/jejjohnson/integrix/issues/23)
* **adjoint:** add Truncated and to_diffrax_adjoint from pipekit-jax ([#39](https://github.com/jejjohnson/integrix/issues/39)) ([7d9045e](https://github.com/jejjohnson/integrix/commit/7d9045e1370837bce6881de82d76170a919c54b1))
* **expect:** add Monte Carlo, randomised quasi-Monte Carlo and importance sampling ([#45](https://github.com/jejjohnson/integrix/issues/45)) ([ce5aa00](https://github.com/jejjohnson/integrix/commit/ce5aa001cf2f1e4f2f0dc4d31313428682a9545a)), closes [#27](https://github.com/jejjohnson/integrix/issues/27)

## [0.0.2](https://github.com/jejjohnson/integrix/compare/v0.0.1...v0.0.2) (2026-11-09)


### Features

* **march:** add AbstractStepper and run, with the AB2, leapfrog-RAF and split-explicit loops ([#35](https://github.com/jejjohnson/integrix/issues/35)) ([d68f87c](https://github.com/jejjohnson/integrix/commit/d68f87c079f6e7bcb032e97edffeac288fb4a850)), closes [#20](https://github.com/jejjohnson/integrix/issues/20)
* **march:** add the eight diffrax-solver steppers and their pure step functions ([#34](https://github.com/jejjohnson/integrix/issues/34)) ([0b0c4d0](https://github.com/jejjohnson/integrix/commit/0b0c4d0b18404b83a7218be85372789031556ff5)), closes [#19](https://github.com/jejjohnson/integrix/issues/19)
* **march:** add the IMEX solver, step-size control and the CFL bound from sesmax-core ([#36](https://github.com/jejjohnson/integrix/issues/36)) ([a985b85](https://github.com/jejjohnson/integrix/commit/a985b85c56400a15cac0986e6c73fb24a013f587)), closes [#21](https://github.com/jejjohnson/integrix/issues/21)
* **rule:** add integrate and weighted_mean, weights against samples over any axes ([#30](https://github.com/jejjohnson/integrix/issues/30)) ([e17b2f6](https://github.com/jejjohnson/integrix/commit/e17b2f6d6855068ca4776bd73e61575464148725)), closes [#16](https://github.com/jejjohnson/integrix/issues/16)
* **scan:** add cumulative, running integrals forward and reverse by associative_scan ([#31](https://github.com/jejjohnson/integrix/issues/31)) ([d356c11](https://github.com/jejjohnson/integrix/commit/d356c1117c101e1222c9bc0a1d9f8b9841997a63)), closes [#17](https://github.com/jejjohnson/integrix/issues/17)

## Changelog
