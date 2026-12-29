---
title: Add it up
subtitle: "Integrals and time stepping with integrix and diffrax: 50 notebooks in nine parts"
short_title: Contents of the series
description: "The contents of the integration tutorials for integrix: 50 notebooks in 19 chapters and nine parts, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

An integral is a sum: take some samples, give each one a weight, and add them up. Do it once and you have a total. Keep the running total and you have an optical depth or the path of a puff. Let the thing you add depend on the total so far, and you have an ocean model. This series follows that one idea from a column of air to a year in the sea, with [integrix](https://jejjohnson.github.io/integrix/) for the sums and [diffrax](https://docs.kidger.site/diffrax/) for the steps. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 24 notebooks with a ★ are the core path, which goes from one weighted sum to the gradient of a long simulation. It can be read alone and in order, and it needs no code that we don't have. If you only want time stepping, start at [Part V](#int-part-5), which stands on its own.

**Who does what.** functax says where the samples go and what they weigh. integrix adds them up, once, as a running total or through time. diffrax runs the time loop when the step has to adapt, and JAX differentiates all of it. Each chapter has an *Under the hood* paragraph that says who does what in that chapter.

**What the letters mean.** [One table](#int-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Where the proofs are.** The notebooks use an equation, show it working and then break it. The derivations are in integrix's mathematical reference, which starts at [the integral](../theory/01_integral.md), and every chapter links its pages.

**Status.** *New* means the notebook has not been written. *Rework* means that an example in our docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#int-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small version of the system it names.

(int-levels-roles)=
## Levels and roles

The whole series is one sentence: **add up samples with the right weights, put the samples where the error is, step forward in time when the samples aren't known yet, and run the whole thing backwards for its gradient.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the three applications of Part IX do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#int-ch1), [2](#int-ch2), [7](#int-ch7), [15](#int-ch15) | a weighted sum, a blur, a random push |
| adjective | what is it like, and what does that allow? | [11](#int-ch11), [13](#int-ch13) | stiff, conservative, energy-keeping |
| verb | what is done? | [3](#int-ch3), [8](#int-ch8), [14](#int-ch14) | step, keep a running total, differentiate |
| adverb | how, and what could you swap? | [4](#int-ch4), [5](#int-ch5), [9](#int-ch9), [12](#int-ch12) | adaptively, at random points, by following the ash cloud |
| noun phrase | what holds the answer? | [6](#int-ch6), [16](#int-ch16) | a belief about a sum, with its error bar |
| sentence | what does the whole thing do? | [17](#int-ch17) to [19](#int-ch19) | a year in the upper ocean, and which forcing mattered |

The adjectives matter most in Parts V and VI. "Stiff" describes the ocean column's equation, and it decides which adverbs you may use: an explicit step blows up, whereas an implicit one doesn't. [Chapter 10](#int-ch10) is marked **mixed**, because it takes one solve apart and its pieces have different roles: the term is a noun, the solver and the controller are adverbs.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [7.1](#int-ch7) is a noun (the blur), but what you call is `convolution`, which builds it. A name with a dot belongs to diffrax.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as an integral operator or a sampled path | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒) or builds the idea by hand. Where a notebook uses several objects, the column gives the one that carries its idea.

(int-contents)=
## Contents

The name in brackets is the [system](#int-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Add it up (50)        ★ = core path, ⚒ = needs new code
                              ├── I · One sum (7): what is an integral, to a computer?
L2    noun                    │   ├── 1  A weighted sum
L3  ◐ noun         primitive  │   │   ├── ★ 1.1  A column, a band, a plume, a map: five integrals, one form  [column of air]
L3  ◐ noun         primitive  │   │   ├── ★ 1.2  Where the weights come from, and why a negative one hurts  [column of air]
L3  ◐ adjective    primitive  │   │   ├── ★ 1.3  Smooth, round or kinked: how fast does the error fall?  [ice edge]
L3  ◐ noun         primitive  │   │   └──   1.4  What if you have coefficients, not samples? Hats, waves, and moving weights between grids  [global map]
L2    noun                    │   └── 2  Sums over the Earth
L3  ◐ noun         primitive  │       ├── ★ 2.1  The mean temperature of a round planet: several axes, missing data  [global map]
L3  ◐ noun         primitive  │       ├── ★ 2.2  Every slice of a plume carries the same gas: line integrals, strips, and fluxes that cancel  [methane plume]
L3  ◐ adjective    primitive  │       └──   2.3  A budget that won't close: single precision and cancellation  [global map]
                              ├── II · A running total (3): how much so far?
L2    verb                    │   └── 3  Scans
L3  ◐ verb         primitive  │       ├── ★ 3.1  How much light is left? Running integrals from either end  [column of air]
L3  ○ verb         primitive  │       ├──   3.2  How far has the puff gone? Drift, distance, and small errors that pile up  [methane puff]
L3  ○ adjective    structure  │       └── ★ 3.3  Yesterday's rain is still in the river: integrals with a memory  [river]
                              ├── III · How many points? (6): and where do they go?
L2    adverb                  │   ├── 4  Let the error decide
L3  ◐ adverb       strategy   │   │   ├── ★ 4.1  Two rules, one error estimate: a narrow line, under jit  [methane line]
L3  ◐ adjective    strategy   │   │   ├──   4.2  When is the next plume? An integral that never ends  [methane plumes]
L3  ◐ adverb       primitive  │   │   └──   4.3  What the satellite missed: heavy tails, added up in logs  [methane plumes]
L2    adverb                  │   ├── 5  Too many dimensions for a grid
L3  ◐ adverb       primitive  │   │   ├── ★ 5.1  Random points, better-spread points, and an honest error bar  [methane plume]
L3  ◐ adverb       primitive  │   │   └──   5.2  Draw from the wrong place, then correct: importance weights and when they lie  [river floods]
L2    noun phrase             │   └── 6  A belief about the sum
L3  ○ noun phrase  primitive  │       └──   6.1  Each point is expensive: Bayesian quadrature, and when its error bar lies  [band of light]
                              ├── IV · An integral at every point (3): what if the answer is a field?
L2    noun                    │   └── 7  Integral operators
L3  ○ noun         setup      │       ├── ★ 7.1  Blur: an operator you never write down, and its FFT  [satellite image]
L3  ○ noun         setup      │       ├──   7.2  One well, then many: Green's functions, and the same trick for plumes  [groundwater]
L3  ○ verb         primitive  │       └──   7.3  The unknown is inside the integral: light between snow and cloud  [snow and cloud]
                              ├── V · One step at a time (9): what if the slope depends on the answer?
L2    verb                    │   ├── 8  One step
L3  ◐ verb         primitive  │   │   ├── ★ 8.1  An ODE is an integral you can't see all of yet: Euler to RK4  [plankton]
L3  ◐ adverb       primitive  │   │   ├── ★ 8.2  Halve the step, then what? Order, and any scheme from its table  [plankton]
L3  ○ adverb       primitive  │   │   └──   8.3  Look back instead of ahead: Adams–Bashforth, leapfrog, and their first steps  [lake waves]
L2    adverb                  │   ├── 9  How big a step?
L3  ◐ adjective    primitive  │   │   ├── ★ 9.1  The step that blows up: stability, wiggles and the CFL limit  [ocean column]
L3  ○ adverb       strategy   │   │   └── ★ 9.2  Let the error choose the step: tolerances, controllers, and units that fool them  [plankton]
L2    mixed                   │   └── 10 Diffrax: small parts that snap together
L3  ○ mixed        algorithm  │       ├── ★ 10.1 One solve, five parts: term, solver, controller, saving, adjoint  [plankton]
L3  ○ noun                    │       ├── ★ 10.2 What the solver remembers: its state, and the loop written by hand  [lake waves]
L3  ◐ noun         structure  │       ├──   10.3 Daily weather into an ODE: samples that cost you an order, and stopping when the snow is gone  [snowmelt]
L3  ○ adverb                  │       └──   10.4 Write your own solver, and test it  [plankton]
                              ├── VI · Fast and slow (11): what if one part is in a hurry?
L2    adjective               │   ├── 11 Stiff problems
L3  ○ adverb       strategy   │   │   ├── ★ 11.1 A thousand tiny steps for nothing: what stiff means, and implicit steps  [carbon pools]
L3  ○ adverb       setup      │   │   ├── ★ 11.2 Explicit where you can, implicit where you must: IMEX, matrix-free  [ocean column]
L3  ○ adverb                  │   │   ├──   11.3 Solve the linear part exactly: a closed form inside the step  ⚒  [lake waves]
L3  ○ adverb       primitive  │   │   └──   11.4 Fast waves, slow currents: small steps inside a big one  [lake waves]
L2    adverb                  │   ├── 12 Go with the flow
L3  ◐ adverb       primitive  │   │   ├── ★ 12.1 Ask where the air came from: semi-Lagrangian steps  [ash cloud]
L3  ○ adverb       primitive  │   │   ├──   12.2 Follow the buoys, even over the pole: steps on a curved surface  [drifting buoys]
L3  ○ adverb                  │   │   └──   12.3 Round the pole, with waves and forcing  ⚒  [ash cloud]
L2    adjective               │   └── 13 Keep what nature keeps
L3  ○ adjective    strategy   │       ├── ★ 13.1 No new highs, no new lows: steps that keep a sharp edge clean  [ash cloud]
L3  ○ adjective               │       ├──   13.2 Never below zero, never lose a gram: positive, conservative steps  ⚒  [carbon pools]
L3  ○ adjective    strategy   │       ├──   13.3 A million years without drifting off: energy and symplectic steps  [comet]
L3  ○ verb                    │       └──   13.4 A quiet start: filter out the waves you didn't ask for  ⚒  [lake waves]
                              ├── VII · Run it backwards (5): what made the answer change?
L2    verb                    │   └── 14 Gradients through time
L3  ◐ verb         primitive  │       ├── ★ 14.1 The gradient of a sum is its weights, and of a running sum a sum from the other end  [column of air]
L3  ◐ adverb       strategy   │       ├── ★ 14.2 The backward march: differentiate the steps, or step the derivative?  [plankton]
L3  ◐ adverb       strategy   │       ├── ★ 14.3 Ten thousand steps won't fit in memory: checkpoints, truncation, reversible steps  [lake waves]
L3  ○ adverb                  │       ├──   14.4 Through an implicit step, without the matrix  ⚒  [ocean column]
L3  ○ verb         algorithm  │       └──   14.5 Learn the term you left out: a small network inside the ODE  [plankton]
                              ├── VIII · Not quite sure (3): what if the push is random, or the solver is wrong?
L2    noun                    │   ├── 15 Random pushes
L3  ○ noun         structure  │   │   ├── ★ 15.1 Weather shakes the sea: Brownian motion, SDEs, and two kinds of right  [sea temperature]
L3  ○ noun                    │   │   └──   15.2 One particle or the whole cloud: from paths to a density, and the drift you forgot  [ash cloud]
L2    noun phrase             │   └── 16 A belief about the solution
L3  ◐ noun phrase  strategy   │       └──   16.1 An ODE solver with error bars, and what a filter does with them  [plankton]
                              └── IX · Put it to work (3): does it hold up on a real problem?
L1    sentence                    ├── 17 Atmosphere
L1  ◐ sentence     algorithm      │   └──   17.1 From a spectrum to an emission rate, and how sure we are  [methane plume]
L1    sentence                    ├── 18 Ocean
L1  ○ sentence     setup          │   └──   18.1 A year in the upper ocean, and which forcing mattered  [ocean column]
L1    sentence                    └── 19 Land
L1  ○ sentence     structure          └──   19.1 From rain and snow to a river, tuned on its gauge  [river]
```

(int-systems)=
## The systems

Every example is something in nature that people really do add up or step forward. Each one is small enough to run in a notebook.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Column of air | gas and haze from the ground to space | the simplest integral there is, and one that can run from either end |
| Band of light, methane line | a spectrum with narrow dips in it | a feature so thin that a rule can step over it |
| Global map, ice edge | temperature and sea ice on a round planet | several axes, uneven areas, holes in the data, and a corner |
| Methane plume, puff and plumes | gas blowing away from a leak | areas, lines, running distances, and events that come and go |
| River and river floods | water at a gauge | a memory of past rain, and rare large values |
| Satellite image, groundwater, snow and cloud | a blurred picture, wells in an aquifer, light trapped between two bright layers | answers that are whole fields |
| Plankton | nutrients, algae and the animals that eat them | a small nonlinear system that nobody can solve by hand |
| Lake waves | water sloshing in a long basin | fast waves that a step can spoil |
| Ocean column, sea temperature | heat mixing down, and weather shaking the surface | thin layers that force tiny steps, and random forcing |
| Snowmelt | a snowpack in spring | forcing known once a day, and a moment when the snow is gone |
| Carbon pools | sugar, litter and old soil | rates from an hour to decades, and amounts that can't be negative |
| Ash cloud, drifting buoys | things carried by a flow | paths, sharp edges, and the poles |
| Comet | an orbit that repeats for a million years | an energy that should not drift |

(int-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, a bold capital is a matrix, and $D$ counts entries: $D_s$ coordinates, $D_x$ entries in the state and $D_\theta$ parameters. Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\vect{s}$, $s$ | $(D_s,)$, a number | a place, when the sum runs over space, height or wavelength |
| $f(\vect{s})$ | a number | what you add up: the integrand |
| $N$, $\vect{s}_n$ | a number, $(D_s,)$ | how many samples there are, and where sample $n$ sits (a node) |
| $\vect{f}$, $f_n$ | $(N,)$, a number | the samples, $f_n = f(\vect{s}_n)$ |
| $\vect{w}$, $w_n$ | $(N,)$, a number | the weights, one for each sample |
| $I$, $\hat{I}$ | numbers | the true integral, and the weighted sum that stands in for it |
| $t$, $T$ | numbers | time, and the time at which a run ends |
| $\vect{x}(t)$, $\vect{x}_k$ | $(D_x,)$ | the state of a system, and its value after $k$ steps |
| $f(\vect{x}, t)$ | $(D_x,)$ | the slope of the state, which is the integrand from Part V on |
| $h$, $K$ | numbers | the length of a step, and how many steps there are, so $T = K h$; on a regular grid $h$ is also the spacing of the samples |
| $\mat{J}_f = \partial f / \partial \vect{x}$ | $(D_x, D_x)$ | the Jacobian of the slope |
| $\mathcal{J}$ | a number | a cost, or any single number you want the gradient of |
| $\gvect{\theta}$ | $(D_\theta,)$ | the parameters of a model |
| $\mat{I}$ | square | the identity matrix, in bold so that it isn't the integral |

A dot is a derivative in time, $\dot{\vect{x}} = \mathrm{d} \vect{x} / \mathrm{d} t$, $\Vert \cdot \Vert$ is the length of a vector, $\mathbb{E}$ is an average over random draws, and $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ is a Gaussian with that mean and covariance. $O(h^q)$ means an error that shrinks by $2^q$ when the step is halved.

(int-course)=
## The series

**What it is.** Parts I to IV are about integrals you can see all of: one total, a running total, where to put the samples, and an integral at every point of a map. Parts V to VIII are about time, where each step adds a small integral of a slope that depends on the answer so far. They cover the step itself, systems with a fast and a slow side, gradients through a run, and what to do when the push is random or the solver is unsure. Part IX puts the pieces together on three larger problems.

**The essence.** Every integral is a weighted sum, and a time step is a small integral whose samples you have to guess.

**Objectives.** By the end of the series you can:

- turn a question about nature into a weighted sum, and say how wrong the sum is;
- choose where to put the samples, or let the error choose;
- pick a time step and a scheme, and say what would make them fail;
- take a diffrax solve apart and put it back together;
- keep a quantity positive, conserved or free of false wiggles;
- take a gradient through ten thousand steps without running out of memory.

(int-part-1)=
## Part I · One sum

*What is an integral, to a computer?*

**What it is.** A computer never sees a curve. It sees samples, and it has to turn them into a total. This part does that for a line, then for the surface of the Earth, and looks at the two things that go wrong: samples that stand for unequal shares, and totals that should balance and don't.

**The essence.** Choose the weights well and the rest is addition.

**Objectives.** By the end of the part you can:

- write any integral as nodes and weights;
- predict how fast the error falls;
- close a budget, or say why it won't close.

(int-ch1)=
### 1 · A weighted sum

**Level 2 · noun.** The weighted sum, which is what an integral is to a computer.

**ELI5.** You want to know how much juice is in an oddly shaped bottle. You cut it into slices in your mind, guess how wide each slice is, and add them up. A thick slice counts for more than a thin one. If the bottle is smooth, a few slices will do. If it has a sharp shoulder, you need a slice edge exactly there, or a great many slices.

**What it is.** The first notebook takes five quantities that look different, from the methane in a column of air to the mean of a global map, and writes them all in the same form. The second asks where the weights come from, and shows why a clever rule with negative weights ruins noisy data. The third measures how fast the error falls for a smooth curve, for a curve that goes round a circle and for one with a corner in it. The fourth starts from a field stored as coefficients, and moves a set of weights from one grid to another.

**The essence.** The weights say how much of the world each sample stands for.

**Objectives.** By the end of the chapter you can:

- write an average, a flux or a mass as a weighted sum;
- say what a rule gets exactly right, and what it does to noise;
- tell from the shape of the curve how many samples you need;
- integrate a field from its coefficients.

**Symbols.** $m$ is the power in $s^m$, and $m^\star$ is the highest power that a rule gets exactly right. $\sigma$ is the standard deviation of the noise in each sample. $\phi_d(\vect{s})$ is one of $D_z$ basis functions, $\vect{z}$ holds their coefficients, $(D_z,)$, and $\vect{v}$ holds their integrals, $(D_z,)$. $\mat{H}$ turns values on one grid into values on another, $(N_\text{target}, N_\text{source})$, $\vect{c}$ holds the values on the first grid, $(N_\text{source},)$, and $\vect{w}_\text{target}$ is a set of weights on the second, $(N_\text{target},)$.

**Key equations**

- One form for all of them: $I = \int f(\vect{s}) \mathrm{d}\vect{s} \approx \hat{I} = \sum_{n=1}^{N} w_n f(\vect{s}_n)$
- What a rule gets exactly right: $\sum_n w_n s_n^m = \int s^m \mathrm{d}s$ for every $m \le m^\star$
- What it does to noise: the standard deviation of $\hat{I}$ is $\sigma (\sum_n w_n^2)^{1/2}$ when the errors are independent, so large weights of opposite sign hurt
- The trapezoid rule on a smooth curve: the error is $O(h^2)$, and on a smooth curve that closes on itself it falls faster than any power of $h$
- From coefficients: $f(\vect{s}) = \sum_d z_d \phi_d(\vect{s})$ gives $I = \vect{v}^\top \vect{z}$
- Moving weights to another grid: $\vect{w}_\text{target}^\top (\mat{H} \vect{c}) = (\mat{H}^\top \vect{w}_\text{target})^\top \vect{c}$

**Under the hood.** A rule is data: nodes and weights from `functax.quad`, or any array of weights that came with your dataset. `integrix.rule.integrate` multiplies, masks and sums, and its `weighted_mean` uses the same weights above and below the line.

**Derivations.** integrix: [the integral](../theory/01_integral.md), [weighted summation](../theory/02_weighted_summation.md), [global and local](../theory/03_global_and_local.md), [bases and stencils](../theory/04_bases_and_stencils.md).

**Where it breaks.** Take a methane profile at 21 evenly spaced pressures, with 1% noise on each value. The highest-order rule for those points is exact without the noise, and with it the column average is off by about 3,250 ppb, which is more than the methane that is there. The plain trapezoid rule is off by 4 ppb.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | A column, a band, a plume, a map: five integrals, one form | noun | `integrate` (primitive) | column of air | nodes and weights, one form for an average, a flux and a mass | rework, [theory 1](../theory/01_integral.md) |
| 1.2 ★ | Where the weights come from, and why a negative one hurts | noun | `integrate` (primitive) | column of air | matching powers, positive and negative weights, noise | rework, [theory 2](../theory/02_weighted_summation.md) |
| 1.3 ★ | Smooth, round or kinked: how fast does the error fall? | adjective | `integrate` (primitive) | ice edge | rates you can measure, a circle, a corner, splitting at the kink | rework, [global and local convergence](theory_convergence.ipynb) |
| 1.4 | What if you have coefficients, not samples? Hats, waves, and moving weights between grids | noun | `integrate` (primitive) | global map | weights of a basis, the transpose moves a rule, zonal means from harmonics | rework, [theory 4](../theory/04_bases_and_stencils.md) |

(int-ch2)=
### 2 · Sums over the Earth

**Level 2 · noun.** Sums over cells, slices and masks of the Earth.

**ELI5.** Peel an orange and flatten the peel. The strips near the top and the bottom are tiny, and the ones in the middle are wide. If you ask every strip how warm it is and count each answer once, the tiny cold strips get far too much say. So you weigh each answer by the size of its strip.

**What it is.** The first notebook takes the mean temperature of the planet, with areas that shrink toward the poles and gaps where nobody measured. The second follows a plume of methane: the mass in a patch, the flow across a line, and why every line across a steady plume carries the same gas. The third adds up an energy budget that should come to almost nothing, and finds that the way you add matters more than the data.

**The essence.** Count every patch by its area, and what leaves one patch must enter the next.

**Objectives.** By the end of the chapter you can:

- average over a sphere, with a mask and missing values;
- measure the flux across a line, two ways;
- turn a local budget into a global one;
- order a sum so that small differences survive.

**Symbols.** $\phi_j$ and $\vartheta$ are latitude and longitude, with $\phi_{j \pm 1/2}$ the edges of band $j$ and $\Delta \vartheta$ the width of a cell. $m_n$ is 1 for a sample that counts and 0 for one that doesn't. $\Omega(\vect{s})$ is the methane above each square metre, in kg m⁻², $\vect{u}$ is the wind and $\vect{n}$ is the direction straight across the line, both $(2,)$. $M$ is the mass inside a region, $Q$ is what a source adds each second, and $\vect{F}$ is the flux, $(2,)$.

**Key equations**

- The share of a cell: $w_j = (\sin \phi_{j+1/2} - \sin \phi_{j-1/2}) \Delta \vartheta / 4 \pi$, and these add up to one
- With gaps: $\bar{f} = \sum_n m_n w_n f_n / \sum_n m_n w_n$
- The flow across a line: $\Phi = \int \Omega(\vect{s}) \vect{u} \cdot \vect{n} \mathrm{d}\ell$, where $\ell$ is the distance along the line
- A budget: $\mathrm{d} M / \mathrm{d} t = Q - \oint \vect{F} \cdot \vect{n} \mathrm{d}\ell$, because the flow between two cells inside the region cancels
- How much a sum loses: $\kappa = \sum_n \vert w_n f_n \vert / \vert \sum_n w_n f_n \vert$, so a budget with $\kappa = 1000$ costs three digits

**Under the hood.** A tuple of rules is a rule over several axes. `where=` drops a sample before it is multiplied, so a NaN over land touches neither the sum nor its gradient. The sum itself runs in pairs, which keeps single precision honest.

**Derivations.** integrix: [rules](../theory/05_rules.md), [precision](../theory/11_precision.md), [spatial integrals](../theory/12_spatial.md).

**Where it breaks.** Average a map of temperature without the areas and the planet comes out 5 K too cold. A finer grid doesn't help: the error is 5 K at ten degrees, at one degree and at a quarter of a degree.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | The mean temperature of a round planet: several axes, missing data | noun | `weighted_mean` (primitive) | global map | areas of cells, several axes, masks, NaN as a choice of domain | rework, [theory 5](../theory/05_rules.md), [spatial integrals](../guide/spatial_integrals.md) |
| 2.2 ★ | Every slice of a plume carries the same gas: line integrals, strips, and fluxes that cancel | noun | `integrate` (primitive) | methane plume | mass in a patch, flow across a line, the divergence theorem in cells | rework, [theory 12](../theory/12_spatial.md), [spatial integrals](../guide/spatial_integrals.md) |
| 2.3 | A budget that won't close: single precision and cancellation | adjective | `integrate` (primitive) | global map | rounding, the order of a sum, subtract first and add later | rework, [theory 11](../theory/11_precision.md) |

(int-part-2)=
## Part II · A running total

*How much so far?*

**What it is.** Sometimes the total is not enough, and you want to know how it built up. How much light is left at each height, how far has the puff travelled, how much of last week's rain is still in the river? All of these are running sums, and a running sum is a scan.

**The essence.** Keep every partial sum, and don't start again for each one.

**Objectives.** By the end of the part you can:

- run an integral from either end;
- say how small errors grow along it;
- give an integral a memory that fades.

(int-ch3)=
### 3 · Scans

**Level 2 · verb.** Keep a running total.

**ELI5.** You are walking home and counting your steps. At every lamp post you can say how far you have come, because you kept the count. If each step is measured a tiny bit too long, nobody notices at the first lamp post. At the thousandth you think you are in the next town.

**What it is.** The first notebook lets sunlight down through the air and asks what is left at each height, which is a running sum from the top. The second follows a puff of methane with a wind that changes, and separates how far it has drifted from how far it has travelled. The third gives the sum a memory: yesterday's rain still counts, last month's hardly does, and one number is enough to carry all of it. The same trick works for events that set off more events.

**The essence.** One pass gives every partial sum, and a memory that fades exponentially needs only one number.

**Objectives.** By the end of the chapter you can:

- compute a running integral in one pass, forwards or backwards;
- tell an error that grows with time from one that averages out;
- replace a long memory with a short recursion.

**Symbols.** $F_k$ is the running total up to sample $k$, and $\Delta_k$ is the piece that sample $k$ adds. $\beta(z)$ is how strongly the air absorbs at height $z$, and $\tau(z)$ is the optical depth above it, with $z_\text{top}$ the top of the air. $\vect{u}(t)$ is the wind, $(2,)$, $\vect{X}(t)$ is where the puff is, $(2,)$, and $S(t)$ is how far it has travelled. $P(t)$ is the rain, $R(t)$ is the river, and $\tau_\text{r}$ is how long the river remembers.

**Key equations**

- The running sum: $F_k = F_{k-1} + \Delta_k$, with $\Delta_k = \frac{h}{2} (f_{k-1} + f_k)$
- From the top down: $\tau(z) = \int_z^{z_\text{top}} \beta(z') \mathrm{d}z'$, and the share of light that is left is $e^{-\tau(z)}$
- Drift and distance: $\vect{X}(t) = \vect{X}(0) + \int_0^t \vect{u} \mathrm{d}t'$ and $S(t) = \int_0^t \Vert \vect{u} \Vert \mathrm{d}t'$
- A steady error $b$ in the wind grows like $b t$, and independent errors grow like $\sqrt{t}$
- A fading memory: $R(t) = \frac{1}{\tau_\text{r}} \int_0^t e^{-(t - t') / \tau_\text{r}} P(t') \mathrm{d}t'$
- The same thing with one number: $R_{k+1} = e^{-h / \tau_\text{r}} R_k$ plus the rain of the last step

**Under the hood.** Addition can be grouped in any order, so `jax.lax.associative_scan` builds the partial sums as a tree, in a few parallel sweeps. `integrix.scan.cumulative` does that for samples, `adapt.cumulative_adaptive` refines each interval when the curve has a corner, and `operator.VolterraOperator` is the fading memory.

**Derivations.** integrix: [scans](../theory/06_scans.md). plumax: [the Gaussian puff](https://jejjohnson.github.io/plumax/gaussian-puff-derivation/).

**Where it breaks.** Follow a puff for a day with a wind that is measured every ten minutes. Random errors of 0.5 m s⁻¹ leave it 3.6 km from where it should be. A steady bias of only 0.1 m s⁻¹ leaves it 8.6 km away.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | How much light is left? Running integrals from either end | verb | `cumulative` (primitive) | column of air | optical depth, from the top or the bottom, a scan as a tree | rework, [theory 6](../theory/06_scans.md) |
| 3.2 | How far has the puff gone? Drift, distance, and small errors that pile up | verb | `cumulative_adaptive` (primitive) | methane puff | path against distance, a corner in calm air, bias against noise | new |
| 3.3 ★ | Yesterday's rain is still in the river: integrals with a memory | adjective | `VolterraOperator` (structure) | river | a fading memory, one number in place of all the past, events that set off events | new |

(int-part-3)=
## Part III · How many points?

*And where do they go?*

**What it is.** So far the samples were given. This part is about the cases where you choose them: a function you can call anywhere, in one dimension or in twenty, cheaply or at great cost. Each chapter has its own answer, and its own idea of an error bar.

**The essence.** Put the samples where the error is, and don't trust an error bar that can't see the problem.

**Objectives.** By the end of the part you can:

- let an error estimate place the samples;
- integrate over many unknowns at once;
- say what each kind of error bar leaves out.

(int-ch4)=
### 4 · Let the error decide

**Level 2 · adverb.** With samples placed where the error is.

**ELI5.** You are painting a fence with a big brush. Most of it is flat, and the big brush is fine. Around the gate there is a lot of fiddly ironwork, so you change to a small brush just there. You know where to change because you paint each bit twice, once quickly and once with care, and look at where the two disagree.

**What it is.** The first notebook measures a methane line a thousand times narrower than the band it sits in, with a rule that splits the interval wherever two estimates disagree, and does it inside a compiled function. The second asks how long until the next plume, which is an integral that runs to infinity. The third asks how much gas a satellite never saw. Small plumes are common and hard to detect, a few huge ones hold much of the mass, and the sum only behaves when it is done in logs.

**The essence.** Two estimates of the same thing tell you where to look harder, unless both miss it.

**Objectives.** By the end of the chapter you can:

- integrate to a tolerance, and read the flag that says whether you got there;
- handle an endless range or a spike at the end;
- integrate over a heavy tail without losing either end of it.

**Symbols.** $\hat{I}_7$ and $\hat{I}_{15}$ are two estimates from 7 and from 15 samples of one interval, and $E$ is the error they suggest. $\lambda$ is the wavelength, $\lambda_0$ is the centre of the line and $\gamma$ is its half-width. $t_0$ is now, $\Delta t$ is the wait for the next plume, and $\Lambda(t_0, t_0 + s)$ is how many plumes you expect in the next $s$ hours. $q$ is the size of a plume in kg h⁻¹, $p(q)$ is how common that size is, and $P_\text{d}(q)$ is the chance of seeing it.

**Key equations**

- Two rules, one error: $E = \vert \hat{I}_{15} - \hat{I}_7 \vert$, where the 15 samples contain the 7
- The line: $L(\lambda) = \frac{1}{\pi} \gamma / ((\lambda - \lambda_0)^2 + \gamma^2)$
- The wait for the next plume: $\mathbb{E}[\Delta t] = \int_0^\infty e^{-\Lambda(t_0, t_0 + s)} \mathrm{d}s$
- For a spike at an end of $[-1, 1]$: set $s = \tanh(\frac{\pi}{2} \sinh v)$ and use evenly spaced $v$
- The share of plumes you detect: $\bar{P} = \int_0^\infty P_\text{d}(q) p(q) \mathrm{d}q$
- The share of the mass you miss: $\int q (1 - P_\text{d}(q)) p(q) \mathrm{d}q / \int q p(q) \mathrm{d}q$
- In logs, with $v = \log q$ and $\mathrm{d}q = e^v \mathrm{d}v$: $\log \bar{P} \approx \log \sum_n \exp(\log w_n + \log P_\text{d}(q_n) + \log p(q_n) + v_n)$

**Under the hood.** A compiled function can't grow an array, so `GaussKronrod` refines inside a buffer of fixed size and returns `converged` in place of an exception. Its gradient is the gradient of the last set of samples, held still, and not of the decisions that led there.

**Derivations.** integrix: [adaptivity](../theory/08_adaptivity.md), [expectations](../theory/10_expectations.md). plumax: [persistency](https://jejjohnson.github.io/plumax/persistency/), [the missing mass paradox](https://jejjohnson.github.io/plumax/missing-mass-paradox/).

**Where it breaks.** Put one absorption line 0.1 nm wide into a band of 40 nm and ask for the light that gets through, to one part in a million. The rule says it has converged, with an error of $10^{-14}$, and it never saw the line. None of its first 15 samples landed on it, so the two estimates agreed perfectly.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Two rules, one error estimate: a narrow line, under `jit` | adverb | `GaussKronrod` (strategy) | methane line | Gauss and Kronrod, splitting, a fixed buffer, the gradient of the last rule | rework, [theory 8](../theory/08_adaptivity.md) |
| 4.2 | When is the next plume? An integral that never ends | adjective | `TanhSinh` (strategy) | methane plumes | an endless range, a spike at the end, halving and extrapolating | rework, [theory 10](../theory/10_expectations.md) |
| 4.3 | What the satellite missed: heavy tails, added up in logs | adverb | `log_integrate` (primitive) | methane plumes | detection, a heavy tail, adding in logs, the mass you miss | rework, [theory 10](../theory/10_expectations.md) |

(int-ch5)=
### 5 · Too many dimensions for a grid

**Level 2 · adverb.** With random samples, when a grid can't hold them.

**ELI5.** You want to know how salty a huge pot of soup is. You could divide the pot into little cubes and taste each one, but there are thousands. Instead you stir, take a few spoonfuls at random and average. A hundred spoonfuls tell you a lot, however big the pot is. They also tell you how sure you are, because you can see how much they differ.

**What it is.** A grid of ten points per axis is nothing for one unknown and hopeless for ten. The first notebook throws the grid away and draws at random, then spreads the points more evenly and compares the two for the uncertainty of an emission rate. The second asks about floods that hardly ever happen, so drawing at random never finds one. It draws from the wrong place on purpose, corrects each draw with a weight, and shows how those weights can lie.

**The essence.** A random sample doesn't care how many dimensions there are, only how much the answer varies.

**Objectives.** By the end of the chapter you can:

- estimate an average over many unknowns, with an error bar;
- say when evenly spread points beat random ones;
- correct draws from the wrong distribution, and test whether to believe the result.

**Symbols.** $\vect{x}$ stands here for the uncertain quantities, $(D_x,)$, and $g(\vect{x})$ is the number you want on average. $\vect{x}^{(e)}$ is draw $e$ out of $N_\mathcal{E}$, and $\hat{\sigma}$ is the standard error. $p(\vect{x})$ is the distribution you care about and $q(\vect{x})$ is the one you draw from. $w^{(e)}$ is the weight of a draw, $N_\text{eff}$ is how many equal draws the weights are worth, and $\hat{k}$ says how heavy their tail is.

**Key equations**

- Random points: $\hat{I} = \frac{1}{N_\mathcal{E}} \sum_e g(\vect{x}^{(e)})$, with the standard error $\hat{\sigma} \propto N_\mathcal{E}^{-1/2}$ in any number of dimensions
- Evenly spread points: close to $N_\mathcal{E}^{-1}$ when $g$ is smooth and the dimensions are not too many
- From the wrong place: $\hat{I} = \sum_e w^{(e)} g(\vect{x}^{(e)}) / \sum_e w^{(e)}$, with $w^{(e)} = p(\vect{x}^{(e)}) / q(\vect{x}^{(e)})$ for draws from $q$
- What the weights are worth: $N_\text{eff} = (\sum_e w^{(e)})^2 / \sum_e (w^{(e)})^2$
- The warning: above about $\hat{k} = 0.7$, don't trust the result

**Under the hood.** `vmap` runs the draws in one batch. A sequence of evenly spread points has no error bar of its own, so `qmc` shifts it at random a few times and looks at the spread.

**Derivations.** integrix: [expectations](../theory/10_expectations.md).

**Where it breaks.** Average $x^2$ over a standard normal, where the answer is 1, with 4,000 draws from a normal that is only 0.3 wide. The estimate is 0.35 with an error bar of 0.04, and the draws claim to be worth 282 good ones. Only $\hat{k} = 0.74$ gives it away.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Random points, better-spread points, and an honest error bar | adverb | `qmc` (primitive) | methane plume | Monte Carlo, Sobol points, random shifts, the standard error | rework, [theory 10](../theory/10_expectations.md) |
| 5.2 | Draw from the wrong place, then correct: importance weights and when they lie | adverb | `importance` (primitive) | river floods | proposals, the effective sample size, a heavy tail in the weights | rework, [theory 10](../theory/10_expectations.md) |

(int-ch6)=
### 6 · A belief about the sum

**Level 2 · noun phrase.** A belief about the sum, with its error bar.

**ELI5.** You want to know how deep a lake is on average, and you can only drop the weight a few times because it's getting dark. Lakes don't jump from shallow to deep in one step, so each drop also tells you about the water around it. You guess the rest, and you know which parts you are guessing. The next drop goes where your guess is worst.

**What it is.** The chapter has one notebook. When one sample costs an hour of computing, you can't afford hundreds, and you need to squeeze each one. A Gaussian process fills in the curve between the samples, and its integral comes with an error bar. The notebook averages a band of light from a few wavelengths, then puts narrow lines into the band and checks whether the error bar still holds.

**The essence.** The error bar is as good as your belief about how smooth the curve is.

**Objectives.** By the end of the chapter you can:

- read a set of weights out of a belief;
- choose the next sample by what it would teach you;
- test an error bar before anyone relies on it.

**Symbols.** $k(s, s')$ is the kernel: how alike you believe the curve is at two places. $\mat{K}$ holds it for every pair of samples, $(N, N)$, and $\vect{z}$ holds the average of the kernel seen from each sample, $(N,)$. $R(s)$ is how much each wavelength counts, and it integrates to one.

**Key equations**

- The belief: $f$ is a Gaussian process with zero mean and kernel $k$
- One average per sample: $z_n = \int k(s, s_n) R(s) \mathrm{d}s$
- The estimate: $\hat{I} = \vect{z}^\top \mat{K}^{-1} \vect{f}$, which is a weighted sum with $\vect{w} = \mat{K}^{-1} \vect{z}$
- Its error bar: $\sigma_I^2 = \iint k(s, s') R(s) R(s') \mathrm{d}s \mathrm{d}s' - \vect{z}^\top \mat{K}^{-1} \vect{z}$
- Where to look next: the place that makes $\sigma_I^2$ smallest, which you can work out before you look

**Under the hood.** One small solve with $\mat{K}$, through gaussx. The kernel can come from kernellib, and `integrix.expect.kernel_mean` uses a closed form when there is one.

**Derivations.** pyrox: [the Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/). radtrax: [the pilot study](https://github.com/jejjohnson/radtrax/blob/main/docs/notebooks/band_integral_bq_pilot.ipynb) that this notebook builds on.

**Where it breaks.** In radtrax's pilot, the band held thousands of methane lines, all narrower than the gaps between the samples. With evenly spaced samples the 95% interval held the truth in 6% to 18% of 100 atmospheres. Without the lines it held every time.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 | Each point is expensive: Bayesian quadrature, and when its error bar lies | noun phrase | `bayes_quad` (primitive) | band of light | a belief about smoothness, weights from a kernel, the next sample, coverage | new |

(int-part-4)=
## Part IV · An integral at every point

*What if the answer is a field?*

**What it is.** One integral gives one number. Put a different weight on every sample for every place you stand, and you get a whole map of numbers. Blurred images, wells in an aquifer and light bouncing between snow and cloud are all this, and the matrix behind them is far too big to write down.

**The essence.** An operator is something you apply, and seldom something you store.

**Objectives.** By the end of the part you can:

- apply an integral operator without building its matrix;
- choose between a plain sum and a Fourier transform;
- solve for an unknown that sits inside its own integral.

(int-ch7)=
### 7 · Integral operators

**Level 2 · noun.** An integral at every point, as one operator.

**ELI5.** Drop a pebble into a pond and you know the rings it makes. Drop ten pebbles and the rings simply add up. So if you know what one pebble does, you know what any handful does. All you need is the list of where the pebbles fell, and how big each one was.

**What it is.** The first notebook blurs a satellite image, which is an average around every pixel, and does it again with a Fourier transform in a fraction of the time. The second pumps water from one well, then from many, by adding up copies of one answer. A methane plume from many leaks works the same way. The third has its unknown on both sides: light from the snow lights the cloud, which lights the snow.

**The essence.** Learn what one point does, then add up the points.

**Objectives.** By the end of the chapter you can:

- write a blur, a field of wells or a plume as one operator;
- treat the point where the answer is infinite;
- solve an equation with the unknown inside the integral, and read its bounces.

**Symbols.** $k(\vect{s}, \vect{s}')$ is how much the point $\vect{s}'$ adds to the answer at $\vect{s}$. $\vect{g}$ is the answer at the $N$ nodes, $(N,)$, $\mat{K}$ holds $k$ for every pair of nodes, $(N, N)$, and $\mat{W}$ has the weights on its diagonal, $(N, N)$. $r$ is the distance from a well, $G(r)$ is what a well of unit strength does at that distance, and $c$ says how strongly the light comes back. $a_\text{s}$ and $a_\text{c}$ are the shares of light that snow and cloud reflect.

**Key equations**

- An integral at every point: $g(\vect{s}) = \int k(\vect{s}, \vect{s}') f(\vect{s}') \mathrm{d}\vect{s}'$, so $\vect{g} \approx \mat{K} \mat{W} \vect{f}$
- When only the difference $\vect{s} - \vect{s}'$ matters, it is a convolution: $O(N \log N)$ with a Fourier transform, in place of $O(N^2)$
- One well in a wide flat aquifer: $G(r) = -\frac{1}{2 \pi} \log r$, which is infinite at the well, so the cell around it takes the average of $G$
- The unknown inside: $\vect{x} = \vect{f} + c \mat{K} \mat{W} \vect{x}$, so $(\mat{I} - c \mat{K} \mat{W}) \vect{x} = \vect{f}$
- The same thing as bounces: $\vect{x} = \vect{f} + c \mat{K} \mat{W} \vect{f} + (c \mat{K} \mat{W})^2 \vect{f} + \dots$
- For flat snow under a flat cloud the bounces add up to $1 / (1 - a_\text{s} a_\text{c})$

**Under the hood.** `IntegralOperator` evaluates the kernel in batches and never forms the matrix, and lineax sees it as an operator with a transpose. `convolution` pads the image for you, and `green_operator` puts the cell average on the diagonal.

**Derivations.** integrix: [the integral](../theory/01_integral.md), and the API of [`integrix.operator`](xref:api#integrix.operator.IntegralOperator) and [`integrix.green`](xref:api#integrix.green.green_operator).

**Where it breaks.** Blur a picture with a Fourier transform and no padding, and it wraps round like wallpaper. For a bright spot in the third pixel from the right edge and a blur five pixels wide, 30% of its light turns up at the left edge.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Blur: an operator you never write down, and its FFT | noun | `convolution` (setup) | satellite image | an average around every pixel, padding, the transpose of a blur | new |
| 7.2 | One well, then many: Green's functions, and the same trick for plumes | noun | `green_operator` (setup) | groundwater | one answer and many copies, the cell around the well, the same for leaks | new |
| 7.3 | The unknown is inside the integral: light between snow and cloud | verb | `solve_second_kind` (primitive) | snow and cloud | unknown on both sides, bounces, a solve in place of a loop | new |

(int-part-5)=
## Part V · One step at a time

*What if the slope depends on the answer?*

**What it is.** From here on the thing you add up depends on the total so far. The growth of plankton depends on how much plankton there is, so you can't sample the future before you have computed it. You take a short step, look again, and take another. This part builds that step from the sums of Part I, finds out how long it may be, and then takes diffrax apart.

**The essence.** A step is an integral over a short time, with samples you have to guess.

**Objectives.** By the end of the part you can:

- build a scheme, and measure its order;
- tell a step that is too long for accuracy from one that is too long for stability;
- assemble a diffrax solve from its parts, and write a part yourself.

(int-ch8)=
### 8 · One step

**Level 2 · verb.** Take one step in time.

**ELI5.** You are steering a boat in the fog with a compass and a watch. You point the boat, go straight for ten minutes, check, and point it again. The river bends while you go straight, so you end up a bit off. A better sailor peeks ahead: go five minutes, see where the current pulls, then come back and set off with that in mind.

**What it is.** The first notebook starts with the plainest step, which goes straight along the slope, and improves it by sampling the slope a few times inside the step. The weights of those samples are the weights of chapter 1. The second halves the step again and again and reads the order of the scheme off the errors, for any scheme you can write as a table. The third looks back in place of ahead: it reuses the slopes of earlier steps, which is cheap, but it needs a way to start and it can pick up a false wave.

**The essence.** A better step samples the slope in better places, ahead of you or behind you.

**Objectives.** By the end of the chapter you can:

- derive a Runge–Kutta step from a quadrature rule;
- measure the order of a scheme you have never seen;
- start a scheme that needs a history, and keep its false wave in check.

**Symbols.** $\vect{k}_i$ is the slope at stage $i$ of a step, $(D_x,)$. $a_{ij}$, $b_i$ and $c_i$ are the numbers in the table of a scheme, and $q$ is its order. $\alpha$ is the strength of the filter, a small number, and $\vect{x}^{(h)}$ is the end of a run with step $h$, $(D_x,)$.

**Key equations**

- An ODE is an integral: $\vect{x}(t + h) = \vect{x}(t) + \int_t^{t+h} f(\vect{x}(t'), t') \mathrm{d}t'$
- Euler: $\vect{x}_{k+1} = \vect{x}_k + h f(\vect{x}_k, t_k)$
- Runge–Kutta: $\vect{x}_{k+1} = \vect{x}_k + h \sum_i b_i \vect{k}_i$ with $\vect{k}_i = f(\vect{x}_k + h \sum_{j < i} a_{ij} \vect{k}_j, t_k + c_i h)$
- The order: one step is off by $O(h^{q+1})$, and the whole run by $O(h^q)$
- Measure it without the answer: $2^q \approx \Vert \vect{x}^{(h)} - \vect{x}^{(h/2)} \Vert / \Vert \vect{x}^{(h/2)} - \vect{x}^{(h/4)} \Vert$
- Look back: $\vect{x}_{k+1} = \vect{x}_k + \frac{h}{2} (3 f(\vect{x}_k, t_k) - f(\vect{x}_{k-1}, t_{k-1}))$
- Leapfrog: $\vect{x}_{k+1} = \vect{x}_{k-1} + 2 h f(\vect{x}_k, t_k)$, then nudge the middle by $\alpha (\vect{x}_{k-1} - 2 \vect{x}_k + \vect{x}_{k+1})$

**Under the hood.** The table is the scheme: `march.erk_step` reads it from any explicit diffrax solver and unrolls one step. `march.run` carries the history of a multistep scheme in the loop, and takes the first steps with a Runge–Kutta scheme.

**Derivations.** integrix: [marches](../theory/07_marches.md).

**Where it breaks.** Waves in a lake with a little friction should be gone after a few hours, and for seven hours leapfrog agrees. Without its filter a false wave has been growing underneath. After 17 hours it holds as much energy as the waves you started with, and five hours later it holds fourteen thousand times more.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | An ODE is an integral you can't see all of yet: Euler to RK4 | verb | `rk4_step` (primitive) | plankton | from a rule to a step, stages, the same weights as chapter 1 | rework, [theory 7](../theory/07_marches.md) |
| 8.2 ★ | Halve the step, then what? Order, and any scheme from its table | adverb | `erk_step` (primitive) | plankton | local and global error, order without the answer, the table of a scheme | rework, [theory 7](../theory/07_marches.md) |
| 8.3 | Look back instead of ahead: Adams–Bashforth, leapfrog, and their first steps | adverb | `leapfrog_raf_step` (primitive) | lake waves | a history, the first steps, the false wave and its filter | new |

(int-ch9)=
### 9 · How big a step?

**Level 2 · adverb.** With a step as long as accuracy and stability allow.

**ELI5.** Push a child on a swing, gently and in time, and all is well. Push too hard and too late each time, and the swing goes wilder and wilder. Nothing is wrong with the swing. Your pushes come too far apart for how fast it moves.

**What it is.** There are two reasons to shorten a step, and they feel very different. The first notebook is about stability: past a certain step the answer doesn't get a bit worse, it explodes, and the thinnest layer of the model decides where. The second is about accuracy: take each step with two schemes, compare them, and let the difference set the next step. It ends with a tolerance in the wrong units, which fools the whole machine.

**The essence.** Accuracy says how long a step you want, and stability says how long a step you may have.

**Objectives.** By the end of the chapter you can:

- compute the longest safe step before you run;
- recognise an unstable run from its picture;
- set tolerances that mean something in the units of your state.

**Symbols.** $\gamma$ is how fast one pattern in the state grows or decays, and $\zeta = h \gamma$ is the same thing per step. $R(\zeta)$ is what one step multiplies that pattern by. $u$ is the speed of the flow, $\kappa$ is how fast heat mixes, in m² s⁻¹, and $\Delta s$ is the width of a cell. $\vect{e}$ is the difference between two schemes, $(D_x,)$, and $\epsilon_\text{abs}$ and $\epsilon_\text{rel}$ are the tolerances that diffrax calls `atol` and `rtol`.

**Key equations**

- One step multiplies: $\vect{x}_{k+1} = R(\zeta) \vect{x}_k$, with $R(\zeta) = 1 + \zeta$ for Euler, and stable means $\vert R(\zeta) \vert \le 1$
- A flow across a cell: $h \le \Delta s / \vert u \vert$
- Mixing across a cell: $h \le \Delta s^2 / 2 \kappa$, so half the cell costs four times the steps
- The size of the error: $E$ is the root mean square of $e_i / (\epsilon_\text{abs} + \epsilon_\text{rel} \vert x_i \vert)$, and the step is kept when $E \le 1$
- The next step: $h_\text{new} = 0.9 h E^{-1/p}$, when the error estimate shrinks like $h^p$

**Under the hood.** `march.stable_step` gives the bound for a flow and mixing together. In diffrax, the solver supplies the second scheme for free and `PIDController` turns the error into a step, and can use the two errors before it as well.

**Derivations.** integrix: [marches](../theory/07_marches.md), [adaptivity](../theory/08_adaptivity.md). diffrax: [step size controllers](https://docs.kidger.site/diffrax/api/stepsize_controller/).

**Where it breaks.** Run the plankton with an absolute tolerance of $10^{-6}$, once in mmol per cubic metre and once in mol per litre. The first run is off by at most 0.35 at a peak of 7.9. In the second the numbers themselves are about as small as the tolerance, so the controller sees hardly any error, the steps grow, and the answer reaches $-10^{81}$. plumax had the [same bug](https://github.com/jejjohnson/plumax/pull/406) with a small plume in kg m⁻³.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | The step that blows up: stability, wiggles and the CFL limit | adjective | `stable_step` (primitive) | ocean column | growth per step, thin layers, the longest safe step | rework, [theory 7](../theory/07_marches.md) |
| 9.2 ★ | Let the error choose the step: tolerances, controllers, and units that fool them | adverb | `diffrax.PIDController` (strategy) | plankton | two schemes in one, accept or reject, tolerances with units | new |

(int-ch10)=
### 10 · Diffrax: small parts that snap together

**Level 2 · mixed.** One solve, taken apart: what moves, how, how far, and what you keep.

**ELI5.** A toy train set has an engine, some track, a signal box and a few wagons. You can swap the engine and keep the track. You can add a wagon that takes a photo every minute. Once you know what each piece does, you stop buying complete sets and build your own.

**What it is.** `diffeqsolve` looks like one big function, and it is really a loop that calls five parts. The first notebook changes one part at a time and watches what moves. The second looks at what the solver remembers between steps, then writes the loop by hand so that you can stop a run, save it and carry on. The third feeds in weather that is known once a day, and stops when the snow is gone. The fourth writes a new solver from scratch and tests that it has the order it claims.

**The essence.** The term says what moves, the solver says how, the controller says how far, and the loop only calls them.

**Objectives.** By the end of the chapter you can:

- name the five parts of a solve, and swap any one;
- say what is in the solver's state, and what you lose by dropping it;
- feed samples into a solve without losing accuracy;
- stop at an event, and differentiate the time it happened;
- write a solver that diffrax will run, and prove its order.

**Symbols.** $\gvect{\psi}_k$ is what the solver remembers after step $k$, and its shape depends on the solver: nothing for Euler, one slope for many Runge–Kutta schemes, a past state for leapfrog. $\vect{u}(t)$ is the forcing, $(D_u,)$, known at the times $\bar{t}_j$, and $\hat{\vect{u}}(t)$ is the curve drawn through those samples. $g(\vect{x}, t)$ says how the forcing pushes the state, $(D_x, D_u)$. $c(\vect{x}, t)$ is a number that reaches zero when the event happens, at the time $t^\star$.

**Key equations**

- One call to a solver: $(\vect{x}_k, \gvect{\psi}_k) \mapsto (\vect{x}_{k+1}, \vect{e}_{k+1}, \gvect{\psi}_{k+1})$, with $\vect{e}$ the error estimate of chapter 9
- What a term is: $\mathrm{d} \vect{x} = f(\vect{x}, t) \mathrm{d}t + g(\vect{x}, t) \mathrm{d} \vect{u}(t)$, one term for each part
- A straight line between samples: $\hat{\vect{u}}(t) = (1 - \tau) \vect{u}_j + \tau \vect{u}_{j+1}$, with $\tau = (t - \bar{t}_j) / (\bar{t}_{j+1} - \bar{t}_j)$
- What a corner costs: steps that straddle the samples give $O(h^2)$, whatever the order of the scheme
- The event: stop at $t^\star$ where $c(\vect{x}(t^\star), t^\star) = 0$

**Under the hood.** A solver is an Equinox module with `init` and `step`, and its state is a pytree that `SaveAt(solver_state=True)` hands back. `integrix.march.SampledPath` turns samples into a path, and `Event` finds the crossing with a root finder. The whole loop is a compiled `while`, so `max_steps` is fixed before the run starts.

**Derivations.** diffrax: [how to choose a solver](https://docs.kidger.site/diffrax/usage/how-to-choose-a-solver/), [stepping by hand](https://docs.kidger.site/diffrax/usage/manual-stepping/), [extending diffrax](https://docs.kidger.site/diffrax/usage/extending/), [events](https://docs.kidger.site/diffrax/api/events/). integrix: [marches](../theory/07_marches.md), for sampled forcing.

**Where it breaks.** Force a melting snowpack with a temperature every six hours, joined by straight lines, and step it with RK4. With 320 steps that land on the samples, the error is $3 \times 10^{-11}$. With 323 steps that don't, it is $6 \times 10^{-5}$, two million times larger for a slightly shorter step.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | One solve, five parts: term, solver, controller, saving, adjoint | mixed | `diffrax.diffeqsolve` (algorithm) | plankton | swap one part at a time, saving, what a solve returns | new |
| 10.2 ★ | What the solver remembers: its state, and the loop written by hand | noun | — | lake waves | solver state, stepping by hand, stop and carry on, a run in legs | new |
| 10.3 | Daily weather into an ODE: samples that cost you an order, and stopping when the snow is gone | noun | `SampledPath` (structure) | snowmelt | drawing a curve through samples, landing on them, the day the snow is gone | rework, [theory 7](../theory/07_marches.md) |
| 10.4 | Write your own solver, and test it | adverb | — | plankton | `init` and `step`, an error estimate, an order test | new |

(int-part-6)=
## Part VI · Fast and slow

*What if one part is in a hurry?*

**What it is.** Nature likes to mix speeds. Sugar in the soil is gone in an hour and old carbon stays for decades. A wave crosses the lake in minutes while the current under it takes days. An ordinary step has to keep up with the fastest thing in the system, even when that thing no longer matters. This part is about steps that don't, and about steps that respect what nature keeps.

**The essence.** Spend your steps on what you want to see, and treat the rest in a way that can't blow up.

**Objectives.** By the end of the part you can:

- recognise a stiff problem, and choose how to treat it;
- follow the flow in place of the grid;
- keep amounts positive, totals fixed and edges clean.

(int-ch11)=
### 11 · Stiff problems

**Level 2 · adjective.** Stiff: fast and slow at once.

**ELI5.** You are walking a very lively dog along a very long road. The dog runs left and right the whole time, and if you follow its every move you will never get home. Hold the lead firmly and the dog stays near you, whatever it does. Now you can walk at your own pace.

**What it is.** A problem is stiff when the step is held back by something that has already died out. The first notebook shows the waste, and the cure: use the slope at the end of the step, which means solving an equation. The second splits a model in two, and pays for that solve only where it is needed. The third uses a closed form when the fast part is linear. The fourth leaves the fast waves explicit and gives them many small steps inside one big one.

**The essence.** Look at the slope where you will land, and a fast decay can't throw you off.

**Objectives.** By the end of the chapter you can:

- spot stiffness by counting steps;
- take an implicit step, and say what is solved inside it;
- split a model into a slow explicit part and a fast implicit one;
- run the implicit solve without a matrix.

**Symbols.** $f_\text{E}$ is the slow part of the slope and $f_\text{I}$ is the fast part, both $(D_x,)$. $\mat{L}$ is the fast part when it is linear, $(D_x, D_x)$. $\gvect{\delta}$ is the correction in one Newton step, and $\vect{r}$ is what is still wrong, both $(D_x,)$. $M$ is the number of small steps inside a big one.

**Key equations**

- The implicit step: $\vect{x}_{k+1} = \vect{x}_k + h f(\vect{x}_{k+1}, t_{k+1})$, which multiplies a decay by $1 / (1 - h \gamma)$ and so is stable for every $h$ when $\gamma < 0$
- What is solved inside it: $(\mat{I} - h \mat{J}_f) \gvect{\delta} = -\vect{r}$, a few times
- Split: $\vect{x}_{k+1} = \vect{x}_k + h f_\text{E}(\vect{x}_k) + h f_\text{I}(\vect{x}_{k+1})$
- When the fast part is linear: $(\mat{I} - h \mat{L}) \vect{x}_{k+1} = \vect{x}_k + h f_\text{E}(\vect{x}_k)$, one solve and no iteration
- Small steps inside a big one: $M$ steps of $h / M$ for the fast waves, for each step $h$ of the currents

**Under the hood.** `Kvaerno5` in diffrax and `march.imex_solver(matrix_free=False)` build the Jacobian, which is fine for a handful of unknowns. By default `march.imex_solver` runs the solve with GMRES, from products with the Jacobian, and `march.split_explicit_step` does the small steps.

**Derivations.** integrix: [marches](../theory/07_marches.md). gaussx: [the linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/), for the solve.

**Where it breaks.** Three carbon pools turn over in an hour, a month and twenty years, and you want ten years of them. An adaptive explicit solver takes 31,778 steps, almost all of them for a pool that stopped changing on the first day. An implicit one takes 18, and the two agree to three digits or better.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | A thousand tiny steps for nothing: what stiff means, and implicit steps | adverb | `diffrax.Kvaerno5` (strategy) | carbon pools | decay that has already happened, Newton inside a step, counting steps | new |
| 11.2 ★ | Explicit where you can, implicit where you must: IMEX, matrix-free | adverb | `imex_solver` (setup) | ocean column | two terms, GMRES, products with the Jacobian | new |
| 11.3 | Solve the linear part exactly: a closed form inside the step | adverb | — | lake waves | a closed-form solve, no iteration, waves that stay the right size | new ⚒ |
| 11.4 | Fast waves, slow currents: small steps inside a big one | adverb | `split_explicit_step` (primitive) | lake waves | averaging the fast part, how many small steps, keeping the volume | new |

(int-ch12)=
### 12 · Go with the flow

**Level 2 · adverb.** By following the flow.

**ELI5.** A leaf floats past you on a stream, and you wonder where it was a minute ago. You could watch every metre of the stream for a minute. Or you could walk a minute's worth of current back upstream and look at the leaves there. Whatever you find is what will float past you next.

**What it is.** The first notebook stands at each point of the grid, follows the wind backwards for one step and copies what it finds there. There is no limit on the step from the speed of the wind, and the price is a small blur each time. The second goes forwards with a set of drifting buoys, and stays on a curved surface even when one of them crosses the pole. The third does both at once on a whole sphere, with fast waves and forcing along the path.

**The essence.** Follow the thing that moves, and it stops being hard to follow.

**Objectives.** By the end of the chapter you can:

- take steps much longer than one cell;
- choose how to read between grid points, and know what each way costs;
- move particles over a pole without dividing by zero.

**Symbols.** $c(\vect{s}, t)$ is the concentration of ash, a number at each place, and $\vect{u}(\vect{s}, t)$ is the wind, $(D_s,)$. $\vect{s}_\text{d}$ is the departure point: where the air at $\vect{s}$ was one step ago, $(D_s,)$. $\Delta s$ is the grid spacing, and $p$ is the degree of the curve used to read between grid points. $\vect{r}$ is a place on the globe as a vector of length one, $(3,)$, and $\gvect{\omega}$ is its velocity divided by the radius of the Earth, $(3,)$.

**Key equations**

- Nothing changes along the path: $c(\vect{s}, t + h) = c(\vect{s}_\text{d}, t)$
- Where it came from: $\vect{s}_\text{d} = \vect{s} - h \vect{u}(\frac{1}{2} (\vect{s} + \vect{s}_\text{d}), t + \frac{h}{2})$, solved by repeating it once or twice
- The error over a fixed time: $O(h^2) + O(\Delta s^{p+1} / h)$, so very short steps are bad too
- Stay on the sphere: step $\vect{r}$ with $\gvect{\omega}$ as usual, then $\vect{r} \leftarrow \vect{r} / \Vert \vect{r} \Vert$

**Under the hood.** functax reads the old field at the departure points, so the choice of curve is one argument. tracerax moves particles with `march.erk_step` and unit vectors, which is why a pole is a place like any other.

**Derivations.** integrix: [marches](../theory/07_marches.md). tracerax: [its docs](https://jejjohnson.github.io/tracerax/), for the particles.

**Where it breaks.** Carry a puff of ash a little more than half way round a ring of 128 cells, and read between the cells with straight lines. In 10 long steps the puff keeps 97% of its peak. In 800 short steps it keeps 62%, because every step blurs it once more.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Ask where the air came from: semi-Lagrangian steps | adverb | `semi_lagrangian_step` (primitive) | ash cloud | departure points, reading between cells, long steps | rework, [theory 7](../theory/07_marches.md) |
| 12.2 | Follow the buoys, even over the pole: steps on a curved surface | adverb | `erk_step` (primitive) | drifting buoys | unit vectors, particles in a batch, running backwards in time | new |
| 12.3 | Round the pole, with waves and forcing | adverb | — | ash cloud | paths on a sphere, waves along the path, forcing halfway | new ⚒ |

(int-ch13)=
### 13 · Keep what nature keeps

**Level 2 · adjective.** Bounded, conservative, energy-keeping: what the step must keep.

**ELI5.** You pour water between three buckets. However clumsy you are, there is no such thing as minus one litre, and no water appears from nowhere. A computer doesn't know that. It will happily write down minus one litre, and if you tell it to call that zero, it has just invented a litre.

**What it is.** A small error is fine, but some small errors are impossible in nature and poison everything after them. The first notebook carries a cloud with a sharp edge, and keeps the steps from making values higher or lower than any that were there. The second moves carbon between pools with a step that can't go below zero and can't lose a gram. The third follows a comet for a very long time with a step that keeps the energy from drifting. The fourth starts a lake model without the waves that a bad first state sets off.

**The essence.** Build the rule into the step, because a repair afterwards always costs something else.

**Objectives.** By the end of the chapter you can:

- say which steps make no new highs or lows, and how long they may be;
- keep pools positive and their total fixed at any step;
- choose a step for a run that has to last;
- start a model quietly.

**Symbols.** $h_\text{E}$ is the longest step for which plain Euler makes no new highs or lows, and $C$ is a number that belongs to the scheme. $x_i$ is the amount in pool $i$, and $p_{ij}$ is how fast pool $i$ receives from pool $j$. $\vect{r}$ and $\vect{v}$ are the place and the velocity of the comet, both $(2,)$, and $\vect{a}(\vect{r})$ is the pull of the sun, $(2,)$. $\omega_m$, for $m$ from $-M$ to $M$, are the weights of the filter that starts the lake, and $\bar{\vect{x}}_0$ is the quiet first state, $(D_x,)$.

**Key equations**

- No new highs or lows: a scheme made of averages of Euler steps inherits it from Euler, up to $h \le C h_\text{E}$
- Nothing is lost: what pool $i$ receives, pool $j$ gives, so $\sum_i x_i$ never changes
- Positive at any step: multiply each rate $p_{ij}$ by the new amount over the old amount of the pool that gives, and solve one small linear system
- A kick, a drift and a kick: $\vect{v} \leftarrow \vect{v} + \frac{h}{2} \vect{a}(\vect{r})$, $\vect{r} \leftarrow \vect{r} + h \vect{v}$, $\vect{v} \leftarrow \vect{v} + \frac{h}{2} \vect{a}(\vect{r})$, whose energy wobbles and doesn't drift
- A quiet start: $\bar{\vect{x}}_0 = \sum_{m=-M}^{M} \omega_m \vect{x}_m$, from a short run backwards and a short run forwards

**Under the hood.** `march.RK3SSP` is the scheme that gridax's advection notebooks use, and `march.SSP_RK104` goes further with ten stages. diffrax has `SemiImplicitEuler` for the comet. The other two steps are still to be written.

**Derivations.** integrix: [marches](../theory/07_marches.md), for the first one. The rest are still to be written.

**Where it breaks.** Move carbon through three pools with Euler steps that are too long, and set every negative amount to zero. After ten steps there is more than twice as much carbon as you started with.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | No new highs, no new lows: steps that keep a sharp edge clean | adjective | `RK3SSP` (strategy) | ash cloud | averages of Euler steps, limiters, how long the step may be | new |
| 13.2 | Never below zero, never lose a gram: positive, conservative steps | adjective | — | carbon pools | who gives and who receives, a small solve, why clipping adds mass | new ⚒ |
| 13.3 | A million years without drifting off: energy and symplectic steps | adjective | `diffrax.SemiImplicitEuler` (strategy) | comet | a kick and a drift, energy that wobbles, RK4 over a long time | new |
| 13.4 | A quiet start: filter out the waves you didn't ask for | verb | — | lake waves | backwards and forwards, a low-pass filter, the waves that stay away | new ⚒ |

(int-part-7)=
## Part VII · Run it backwards

*What made the answer change?*

**What it is.** You ran the model forwards and got a number: the mass at the end, the misfit to the data, the peak of the bloom. Now you want to know which of the inputs mattered. Running the question backwards through the same steps answers it for all of them at once, and the only hard part is remembering enough of the way forwards.

**The essence.** The backward run costs about as much as the forward one, however many inputs you ask about.

**Objectives.** By the end of the part you can:

- write the backward version of a sum, a scan and a step;
- choose an adjoint by its memory and by what it gets wrong;
- train a piece of a model that sits inside the time loop.

(int-ch14)=
### 14 · Gradients through time

**Level 2 · verb.** Differentiate the run.

**ELI5.** The soup is too salty, and you want to know who is to blame. You could cook it again ten times and leave out one cook each time. Or you could start from the bowl and go back through the recipe, asking at every step how much of the saltiness came from here. One trip back and everyone has their share of the blame. You do need to remember what was in the pot at each step.

**What it is.** The first notebook takes the gradient of a sum, which is its weights, and of a running sum, which is a running sum from the other end. The second asks whether to differentiate the steps you took or to step the derivative itself, and shows that these are different things. The third is about memory, with three ways to run ten thousand steps on a laptop. The fourth goes through an implicit step without building the matrix. The fifth puts a small network inside an ODE and trains it on what the known physics gets wrong.

**The essence.** Differentiate the program you ran, and pay for its memory with a little extra work.

**Objectives.** By the end of the chapter you can:

- write the backward version of any sum in this series;
- say when stepping the derivative gives a wrong gradient;
- fit a long run into memory;
- learn a missing term without spoiling the known ones.

**Symbols.** $\vect{x}^\dagger_k$ is the adjoint: how much the final number would change with the state at step $k$, $(D_x,)$. $\Phi$ is one step, so $\vect{x}_{k+1} = \Phi(\vect{x}_k)$, and $\mat{J}_{\Phi,k}$ is its Jacobian, $(D_x, D_x)$. $\mathcal{J}_k$ is the part of the cost that looks at step $k$. $B$ is the number of steps between two saved states. $\vect{g}$ is a gradient that arrives at an implicit step, and $\vect{v}$ is what leaves it, both $(D_x,)$. $\mathrm{NN}_{\gvect{\theta}}$ is a small network, $(D_x,)$ in and $(D_x,)$ out.

**Key equations**

- A sum: $\partial \hat{I} / \partial f_n = w_n$
- A running sum: if $F_k = \sum_{j \le k} \Delta_j$, the share of $\Delta_j$ is the sum of everything that arrives at $F_k$ for $k \ge j$
- The backward march: $\vect{x}^\dagger_k = \mat{J}_{\Phi,k}^\top \vect{x}^\dagger_{k+1} + \nabla_{\vect{x}_k} \mathcal{J}_k$, and $\nabla_{\vect{x}_0} \mathcal{J} = \vect{x}^\dagger_0$
- Step the derivative in place of the steps: $\dot{\vect{x}}^\dagger = -\mat{J}_f^\top \vect{x}^\dagger$, run backwards in time, with $\vect{x}(t)$ recomputed on the way
- Memory with a saved state every $B$ steps: $K / B + B$ states, smallest at $B = \sqrt{K}$
- Through an implicit step: $(\mat{I} - h \mat{J}_f)^\top \vect{v} = \vect{g}$, one more solve and no loop to undo
- A term to learn: $\dot{\vect{x}} = f(\vect{x}, t) + \mathrm{NN}_{\gvect{\theta}}(\vect{x})$

**Under the hood.** One pull of chapter 2 in [the optimisation series](https://jejjohnson.github.io/argminax/tutorials/) for each step. `Checkpointed(every=B)` and diffrax's `RecursiveCheckpointAdjoint` recompute, `Truncated` forgets on purpose, and `BacksolveAdjoint` steps the derivative. Today the gradient through `imex_solver` builds a dense matrix: on a line of 16,384 points the run needs 7.9 MB and the gradient 8.9 GB ([integrix#161](https://github.com/jejjohnson/integrix/issues/161)).

**Derivations.** integrix: [adjoints](../theory/09_adjoints.md). vardax: [adjoint methods](https://jejjohnson.github.io/vardax/adjoint-methods/). diffrax: [adjoints](https://docs.kidger.site/diffrax/api/adjoints/).

**Where it breaks.** Let heat mix down through ten layers of sea for a month, with mixing that weakens where the temperature changes fast. `BacksolveAdjoint` runs the mixing backwards to recover the past, and heat can't be unmixed. Its gradient is 52% wrong with ten layers and 84% wrong with twenty, at a tolerance of $10^{-6}$, and nothing warns you.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | The gradient of a sum is its weights, and of a running sum a sum from the other end | verb | `integrate` (primitive) | column of air | weights as a gradient, a reversed scan, a check by hand | rework, [theory 9](../theory/09_adjoints.md) |
| 14.2 ★ | The backward march: differentiate the steps, or step the derivative? | adverb | `diffrax.BacksolveAdjoint` (strategy) | plankton | two orders of the same idea, what each one stores, heat that can't be unmixed | rework, [theory 9](../theory/09_adjoints.md) |
| 14.3 ★ | Ten thousand steps won't fit in memory: checkpoints, truncation, reversible steps | adverb | `Checkpointed` (strategy) | lake waves | counting stored states, the square root rule, cutting the past on purpose | rework, [theory 9](../theory/09_adjoints.md) |
| 14.4 | Through an implicit step, without the matrix | adverb | — | ocean column | one transposed solve, memory against grid size | new ⚒ |
| 14.5 | Learn the term you left out: a small network inside the ODE | verb | `diffrax.diffeqsolve` (algorithm) | plankton | known physics plus a network, training through the solver, what it learned | new |

(int-part-8)=
## Part VIII · Not quite sure

*What if the push is random, or the solver is wrong?*

**What it is.** Until now every run gave one answer and kept quiet about its doubts. There are two kinds of doubt here. The world may push at random, so that two runs from the same start end in different places. Or the world is certain and the solver isn't, because it took steps.

**The essence.** Carry the doubt along with the state, and say where it came from.

**Objectives.** By the end of the part you can:

- step an equation with noise in it, and say which kind of right you need;
- go from many paths to a density;
- read a solver's own error bar, and know what it leaves out.

(int-ch15)=
### 15 · Random pushes

**Level 2 · noun.** A random push added to the equation.

**ELI5.** Someone leaves a pub and walks home, a little unsteadily. You can't say where they will be in ten minutes. You can say how far from the pub they will typically be. If a hundred people leave at once, the cloud of people is something you can predict very well.

**What it is.** The first notebook heats and cools the surface of the sea with weather, which is so fast that it looks like noise, and gets slow swings in temperature out of it. It shows that a scheme can have every path wrong and still get the statistics right. The second follows ash particles in air that mixes more strongly in some layers than in others, and compares the cloud of particles with an equation for its density. A walk that ignores where the mixing changes piles the ash up where the air is calm.

**The essence.** Decide whether you need the right path or the right cloud, because they cost different amounts.

**Objectives.** By the end of the chapter you can:

- step an equation driven by Brownian motion;
- measure both kinds of order;
- add the drift that keeps a well-mixed cloud well mixed.

**Symbols.** Here the state is one number $x$, and $W(t)$ is Brownian motion, whose steps are $\Delta W \sim \mathcal{N}(0, h)$. $a(x)$ is the steady push and $b(x)$ is the strength of the random one. $\lambda$ is how fast the sea forgets a warm spell. $p(x, t)$ is the density of the cloud, and $\kappa(z)$ is how strongly the air mixes at height $z$.

**Key equations**

- The equation: $\mathrm{d} x = a(x) \mathrm{d}t + b(x) \mathrm{d}W$
- One step: $x_{k+1} = x_k + a(x_k) h + b(x_k) \Delta W_k$
- Two kinds of right: the path is off by $O(\sqrt{h})$ and the averages by $O(h)$
- A sea under random weather: $\mathrm{d} x = -\lambda x \mathrm{d}t + b \mathrm{d}W$, which settles to a variance of $b^2 / 2 \lambda$
- The cloud: $\partial_t p = -\partial_x (a p) + \frac{1}{2} \partial_x^2 (b^2 p)$
- The drift that is easy to forget: $\mathrm{d} z = \kappa'(z) \mathrm{d}t + \sqrt{2 \kappa(z)} \mathrm{d}W$

**Under the hood.** A `ControlTerm` with a `VirtualBrownianTree` gives the same path at any step, which is how you measure the order along a path. tracerax takes the noise as an argument too, so two runs can share it.

**Derivations.** diffrax: [Brownian motion](https://docs.kidger.site/diffrax/api/brownian/). gauss_flows: [changing the variable](https://jejjohnson.github.io/gauss_flows/tutorials/), for densities that move.

**Where it breaks.** Start with ash spread evenly through a kilometre of air that mixes most in the middle, and let it walk for six hours without the extra drift. The lowest and the highest 50 m end up with five times their share. With the drift every layer stays within 4% of where it began.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 ★ | Weather shakes the sea: Brownian motion, SDEs, and two kinds of right | noun | `diffrax.VirtualBrownianTree` (structure) | sea temperature | steps of random size, the right path or the right averages, slow swings from fast weather | new |
| 15.2 | One particle or the whole cloud: from paths to a density, and the drift you forgot | noun | — | ash cloud | a histogram against an equation, the well-mixed test, shared noise | new |

(int-ch16)=
### 16 · A belief about the solution

**Level 2 · noun phrase.** A belief about the solution, step by step.

**ELI5.** You ask a friend to guess the next number in a list, and they say "about twelve, give or take one". That last part is worth a lot. If the true answer is thirty, though, it isn't their arithmetic that was off. They were guessing from the wrong list.

**What it is.** The chapter has one notebook. It treats the solution of an ODE as something to be inferred, starts from a belief that it is smooth, and lets every evaluation of the slope narrow it down. What comes out is a solution with an error bar, and the method is a Kalman filter with the equation in place of data. The notebook then hands that error bar to a real filter, which adds it to the doubt about the model.

**The essence.** The error bar covers the steps you took, and says nothing about the equation you chose.

**Objectives.** By the end of the chapter you can:

- run a solver that says how wrong it might be, and check it;
- add its doubt to a forecast, next to the doubt about the model.

**Symbols.** $\gvect{\xi}$ holds the state and its first $\nu$ derivatives, $((\nu + 1) D_x,)$, and $\mat{E}_0$ and $\mat{E}_1$ pick the state and the first derivative out of it, $(D_x, (\nu + 1) D_x)$. $\vect{r}_k$ is what is left over when the guess is put into the equation, $(D_x,)$. $\gmat{\Sigma}_\text{step}$ is the solver's covariance and $\gmat{\Sigma}_\text{model}$ is the one for what the equation leaves out, both $(D_x, D_x)$.

**Key equations**

- The belief: $\gvect{\xi} = [\vect{x}; \dot{\vect{x}}; \dots; \vect{x}^{(\nu)}]$, where the highest derivative wanders like Brownian motion
- The data is the equation: $\vect{r}_k = \mat{E}_1 \gvect{\xi}_k - f(\mat{E}_0 \gvect{\xi}_k, t_k) = \vect{0}$
- One step: predict $\gvect{\xi}$, then correct it as a Kalman filter would
- For a forecast: $\gmat{\Sigma} = \gmat{\Sigma}_\text{model} + \gmat{\Sigma}_\text{step}$, a sum and never a swap

**Under the hood.** `march.ODEFilter` runs under `march.run` like any other stepper, with square-root updates from gaussx. filterax reads its result through `SolverErrorNoise`.

**Derivations.** integrix: [marches](../theory/07_marches.md), for the ODE filter. vardax: [the data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/), for the filter that uses it.

**Where it breaks.** For the plankton the solver does well: after the first day of the run, its error never exceeds about two of its own standard deviations. Now make the growth rate 5% wrong. The answer moves by 1 mmol m⁻³, which is about 700 of those standard deviations, and the error bar is as narrow as before.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 | An ODE solver with error bars, and what a filter does with them | noun phrase | `ODEFilter` (strategy) | plankton | smoothness as a prior, the equation as data, adding two kinds of doubt | rework, [theory 7](../theory/07_marches.md) |

(int-part-9)=
## Part IX · Put it to work

*Does it hold up on a real problem?*

**What it is.** Three larger problems, one notebook each. Each is chosen because it needs sums, steps and gradients at once, and each one ends with a check that could fail.

**The essence.** The method is finished when the budget closes.

**Objectives.** By the end of the part you can:

- plan a whole calculation, from the samples to the error bar;
- say which step of it matters most.

(int-ch17)=
### 17 · Atmosphere

**Level 1 · sentence.** From a methane spectrum to an emission rate, with its error bar.

**ELI5.** A pipe is leaking gas that nobody can see. A satellite passes over and notices that the sunlight is a little dimmer in one colour. From that faint shadow you have to say how many kilograms leak out every hour. And you have to say how sure you are, because someone is going to send a repair crew.

**What it is.** The chapter makes a plume, lets a satellite look at it, and works its way back to the leak. Nearly every step is an integral from this series: light through a column, a band of wavelengths, a plume that marches downwind, the mass in a patch, the flow across a line. It gets the emission rate in two ways and finds out why they disagree.

**The essence.** Every step is a weighted sum, and the uncertainty of the wind goes straight through all of them.

**Objectives.** By the end of the chapter you can:

- follow a measurement from photons to kilograms per hour;
- compare two estimates, and explain the gap;
- put an error bar on the result, and say what dominates it.

**Symbols.** $\hat{\Omega}$ is the methane above each pixel, in kg m⁻², as the satellite sees it, and $P$ is the set of pixels that count as plume. $U$ is the wind speed and $L_P$ is the length of the plume along the wind. $Q$ is the emission rate, and $y$ runs across the wind.

**Key equations**

- The mass you can see: $M_P = \sum_{n \in P} \hat{\Omega}_n \Delta A$, with $\Delta A$ the area of a pixel
- From mass to rate: $\hat{Q} = M_P U / L_P$
- From a line across the plume: $\hat{Q} = U \int \hat{\Omega}(x, y) \mathrm{d}y$
- How sure: the mean and the spread of $\hat{Q}$ over random draws of the wind and the noise

**Under the hood.** `rule`, `scan`, `march`, `adjoint` and `expect`, one after the other. The derivative of the mass with respect to the wind goes back through every step of the plume.

**Derivations.** integrix: [a methane plume from end to end](../theory/13_methane_example.md), which this notebook takes over. plumax: [its docs](https://jejjohnson.github.io/plumax/), for real plumes.

**Where it breaks.** The leak is 1,080 kg h⁻¹. Adding up the mass in the visible plume gives 857 kg h⁻¹, a fifth too low, because the faint edges fall below the noise and are never counted. The average of many lines across the plume gives 1,075.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 | From a spectrum to an emission rate, and how sure we are | sentence | `run` (algorithm) | methane plume | every module once, two estimates of one leak, the wind and the noise | rework, [theory 13](../theory/13_methane_example.md) |

(int-ch18)=
### 18 · Ocean

**Level 1 · sentence.** A year in the upper ocean, and which forcing mattered.

**ELI5.** In spring the sun warms the top of the sea, and in autumn the wind stirs it all up again. At the end of the year the water is a little warmer than at the start. Was it the sunny week in June, the calm in August, or the storm that never came? You can't run the year again without June, but your computer can do something better.

**What it is.** The chapter steps one column of the upper ocean through a year, with heat and wind from a record. The slow parts are explicit and the mixing is implicit. It checks that the heat that went in is the heat that is there, and then runs backwards to say how much each day of the record contributed.

**The essence.** Close the budget forwards, then ask the question backwards.

**Objectives.** By the end of the chapter you can:

- run a stiff column model for a year;
- close its heat budget;
- rank the days of a forcing record by how much they mattered.

**Symbols.** $T(z, t)$ is the temperature at depth $z$, and $\kappa$ is how fast heat mixes there, in m² s⁻¹. $q(t)$ is the heat that enters at the surface, in W m⁻², with $q_j$ its value on day $j$, and $\rho c_p$ turns heat into temperature. $H$ is the depth of the column and $E$ is the heat in it, in J m⁻².

**Key equations**

- The column: $\partial_t T = \partial_z (\kappa \partial_z T)$, with $q(t)$ coming in at the top
- The heat in it: $E(t) = \rho c_p \int_0^H T(z, t) \mathrm{d}z$
- The budget: $E(T_\text{end}) - E(0) = \int_0^{T_\text{end}} q(t) \mathrm{d}t$, with no heat through the bottom
- What each day did: $\partial \mathcal{J} / \partial q_j$ for all 365 days, from one backward run

**Under the hood.** An IMEX march with a checkpointed adjoint, and the forcing as a `SampledPath`.

**Derivations.** integrix: [quickstart](../guide/quickstart.md), for ten days of the same column.

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 | A year in the upper ocean, and which forcing mattered | sentence | `imex_solver` (setup) | ocean column | a year of forcing, a closed heat budget, a ranking of days | new |

(int-ch19)=
### 19 · Land

**Level 1 · sentence.** From rain and snow to a river, tuned on its gauge.

**ELI5.** It snowed all winter, and in April the river is suddenly full. The rain that falls today is in the river tomorrow. The snow that fell in January has been waiting. You have a thermometer, a rain gauge and a measurement of the river, and you want to know what next week looks like.

**What it is.** The chapter builds a small river model: snow that waits, a store that drains, and a gauge to compare with. The daily weather comes in as samples, the melt starts and stops, and nothing may go below zero. A handful of numbers are then tuned on the gauge, with gradients through several winters.

**The essence.** A river is an integral with a memory, and the gauge tells you how long the memory is.

**Objectives.** By the end of the chapter you can:

- couple a snowpack to a river;
- tune the model on one set of years and test it on another;
- say which number the gauge can't pin down.

**Symbols.** $S$ is the water held as snow and $V$ is the water in the store, both in mm. $T_\text{air}$ is the temperature of the air and $T_0$ is the temperature at which snow melts. $P_\text{s}$ and $P_\text{r}$ are snowfall and rain, in mm per day, $m$ is how much snow melts per degree and day, and $F$ is the melt, in mm per day. $\tau_\text{r}$ is how long the store remembers, $R_k$ is the river on day $k$, $y_k$ is the gauge and $\sigma$ is its noise.

**Key equations**

- The melt: $F = m \max(T_\text{air} - T_0, 0)$ while $S > 0$, and $F = 0$ once the snow is gone
- Snow: $\dot{S} = P_\text{s} - F$
- The store: $\dot{V} = P_\text{r} + F - V / \tau_\text{r}$, with the same $F$, so no water appears from nowhere; the river is $R = V / \tau_\text{r}$
- The cost: $\mathcal{J}(\gvect{\theta}) = \frac{1}{2} \sum_k (R_k(\gvect{\theta}) - y_k)^2 / \sigma^2$ for $\gvect{\theta} = (m, T_0, \tau_\text{r})$

**Under the hood.** One solve with samples and events, one gradient through it, and a solver from [the optimisation series](https://jejjohnson.github.io/argminax/tutorials/).

**Derivations.** Still to be written.

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 | From rain and snow to a river, tuned on its gauge | sentence | `SampledPath` (structure) | river | waiting snow, a draining store, training years and test years | new |

(int-left-out)=
## What this page leaves out

These subjects touch integrals and time stepping and are taught elsewhere, on purpose.

- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** particle filters and resampling, and costs over a window of time.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** integrals of a kernel over an uncertain input.
- **Taught in the [optimisation series](https://jejjohnson.github.io/argminax/tutorials/):** what a gradient, a JVP and a VJP are, and the solvers that use them.
- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** how the systems inside an implicit step are solved.
- **Kept for a series on simulating the ocean and the atmosphere:** grids in two and three dimensions, the tendencies that live on them, and elliptic solves. Here space is a column, a ring or a lake at most.
- **Not planned:** delay equations, boundary-value problems, and jumps driven by rare events.

(int-build-list)=
## What has to be built first

Five notebooks carry a ⚒, and none of them is on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 11.3 | a split step that takes the exact solve of its linear part | [integrix#156](https://github.com/jejjohnson/integrix/issues/156) |
| 12.3 | departure points that stay on the sphere | [integrix#158](https://github.com/jejjohnson/integrix/issues/158) |
| 12.3 | a semi-Lagrangian step with fast waves and forcing | [integrix#159](https://github.com/jejjohnson/integrix/issues/159) |
| 13.2 | modified Patankar steps, positive and conservative | [integrix#155](https://github.com/jejjohnson/integrix/issues/155) |
| 13.4 | a digital filter for the first state | [integrix#157](https://github.com/jejjohnson/integrix/issues/157) |
| 14.4 | implicit solvers with a matrix-free gradient, and the memory bug it fixes | [integrix#160](https://github.com/jejjohnson/integrix/issues/160), [integrix#161](https://github.com/jejjohnson/integrix/issues/161) |

Everything else on the page can be written with the code we have.

(int-written)=
## Where the written pages go

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here. The guides and the mathematical reference keep their own sections.

The chapters of the mathematical reference stay where they are, because they hold the derivations. The series takes over their examples, and those of the guides.

| Written page | Goes into |
| --- | --- |
| [Global and local convergence](theory_convergence.ipynb) | 1.3 |
| [Quickstart](../guide/quickstart.md) | 3.1, 9.1, 14.3, 18.1 |
| [Spatial integrals](../guide/spatial_integrals.md) | 2.1, 2.2 |
| [The integral](../theory/01_integral.md), [weighted summation](../theory/02_weighted_summation.md), [bases and stencils](../theory/04_bases_and_stencils.md) | 1.1, 1.2, 1.4 |
| [Rules](../theory/05_rules.md), [precision](../theory/11_precision.md) | 2.1, 2.3 |
| [Scans](../theory/06_scans.md), [adaptivity](../theory/08_adaptivity.md) | 3.1, 4.1 |
| [Marches](../theory/07_marches.md) | 8.1, 8.2, 8.3, 9.1, 10.3, 12.1, 16.1 |
| [Adjoints](../theory/09_adjoints.md) | 14.1, 14.2, 14.3 |
| [Expectations](../theory/10_expectations.md) | 4.2, 4.3, 5.1, 5.2 |
| [A methane plume from end to end](../theory/13_methane_example.md) | 17.1 |
