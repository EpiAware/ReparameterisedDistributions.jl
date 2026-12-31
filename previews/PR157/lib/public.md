# Public API — ReparameterisedDistributions.jl

    ReparameterisedDistributions

Parameter-convention switches for Distributions.jl: wrap a distribution so that
it is parameterised by the quantities a modeller reasons about — its moments —
rather than by its native parameters.

Distributions.jl parameterises each family by its native parameters: a `Gamma`
by shape and scale, a `LogNormal` by the mean and standard deviation of its
logarithm. A delay distribution, though, is elicited as a mean and a standard
deviation, and a prior belongs on the mean. Independent priors on shape and
scale do not give a chosen prior on the mean.

[`reparameterise`](@ref) returns a `Distribution` whose parameters are the
moments. It can be used on the right of a `~` in a probabilistic model, and it
is differentiable, so the moments can be sampled. [`native`](@ref) gives the
native distribution, and through it the native parameters. [`rescale`](@ref)
scales one parameter and holds the others fixed.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> d = reparameterise(LogNormal; mean = 8.0, sd = 2.0);

julia> (params(d), round(mean(d); digits = 4), round(std(d); digits = 4))
((8.0, 2.0), 8.0, 2.0)
```

## `AbstractReparameterisedDistribution`


Supertype for a distribution that stands in for a native family under a
different parameterisation.

A subtype stores the alternative parameters and reports them as its own. Its
variate form and value support are those of the family it wraps, so a wrapper
around a discrete family stays discrete.

# See also
- [`reparameterise`](@ref): the public constructor.
- [`Reparameterised`](@ref): the concrete wrapper.

## `GLMDistribution`


A GLM likelihood: the distribution of the observation vector `y`, given the
covariates `X`.

Each `y[i]` follows `family` with mean `linkinv(intercept + X[i, :]' * beta +
offset[i])` and the family's other parameters, such as `dispersion` for
`NegativeBinomial` (as in `reparameterise(NegativeBinomial; mean,
dispersion)`; `overdispersion` works too) or `sd` for `Normal`.

`Poisson` and `NegativeBinomial` with the log link, `Normal` with the identity
link and `Bernoulli` with the logit link are fast. They follow Stan's
`poisson_log_glm`, `neg_binomial_2_log_glm`, `normal_id_glm` and
`bernoulli_logit_glm`. `Exponential`, `Gamma`, `LogNormal`, `Beta`,
`InverseGaussian` and `Weibull` also work, with the parameters that
`reparameterise` takes beside their `mean`. So does a family you register by
`mean`.

# Arguments
- `family`: the observation family, such as `Poisson`, as a type or an
  instance.
- `X`: the covariates, one row per observation; a sparse matrix works too.
- `beta`: the coefficients, one per column of `X`.

# Keyword Arguments
- `link`: `log`, `identity` or `logit`; the usual link by default for the four
  fast families, and required for any other.
- `intercept`: `0` by default.
- `offset`: a vector added to each linear predictor, or `nothing`.
- `check_args`: whether to reject an invalid `dispersion`, `overdispersion` or
  `sd`, `true` by default. With `false`, `logpdf` is `-Inf` there, as a
  sampler needs.
- the family's other parameters, by name.

# Fields
- `X`, `beta`, `intercept`, `offset`, `link`: as above.
- `others`: the family's other parameters.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: GLMDistribution

julia> d = GLMDistribution(Poisson, [0.5; -0.5;;], [0.3]; intercept = 1.0);

julia> round.(mean(d); digits = 3)
2-element Vector{Float64}:
 3.158
 2.34
```

# See also
- [`reparameterise`](@ref): how the other families are parameterised.

## `Reparameterised`


A native distribution family stood up under an alternative parameterisation.

Stores the alternative parameter values in the order of the registered `names`,
and converts to the native family through [`to_native`](@ref) whenever a
density, moment or sample is asked for. `params` reports the alternative values,
not the native ones, so it is those that the ecosystem's parameter introspection
sees and that a prior can be placed on.

The family `D`, the parameter `names` and the variate form and value support are
type parameters, so a wrapper around a discrete family stays discrete and the
conversion is resolved at compile time.

# Fields
- `vals`: the alternative parameter values, in registered `names` order.

# See also
- [`reparameterise`](@ref): the public constructor.

## `native`


The native distribution a wrapper's alternative parameters convert to.

Most methods on a `Reparameterised` go through this, so it is also the way to reach the native parameters — the ones the
wrapped family was actually built from — when the moments alone are not
enough: `params(native(d))` rather than `params(d)`. Throws a `DomainError`
if `d`'s parameters are invalid — see [`valid_moments`](@ref).

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> d = reparameterise(LogNormal; mean = 8.0, sd = 2.0);

julia> native(d) isa LogNormal
true

julia> round.(params(native(d)); digits = 4)
(2.0491, 0.2462)
```

# See also
- [`to_native`](@ref): the per-family closed form this dispatches to.
- [`valid_moments`](@ref): the per-family guard checked first.

## `parameter_support`


The interval each alternative parameter of a family lies in.

A fitting package reads it to choose a default prior and a transform for each
parameter. It is a box, one `(lo, hi)` per name: [`valid_moments`](@ref) still
decides whether a point is valid, for example when one parameter bounds another.

Most parameters are positive, so the fallback gives `(0.0, Inf)` for every name.
A family with a parameter outside the positive half-line adds a method
alongside its [`to_native`](@ref) registration.

# Arguments
- the native family.
- `Val(names)`: the alternative parameter names, in canonical (sorted) order.

# Returns
A tuple of `(lo, hi)` pairs of `Float64`, one per name, in `names` order. A
parameter that is data has `nothing` in its place, as the `trials` of a
`BetaBinomial` do. A fit should leave it as it is.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: parameter_support

julia> parameter_support(Beta, Val((:mean, :sd)))
((0.0, 1.0), (0.0, Inf))

julia> parameter_support(reparameterise(Gamma; mean = 4.0, sd = 2.0))
((0.0, Inf), (0.0, Inf))
```

# See also
- [`valid_moments`](@ref): the validity check, which can be tighter.

## `reparameterise`


Wrap `dist_or_type` so that the keyword parameters given here are its parameters.

The keywords name an alternative parameterisation of the family. The wrapper
converts to the native family, by a formula where there is one and by a numeric
solve otherwise (`Weibull`). The result is a `Distribution`, so it can be used
on the right of a `~` in a probabilistic model.

`params` reports the alternative parameters, so priors are placed on them and
not on the native ones. Independent priors on a `Gamma`'s shape and scale do not
give a chosen prior on its mean.

Pass the family (`LogNormal`) or an instance of it, whose parameter values are
ignored. The keywords can be in any order.

# Arguments
- `dist_or_type`: the native family to wrap, as a type or an instance.

# Keyword Arguments
- `check_args`: whether to reject invalid parameters at construction, `true` by
  default. Turn it off for a sampler that can propose invalid parameters.
  `logpdf`, `logcdf`, `logccdf` and `loglikelihood` are then `-Inf`, and `pdf`,
  `cdf` and `ccdf` are `0`. Everything else, such as `mean`, `quantile` and
  `rand`, raises an error.
- `alt_params`: the alternative parameters.

A parameter can be an array, such as a vector of means. The result is then an
array of distributions, one for each element, that share the parameters given as
one number. `product_distribution` of it is the distribution of the whole array
of observations. It scores counts by their mean and overdispersion together,
which is faster than one at a time.

A `BetaBinomial` takes `probability`, `correlation` and `trials`. In its native
parameters the correlation is `1 / (alpha + beta + 1)`. The trials are data: a
whole number, or an array of them, that a fit leaves as it is.

A mean of 0 with an `sd` or `var` of 0 gives a point mass at 0 for `Gamma`,
`LogNormal`, `Weibull` and `InverseGaussian`, as for an expected concentration
of 0. So do values too small for the native parameters. Its `logpdf` is `0` at 0
and `-Inf` elsewhere. It has no [`native`](@ref) distribution.

!!! note
    `typeof(d)(params(d)...)` raises an error for one of these. Rebuild it
    with `reparameterise`. For the native parameters use `params(native(d))`.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> d = reparameterise(LogNormal; mean = 8.0, sd = 2.0);

julia> params(d)
(8.0, 2.0)

julia> isapprox(mean(d), 8.0)
true

julia> round.(params(native(d)); digits = 4)
(2.0491, 0.2462)
```

# See also
- [`native`](@ref): the native distribution a wrapper converts to.

## `rescale`


Scale `d`'s named parameter by `factor`, holding the others fixed.

The parameters are the ones `d` was built with. Scaling a mean this way keeps a
discrete family such as `NegativeBinomial` discrete, which scaling its values
would not.

`parameter` must be one of `d`'s parameters, and `d` must be a
[`Reparameterised`](@ref) distribution. Anything else raises an
`ArgumentError`.

# Arguments
- `d`: the distribution to rescale.
- `factor`: the multiplicative factor applied to `parameter`.

# Keyword Arguments
- `parameter`: the registered name to scale. Defaults to `:mean`.
- `check_args`: forwarded to the rebuilt wrapper; see [`reparameterise`](@ref).

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> d = reparameterise(Gamma; mean = 8.0, shape = 2.0);

julia> mean(rescale(d, 2.0))
16.0
```

# See also
- [`reparameterise`](@ref): the constructor `rescale` rebuilds through.

## `solve_moment`


Solve a family's moment equation for a scalar `s`, with an exact derivative.

Call this inside a [`to_native`](@ref) method, with three functions of your own.

- `residual(s, vals)` is the moment equation, zero at the solution.
- `deriv(s, vals)` is its derivative with respect to `s`.
- `bracket(pvals) -> (lo, hi)` is a sign-changing interval for `residual`,
  evaluated on `vals` stripped to its primal type.

The root-find runs on plain numbers. Two steps of `s - residual / deriv` then
leave the value unchanged and give the derivative from the implicit function
theorem. One step is enough for a gradient, and a Hessian needs both.

# Arguments
- the native family being converted to.
- `Val(names)`: the alternative parameter names.
- `residual`, `deriv`, `bracket`: the family's own moment equation.
- `vals`: the alternative parameter values, in `names` order.

# Examples
The `to_native` method that calls this must be registered under the
parameter names sorted alphabetically, as `reparameterise` canonicalises
its keywords that way before dispatching.

`solve_moment` is public but not exported, so import it by name.

```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: solve_moment

julia> s = solve_moment(
           Gamma, Val((:shape,)), (s, vals) -> exp(s) - vals[1],
           (s, vals) -> exp(s), pvals -> (-10.0, 10.0), (2.0,)
       );

julia> isapprox(s, log(2.0))
true
```

# See also
- [`to_native`](@ref): the conversion a numeric family calls this from.

## `test_reparameterisation`


Check a registered (family, parameter-name) pair against the whole
registration contract.

Runs one `@testset` covering everything a registration has to get right:
that it is registered at all and under the canonical (alphabetically
sorted) parameter names; that [`valid_moments`](@ref) answers `Bool` and
answers `true` at the point given; that [`to_native`](@ref) is inferred to
a concrete distribution of the family and never admits `nothing`; that the
wrapper builds, reports the given parameters as its own, keeps the
family's variate form and value support, and evaluates and samples as the
native distribution does; that any parameter named `mean`, `sd` or `var`
comes back out of the built distribution; and that each invalid point
given is rejected at construction and yields `-Inf` without it.

Written for a family registered from another package as much as for this
one's own: it imports nothing private, so a downstream registration can be
held to the same contract by the same code.

`Test` supplies this through a package extension, so a test suite reaches
it with `using Test`. Calling it without `Test` loaded raises.

# Arguments
- the native family the registration converts to.
- `names`: the alternative parameter names, as a tuple of `Symbol`s, in the
  order they are registered under.
- `vals`: valid alternative parameter values, in `names` order.

# Keyword Arguments
- `invalid`: alternative parameter tuples that must be rejected. Empty by
  default, but passing at least one is what checks that the family's guard
  actually guards.
- `rtol`: the relative tolerance the `mean`/`sd`/`var` round-trip is held
  to. Loose enough by default for a numeric conversion.

# Examples
```julia
using ReparameterisedDistributions, Distributions, Test
using ReparameterisedDistributions: test_reparameterisation

test_reparameterisation(Gamma, (:mean, :sd), (8.0, 3.0);
    invalid = ((8.0, -1.0), (-8.0, 1.0)))
```

# See also
- [`to_native`](@ref): one of the two hooks this checks.
- [`valid_moments`](@ref): the other.

## `to_native`


The conversion from a family's alternative parameters to the native
distribution.

Add a method for each family and set of names. Use a formula where there is one,
and otherwise call [`solve_moment`](@ref). Build the native distribution with
`check_args = false`, so the conversion stays differentiable.

A method can assume that [`valid_moments`](@ref) has passed. It must always
return a concrete `D`, never `nothing` for some inputs: Enzyme reverse mode can
give a silently wrong gradient for a call that returns either.

Check [`valid_moments`](@ref) before calling this directly. For invalid
parameters it may return a meaningless distribution or throw.

# Arguments
- the native family being converted to.
- `Val(names)`: the alternative parameter names, as a value type so the
  conversion is resolved at compile time.
- `vals`: the alternative parameter values, in `names` order.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: to_native

julia> nd = to_native(LogNormal, Val((:mean, :sd)), (8.0, 2.0));

julia> (nd isa LogNormal, round.(params(nd); digits = 4))
(true, (2.0491, 0.2462))
```

# See also
- [`reparameterise`](@ref): the public constructor that dispatches to this.
- [`native`](@ref): the wrapper-level accessor most callers want instead.
- [`valid_moments`](@ref): the guard checked before this runs.

## `valid_moments`


Whether a family's alternative parameters describe a member of the family,
answered without converting or throwing.

Every method checks this before it calls [`to_native`](@ref), which can then
assume valid parameters.

The check has to be on the alternative parameters. A conversion can hide an
invalid value: `LogNormal` and `Gamma` square the standard deviation, so a
negative one gives the same native distribution as a positive one.

Add a method for each family and set of names that has a [`to_native`](@ref)
method. Without one, every value counts as valid, and an invalid point gives a
finite, wrong density instead of `-Inf`.

# Arguments
- the native family being checked for.
- `Val(names)`: the alternative parameter names, as a value type so the
  check is resolved at compile time.
- `vals`: the alternative parameter values, in `names` order.

# Returns
`Bool`. Must not throw, and must also exclude points [`to_native`](@ref)
cannot represent even though the moment itself looks fine, such as a
numeric family's solvable window.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: valid_moments

julia> valid_moments(LogNormal, Val((:mean, :sd)), (8.0, 2.0))
true

julia> valid_moments(LogNormal, Val((:mean, :sd)), (8.0, -1.0))
false
```

# See also
- [`to_native`](@ref): the conversion this guards, registered alongside it.
