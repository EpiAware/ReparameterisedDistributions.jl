@doc raw"""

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
"""
struct Reparameterised{
        D, names, N, T <: Real, F <: VariateForm,
        S <: ValueSupport, V <: NTuple{N, Real},
    } <: AbstractReparameterisedDistribution{F, S}
    "The alternative parameter values, in registered `names` order."
    vals::V
end

# Build the wrapper, taking the variate form and value support from the family
# being wrapped so a discrete family (a NegativeBinomial by mean and
# overdispersion, say) does not silently become continuous.
# Inlined, as Enzyme in reverse mode crashes on a call that returns the wrapper.
@inline function _reparameterised(
        ::Type{D}, names::Tuple{Vararg{Symbol}},
        vals::Tuple{Vararg{Real}}
    ) where {D}
    kept = _stored(D, Val(names), vals)
    return _wrapper_type(D, Val(names), eltype(vals), typeof(kept))(kept)
end
@inline function _wrapper_type(
        ::Type{D}, ::Val{names}, ::Type{T}, ::Type{V}
    ) where {D, names, T, V}
    F, S = Distributions.variate_form(D), Distributions.value_support(D)
    return Reparameterised{D, names, length(names), T, F, S, V}
end

# The parameters are numbers of one type `T`, except that a whole number, such
# as the trials of a `BetaBinomial`, is stored as an `Int`. `_vals` gives them
# all as one type again, as the methods for any family take them.
_stored(::Type, ::Val, vals) = vals
_vals(d::Reparameterised) = promote(d.vals...)
# One type of float. Promoted first, as a whole number does not widen a Float32.
_floats(vals) = map(float, promote(vals...))

@doc raw"""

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
- `check_args`: whether to reject invalid parameters at construction, `true` by
  default. Turn it off for a sampler that can propose invalid parameters.
  `logpdf`, `logcdf`, `logccdf` and `loglikelihood` are then `-Inf`, and `pdf`,
  `cdf` and `ccdf` are `0`. Everything else, such as `mean`, `quantile` and
  `rand`, raises an error.
- `alt_params`: the alternative parameters, as keywords.

A parameter can be an array, such as a vector of means. The result is then an
array of distributions, one for each element, that share the parameters given as
one number. `product_distribution` of it is the distribution of the whole array
of observations. For counts with one overdispersion it scores them together,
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
"""
function reparameterise(
        ::Type{D}; check_args::Bool = true,
        alt_params...
    ) where {D <: Distribution}
    nt = values(alt_params)
    isempty(keys(nt)) && _throw_no_parameters(D)
    return _build(D, Val(keys(nt)), values(nt); check_args = check_args)
end
@noinline function _throw_no_parameters(D)
    throw(
        ArgumentError(
            "reparameterise($(D)) needs the alternative parameters " *
                "as keywords, e.g. " *
                "reparameterise($(D); mean = 8.0, sd = 2.0)"
        )
    )
end

function reparameterise(
        ::Union{
            Truncated, Distributions.Censored, Distributions.AffineDistribution,
        }; kwargs...
    )
    throw(
        ArgumentError(
            "reparameterise the distribution first, and truncate, censor, " *
                "shift or scale the result, e.g. " *
                "truncated(reparameterise(Gamma; mean = 8.0, sd = 2.0); " *
                "upper = 10.0)"
        )
    )
end
function reparameterise(d::Distribution; kwargs...)
    return reparameterise(Base.typename(typeof(d)).wrapper; kwargs...)
end

@doc raw"""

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
"""
function rescale(
        d::Reparameterised{D, names}, factor::Real;
        parameter::Symbol = :mean, check_args::Bool = true
    ) where {D, names}
    idx = findfirst(==(parameter), names)
    idx === nothing && throw(
        ArgumentError(
            "$(D) is not registered by a `$(parameter)` parameter; the " *
                "registered parameters are $(names)"
        )
    )
    scaled = ntuple(
        i -> i == idx ? d.vals[i] * factor : d.vals[i],
        length(names)
    )
    return _build(D, Val(names), scaled; check_args = check_args)
end

function rescale(
        d::Distribution, factor::Real; parameter::Symbol = :mean,
        check_args::Bool = true
    )
    throw(
        ArgumentError(
            "rescale needs a distribution built by `reparameterise`, which " *
                "fixes the registered parameterisation to route " *
                "through; wrap " *
                "$(Base.typename(typeof(d)).wrapper) first, e.g. " *
                "rescale(reparameterise($(Base.typename(typeof(d)).wrapper); " *
                "mean = ..., ...), $(factor))"
        )
    )
end

# Keyword arguments are order-insensitive everywhere else in Julia, but `keys`
# of a keyword NamedTuple preserves the CALL-SITE order and the conversions
# dispatch on those names. Sort into a canonical order so that
# `reparameterise(LogNormal; sd = 2.0, mean = 8.0)` means what
# `reparameterise(LogNormal; mean = 8.0, sd = 2.0)` means.
#
# Generated, so the sort happens once at compile time from the names alone and
# the emitted code is a bare tuple permutation. Sorting at run time would
# compare `Symbol`s, and comparing `Symbol`s goes through a `ccall`
# (`jl_symbol_name`) that Mooncake cannot differentiate — and this sits on the
# sampler's hot path, because a model reconstructs the distribution at every
# gradient evaluation.
@generated function _canonical(::Val{names}, vals::Tuple) where {names}
    p = sortperm(collect(names))
    sorted = Tuple(collect(names)[p])
    permuted = Expr(:tuple, (:(vals[$(p[i])]) for i in eachindex(p))...)
    return :((Val($(QuoteNode(sorted))), $permuted))
end

# The construction shared by `reparameterise` and `rescale`. It sorts the names
# and promotes the values, so a mix of `Int` and `Float64` is stored as one
# concrete type.
#
# `names` is a `Val` because the names are type parameters of the result, which
# cannot be inferred from a plain tuple.
function _build(
        ::Type{D}, ::Val{names},
        vals::Tuple{Vararg{Real}}; check_args::Bool = true
    ) where {D, names}
    length(names) == length(vals) || throw(
        ArgumentError(
            "expected one value per parameter name, got " *
                "$(length(names)) names " *
                "and $(length(vals)) values"
        )
    )
    sorted, cvals = _canonical(Val(names), vals)
    pvals = _floats(cvals)
    d = _reparameterised(D, _names_in(sorted), pvals)
    check_args && _check_args(D, sorted, map(primal, pvals))
    return d
end
_names_in(::Val{names}) where {names} = names

# Raises an error for invalid parameters. It works on plain numbers and has no
# derivative.
function _check_args(::Type{D}, ::Val{names}, vals) where {D, names}
    if _valid(D, Val(names), vals)
        _check_conversion(D, Val(names), vals)
    elseif !_is_zero(D, Val(names), vals)
        _throw_invalid(D, Val(names), vals)
    end
    return nothing
end
@noinline function _throw_invalid(
        ::Type{D}, ::Val{names}, vals
    ) where {D, names}
    throw(
        DomainError(
            vals,
            "invalid $(collect(names)) for $(D)" *
                _requirement(D, Val(names)) *
                ". In a fit, pass `check_args = false`: impossible " *
                "values then have a `logpdf` of `-Inf`"
        )
    )
end

# What valid parameters need, where that is not plain from their names.
_requirement(::Type, ::Val) = ""

# A family whose density does not use the native distribution can skip this.
function _check_conversion(::Type{D}, names::Val, vals) where {D}
    return _check_native(to_native(D, names, vals))
end

# A comment between a docstring and its function detaches the docstring.
@doc raw"""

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
"""
valid_moments(::Type{D}, ::Val{names}, vals) where {D, names} = true

@doc raw"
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
"
function parameter_support(::Type{D}, ::Val{names}) where {D, names}
    return ntuple(_ -> (0.0, Inf), Val(length(names)))
end

function parameter_support(d::Reparameterised{D, names}) where {D, names}
    return parameter_support(D, Val(names))
end

# `valid_moments` on plain numbers. ForwardDiff breaks a tie by the derivative,
# so for its numbers `x > 0` can hold, and `x >= 0` fail, at exactly zero.
function _valid(::Type{D}, names::Val, vals) where {D}
    return valid_moments(D, names, map(primal, vals))::Bool
end
function _valid(d::Reparameterised{D, names}) where {D, names}
    return _valid(D, Val(names), _vals(d))
end

# Whether these are a mean and a spread of 0, which make a positive family a
# point mass at 0, or so close to it that the native parameters, which take
# powers up to `mean^3`, cannot be formed. It is not one of the `valid_moments`,
# so each method answers for it itself. The methods a sampler calls ask only
# once the parameters are not valid, so that it costs the usual ones nothing.
const _PositiveFamily = Union{Gamma, InverseGaussian, LogNormal, Weibull}
_is_zero(::Type, ::Val, vals) = false
function _is_zero(
        ::Type{D}, names::Union{Val{(:mean, :sd)}, Val{(:mean, :var)}}, vals
    ) where {D <: _PositiveFamily}
    tiny(x) = 0 <= x && x^3 < floatmin(x)
    return all(tiny, map(primal, vals)) && !_valid(D, names, vals)
end
function _is_zero(d::Reparameterised{D, names}) where {D, names}
    return _is_zero(D, Val(names), _vals(d))
end

# Force the native conversion through the family's own argument checks once,
# at construction. `to_native` itself builds with `check_args = false` so it
# stays branch-free and differentiable on the hot path; this catches a class
# of invalid input the moment guard structurally cannot, such as an infinite
# moment (`Gamma(mean = Inf, sd = 1.0)` passes `mean > 0` but is not a Gamma).
function _check_native(nd::Distribution)
    Base.typename(typeof(nd)).wrapper(Distributions.params(nd)...)
    return nothing
end

@doc raw"""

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
"""
function native(d::Reparameterised{D, names}) where {D, names}
    _valid(d) || throw(
        DomainError(
            d.vals,
            _is_zero(d) ? "a point mass at 0 has no $(D) parameters" :
                "invalid $(collect(names)) for $(D)"
        )
    )
    return to_native(D, Val(names), _vals(d))
end

# Reached only for a family and names with no `to_native` method of their own.
# A comment between a docstring and its function detaches the docstring.
@doc raw"""

The conversion from a family's alternative parameters to the native
distribution.

Add a method for each family and set of names. Use a formula where there is one,
and otherwise call [`solve_moment`](@ref). Build the native distribution with
`check_args = false`, so the conversion stays differentiable.

A method can assume that [`valid_moments`](@ref) has passed. It must always
return a concrete `D`, never `nothing` for some inputs: a call that could return
either has given a silently wrong gradient in Enzyme reverse mode.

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
"""
function to_native(::Type{D}, ::Val{names}, vals) where {D, names}
    known = map(_listed, _registered(D))
    # A variance is looked up as its standard deviation.
    asked = names == (:mean, :sd) ? "mean and sd (or var)" : _listed(names)
    throw(
        ArgumentError(
            "no reparameterisation of $(D) by $(asked) is " *
                "registered; " * (
                isempty(known) ? "the family has none" :
                    "the family can be given by " * join(known, ", or by ")
            )
        )
    )
end

_listed(names) = join(names, ", ", " and ")

# The names a family is registered by.
function _registered(::Type{D}) where {D}
    found = Tuple{Vararg{Symbol}}[]
    for m in methods(to_native, Tuple{Type{D}, Val, Any})
        names = first(Base.unwrap_unionall(m.sig).parameters[3].parameters)
        names isa Tuple && push!(found, names)
    end
    # The variance form exists for any family, but needs the one by `sd`.
    (:mean, :sd) in found || filter!(!=((:mean, :var)), found)
    return sort!(found)
end

# --- Distributions.jl interface --------------------------------------------
#
# The moments are the parameters: `params` reports the alternative values, so
# the ecosystem's parameter introspection reads and rebuilds in those
# coordinates. Everything else delegates to the native distribution.

params(d::Reparameterised) = d.vals

Base.minimum(d::Reparameterised) = minimum(native(d))
Base.maximum(d::Reparameterised) = maximum(native(d))
# These have the same support at any parameters, so they need no conversion and
# answer at invalid ones too.
const _FixedSupport = Union{
    Beta, Exponential, Gamma, InverseGaussian, LogNormal, Normal, SkewNormal,
    Weibull,
}
Base.minimum(::Reparameterised{D}) where {D <: _FixedSupport} = minimum(D)
Base.maximum(::Reparameterised{D}) where {D <: _FixedSupport} = maximum(D)

function insupport(d::Reparameterised, x::Real)
    return _is_zero(d) ? iszero(x) : insupport(native(d), x)
end

# The methods a sampler calls. At invalid parameters they give `-Inf` or `0` in
# the promoted type, because raising would stop the sampler and a native
# distribution built from those parameters could give `NaN` gradients. The
# moments, `quantile` and `rand` raise there, through `native`.
#
# The `*_ad_safe` functions from EpiAwareADTools replace the native ones that
# automatic differentiation cannot handle, such as the `Gamma` cdf.
#
# Check `valid_moments` before calling `to_native`, so that the distribution
# always has a concrete type (see the `to_native` docstring). The two are one
# step for ReverseDiff (see `_one_step`), so a compiled tape makes the check
# again at each point it is replayed at.
function _evaluate(
        f::F, bad, d::Reparameterised{D, names}, x::Real
    ) where {F, D, names}
    return _one_step(_vals(d), x) do vals, at
        if !_valid(D, Val(names), vals)
            T = promote_type(eltype(vals), typeof(float(at)))
            return convert(T, _at_invalid(f, bad, D, Val(names), vals, at))
        end
        return f(to_native(D, Val(names), vals), at)
    end
end

# The result there: `bad`, unless it is a point mass at 0. It is a constant, and
# a separate call with an Enzyme rule that says so. Compiled as part of
# `_evaluate`, it made Enzyme crash on a Hessian of a `Weibull`. Both results
# are `Float64`, as Enzyme cannot compile a choice between two types.
@noinline function _at_invalid(
        f::F, bad, ::Type{D}, names::Val, vals, x
    ) where {F, D}
    return _is_zero(D, names, vals) ? _at_zero(f, primal(x)) : bad
end

# The result for a point mass at 0. Its density is a probability there, as for a
# `Dirac`.
_at_zero(::typeof(logpdf), x) = iszero(x) ? 0.0 : -Inf
_at_zero(::typeof(pdf_ad_safe), x) = iszero(x) ? 1.0 : 0.0
_at_zero(::typeof(cdf_ad_safe), x) = x >= 0 ? 1.0 : 0.0
_at_zero(::typeof(logcdf_ad_safe), x) = x >= 0 ? 0.0 : -Inf
_at_zero(::typeof(ccdf_ad_safe), x) = x >= 0 ? 0.0 : 1.0
_at_zero(::typeof(logccdf_ad_safe), x) = x >= 0 ? -Inf : 0.0

logpdf(d::Reparameterised, x::Real) = _evaluate(logpdf, -Inf, d, x)
pdf(d::Reparameterised, x::Real) = _evaluate(pdf_ad_safe, 0.0, d, x)
cdf(d::Reparameterised, x::Real) = _evaluate(cdf_ad_safe, 0.0, d, x)
logcdf(d::Reparameterised, x::Real) = _evaluate(logcdf_ad_safe, -Inf, d, x)
ccdf(d::Reparameterised, x::Real) = _evaluate(ccdf_ad_safe, 0.0, d, x)
logccdf(d::Reparameterised, x::Real) = _evaluate(logccdf_ad_safe, -Inf, d, x)

# The law whose cdf to use. Two families have their own, which need no
# conversion.
@inline function _law_for_cdf(::Type{D}, names::Val, vals) where {D}
    return to_native(D, names, vals)
end
@inline function _law_for_cdf(
        ::Type{D}, ::Val{names}, vals
    ) where {D <: Union{BetaBinomial, NegativeBinomial}, names}
    return _reparameterised(D, names, vals)
end

# log P(y < X <= x), from the upper tail when both points are above the mean.
# The Distributions method always uses the lower one, whose logs are both 0 far
# up.
function logdiffcdf(
        d::Reparameterised{D, names}, x::Real, y::Real
    ) where {D, names}
    primal(x) < primal(y) && throw(ArgumentError("requires x >= y."))
    return _one_step(promote(y, d.vals...), x) do args, high
        low, vals = first(args), Base.tail(args)
        T = promote_type(eltype(args), typeof(float(high)))
        if !_valid(D, Val(names), vals)
            inside = primal(low) < 0 <= primal(high)
            return T(inside && _is_zero(D, Val(names), vals) ? 0.0 : -Inf)
        end
        law = _law_for_cdf(D, Val(names), vals)
        upper = primal(low) > primal(mean(law))
        big = upper ? logccdf_ad_safe(law, low) : logcdf_ad_safe(law, high)
        small = upper ? logccdf_ad_safe(law, high) : logcdf_ad_safe(law, low)
        # The two are equal when nothing lies between the points.
        primal(small) < primal(big) || return T(-Inf)
        # Nothing lies beyond the second point, and -Inf has no slope.
        primal(small) == -Inf && return convert(T, big)
        return convert(T, big + log1mexp(small - big))
    end
end

function quantile(d::Reparameterised, q::Real)
    _is_zero(d) || return quantile(native(d), q)
    0 <= q <= 1 || throw(DomainError(q, "the quantile needs 0 <= q <= 1"))
    return zero(promote_type(eltype(_vals(d)), typeof(q)))
end

# A mean and a spread of 0 are the first two moments of a point mass at 0.
mean(d::Reparameterised) = _is_zero(d) ? d.vals[1] : mean(native(d))
function var(d::Reparameterised{D, names}) where {D, names}
    _is_zero(d) || return var(native(d))
    return last(names) == :var ? last(d.vals) : last(d.vals)^2
end
# `std` and `median` follow from `var` and `quantile`. These do not, and would
# fail with an `iterate` error without a method.
mode(d::Reparameterised) = mode(native(d))
modes(d::Reparameterised) = modes(native(d))
skewness(d::Reparameterised) = skewness(native(d))
kurtosis(d::Reparameterised) = kurtosis(native(d))
entropy(d::Reparameterised) = entropy(native(d))
mgf(d::Reparameterised, t::Real) = mgf(native(d), t)
cf(d::Reparameterised, t::Real) = cf(native(d), t)

sampler(d::Reparameterised) = _is_zero(d) ? d : sampler(native(d))
function Base.rand(rng::AbstractRNG, d::Reparameterised)
    return _is_zero(d) ? zero(eltype(_vals(d))) : rand(rng, native(d))
end

# `truncated` divides by the probability of the interval, which is 0 at invalid
# parameters and turns the `-Inf` there into `NaN`. Giving the interval all the
# probability instead keeps the density at 0 and its gradient finite. Drawing
# from it still raises, through `native`.
const _UnivariateWrapper =
    Reparameterised{<:Any, <:Any, <:Any, <:Any, Univariate}

function truncated(d::_UnivariateWrapper, l::T, u::T) where {T <: Real}
    return _truncated(d, l, u)
end
truncated(d::_UnivariateWrapper, l::Real, ::Nothing) = _truncated(d, l, nothing)
truncated(d::_UnivariateWrapper, ::Nothing, u::Real) = _truncated(d, nothing, u)

function _truncated(d::Reparameterised{D, names}, l, u) where {D, names}
    l === nothing || u === nothing || l <= u ||
        error("the lower bound must be less or equal than the upper bound")
    lower, upper = Val(l !== nothing), Val(u !== nothing)
    args = promote(_given(l)..., _given(u)..., d.vals...)
    terms = _steps(Val(5), args) do args
        _truncation(D, Val(names), lower, upper, args)
    end
    bound(x) = x === nothing ? nothing : convert(eltype(terms), x)
    return Truncated(d, bound(l), bound(u), terms...)
end

_given(::Nothing) = ()
_given(x) = (x,)
_split(::Val{true}, args) = first(args), Base.tail(args)
_split(::Val{false}, args) = nothing, args

# The terms `Truncated` keeps about its interval, from the bounds that are given
# and then the parameters: the log-cdf and cdf at the lower bound, the cdf at
# the upper one, and the probability between them and its log.
function _truncation(
        ::Type{D}, ::Val{names}, lower, upper, args
    ) where {D, names}
    l, rest = _split(lower, args)
    u, vals = _split(upper, rest)
    # At invalid parameters nothing is cut off (see above).
    T = eltype(args)
    _valid(D, Val(names), vals) || return _interval(T(-Inf), zero(T), zero(T))
    law = _law_for_cdf(D, Val(names), vals)
    # Nor does a bound at or past the edge of the support cut anything off. It
    # is dropped because the log of a probability of 0 has no finite derivative.
    cuts_low = l !== nothing && primal(l) > primal(minimum(law))
    cuts_high = u !== nothing && primal(u) < primal(maximum(law))
    # Above the mean, from the upper tail, as the cdf can be 1 at both bounds.
    if cuts_low && primal(l) > primal(mean(law))
        above = T(_log_above(law, l))
        past = cuts_high ? T(logccdf_ad_safe(law, u)) : T(-Inf)
        between = cuts_high ? logsubexp(above, past) : above
        upto = cuts_high ? log1mexp(past) : zero(T)
        return _interval(log1mexp(above), upto, between)
    end
    below = cuts_low ? T(_log_below(law, l)) : T(-Inf)
    upto = cuts_high ? T(logcdf_ad_safe(law, u)) : zero(T)
    between = cuts_low ?
        (cuts_high ? logsubexp(below, upto) : log1mexp(below)) : upto
    return _interval(below, upto, between)
end

function _interval(below, upto, between)
    return below, exp(below), exp(upto), exp(between), between
end

# log P(X < l) and log P(X >= l).
_log_below(d::ContinuousUnivariateDistribution, l) = logcdf_ad_safe(d, l)
_log_below(d, l) = logsubexp(logcdf_ad_safe(d, l), logpdf(d, l))
_log_above(d::ContinuousUnivariateDistribution, l) = logccdf_ad_safe(d, l)
_log_above(d, l) = logaddexp(logccdf_ad_safe(d, l), logpdf(d, l))

# The search for a draw would not end for a point mass outside the bounds.
function Base.rand(rng::AbstractRNG, d::Truncated{<:_UnivariateWrapper})
    _is_zero(d.untruncated) && !insupport(d, 0) && throw(
        DomainError((d.lower, d.upper), "a point mass at 0 is outside these")
    )
    return invoke(rand, Tuple{AbstractRNG, Truncated}, rng, d)
end

# EpiAwareADTools' version gives `NaN` at invalid parameters, so it is this one.
function truncated_ad_safe(
        d::_UnivariateWrapper, lower::Union{Real, Nothing},
        upper::Union{Real, Nothing}
    )
    return truncated(d, lower, upper)
end

# Scoring many observations converts the parameters once. The Distributions
# methods convert them again for each observation.
function loglikelihood(
        d::Truncated{<:_UnivariateWrapper}, x::AbstractArray{<:Real}
    )
    l, u = d.lower, d.upper
    total = loglikelihood(d.untruncated, x) - length(x) * d.logtp
    inside(xi) = (l === nothing || primal(xi) >= primal(l)) &&
        (u === nothing || primal(xi) <= primal(u))
    return all(inside, x) ? total : oftype(total, -Inf)
end

function loglikelihood(
        d::Distributions.Censored{<:_UnivariateWrapper},
        x::AbstractArray{<:Real}
    )
    l, u = d.lower, d.upper
    inside(xi) = (l === nothing || primal(xi) > primal(l)) &&
        (u === nothing || primal(xi) < primal(u))
    at(bound) = xi -> bound !== nothing && primal(xi) == primal(bound)
    within = filter(inside, x)
    n_low = count(at(l), x)
    n_high = u === nothing || at(l)(u) ? 0 : count(at(u), x)
    total = zero(eltype(_vals(d.uncensored))) * zero(float(eltype(x)))
    length(within) + n_low + n_high == length(x) || return oftype(total, -Inf)
    isempty(within) || (total += loglikelihood(d.uncensored, within))
    l === nothing || n_low == 0 || (total += n_low * logpdf(d, l))
    u === nothing || n_high == 0 || (total += n_high * logpdf(d, u))
    return total
end

# Invalid values pass through unchecked, as a sampler can propose them. `g` may
# return different number types, which are promoted to one.
function map_params(g::G, d::Reparameterised{D, names}) where {G, D, names}
    return _reparameterised(D, names, promote(map(g, d.vals)...))
end

# The generic `loglikelihood` sums `logpdf`, which would convert to the native
# distribution once per observation. This converts once, which matters most for
# a numeric conversion.
#
# It is limited to univariate families because a fully generic method would be
# ambiguous with the one in Distributions.
function loglikelihood(
        d::Reparameterised{D, names, N1, T, Univariate},
        x::AbstractArray{<:Real, M}
    ) where {D, names, N1, T, M}
    return _one_step(_vals(d)) do vals
        if !_valid(D, Val(names), vals)
            zeros = _is_zero(D, Val(names), vals) && all(iszero, x)
            out = promote_type(eltype(vals), float(eltype(x)))
            return convert(out, zeros ? 0.0 : -Inf)
        end
        return loglikelihood(to_native(D, Val(names), vals), x)
    end
end

function Base.show(io::IO, d::Reparameterised{D, names}) where {D, names}
    args = join(("$n = $v" for (n, v) in zip(names, d.vals)), ", ")
    # `nameof`, not `D` itself: printing the type directly qualifies it by
    # module whenever the active module differs from the one `D` is defined
    # in (a doctest sandbox, a TestItemRunner module, ...), so the same call
    # would print as `Distributions.Gamma` in one context and `Gamma` in
    # another. The short name is what a user actually typed and is always
    # in scope wherever `reparameterise` itself is, so it stays both
    # pasteable and stable across contexts.
    return print(io, "reparameterise(", nameof(D), "; ", args, ")")
end

# The compact form above stays code-reconstructable, so error messages and
# `join`/interpolation keep printing something a user can paste back in. The
# REPL can afford one more line: the native distribution the wrapper
# actually evaluates as, which is the thing a user most often wants to check
# when the moments are unfamiliar territory.
function Base.show(
        io::IO, ::MIME"text/plain",
        d::Reparameterised{D, names}
    ) where {D, names}
    show(io, d)
    print(io, "\n  native: ")
    if _valid(d)
        show(io, to_native(D, Val(names), _vals(d)))
    else
        print(io, "invalid parameters")
    end
    return nothing
end
