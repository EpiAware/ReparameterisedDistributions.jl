# Generalised linear model likelihoods: a distribution over the observation
# vector `y`, given covariates `X` held as data. The linear predictor is
# `eta = intercept .+ X * beta .+ offset`, and each observation follows the
# family with mean `linkinv(eta[i])` and the family's other parameters.
#
# Four (family, link) pairs have a fused log-density, written from the
# published formulas of Stan's GLM functions: Poisson with the log link
# (`poisson_log_glm`), NegativeBinomial with the log link
# (`neg_binomial_2_log_glm`), Normal with the identity link (`normal_id_glm`)
# and Bernoulli with the logit link (`bernoulli_logit_glm`). Any other pair
# sums the log-density of each observation's distribution.

@doc raw"""

A generalised linear model likelihood: a distribution over the observation
vector `y`, with the covariates `X` held as data.

The linear predictor is `eta = intercept .+ X * beta .+ offset`, and each
observation `y[i]` follows `family` with mean `linkinv(eta[i])`. The family's
other parameters are given by name and shared by every observation:
`dispersion` for `NegativeBinomial`, on the same mean and dispersion convention
as `reparameterise(NegativeBinomial; mean, dispersion)`, and `sd` for `Normal`.

`Poisson` and `NegativeBinomial` with the log link, `Normal` with the identity
link and `Bernoulli` with the logit link have a fused log-density, written from
the published formulas of Stan's `poisson_log_glm`, `neg_binomial_2_log_glm`,
`normal_id_glm` and `bernoulli_logit_glm` functions.
Any other family that is registered by `:mean` (for example `Gamma` by `mean`
and `shape`) sums the log-density of each observation instead.

An observation outside the family's support, or a non-positive `dispersion` or
`sd`, gives a log-density of `-Inf`.

# Arguments
- `family`: the observation family, such as `Poisson`.
- `X`: the covariates, one row per observation; any `AbstractMatrix`,
  sparse matrices included.
- `beta`: the coefficients, one per column of `X`.

# Keyword arguments
- `link`: `log`, `identity` or `logit`. Defaults to `log` for `Poisson` and
  `NegativeBinomial`, `identity` for `Normal` and `logit` for `Bernoulli`, and
  must be given for any other family.
- `intercept`: added to every linear predictor; `0` by default.
- `offset`: a vector added to the linear predictor, or `nothing` (the default).
- the family's other parameters, by name.

# Fields
- `X`: the covariates.
- `beta`: the coefficients.
- `intercept`: the intercept.
- `offset`: the offset, or `nothing`.
- `link`: the link function.
- `others`: the family's other parameters, as a `NamedTuple`.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> using ReparameterisedDistributions: GLMDistribution

julia> X = [1.0 0.5; 1.0 -0.5; 1.0 0.0];

julia> d = GLMDistribution(NegativeBinomial, X, [1.0, 0.3]; dispersion = 5.0);

julia> round.(mean(d); digits = 3)
3-element Vector{Float64}:
 3.158
 2.34
 2.718

julia> y = [3, 2, 4];

julia> each = [
           reparameterise(NegativeBinomial; mean = m, dispersion = 5.0)
           for m in mean(d)
       ];

julia> logpdf(d, y) ≈ sum(logpdf.(each, y))
true
```

# See also
- [`reparameterise`](@ref): the family parameterisation the generic path uses.
"""
struct GLMDistribution{
        D, L, M <: AbstractMatrix, B <: AbstractVector, T <: Real, O,
        P <: NamedTuple, S <: ValueSupport,
    } <: Distribution{Multivariate, S}
    "The covariates, one row per observation."
    X::M
    "The coefficients, one per column of `X`."
    beta::B
    "Added to every linear predictor."
    intercept::T
    "Added to the linear predictor, or `nothing`."
    offset::O
    "The link function: `log`, `identity` or `logit`."
    link::L
    "The family's other parameters, by name."
    others::P
end

function GLMDistribution(
        ::Type{D}, X::AbstractMatrix, beta::AbstractVector;
        link = _canonical_link(D), intercept::Real = false,
        offset::Union{Nothing, AbstractVector} = nothing, others...
    ) where {D <: Distribution}
    size(X, 2) == length(beta) || throw(
        DimensionMismatch(
            "X has $(size(X, 2)) columns but beta has $(length(beta)) entries"
        )
    )
    offset === nothing || length(offset) == size(X, 1) || throw(
        DimensionMismatch(
            "X has $(size(X, 1)) rows but offset has $(length(offset))"
        )
    )
    _check_link(link)
    o = NamedTuple(others)
    _check_others(D, o)
    S = Distributions.value_support(D)
    return GLMDistribution{
        D, typeof(link), typeof(X), typeof(beta), typeof(intercept),
        typeof(offset), typeof(o), S,
    }(X, beta, intercept, offset, link, o)
end

# --- Links -------------------------------------------------------------------

_canonical_link(::Type{<:Poisson}) = log
_canonical_link(::Type{<:NegativeBinomial}) = log
_canonical_link(::Type{<:Normal}) = identity
_canonical_link(::Type{<:Bernoulli}) = logit
function _canonical_link(::Type{D}) where {D}
    throw(ArgumentError("give the `link` for a $(D) GLM"))
end

_check_link(::Union{typeof(log), typeof(identity), typeof(logit)}) = nothing
function _check_link(link)
    throw(ArgumentError("the link must be `log`, `identity` or `logit`"))
end

_linkinv(::typeof(log), eta) = exp(eta)
_linkinv(::typeof(identity), eta) = eta
_linkinv(::typeof(logit), eta) = logistic(eta)

# --- The family's other parameters -------------------------------------------

_check_others(::Type{<:Poisson}, o::NamedTuple) = _need_names(Poisson, (), o)
function _check_others(::Type{<:Bernoulli}, o::NamedTuple)
    return _need_names(Bernoulli, (), o)
end
function _check_others(::Type{<:NegativeBinomial}, o::NamedTuple)
    return _need_names(NegativeBinomial, (:dispersion,), o)
end
_check_others(::Type{<:Normal}, o::NamedTuple) = _need_names(Normal, (:sd,), o)
# Any other family is reached through its `:mean` registration, so building
# one observation checks that the names are registered.
function _check_others(::Type{D}, o::NamedTuple) where {D}
    reparameterise(D; mean = 1.0, o..., check_args = false)
    return nothing
end

function _need_names(::Type{D}, names, o::NamedTuple) where {D}
    keys(o) == names && return nothing
    want = isempty(names) ? "no other parameters" : join(names, ", ")
    throw(ArgumentError("a $(D) GLM takes $(want), got $(join(keys(o), ", "))"))
end

# The distribution of one observation with mean `mu`.
_observation(::Type{<:Poisson}, mu, o) = Poisson(mu; check_args = false)
_observation(::Type{<:Bernoulli}, mu, o) = Bernoulli(mu; check_args = false)
_observation(::Type{<:Normal}, mu, o) = Normal(mu, o.sd; check_args = false)
function _observation(::Type{D}, mu, o) where {D}
    return reparameterise(D; mean = mu, o..., check_args = false)
end

# --- The linear predictor ----------------------------------------------------

function _linear_predictor(d::GLMDistribution)
    return _add_offset(d.X * d.beta .+ d.intercept, d.offset)
end
_add_offset(eta, ::Nothing) = eta
_add_offset(eta, offset) = eta .+ offset

# --- Distributions interface -------------------------------------------------

Base.length(d::GLMDistribution) = size(d.X, 1)

function params(d::GLMDistribution)
    return (d.intercept, d.beta, values(d.others)...)
end

function mean(d::GLMDistribution)
    return _linkinv.(Ref(d.link), _linear_predictor(d))
end

function var(d::GLMDistribution{D}) where {D}
    return [var(_observation(D, mu, d.others)) for mu in mean(d)]
end

function insupport(d::GLMDistribution{D}, y::AbstractVector{<:Real}) where {D}
    length(y) == length(d) || return false
    mu = mean(d)
    return all(eachindex(y)) do i
        insupport(_observation(D, mu[i], d.others), y[i])
    end
end

function _rand!(
        rng::AbstractRNG, d::GLMDistribution{D}, x::AbstractVector{<:Real}
    ) where {D}
    for (i, mu) in enumerate(mean(d))
        x[i] = rand(rng, _observation(D, mu, d.others))
    end
    return x
end

function _logpdf(d::GLMDistribution{D}, y::AbstractVector{<:Real}) where {D}
    return _glm_loglik(D, d.link, y, _linear_predictor(d), d.others)
end

function Base.show(io::IO, d::GLMDistribution{D}) where {D}
    n, p = size(d.X)
    print(io, "GLMDistribution{", nameof(D), "}")
    print(io, "(n = ", n, ", p = ", p, ", link = ", d.link, ")")
    return nothing
end

# --- Log-likelihood kernels -------------------------------------------------

# A non-finite answer of the kernels' own type, for an invalid point.
function _neg_inf(y, eta, o)
    T = promote_type(float(eltype(y)), eltype(eta), map(typeof, values(o))...)
    return convert(T, -Inf)
end

_count(y) = y >= 0 && isinteger(y)

# Whether `mu` is a valid mean for a native family. A reparameterised family
# guards its own parameters, so it accepts any mean here.
_valid_mean(::Type{<:Poisson}, mu) = isfinite(mu) && mu >= 0
_valid_mean(::Type{<:Bernoulli}, mu) = 0 <= mu <= 1
_valid_mean(::Type{<:Normal}, mu) = isfinite(mu)
_valid_mean(::Type, mu) = true

# Any family and link: the sum of each observation's log-density.
function _glm_loglik(::Type{D}, link, y, eta, o) where {D}
    acc = zero(_neg_inf(y, eta, o))
    for i in eachindex(y, eta)
        mu = _linkinv(link, eta[i])
        _valid_mean(D, mu) || return _neg_inf(y, eta, o)
        acc += logpdf(_observation(D, mu, o), y[i])
    end
    return acc
end

# Poisson, log link: y * eta - exp(eta) - log(y!).
function _glm_loglik(::Type{<:Poisson}, ::typeof(log), y, eta, o)
    all(_count, y) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    for i in eachindex(y, eta)
        acc += y[i] * eta[i] - exp(eta[i]) - loggamma(y[i] + 1)
    end
    return acc
end

# NegativeBinomial by mean exp(eta) and dispersion phi, log link:
# lgamma(y + phi) - lgamma(y + 1) - lgamma(phi) + phi * log(phi)
#   + y * eta - (y + phi) * log(exp(eta) + phi).
function _glm_loglik(::Type{<:NegativeBinomial}, ::typeof(log), y, eta, o)
    phi = o.dispersion
    (isfinite(phi) && phi > 0 && all(_count, y)) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    log_phi = log(phi)
    for i in eachindex(y, eta)
        acc += loggamma(y[i] + phi) - loggamma(y[i] + 1) - loggamma(phi) +
            phi * log_phi + y[i] * eta[i] -
            (y[i] + phi) * logaddexp(eta[i], log_phi)
    end
    return acc
end

# Normal, identity link: -log(2 pi) / 2 - log(sd) - (y - eta)^2 / (2 sd^2).
function _glm_loglik(::Type{<:Normal}, ::typeof(identity), y, eta, o)
    sd = o.sd
    (isfinite(sd) && sd > 0) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    log_norm = log(2 * oftype(float(sd), pi)) / 2 + log(sd)
    for i in eachindex(y, eta)
        acc += -log_norm - (y[i] - eta[i])^2 / (2 * sd^2)
    end
    return acc
end

# Bernoulli, logit link: y * eta - log(1 + exp(eta)).
function _glm_loglik(::Type{<:Bernoulli}, ::typeof(logit), y, eta, o)
    all(v -> v == 0 || v == 1, y) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    for i in eachindex(y, eta)
        acc += y[i] * eta[i] - log1pexp(eta[i])
    end
    return acc
end
