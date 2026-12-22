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

A GLM likelihood: the distribution of the observation vector `y`, given the
covariates `X`.

Each `y[i]` follows `family` with mean `linkinv(intercept + X[i, :]' * beta +
offset[i])` and the family's other parameters, such as `dispersion` for
`NegativeBinomial` (as in `reparameterise(NegativeBinomial; mean,
dispersion)`) or `sd` for `Normal`.

`Poisson` and `NegativeBinomial` with the log link, `Normal` with the identity
link and `Bernoulli` with the logit link are fast. They follow Stan's
`poisson_log_glm`, `neg_binomial_2_log_glm`, `normal_id_glm` and
`bernoulli_logit_glm`. Any other family registered by `mean`, such as `Gamma`
by `mean` and `shape`, also works.

# Arguments
- `family`: the observation family, such as `Poisson`.
- `X`: the covariates, one row per observation; a sparse matrix works too.
- `beta`: the coefficients, one per column of `X`.

# Keyword arguments
- `link`: `log`, `identity` or `logit`; the usual link by default for the four
  fast families, and required for any other.
- `intercept`: `0` by default.
- `offset`: a vector added to each linear predictor, or `nothing`.
- `check_args`: whether to reject an invalid `dispersion` or `sd`, `true` by
  default. With `false`, `logpdf` is `-Inf` there, as a sampler needs.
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
        offset::Union{Nothing, AbstractVector} = nothing,
        check_args::Bool = true, others...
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
    haskey(o, :mean) && throw(
        ArgumentError("a GLM's mean comes from `X` and `beta`; drop `mean`")
    )
    _check_others(D, o)
    check_args && !_valid_others(D, o) && _throw_others(D, o)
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
# Any other family is reached through its `:mean` registration. Only the names
# matter here: scoring one observation throws if they are not registered.
function _check_others(::Type{D}, o::NamedTuple) where {D}
    logpdf(_observation(D, 1.0, map(_ -> 1.0, o)), 1.0)
    return nothing
end

function _need_names(::Type{D}, names, o::NamedTuple) where {D}
    keys(o) == names && return nothing
    want = isempty(names) ? "no other parameters" : join(names, ", ")
    throw(ArgumentError("a $(D) GLM takes $(want), got $(join(keys(o), ", "))"))
end

# Whether the other parameters are valid. A reparameterised family judges them
# together with the mean, so it accepts any here.
function _valid_others(::Type{<:NegativeBinomial}, o)
    return isfinite(o.dispersion) && o.dispersion > 0
end
_valid_others(::Type{<:Normal}, o) = isfinite(o.sd) && o.sd > 0
_valid_others(::Type, o) = true

@noinline function _throw_others(::Type{D}, o) where {D}
    throw(DomainError(o, "invalid parameters for a $(D) GLM"))
end

# The distribution of one observation with mean `mu`.
_observation(::Type{<:Poisson}, mu, o) = Poisson(mu; check_args = false)
_observation(::Type{<:Bernoulli}, mu, o) = Bernoulli(mu; check_args = false)
_observation(::Type{<:Normal}, mu, o) = Normal(mu, o.sd; check_args = false)
function _observation(::Type{D}, mu, o) where {D}
    return reparameterise(D; mean = mu, o..., check_args = false)
end

# --- The linear predictor ----------------------------------------------------

# The covariates, wrapped so the Enzyme extension can give the linear predictor
# a rule. A sparse `X` is passed by reference, and Enzyme needs runtime activity
# to differentiate the call that copies it unless the call has a rule.
struct _Data{A}
    data::A
end

function _linear_predictor(d::GLMDistribution)
    return _linear_predictor(d.X, d.beta, d.intercept, d.offset)
end
function _linear_predictor(X, beta, intercept, offset)
    return _add_offset(X * beta .+ intercept, offset)
end
_linear_predictor(X::_Data, args...) = _linear_predictor(X.data, args...)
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
    _valid_others(D, d.others) || _throw_others(D, d.others)
    for (i, mu) in enumerate(mean(d))
        _valid_mean(D, mu) ||
            throw(DomainError(mu, "invalid mean for a $(D) GLM"))
        x[i] = rand(rng, _observation(D, mu, d.others))
    end
    return x
end

# The log-density reads the struct's fields straight away and passes them on as
# separate arguments, with `X` wrapped as data, so the struct, which holds
# constant data beside active coefficients, is not passed into the
# differentiated code. Enzyme needs runtime activity to differentiate through a
# struct like that.
function logpdf(d::GLMDistribution{D}, y::AbstractVector{<:Real}) where {D}
    length(y) == length(d) || throw(
        DimensionMismatch(
            "y has $(length(y)) observations but X has $(length(d)) rows"
        )
    )
    return _glm_logpdf(
        D, d.link, _Data(d.X), d.beta, d.intercept, d.offset, d.others, y
    )
end

function _logpdf(
        d::GLMDistribution{D}, y::AbstractVector{<:Real}
    ) where {D}
    return _glm_logpdf(
        D, d.link, _Data(d.X), d.beta, d.intercept, d.offset, d.others, y
    )
end

function _glm_logpdf(
        ::Type{D}, link, X::_Data, beta, intercept, offset, o, y
    ) where {D}
    eta = _linear_predictor(X, beta, intercept, offset)
    return _glm_loglik(D, link, y, eta, o)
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

# `y * eta`, with `0 * -Inf` as the limit `0`: a zero count at a zero mean.
_y_eta(y, eta) = iszero(y) ? zero(y * eta) : y * eta

# An infinite mean has no finite log-density.
_infinite(eta) = any(==(Inf), eta)

# Poisson, log link: y * eta - exp(eta) - log(y!).
function _glm_loglik(::Type{<:Poisson}, ::typeof(log), y, eta, o)
    (all(_count, y) && !_infinite(eta)) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    for i in eachindex(y, eta)
        acc += _y_eta(y[i], eta[i]) - exp(eta[i]) - loggamma(y[i] + 1)
    end
    return acc
end

# The tail of Stirling's series, loggamma(x) - (x - 1/2) * log(x) + x
# - log(2 pi) / 2 = 1/12x - 1/360x^3 + 1/1260x^5 - 1/1680x^7 + 1/1188x^9, to
# full precision for x >= 10.
function _stirling_tail(x)
    z = inv(x)
    w = z * z
    return z / 12 *
        (1 - w / 30 * (1 - 2w / 7 * (1 - 3w / 4 * (1 - 140w / 99))))
end

# loggamma(y + phi) - loggamma(phi) - y * log(phi), as a function of `y`. For a
# large phi the terms are far larger than their sum, which tends to 0, so the
# difference is taken in Stirling's series instead. `_rising_start` is the part
# that does not depend on `y`.
_rising_start(phi) = phi < 10 ? loggamma(phi) : _stirling_tail(phi)
function _log_rising(y, phi, log_phi, start)
    x = y + phi
    phi < 10 && return loggamma(x) - start - y * log_phi
    return (x - one(phi) / 2) * log1p(y / phi) - y + _stirling_tail(x) - start
end

# NegativeBinomial by mean exp(eta) and dispersion phi, log link:
# y * eta - log(y!) + log_rising(y, phi) - (y + phi) * log(1 + exp(eta) / phi).
# This tends to the Poisson log-density as phi grows.
function _glm_loglik(::Type{<:NegativeBinomial}, ::typeof(log), y, eta, o)
    phi = o.dispersion
    (_valid_others(NegativeBinomial, o) && all(_count, y) && !_infinite(eta)) ||
        return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    log_phi = log(phi)
    start = _rising_start(phi)
    for i in eachindex(y, eta)
        acc += _y_eta(y[i], eta[i]) - loggamma(y[i] + 1) +
            _log_rising(y[i], phi, log_phi, start) -
            (y[i] + phi) * log1pexp(eta[i] - log_phi)
    end
    return acc
end

# Normal, identity link: -log(2 pi) / 2 - log(sd) - (y - eta)^2 / (2 sd^2).
function _glm_loglik(::Type{<:Normal}, ::typeof(identity), y, eta, o)
    sd = o.sd
    _valid_others(Normal, o) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    log_norm = log(2 * oftype(float(sd), pi)) / 2 + log(sd)
    for i in eachindex(y, eta)
        acc += -log_norm - (y[i] - eta[i])^2 / (2 * sd^2)
    end
    return acc
end

# Bernoulli, logit link: y * eta - log(1 + exp(eta)). At an infinite eta that is
# Inf - Inf, so the equal form -log(1 + exp(-eta)) for a 1 gives the limit.
function _bernoulli_term(y, eta)
    isinf(eta) && return -log1pexp((1 - 2 * y) * eta)
    return y * eta - log1pexp(eta)
end

function _glm_loglik(::Type{<:Bernoulli}, ::typeof(logit), y, eta, o)
    all(v -> v == 0 || v == 1, y) || return _neg_inf(y, eta, o)
    acc = zero(_neg_inf(y, eta, o))
    for i in eachindex(y, eta)
        acc += _bernoulli_term(y[i], eta[i])
    end
    return acc
end
