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
    for (i, mu) in enumerate(mean(d))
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
#
# Each fused kernel is a plain function of the observations, the linear
# predictor and the family's other parameter, and has a `_grad` companion that
# returns the log-density with its derivatives in one pass. The AD extensions
# turn the companions into rules, so reverse mode never differentiates
# `loggamma` or `digamma` itself; forward mode differentiates the kernel.

# A non-finite answer of the kernels' own type, for an invalid point.
function _neg_inf(y, eta, pars...)
    T = promote_type(float(eltype(y)), eltype(eta), map(typeof, pars)...)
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
    acc = zero(_neg_inf(y, eta, values(o)...))
    for i in eachindex(y, eta)
        mu = _linkinv(link, eta[i])
        _valid_mean(D, mu) || return _neg_inf(y, eta, values(o)...)
        acc += logpdf(_observation(D, mu, o), y[i])
    end
    return acc
end

function _glm_loglik(::Type{<:Poisson}, ::typeof(log), y, eta, o)
    return _poisson_log(y, eta)
end
function _glm_loglik(::Type{<:NegativeBinomial}, ::typeof(log), y, eta, o)
    return _negbin_log(y, eta, o.dispersion)
end
function _glm_loglik(::Type{<:Normal}, ::typeof(identity), y, eta, o)
    return _normal_id(y, eta, o.sd)
end
function _glm_loglik(::Type{<:Bernoulli}, ::typeof(logit), y, eta, o)
    return _bernoulli_logit(y, eta)
end

# Poisson, log link: y * eta - exp(eta) - log(y!).
function _poisson_log(y, eta)
    all(_count, y) || return _neg_inf(y, eta)
    acc = zero(_neg_inf(y, eta))
    for i in eachindex(y, eta)
        acc += y[i] * eta[i] - exp(eta[i]) - loggamma(y[i] + 1)
    end
    return acc
end

# d/d eta = y - exp(eta).
function _poisson_log_grad(y, eta)
    acc = zero(_neg_inf(y, eta))
    g = zeros(typeof(acc), length(eta))
    all(_count, y) || return _neg_inf(y, eta), g
    for (k, i) in enumerate(eachindex(y, eta))
        mu = exp(eta[i])
        acc += y[i] * eta[i] - mu - loggamma(y[i] + 1)
        g[k] = y[i] - mu
    end
    return acc, g
end

# NegativeBinomial by mean exp(eta) and dispersion phi, log link:
# lgamma(y + phi) - lgamma(y + 1) - lgamma(phi) + phi * log(phi)
#   + y * eta - (y + phi) * log(exp(eta) + phi).
function _negbin_log(y, eta, phi)
    (isfinite(phi) && phi > 0 && all(_count, y)) ||
        return _neg_inf(y, eta, phi)
    acc = zero(_neg_inf(y, eta, phi))
    log_phi = log(phi)
    for i in eachindex(y, eta)
        acc += loggamma(y[i] + phi) - loggamma(y[i] + 1) - loggamma(phi) +
            phi * log_phi + y[i] * eta[i] -
            (y[i] + phi) * logaddexp(eta[i], log_phi)
    end
    return acc
end

# With w = exp(eta) / (exp(eta) + phi) and r = (y + phi) / (exp(eta) + phi):
# d/d eta = y - (y + phi) * w, and
# d/d phi = digamma(y + phi) - digamma(phi) + log(phi) + 1
#   - log(exp(eta) + phi) - r.
function _negbin_log_grad(y, eta, phi)
    acc = zero(_neg_inf(y, eta, phi))
    g = zeros(typeof(acc), length(eta))
    g_phi = zero(acc)
    (isfinite(phi) && phi > 0 && all(_count, y)) ||
        return _neg_inf(y, eta, phi), g, g_phi
    log_phi = log(phi)
    for (k, i) in enumerate(eachindex(y, eta))
        log_den = logaddexp(eta[i], log_phi)
        acc += loggamma(y[i] + phi) - loggamma(y[i] + 1) - loggamma(phi) +
            phi * log_phi + y[i] * eta[i] - (y[i] + phi) * log_den
        g[k] = y[i] - (y[i] + phi) * exp(eta[i] - log_den)
        g_phi += digamma(y[i] + phi) - digamma(phi) + log_phi + 1 - log_den -
            (y[i] + phi) * exp(-log_den)
    end
    return acc, g, g_phi
end

# Normal, identity link: -n * (log(2 pi) / 2 + log(sd)) - ss / (2 sd^2), with
# ss the sum of squared residuals.
function _normal_id(y, eta, sd)
    (isfinite(sd) && sd > 0) || return _neg_inf(y, eta, sd)
    ss = zero(_neg_inf(y, eta, sd))
    @simd for i in eachindex(y, eta)
        ss += abs2(y[i] - eta[i])
    end
    return -length(y) * (log(2 * oftype(float(sd), pi)) / 2 + log(sd)) -
        ss / (2 * sd^2)
end

# d/d eta = (y - eta) / sd^2 = -d/d y, and d/d sd = -n / sd + ss / sd^3.
function _normal_id_grad(y, eta, sd)
    T = typeof(_neg_inf(y, eta, sd))
    g = zeros(T, length(eta))
    (isfinite(sd) && sd > 0) || return _neg_inf(y, eta, sd), g, -g, zero(T)
    ss = zero(T)
    for (k, i) in enumerate(eachindex(y, eta))
        r = y[i] - eta[i]
        ss += r^2
        g[k] = r / sd^2
    end
    n = length(y)
    val = -n * (log(2 * oftype(float(sd), pi)) / 2 + log(sd)) - ss / (2 * sd^2)
    return val, g, -g, -n / sd + ss / sd^3
end

_binary(y) = y == 0 || y == 1

# Bernoulli, logit link: y * eta - log(1 + exp(eta)).
function _bernoulli_logit(y, eta)
    all(_binary, y) || return _neg_inf(y, eta)
    acc = zero(_neg_inf(y, eta))
    for i in eachindex(y, eta)
        acc += y[i] * eta[i] - log1pexp(eta[i])
    end
    return acc
end

# d/d eta = y - logistic(eta).
function _bernoulli_logit_grad(y, eta)
    acc = zero(_neg_inf(y, eta))
    g = zeros(typeof(acc), length(eta))
    all(_binary, y) || return _neg_inf(y, eta), g
    for (k, i) in enumerate(eachindex(y, eta))
        acc += y[i] * eta[i] - log1pexp(eta[i])
        g[k] = y[i] - logistic(eta[i])
    end
    return acc, g
end
