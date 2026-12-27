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

# Keyword arguments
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

# The checks are a separate call, given sizes and not the data, so this can
# be inlined. Enzyme needs runtime activity to differentiate a call
# that returns constant data beside active coefficients.
@inline function GLMDistribution(
        ::Type{D}, X::AbstractMatrix, beta::AbstractVector;
        link = _canonical_link(D), intercept::Real = zero(eltype(beta)),
        offset::Union{Nothing, AbstractVector} = nothing,
        check_args::Bool = true, others...
    ) where {D <: Distribution}
    o = NamedTuple(others)
    n_offset = offset === nothing ? size(X, 1) : length(offset)
    _check_glm(D, size(X), length(beta), n_offset, link, o, check_args)
    S = Distributions.value_support(D)
    return GLMDistribution{
        D, typeof(link), typeof(X), typeof(beta), typeof(intercept),
        typeof(offset), typeof(o), S,
    }(X, beta, intercept, offset, link, o)
end

function GLMDistribution(
        d::Distribution, X::AbstractMatrix, beta::AbstractVector; kwargs...
    )
    return GLMDistribution(
        Base.typename(typeof(d)).wrapper, X, beta; kwargs...
    )
end

@noinline function _check_glm(
        ::Type{D}, (n, p), n_beta, n_offset, link, o, check_args
    ) where {D}
    p == n_beta || throw(
        DimensionMismatch("X has $p columns but beta has $n_beta entries")
    )
    n == n_offset || throw(
        DimensionMismatch("X has $n rows but offset has $n_offset")
    )
    _check_link(link)
    haskey(o, :mean) && throw(
        ArgumentError("a GLM's mean comes from `X` and `beta`; drop `mean`")
    )
    _check_others(D, o)
    check_args && !_valid_others(D, o) && _throw_others(D, o)
    return nothing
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
    keys(o) == (:overdispersion,) && return nothing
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

_overdispersion(o::NamedTuple{(:overdispersion,)}) = o.overdispersion
_overdispersion(o::NamedTuple{(:dispersion,)}) = inv(o.dispersion)

# Whether the other parameters are valid. A reparameterised family judges them
# together with the mean, so it accepts any here.
function _valid_others(::Type{<:NegativeBinomial}, o)
    return _nonnegative(_overdispersion(o))
end
_valid_others(::Type{<:Normal}, o) = _positive(o.sd)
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
# struct like that, and `@inline` is what keeps the struct from being built.
# `_glm_logpdf` needs it too, or its wrapped `X` is stored for the call.
@inline function logpdf(
        d::GLMDistribution{D}, y::AbstractVector{<:Real}
    ) where {D}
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

@inline function _glm_logpdf(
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

# Whether `mu` is a valid mean for a native family. A reparameterised family
# guards its own parameters, so it accepts any mean here.
_valid_mean(::Type{<:Poisson}, mu) = _nonnegative(mu)
_valid_mean(::Type{<:Bernoulli}, mu) = 0 <= primal(mu) <= 1
_valid_mean(::Type{<:Normal}, mu) = isfinite(mu)
_valid_mean(::Type, mu) = true

# Any family and link: the sum of each observation's log-density. Each one is
# one step for ReverseDiff (see `_one_step` in negbin.jl), as a compiled tape
# would otherwise keep the answer to whether the mean is valid.
function _glm_loglik(::Type{D}, link, y, eta, o) where {D}
    acc = zero(_neg_inf(y, eta, values(o)...))
    names = Val(keys(o))
    for i in eachindex(y, eta)
        acc += _one_step(promote(eta[i], values(o)...), y[i]) do vals, at
            _glm_term(D, link, names, vals, at)
        end
    end
    return acc
end

# One observation's log-density, given its linear predictor and then the
# family's other parameters, called `names`.
function _glm_term(::Type{D}, link, ::Val{names}, vals, y) where {D, names}
    mu = _linkinv(link, first(vals))
    o = NamedTuple{names}(Base.tail(vals))
    (_valid_mean(D, mu) && _valid_others(D, o)) || return _neg_inf(y, vals...)
    return logpdf(_observation(D, mu, o), y)
end

function _glm_loglik(::Type{<:Poisson}, ::typeof(log), y, eta, o)
    return _poisson_log(y, eta)
end
function _glm_loglik(::Type{<:NegativeBinomial}, ::typeof(log), y, eta, o)
    return _negbin_log(y, eta, _overdispersion(o))
end
function _glm_loglik(::Type{<:Normal}, ::typeof(identity), y, eta, o)
    return _normal_id(y, eta, o.sd)
end
function _glm_loglik(::Type{<:Bernoulli}, ::typeof(logit), y, eta, o)
    return _bernoulli_logit(y, eta)
end

# `y * eta`, with `0 * -Inf` as the limit `0`: a zero count at a zero mean.
_y_eta(y, eta) = iszero(y) ? zero(y * eta) : y * eta

# Counts with no infinite mean, which has no finite log-density.
_valid_counts(y, eta) = all(_is_count, y) && !any(e -> primal(e) == Inf, eta)

# Poisson, log link: y * eta - exp(eta) - log(y!).
function _poisson_log(y, eta)
    _valid_counts(y, eta) || return _neg_inf(y, eta)
    acc = zero(_neg_inf(y, eta))
    for i in eachindex(y, eta)
        acc += _y_eta(y[i], eta[i]) - exp(eta[i]) - loggamma(y[i] + 1)
    end
    return acc
end

# d/d eta = y - exp(eta).
function _poisson_log_grad(y, eta)
    acc = zero(_neg_inf(y, eta))
    g = zeros(typeof(acc), length(eta))
    _valid_counts(y, eta) || return _neg_inf(y, eta), g
    for (k, i) in enumerate(eachindex(y, eta))
        mu = exp(eta[i])
        acc += _y_eta(y[i], eta[i]) - mu - loggamma(y[i] + 1)
        g[k] = y[i] - mu
    end
    return acc, g
end

# NegativeBinomial, log link: the density in src/negbin.jl, which is the Poisson
# one at no overdispersion. Past eta = 34 it works from eta, not from exp(eta),
# which may overflow.
_large_eta(eta, a) = eta > 34 && a > exp(-eta)

function _negbin_log_term(y, eta, a, start)
    _large_eta(eta, a) && return _negbin_logpdf_large(y, eta, a, start)
    mean = exp(eta)
    isfinite(mean) || return oftype(a * mean, -Inf)
    return _negbin_logpdf(y, mean, a, start)
end

function _negbin_log(y, eta, a)
    (_nonnegative(a) && _valid_counts(y, eta)) ||
        return _neg_inf(y, eta, a)
    acc = zero(_neg_inf(y, eta, a))
    start = _stirling_error(a)
    for i in eachindex(y, eta)
        acc += _negbin_log_term(y[i], eta[i], a, start)
    end
    return acc
end

# The derivatives of `_negbin_log_term` with respect to eta and `a`, given
# `_stirling_error_slope(a)`. The one for eta is
# g = (y - mean) / (1 + a * mean), and the deviance contributes
# (v - log(1 + v)) / a^2 at v = a * g to the other.
function _negbin_log_slopes(y, eta, a, start_slope)
    large = _large_eta(eta, a)
    mean, inv_mean = exp(eta), exp(-eta)
    g = large ? (y * inv_mean - 1) / (inv_mean + a) :
        (y - mean) / (1 + a * mean)
    v = a * g
    t = 1 + a * y
    if abs(v) < 0.1
        deviance = g^2 * _log1p_loss_ratio(v)
    else
        # Near v = -1, from 1 + v = (1 + a * y) / (1 + a * mean).
        l = v > -0.5 ? log1p(v) :
            log(t) - (large ? eta + log(a + inv_mean) : log1p(a * mean))
        deviance = (v - l) / a^2
    end
    rest = _stirling_error_slope(a / t) / t^2 - start_slope - y / (2t)
    return g, deviance + rest
end

function _negbin_log_grad(y, eta, a)
    acc = zero(_neg_inf(y, eta, a))
    g = zeros(typeof(acc), length(eta))
    g_a = zero(acc)
    (_nonnegative(a) && _valid_counts(y, eta)) ||
        return _neg_inf(y, eta, a), g, g_a
    start, start_slope = _stirling_error(a), _stirling_error_slope(a)
    for (k, i) in enumerate(eachindex(y, eta))
        acc += _negbin_log_term(y[i], eta[i], a, start)
        g[k], d_a = _negbin_log_slopes(y[i], eta[i], a, start_slope)
        g_a += d_a
    end
    return acc, g, g_a
end

# Normal, identity link: -n * (log(2 pi) / 2 + log(sd)) - ss / (2 sd^2), with
# ss the sum of squared residuals.
function _normal_id(y, eta, sd)
    _positive(sd) || return _neg_inf(y, eta, sd)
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
    _positive(sd) || return _neg_inf(y, eta, sd), g, -g, zero(T)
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

# Bernoulli, logit link: y * eta - log(1 + exp(eta)). At an infinite eta that is
# Inf - Inf, so the equal form -log(1 + exp(-eta)) for a 1 gives the limit.
function _bernoulli_term(y, eta)
    isinf(eta) && return -log1pexp((1 - 2 * y) * eta)
    return y * eta - log1pexp(eta)
end

function _bernoulli_logit(y, eta)
    all(_binary, y) || return _neg_inf(y, eta)
    acc = zero(_neg_inf(y, eta))
    for i in eachindex(y, eta)
        acc += _bernoulli_term(y[i], eta[i])
    end
    return acc
end

# d/d eta = y - logistic(eta).
function _bernoulli_logit_grad(y, eta)
    acc = zero(_neg_inf(y, eta))
    g = zeros(typeof(acc), length(eta))
    all(_binary, y) || return _neg_inf(y, eta), g
    for (k, i) in enumerate(eachindex(y, eta))
        acc += _bernoulli_term(y[i], eta[i])
        g[k] = y[i] - logistic(eta[i])
    end
    return acc, g
end
