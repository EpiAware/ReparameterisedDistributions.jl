# The NegativeBinomial log-density by mean and overdispersion `a`.
#
# The native NegativeBinomial(r, p) has r = 1 / a and p = 1 / (1 + a * mean).
# Close to a Poisson `a` is small, so `r` is huge and `p` rounds to 1, and both
# the density and its gradient lose their digits. This is written in `a` itself
# and holds down to a = 0, which is the Poisson.
#
# It is Loader's saddle-point form, as in R's `dnbinom_mu`: a deviance, which is
# 0 where y = mean, plus small terms. No two large terms cancel, so it is also
# accurate at large counts and in Float32.

# log1p(u) / u. At a small `u` only the series keeps the derivative's digits.
function _log1p_ratio(u)
    abs(u) > 0.02 && return log1p(u) / u
    series = evalpoly(
        u, (1, -1 / 2, 1 / 3, -1 / 4, 1 / 5, -1 / 6, 1 / 7, -1 / 8, 1 / 9)
    )
    return oftype(u, series)
end

# log1p(u) = 2s + 2s^3 * _log1p_series(s) at s = u / (2 + u), for abs(u) <= 0.1.
function _log1p_series(s)
    return evalpoly(s * s, (1 / 3, 1 / 5, 1 / 7, 1 / 9, 1 / 11, 1 / 13))
end

# (u - log1p(u)) / u^2 for abs(u) <= 0.1.
function _log1p_loss_ratio(u)
    s = u / (2 + u)
    return oftype(u, (1 - 2 * s * _log1p_series(s) / (2 + u)) / (2 + u))
end

# ((1 + u) * log1p(u) - u) / u^2 for abs(u) <= 0.1.
function _deviance_ratio(u)
    s = u / (2 + u)
    series = _log1p_series(s)
    return oftype(u, (1 + 2 * (1 + u) * s * series / (2 + u)) / (2 + u))
end

# The error of Stirling's formula at x = 1 / z: loggamma(x) - (x - 1/2) * log(x)
# + x - log(2 pi) / 2. The series is to full precision for x >= 10.
function _stirling_error(z)
    if z > 0.1
        x = inv(z)
        err = loggamma(x) - (x - one(x) / 2) * log(x) + x - log(2pi) / 2
        return oftype(z, err)
    end
    series = evalpoly(
        z * z, (
            1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188, -691 / 360360,
        )
    )
    return oftype(z, z * series)
end

# Its derivative.
function _stirling_error_slope(z)
    if z > 0.1
        x = inv(z)
        return oftype(z, (log(x) - digamma(x) - z / 2) * x^2)
    end
    series = evalpoly(
        z * z, (1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760)
    )
    return oftype(z, series)
end

# The part of the log-density that depends on neither parameter:
# y * log(y) - y - log(y!). The small counts are looked up, for speed.
const _SMALL_COUNT_TERMS = ntuple(
    i -> i == 1 ? 0.0 : (i - 1) * log(i - 1) - (i - 1) - loggamma(i), 10
)
function _count_term(y)
    y < 10 && return @inbounds _SMALL_COUNT_TERMS[Int(y) + 1]
    return -log(2pi * y) / 2 - _stirling_error(inv(float(y)))
end

# The parts that do not depend on the mean, given `start = _stirling_error(a)`.
function _dispersion_term(y, a, start)
    t = 1 + a * y
    rest = _stirling_error(a / t) - start - log(t) / 2 + _count_term(y)
    return oftype(t, rest)
end

# The log-density of the count `y` given the mean, the overdispersion `a` and
# `_stirling_error(a)`.
function _negbin_logpdf(y, mean, a, start)
    m = a * mean
    iszero(y) && return -mean * _log1p_ratio(m)
    iszero(mean) && return oftype(m, -Inf)
    t = a * y
    diff = y - mean
    v = a * diff / (1 + m)
    if m > 1
        # y * log(y (1 + m) / (mean (1 + t))) - log((1 + t) / (1 + m)) / a, with
        # each log taken from its distance to 1 when that is small.
        w = diff / mean / (1 + t)
        gain = w > -0.5 ? log1p(w) : log(y * (a + inv(mean)) / (1 + t))
        loss = v > -0.5 ? diff / (1 + m) * _log1p_ratio(v) :
            log((1 + t) / (1 + m)) / a
        deviance = y * gain - loss
    else
        # The Poisson deviance less what the overdispersion takes off it.
        poisson = abs(diff) < mean / 10 ?
            diff * (diff / mean) * _deviance_ratio(diff / mean) :
            y * (oftype(mean, log(y)) - log(mean)) - diff
        excess = abs(v) < 0.1 ? diff * v * _deviance_ratio(v) :
            (1 + t) * log1p(v) / a - diff
        deviance = poisson - excess
    end
    return _dispersion_term(y, a, start) - deviance
end

# The same for a mean too large for its square, or its own exponential, given
# log(mean) and with a * mean > 1.
function _negbin_logpdf_large(y, log_mean, a, start)
    log_m = log_mean + log(a)
    l = log1p(exp(-log_m))
    t = a * y
    zeros = (log1p(t) - log_m - l) / a
    iszero(y) && return zeros
    return _dispersion_term(y, a, start) + zeros - y * (l - log1p(inv(t)))
end

_is_count(y) = y >= 0 && isinteger(y)

# --- The wrapper's methods, for both registered names ------------------------

const _NegBinWrapper = Reparameterised{NegativeBinomial}

function _mean_overdispersion(
        d::Reparameterised{NegativeBinomial, (:mean, :overdispersion)}
    )
    return d.vals
end
function _mean_overdispersion(
        d::Reparameterised{NegativeBinomial, (:dispersion, :mean)}
    )
    dispersion, mean = d.vals
    return mean, inv(dispersion)
end

function _valid(d::Reparameterised{D, names}) where {D, names}
    return valid_moments(D, Val(names), d.vals)::Bool
end

# The density holds where the native parameters do not, so building one does not
# need them.
_check_conversion(::Type{NegativeBinomial}, ::Val, vals) = nothing

# An integer count leaves the parameters' own type alone.
_negbin_type(d, ::Type{<:Integer}) = float(eltype(d.vals))
_negbin_type(d, ::Type{Y}) where {Y} = promote_type(eltype(d.vals), float(Y))

function _negbin_logpdf(y, mean, a, start, ::Type{T}) where {T}
    large = mean > 1.0e15 && a * mean > 1
    return convert(
        T, large ? _negbin_logpdf_large(y, log(mean), a, start) :
            _negbin_logpdf(y, mean, a, start)
    )
end

function logpdf(d::_NegBinWrapper, y::Real)
    T = _negbin_type(d, typeof(y))
    (_valid(d) && _is_count(y)) || return convert(T, -Inf)
    mean, a = _mean_overdispersion(d)
    return _negbin_logpdf(y, mean, a, _stirling_error(a), T)
end

pdf(d::_NegBinWrapper, y::Real) = exp(logpdf(d, y))

function loglikelihood(d::_NegBinWrapper, y::AbstractArray{<:Real})
    T = _negbin_type(d, eltype(y))
    (_valid(d) && all(_is_count, y)) || return convert(T, -Inf)
    mean, a = _mean_overdispersion(d)
    start = _stirling_error(a)
    return sum(yi -> _negbin_logpdf(yi, mean, a, start, T), y; init = zero(T))
end

# The support is known without the native parameters.
Base.minimum(::_NegBinWrapper) = 0
Base.maximum(::_NegBinWrapper) = Inf
insupport(::_NegBinWrapper, y::Real) = _is_count(y)

# The moments and draws come from the mean and overdispersion too: the native
# mean is r * (1 - p) / p, which is 0 once `p` rounds to 1.
function mean(d::_NegBinWrapper)
    _valid(d) || native(d)
    return first(_mean_overdispersion(d))
end
function var(d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    return mean + a * mean^2
end
function Base.rand(rng::AbstractRNG, d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    r, scale = inv(a), a * mean
    # Too small an overdispersion to invert is a Poisson.
    rate = isfinite(r) && scale > 0 ? rand(rng, Gamma(r, scale)) : mean
    return rand(rng, Poisson(rate))
end
# Several draws go through `sampler`, which would otherwise be the native one.
sampler(d::_NegBinWrapper) = d
