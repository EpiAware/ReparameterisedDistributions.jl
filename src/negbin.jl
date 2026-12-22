# The NegativeBinomial log-density by mean and overdispersion `a`.
#
# The native NegativeBinomial(r, p) has r = 1 / a and p = 1 / (1 + a * mean).
# Close to a Poisson `a` is small, so `r` is huge and `p` rounds to 1, and both
# the density and its gradient lose their digits. These are written in `a`
# itself, so they stay accurate down to the Poisson limit.

# log(1 + t) / t for t >= 0, given l = log(1 + t). At a small `t` the quotient
# loses the digits of its derivative, so use the series in s = t / (2 + t).
function _log1p_ratio(t, l)
    t > 0.02 && return l / t
    s = t / (2 + t)
    w = s * s
    return 1 - s + 2w / (2 + t) * (1 + 3w / 5 * (1 + 5w / 7)) / 3
end

# The tail of Stirling's series at x = 1 / z: loggamma(x) - (x - 1/2) * log(x)
# + x - log(2 pi) / 2 = z/12 - z^3/360 + z^5/1260 - z^7/1680 + z^9/1188, to full
# precision for x >= 10.
function _stirling_tail(z)
    w = z * z
    return z / 12 *
        (1 - w / 30 * (1 - 2w / 7 * (1 - 3w / 4 * (1 - 140w / 99))))
end

# The part of the log-density that depends on the overdispersion alone.
function _negbin_start(a)
    return a > 0.1 ? loggamma(inv(a)) : _stirling_tail(a)
end

# The log-density of the count `y`, given log(mean), the mean, overdispersion
# `a`, log(a) and `_negbin_start(a)`:
#   y * log(mean) - log(y!) + sum(log(1 + k * a) for k in 0:(y - 1))
#     - (y + 1 / a) * log(1 + a * mean).
function _negbin_logpdf(y, log_mean, mean, a, log_a, start)
    if a > 0.1
        rising = loggamma(y + inv(a)) - start + y * log_a
    else
        t = a * y
        lt = log1p(t)
        rising = y * (_log1p_ratio(t, lt) - 1) + (y - one(t) / 2) * lt +
            _stirling_tail(a / (1 + t)) - start
    end
    m = a * mean
    # Past 1e100 the 1 is lost, and working from logs avoids an overflow.
    big = m > 1.0e100
    l = big ? log_mean + log_a : log1p(m)
    rate = big ? l / a : mean * _log1p_ratio(m, l)
    # A zero count at a zero mean is the limit 0 * -Inf = 0.
    y_log_mean = iszero(y) ? zero(y * log_mean) : y * log_mean
    return y_log_mean - loggamma(y + 1) + rising - y * l - rate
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

function logpdf(d::_NegBinWrapper, y::Real)
    T = _restype(d, y)
    (_valid(d) && _is_count(y)) || return convert(T, -Inf)
    mean, a = _mean_overdispersion(d)
    return convert(
        T, _negbin_logpdf(y, log(mean), mean, a, log(a), _negbin_start(a))
    )
end

pdf(d::_NegBinWrapper, y::Real) = exp(logpdf(d, y))

function loglikelihood(d::_NegBinWrapper, y::AbstractArray{<:Real})
    T = _restype(d, zero(eltype(y)))
    (_valid(d) && all(_is_count, y)) || return convert(T, -Inf)
    mean, a = _mean_overdispersion(d)
    log_mean, log_a, start = log(mean), log(a), _negbin_start(a)
    return sum(y; init = zero(T)) do yi
        _negbin_logpdf(yi, log_mean, mean, a, log_a, start)
    end
end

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
    return rand(rng, Poisson(rand(rng, Gamma(inv(a), a * mean))))
end
# Several draws go through `sampler`, which would otherwise be the native one.
sampler(d::_NegBinWrapper) = d
