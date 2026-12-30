# The NegativeBinomial log-density by mean and overdispersion `a`.
#
# The native NegativeBinomial(r, p) has r = 1 / a and p = 1 / (1 + a * mean).
# Close to a Poisson `a` is small, so `r` is huge and `p` rounds to 1, and both
# the density and its gradient lose their digits. This is written in `a` itself
# and holds down to a = 0, which is the Poisson.
#
# It is Loader's saddle-point form, as in R's `dnbinom_mu`: a deviance, which is
# 0 where y = mean, plus small terms. No two large terms cancel, so it is also
# accurate at large counts and in Float32. Away from the Poisson the density
# uses the usual formula, which is faster (see `_far_from_poisson`).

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
# log(y!), which is looked up for a count below 256.
const _LOG_FACTORIALS = [loggamma(i) for i in 1.0:256.0]
function _log_factorial(y)
    y < 256 && return @inbounds _LOG_FACTORIALS[Int(y) + 1]
    return loggamma(float(y) + 1)
end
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

# The slope 1 / mean of log(mean), no larger than leaves it finite when it is
# multiplied by a count. The mean is below 1e-300 where that matters.
_largest_slope(x) = floatmax(typeof(primal(x))) / 100_000_000
_smallest_mean(x) = inv(_largest_slope(x))
_is_tiny(mean) = primal(mean) < _smallest_mean(mean)
function _inverse_mean(mean)
    return _is_tiny(mean) ? oftype(mean, _largest_slope(mean)) : inv(mean)
end
# log(mean) with that slope. The rare case is apart, so that the other inlines.
# `_constant` has no derivative on any backend.
@inline _log_mean_of(mean) = _is_tiny(mean) ? _log_tiny(mean) : log(mean)
@noinline function _log_tiny(mean)
    at = _constant(mean)
    return log(at) + (mean - at) * _inverse_mean(at)
end
_constant(x) = primal(x)

# The log-density of the count `y` given the mean, the overdispersion `a` and
# `_stirling_error(a)`.
function _negbin_logpdf(y, mean, a, start)
    m = a * mean
    iszero(y) && return -mean * _log1p_ratio(m)
    # ForwardDiff compares derivatives too, so test the value alone.
    primal(mean) > 0 || return oftype(m, -Inf)
    if _is_tiny(mean)
        # So close to 0 the log-density is linear in log(mean).
        low = _smallest_mean(mean)
        return _negbin_logpdf(y, oftype(mean, low), a, start) +
            y * (_log_mean_of(mean) - log(low))
    end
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

# --- The distribution function -----------------------------------------------

# P(Y <= y) / P(Y = y), adding the ratios of neighbouring terms from `y` down.
function _sum_below(y, mean, a)
    m = a * mean
    term = total = one(m)
    for j in y:-1:1
        term *= j * (1 + m) / (mean * (1 + (j - 1) * a))
        total += term
        term < 1.0e-20 * total && break
    end
    return total
end

# The continued fraction 1 / (1 + odd(0) / (1 + even(1) / (1 + odd(1) / ...)))
# by Lentz's method, taking `extra` more steps once it settles.
function _continued_fraction(odd, even, extra)
    first = odd(0)
    c = one(first)
    d = h = inv(1 + first)
    tol = 40 * eps(typeof(primal(h)))
    left = 3 + extra
    for i in 1:10_000_000
        for coef in (even(i), odd(i))
            d = inv(1 + coef * d)
            c = 1 + coef / c
            h *= d * c
        end
        abs(primal(d * c) - 1) <= tol && (left -= 1)
        left <= 0 && return h
    end
    throw(ErrorException("the NegativeBinomial cdf did not converge"))
end

# P(Y <= y) / P(Y = y + 1), as the continued fraction of the incomplete beta
# function (Numerical Recipes, 6.4) with its terms written in `a`. It needs few
# steps where the sum has many terms, but divides by `a`.
function _fraction_below(y, mean, a)
    n = oftype(a, y) + 1
    x = inv(1 + a * mean)
    odd(i) = -(1 + i * a) * (1 + (n + i) * a) * x /
        ((1 + 2i * a) * (1 + (2i + 1) * a))
    even(i) = i * (n - i) * x * a^2 / ((1 + (2i - 1) * a) * (1 + 2i * a))
    return n * a * _continued_fraction(odd, even, 0)
end

# P(Y > y) / P(Y = y + 1), as Gauss's continued fraction for
# (1 + m) * 2F1(1, 1 - 1 / a; y + 2; -m) at m = a * mean, with its terms written
# in the mean and `a`. At a = 0 it is the one for the Poisson.
function _fraction_above(y, mean, a)
    n = oftype(a, y) + 1
    odd(i) = -mean * (1 - (1 + i) * a) * (n + i) / ((n + 2i) * (n + 2i + 1))
    even(i) = i * mean * (1 + (n - 1 + i) * a) / ((n + 2i - 1) * (n + 2i))
    # When 1 / a is a whole number a term is 0, so the value settles before its
    # derivative does. The later terms matter more the larger `a` is.
    a0 = primal(a)
    extra = a0 <= 1 ? ceil(Int, 130 * a0) : 0
    return (1 + a * mean) * _continued_fraction(odd, even, extra)
end

# P(Y > y) at a large overdispersion, where nearly all the mass is at 0 and
# 1 - P(Y <= y) would lose its digits: 1 - P(0), less P(1), ..., P(y).
function _sum_above(y, mean, a)
    m = a * mean
    rest = log1p(m) / a
    term, total = exp(-rest), zero(m)
    for k in 1:Int(y)
        term *= mean * (1 + (k - 1) * a) / (k * (1 + m))
        total += term
    end
    return -expm1(-rest) - total
end

# The log of one tail at the count `y`, and whether it is the lower one:
# log P(Y <= y) below the mean and log P(Y > y) above it, so that a small
# probability keeps its digits. Far below a * mean the upper tail is not small
# and its fraction is slow, so the lower one is used there too.
function _negbin_tail(y, mean, a, ::Type{T}) where {T}
    start = _stirling_error(a)
    log_pdf(y) = _negbin_logpdf(y, mean, a, start, T)
    m = a * mean
    # Up to 4 standard deviations above the mean the upper tail is not small
    # either, and for a small count the sum below is quicker than its fraction.
    near = y <= 100 && (y - mean)^2 <= 16 * mean * (1 + m)
    below = y < mean || y < 1 || y < 0.03 * m || near
    if below && a > 1000 && y <= 100_000
        return false, convert(T, log(_sum_above(y, mean, a)))
    end
    if below
        log_p = m <= 1 || y <= 100 ? log_pdf(y) + log(_sum_below(y, mean, a)) :
            log_pdf(y + 1) + log(_fraction_below(y, mean, a))
    else
        log_p = log_pdf(y + 1) + log(_fraction_above(y, mean, a))
    end
    # Rounding can take a probability of 1 just past it. `min` would drop the
    # derivative of one that is exactly 1.
    return below, convert(T, primal(log_p) > 0 ? zero(log_p) : log_p)
end

# log(1 - exp(x)) for x <= 0.
_log1mexp(x) = x > -0.7 ? log(-expm1(x)) : log1p(-exp(x))

# --- The wrapper's methods, for both registered names ------------------------

const _NegBinWrapper = Reparameterised{NegativeBinomial}
const _NegBinBySpread = Union{
    Reparameterised{NegativeBinomial, (:mean, :sd)},
    Reparameterised{NegativeBinomial, (:mean, :var)},
}
_names(::Reparameterised{D, names}) where {D, names} = Val(names)

# The mean and overdispersion. The conversion can overflow at invalid
# parameters, where its derivative would be `NaN`. They give a constant -1
# instead, which is invalid too.
_mean_overdispersion(::Val{(:mean, :overdispersion)}, vals) = vals
_mean_value(vals) = haskey(vals, :mean) ? vals.mean : _capped_exp(vals.log_mean)
# exp(x), with a mean that would overflow taken as one within range. The limit
# is on `x`, as the derivative of an infinite `exp` can turn into `NaN`.
function _capped_exp(x)
    return exp(min(x, oftype(x, log(floatmax(typeof(primal(x)))) - 20)))
end
function _mean_overdispersion(::Val{names}, vals) where {names}
    mean = _mean_value(NamedTuple{names}(vals))
    a = _valid(NegativeBinomial, Val(names), vals) ?
        _overdispersion(Val(names), vals) : oftype(mean, -1)
    return mean, a
end
function _mean_overdispersion(
        d::Reparameterised{NegativeBinomial, names}
    ) where {names}
    return _mean_overdispersion(Val(names), d.vals)
end
# `f(mean, a)`, in one step with the conversion.
function _from_mean(
        f::F, d::Reparameterised{NegativeBinomial, names}
    ) where {F, names}
    return _one_step(d.vals) do vals
        return f(_mean_overdispersion(Val(names), vals)...)
    end
end
_overdispersion(::Val{(:dispersion, :mean)}, vals) = _inverse(first(vals))
_overdispersion(::Val{(:dispersion, :log_mean)}, vals) = _inverse(first(vals))
_overdispersion(::Val{(:log_mean, :overdispersion)}, vals) = last(vals)
_overdispersion(::Val{(:mean, :var)}, vals) = _overdispersion(vals...)
function _overdispersion(::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return _overdispersion(mean, sd^2)
end

# The density holds where the native parameters do not, so building one does not
# need them.
const _NegBinNames = Union{
    Val{(:mean, :overdispersion)}, Val{(:dispersion, :mean)}, _NegBinSpread,
    Val{(:log_mean, :overdispersion)}, Val{(:dispersion, :log_mean)},
}
_check_conversion(::Type{NegativeBinomial}, ::_NegBinNames, vals) = nothing

# `f(args...)`, which the ReverseDiff extension records as one step. A compiled
# tape replays the branches it was recorded with, so a function that chooses its
# formula from the parameters would replay the wrong one at another point.
# `f` must not capture anything that is differentiated. Its arguments are
# numbers, or a tuple of them and then at most one more.
_one_step(f::F, x) where {F} = f(x)
_one_step(f::F, x, y) where {F} = f(x, y)
# The same for `f(args)` that returns a tuple of `N` numbers, one step for each.
_steps(f::F, ::Val{N}, args::Tuple) where {F, N} = f(args)::NTuple{N, Any}

# Checked on plain numbers, as in `_valid`. The GLMs use these too.
_nonnegative(x) = isfinite(primal(x)) && primal(x) >= 0
_positive(x) = isfinite(primal(x)) && primal(x) > 0
_valid_negbin(mean, a) = _nonnegative(mean) && _valid_spread(a)
_valid_spread(a) = _valid_overdispersion(primal(a))

# The type of the result, which an integer count leaves as the parameters'.
_negbin_type(mean, a, ::Type{<:Integer}) = typeof(mean * a)
function _negbin_type(mean, a, ::Type{Y}) where {Y}
    return promote_type(typeof(mean * a), float(Y))
end

function _negbin_logpdf(y, mean, a, start, ::Type{T}) where {T}
    large = mean > 1.0e15 && a * mean > 1
    return convert(
        T, large ? _negbin_logpdf_large(y, log(mean), a, start) :
            _negbin_logpdf(y, mean, a, start)
    )
end

# Away from the Poisson the usual formula, in loggamma, is accurate and faster.
# Its terms grow with 1 / a and with the count, and their rounding with them, so
# it is for the range that keeps that small.
function _far_from_poisson(largest, mean, a)
    m, k = primal(mean), primal(a)
    min_a, max_count = eps(typeof(k)) < 1.0e-10 ? (1.0e-4, 1.0e6) : (0.1, 100.0)
    return k >= min_a && largest <= max_count && !_is_tiny(m) && m < 1.0e15
end

# What the counts share.
function _gamma_terms(mean, a)
    r, m = inv(a), a * mean
    l = log1p(m)
    # log(m / (1 + m)), in the form that keeps its slope on each side of 1.
    each = m < 1 ? log(m) - l : -log1p(inv(m))
    return (; r, start = loggamma(r), zeros = -r * l, each)
end

function _negbin_logpdf_gamma(y, (; r, start, zeros, each))
    iszero(y) && return zeros
    return loggamma(y + r) - start - _log_factorial(y) +
        zeros + y * each
end

# The log-density of one count and of several, with every check on the
# parameters inside, so that both work as one step.
function _negbin_loglik(y::Real, mean, a)
    T = _negbin_type(mean, a, typeof(y))
    (_valid_negbin(mean, a) && _is_count(y)) || return convert(T, -Inf)
    if _far_from_poisson(y, mean, a)
        return convert(T, _negbin_logpdf_gamma(y, _gamma_terms(mean, a)))
    end
    return _negbin_logpdf(y, mean, a, _stirling_error(a), T)
end

# A loop, because Enzyme reverse crashes on a `sum` over counts in a constant.
function _negbin_loglik(y::AbstractArray, mean, a)
    T = _negbin_type(mean, a, eltype(y))
    (_valid_negbin(mean, a) && all(_is_count, y)) || return convert(T, -Inf)
    total = zero(T)
    if _far_from_poisson(maximum(y; init = 0), mean, a)
        terms = _gamma_terms(mean, a)
        for yi in y
            total += convert(T, _negbin_logpdf_gamma(yi, terms))
        end
    else
        start = _stirling_error(a)
        for yi in y
            total += _negbin_logpdf(yi, mean, a, start, T)
        end
    end
    return total
end

# The same for one count or several, with its derivatives by the mean and `a`.
# The reverse rules use it, because Enzyme and Mooncake are slow on a choice of
# formula. Enzyme needs it for one count only.
function _negbin_loglik_grad(y, mean, a)
    val = _negbin_loglik(y, mean, a)
    T = typeof(val)
    isfinite(val) || return val, zero(T), zero(T)
    if _far_from_poisson(maximum(y; init = 0), mean, a)
        r, m, n = inv(a), a * mean, length(y)
        by_m = (sum(y; init = 0) - n * m * r) / (m * (1 + m))
        digamma_r = digamma(r)
        by_r = -n * log1p(m) + sum(y; init = zero(r)) do yi
            iszero(yi) ? zero(r) : digamma(yi + r) - digamma_r
        end
        return val, T(a * by_m), T(mean * by_m - r^2 * by_r)
    end
    slope, by_mean, by_a = _stirling_error_slope(a), zero(T), zero(T)
    for yi in y
        by_eta, d_a = _negbin_log_slopes(yi, log(mean), a, slope)
        by_mean += iszero(yi) ? -inv(1 + a * mean) :
            by_eta * _inverse_mean(mean)
        by_a += d_a
    end
    return val, T(by_mean), T(by_a)
end

# By the log of the mean, which holds where the mean itself does not fit.
const _NegBinLogNames = Union{
    Val{(:log_mean, :overdispersion)}, Val{(:dispersion, :log_mean)},
}
function _negbin_by_log(names::_NegBinLogNames, vals, y)
    mean, a = _mean_overdispersion(names, vals)
    eta = _log_mean(names, vals)
    primal(mean) > 0 && primal(eta) < 34 && return _negbin_loglik(y, mean, a)
    T = _negbin_type(mean, a, eltype(y))
    _valid_spread(a) && primal(eta) < Inf || return convert(T, -Inf)
    total, start = zero(T), _stirling_error(a)
    for yi in y
        _is_count(yi) && (iszero(yi) || primal(eta) > -Inf) ||
            return convert(T, -Inf)
        total += convert(T, _negbin_log_term(yi, eta, a, start))
    end
    return total
end
_log_mean(::Val{names}, vals) where {names} = NamedTuple{names}(vals).log_mean
for (f, Y) in ((:logpdf, :Real), (:loglikelihood, :(AbstractArray{<:Real})))
    @eval function $f(
            d::Reparameterised{NegativeBinomial, names}, y::$Y
        ) where {names}
        Val(names) isa _NegBinLogNames && return _one_step(d.vals) do vals
            return _negbin_by_log(Val(names), vals, y)
        end
        Val(names) isa _NegBinSpread && return _one_step(d.vals) do vals
            return _negbin_by_spread(Val(names), vals, y)
        end
        return _from_mean((mean, a) -> _negbin_loglik(y, mean, a), d)
    end
end

pdf(d::_NegBinWrapper, y::Real) = exp(logpdf(d, y))

# --- A tiny mean beside its variance -----------------------------------------
#
# The overdispersion a = (var - mean) / mean^2 is then huge or overflows. As
# 1 / a goes to 0 the law tends to
#
#   P(y) = q^y / (a * y) for y > 0, where q = 1 - mean / var
#
# with nearly all the mass at 0. Past the limit on `a` this is exact to
# rounding, and it needs only the logs of the mean and of the excess var - mean.

_mean_var(::Val{(:mean, :var)}, vals) = vals
_mean_var(::Val{(:mean, :sd)}, vals) = (first(vals), last(vals)^2)
function _is_past_limit(names, vals)
    at = map(_constant, vals)
    return _valid(NegativeBinomial, names, at) &&
        !_valid_overdispersion(_overdispersion(names, at))
end
function _log_mean_excess(names, vals)
    mean, var = _mean_var(names, vals)
    return _log_mean_of(mean), _log_mean_of(var - mean)
end
# log(1 + exp(x)), whose derivatives do not overflow.
_softplus(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

function _negbin_by_spread(names, vals, y)
    _is_past_limit(names, vals) ||
        return _negbin_loglik(y, _mean_overdispersion(names, vals)...)
    log_mean, log_excess = _log_mean_excess(names, vals)
    T = _negbin_type(log_mean, log_excess, eltype(y))
    valid, zeros, above, total, logs = _limit_counts(y)
    valid || return convert(T, -Inf)
    log_r = 2 * log_mean - log_excess
    at_zero = -exp(log_r) * _softplus(log_excess - log_mean)
    above_zero = above * log_r - total * _softplus(log_mean - log_excess) - logs
    return convert(T, zeros * at_zero + above_zero)
end
# Whether the counts are valid, how many are 0 and how many above, and the sums
# of the counts and of their logs. Apart, as Enzyme crashes on counts in a
# global constant when they are checked twice in one function.
@noinline function _limit_counts(y)
    zeros = count(iszero, y)
    logs = sum(k -> log(max(k, one(k))), y; init = 0.0)
    return all(_is_count, y), zeros, length(y) - zeros, sum(y; init = 0), logs
end

# log P(Y > y) = log(sum of P(k) for k > y). With `x` the log of
# q / (1 - q), the sum of q^k / k has the derivative q^(y + 1) by `x`. So the
# sum is worked out on plain numbers, and its first two derivatives come from
# those of its log, `h` and `h * ((y + 1) * (1 - q) - h)`.
function _limit_logccdf(y, log_mean, log_excess)
    x = log_excess - log_mean
    at = _constant(x)
    rate = _softplus(-at)
    ratio = _limit_sum(y, at, rate)
    h, step = inv(ratio), x - at
    bend = h * ((y + 1) * -expm1(-rate) - h)
    return 2 * log_mean - log_excess - (y + 1) * rate + log(ratio) +
        step * (h + step * bend / 2)
end
# The sum over k > y of q^k / k, divided by q^(y + 1), where q = exp(-rate).
function _limit_sum(y, x, rate)
    if y * rate < 1 && y <= 100_000
        below = sum(k -> exp(-k * rate) / k, 1:Int(y); init = zero(rate))
        return (_softplus(x) - below) * exp((y + 1) * rate)
    end
    # An integral when the terms change slowly.
    middle = y + one(rate) / 2
    rate < 1.0e-5 && return exp(rate / 2) * expintx(rate * middle)
    total, term, k = zero(rate), one(rate), y + 1
    while term > eps(rate) * total * k / 100
        total += term / k
        term *= exp(-rate)
        k += 1
    end
    return total
end

# A Poisson by its mean, for one count or several, as
# y * log(mean) - mean - log(y!).
function _poisson_mean(y, mean::Real)
    T = _negbin_type(mean, one(mean), eltype(y))
    (_nonnegative(mean) && all(_is_count, y)) || return convert(T, -Inf)
    n = sum(y; init = 0)
    iszero(n) && return convert(T, -length(y) * mean)
    primal(mean) > 0 || return convert(T, -Inf)
    total = convert(T, n * _log_mean_of(mean) - length(y) * mean)
    for yi in y
        total -= oftype(total, _log_factorial(yi))
    end
    return total
end
function _poisson_mean_grad(y, mean::Real)
    val = _poisson_mean(y, mean)
    isfinite(val) || return val, zero(val)
    n = sum(y; init = 0)
    from_counts = iszero(n) ? zero(mean) : n * _inverse_mean(mean)
    return val, oftype(val, from_counts - length(y))
end
const _PoissonByMean = Reparameterised{Poisson, (:mean,)}
for (f, Y) in ((:logpdf, :Real), (:loglikelihood, :(AbstractArray{<:Real})))
    @eval function $f(d::_PoissonByMean, y::$Y)
        return _one_step(d.vals) do (mean,)
            return _poisson_mean(y, mean)
        end
    end
end
pdf(d::_PoissonByMean, y::Real) = exp(logpdf(d, y))

# The distribution functions, from whichever tail is smaller. Between counts
# they are those of the count below. Invalid parameters give 0, or -Inf for a
# log. Each is one step for ReverseDiff, as the density is.
for (f, lower, small, large) in (
        (:cdf, true, :exp, :(x -> -expm1(x))),
        (:ccdf, false, :exp, :(x -> -expm1(x))),
        (:logcdf, true, :identity, :_log1mexp),
        (:logccdf, false, :identity, :_log1mexp),
    )
    # The values where there is no probability and where there is all of it.
    none, all = small == :exp ? (0, 1) : (-Inf, 0)
    kernel = Symbol(:_negbin_, f)
    @eval function $kernel(x, mean, a)
        T = _negbin_type(mean, a, typeof(x))
        _valid_negbin(mean, a) || return convert(T, $none)
        isnan(x) && return convert(T, NaN)
        x < 0 && return convert(T, $(lower ? none : all))
        isinf(x) && return convert(T, $(lower ? all : none))
        y = x < 1.0e18 ? floor(Int, x) : floor(x)
        below, log_p = _negbin_tail(y, mean, a, T)
        return below == $lower ? $small(log_p) : $large(log_p)
    end
    @eval function $f(d::_NegBinWrapper, x::Real)
        return _from_mean((mean, a) -> $kernel(x, mean, a), d)
    end
    @eval function $f(d::_NegBinBySpread, x::Real)
        names = _names(d)
        return _one_step(d.vals) do vals
            _is_past_limit(names, vals) ||
                return $kernel(x, _mean_overdispersion(names, vals)...)
            log_mean, log_excess = _log_mean_excess(names, vals)
            # Off the support the parameters do not matter.
            0 <= x < Inf || return $kernel(x, exp(log_mean), zero(log_mean))
            log_p = _limit_logccdf(floor(x), log_mean, log_excess)
            T = _negbin_type(log_mean, log_excess, typeof(x))
            return convert(T, $(lower ? large : small)(log_p))
        end
    end
end

# The native quantile where the native parameters hold the law. Closer to a
# Poisson, a search on the cdf from the Poisson's quantile, widened to match the
# variance.
function quantile(d::_NegBinWrapper, q::Real)
    _valid(d) || native(d)
    0 <= q < 1 || throw(DomainError(q, "the quantile needs 0 <= q < 1"))
    mean, a = map(primal, _mean_overdispersion(d))
    # Past the limit all but 1e-29 of the mass is at 0.
    _valid_overdispersion(a) || return 0
    _native_holds(inv(a), mean) && return quantile(native(d), q)
    x = mean + (quantile(Poisson(mean), q) - mean) * sqrt(1 + a * mean)
    high = max(round(Int, x), 0)
    step = 1
    while cdf(d, high) < q
        high += step
        step *= 2
    end
    low = high
    step = 1
    while low >= 0 && cdf(d, low) >= q
        low -= step
        step *= 2
    end
    # cdf(low) < q <= cdf(high), with everything below 0 having no probability.
    low = max(low, -1)
    while high - low > 1
        mid = (low + high) ÷ 2
        cdf(d, mid) < q ? (low = mid) : (high = mid)
    end
    return high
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
function var(d::_NegBinBySpread)
    _valid(d) || native(d)
    return last(_mean_var(_names(d), d.vals))
end
function mode(d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    return a < 1 ? floor(Int, mean * (1 - a)) : 0
end
modes(d::_NegBinWrapper) = [mode(d)]
function skewness(d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    ratio = 1 + a * mean
    return (2 - inv(ratio)) * sqrt(ratio / mean)
end
function kurtosis(d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    return 6 * a + inv(mean * (1 + a * mean))
end
function Base.rand(rng::AbstractRNG, d::_NegBinWrapper)
    _valid(d) || native(d)
    mean, a = _mean_overdispersion(d)
    _valid_spread(a) || return 0
    r, scale = inv(a), a * mean
    # Too small an overdispersion to invert is a Poisson.
    rate = isfinite(r) && scale > 0 ? rand(rng, Gamma(r, scale)) : mean
    return rand(rng, Poisson(rate))
end
# Several draws go through `sampler`, which would otherwise be the native one.
sampler(d::_NegBinWrapper) = d
