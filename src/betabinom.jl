# The BetaBinomial by the probability of a success, the correlation between the
# trials of one record, and the number of trials.
#
# The native BetaBinomial(n, alpha, beta) has alpha = s * p and
# beta = s * (1 - p), where s = (1 - correlation) / correlation. Close to a
# Binomial `s` is huge and the density loses its digits. There it is written in
# t = 1 / s, which holds down to t = 0, the Binomial:
#
#   P(y) = rise(y, p) * rise(n - y, 1 - p) / rise(n, 1)
#   rise(y, x) = x * (x + t) * ... * (x + (y - 1) * t) / y!

const _BetaBinomialNames = Val{(:correlation, :probability, :trials)}
const _BetaBinomialWrapper = Reparameterised{BetaBinomial}

# --- The registration --------------------------------------------------------

# The number of trials is whole. Any other becomes -1, which is not valid.
@inline function _stored(::Type{BetaBinomial}, ::_BetaBinomialNames, vals)
    correlation, probability, trials = vals
    n = primal(trials)
    whole = _is_count(n) && n < 1.0e15
    return correlation, probability, whole ? Int(n) : -1
end

function to_native(::Type{BetaBinomial}, ::_BetaBinomialNames, vals)
    c, p, trials = vals
    _native_betabinom_holds(primal(c), primal(p)) || _throw_near_binomial(vals)
    s = (1 - c) / c
    return BetaBinomial(
        Int(primal(trials)), s * p, s * (1 - p); check_args = false
    )
end
_native_betabinom_holds(c, p) = c >= sqrt(eps(typeof(c))) && 0 < p < 1
@noinline function _throw_near_binomial(vals)
    correlation, probability, trials = vals
    throw(
        DomainError(
            (; correlation, probability, trials),
            "a BetaBinomial has no native parameters at a probability of 0 " *
                "or 1, or for a correlation this close to 0; use the " *
                "reparameterised distribution itself, whose density, cdf, " *
                "quantile, mean, variance and draws still work"
        )
    )
end

# A correlation of 0 is the Binomial.
function valid_moments(::Type{BetaBinomial}, ::_BetaBinomialNames, vals)
    c, p, trials = vals
    return 0 <= c < 1 && 0 <= p <= 1 && _is_count(trials)
end
function parameter_support(::Type{BetaBinomial}, ::_BetaBinomialNames)
    return (0.0, 1.0), (0.0, 1.0), nothing
end
_requirement(::Type{BetaBinomial}, ::_BetaBinomialNames) =
    ": the correlation must be in [0, 1), the probability in [0, 1] and " *
    "the trials a whole number"
_check_conversion(::Type{BetaBinomial}, ::_BetaBinomialNames, vals) = nothing

# --- The density -------------------------------------------------------------

# Close to a Binomial: log(rise(y, x)), by Stirling's formula. The first factor
# is kept apart, as `x` can be tiny.
function _log_rise(y, x, t)
    iszero(y) && return zero(x * t)
    first = log(x / y)
    isone(y) && return first + zero(t)
    n = y - 1
    low = x + t
    high = low + n * t
    u = n * t / low
    return first + n * (log(high / n) + _log1p_ratio(u)) - log1p(u) / 2 +
        _stirling_error(t / high) - _stirling_error(t / low) +
        oftype(u, _count_term(n))
end

# Its derivatives by `x` and `t`.
function _log_rise_slopes(y, x, t)
    iszero(y) && return zero(x * t), zero(x * t)
    isone(y) && return inv(x), zero(x * t)
    n = y - 1
    low = x + t
    high = low + n * t
    u = n * t / low
    loss = u < 0.1 ? _log1p_loss_ratio(u) : (1 - log1p(u) / u) / u
    slope_low = _stirling_error_slope(t / low) / low
    slope_high = _stirling_error_slope(t / high) / high
    by_low = n / low * (1 - u * loss) + u / (2 * high) +
        t / low * slope_low - t / high * slope_high
    by_t = n * (n / low) * loss - n / (2 * high) +
        low / high * slope_high - slope_low
    # `t` is in `low` as well.
    return inv(x) + by_low, by_low + by_t
end

# Elsewhere: log(a * (a + 1) * ... * (a + y - 1)), and its derivative by `a`. A
# short product is quicker than `loggamma`.
function _log_rising(a, y)
    y > 8 && return loggamma(a + y) - loggamma(a)
    total = one(a)
    for k in 0:(Int(y) - 1)
        total *= a + k
    end
    return log(total)
end
function _log_rising_slope(a, y)
    y > 8 && return digamma(a + y) - digamma(a)
    total = zero(a)
    for k in 0:(Int(y) - 1)
        total += inv(a + k)
    end
    return total
end

# The same for y = 0, 1, ..., and its derivatives.
function _rising_table(largest, a)
    table = zeros(typeof(a), largest + 1)
    for k in 1:largest
        table[k + 1] = table[k] + log(a + k - 1)
    end
    return table
end
function _rising_table_slopes(largest, a)
    slopes = zeros(typeof(a), largest + 1)
    for k in 1:largest
        slopes[k + 1] = slopes[k] + inv(a + k - 1)
    end
    return slopes
end

# From a table, which is empty where it would be longer than the data.
_risen(table, a, y) = isempty(table) ? _log_rising(a, y) : table[Int(y) + 1]
function _risen_slope(table, a, y)
    return isempty(table) ? _log_rising_slope(a, y) : table[Int(y) + 1]
end

# At a probability of 0 or 1 only one count is possible.
function _valid_record(y, n, p)
    at = primal(p)
    return _is_count(n) && _is_count(y) && y <= n &&
        0 <= at <= 1 && (at > 0 || iszero(y)) && (at < 1 || y == n)
end
function _valid_records(y, trials, p, c)
    return 0 <= primal(c) < 1 && all(eachindex(y)) do i
        _valid_record(y[i], _entry(trials, i), _entry(p, i))
    end
end

# The log-density of a count or of several, with the trials and the probability
# of each or one for all. A record with no trials adds nothing.
function _betabinom(y, trials, p, c)
    T = _negbin_type(one(eltype(p)), c, eltype(y))
    _valid_records(y, trials, p, c) || return convert(T, -Inf)
    total, largest = zero(T), maximum(trials; init = 0)
    if _far_from_poisson(largest, one(c), c)
        s = convert(T, (1 - c) / c)
        R = typeof(primal(s))
        rows = _has_table(largest, length(y), R) ? Int(largest) : -1
        factorials = _rising_table(rows, one(R))
        risen = _rising_table(rows, s)
        for i in eachindex(y)
            n, k = _entry(trials, i), y[i]
            iszero(n) && continue
            x = convert(T, _entry(p, i))
            ways = _risen(factorials, one(R), n) -
                _risen(factorials, one(R), k) -
                _risen(factorials, one(R), n - k)
            iszero(k) || (total += _log_rising(s * x, k))
            k == n || (total += _log_rising(s * (1 - x), n - k))
            total += ways - _risen(risen, s, n)
        end
        return total
    end
    t = convert(T, c / (1 - c))
    for i in eachindex(y)
        n, k = _entry(trials, i), y[i]
        iszero(n) && continue
        x = convert(T, _entry(p, i))
        total += _log_rise(k, x, t) + _log_rise(n - k, 1 - x, t) -
            _log_rise(n, one(T), t)
    end
    return total
end

# The same with its derivatives by the probability, or each of them, and by the
# correlation, for the reverse rules.
function _betabinom_grad(y, trials, p, c)
    total = _betabinom(y, trials, p, c)
    T = typeof(total)
    g, g_c = zeros(T, length(p)), zero(T)
    by_p(g) = p isa Real ? only(g) : g
    isfinite(total) || return total, by_p(g), g_c
    largest = maximum(trials; init = 0)
    if _far_from_poisson(largest, one(c), c)
        s = convert(T, (1 - c) / c)
        rows = _has_table(largest, length(y), T) ? Int(largest) : -1
        risen = _rising_table_slopes(rows, s)
        for i in eachindex(y)
            n, k = _entry(trials, i), y[i]
            iszero(n) && continue
            x = convert(T, _entry(p, i))
            hits = iszero(k) ? zero(T) : _log_rising_slope(s * x, k)
            misses = k == n ? zero(T) : _log_rising_slope(s * (1 - x), n - k)
            g[p isa Real ? 1 : i] += s * (hits - misses)
            g_c += x * hits + (1 - x) * misses - _risen_slope(risen, s, n)
        end
        return total, by_p(g), -g_c / convert(T, c)^2
    end
    t = convert(T, c / (1 - c))
    for i in eachindex(y)
        n, k = _entry(trials, i), y[i]
        iszero(n) && continue
        x = convert(T, _entry(p, i))
        hits, hits_t = _log_rise_slopes(k, x, t)
        misses, misses_t = _log_rise_slopes(n - k, 1 - x, t)
        g[p isa Real ? 1 : i] += hits - misses
        g_c += hits_t + misses_t - last(_log_rise_slopes(n, one(T), t))
    end
    return total, by_p(g), g_c / (1 - convert(T, c))^2
end

# With one probability this is one step for ReverseDiff.
function _betabinom_shared(y, trials, p, c)
    return _one_step(promote(p, c)) do (p, c)
        return _betabinom(y, trials, p, c)
    end
end
for (f, Y) in ((:logpdf, :Real), (:loglikelihood, :(AbstractArray{<:Real})))
    @eval function $f(d::_BetaBinomialWrapper, y::$Y)
        c, p, trials = d.vals
        return _betabinom_shared(y, trials, p, c)
    end
end
pdf(d::_BetaBinomialWrapper, y::Real) = exp(logpdf(d, y))

# Many records with one correlation (see counts.jl).
@inline function _joint_logpdf(
        ::_LawsWith{BetaBinomial}, y, c::Real, p::AbstractArray, trials
    )
    return _betabinom(y, _each_trials(trials), _flat(p), float(c))
end
@inline function _joint_logpdf(
        ::_LawsWith{BetaBinomial}, y, c::Real, p::Real, trials
    )
    return _betabinom_shared(y, _each_trials(trials), float(p), float(c))
end
# The trials stay whole numbers.
_each_trials(trials::Real) = trials
_each_trials(trials::AbstractArray) = vec(trials)

# --- The distribution function -----------------------------------------------

# log P(Y <= x) and log P(Y > x). The one on the far side of `x` from the mean
# is added up from the ratios of neighbouring terms.
function _betabinom_tails(x, n, p, c)
    T = _negbin_type(p, c, typeof(x))
    none, all = convert(T, -Inf), zero(T)
    0 <= primal(c) < 1 && 0 <= primal(p) <= 1 && n >= 0 || return none, none
    isnan(x) && return convert(T, NaN), convert(T, NaN)
    x < 0 && return none, all
    x >= n && return all, none
    y, t = floor(Int, x), c / (1 - c)
    term = total = one(T)
    is_below = y < n * primal(p)
    if is_below
        for k in y:-1:1
            term *= k * (1 - p + (n - k) * t) /
                ((n - k + 1) * (p + (k - 1) * t))
            total += term
        end
    else
        for k in (y + 1):(n - 1)
            term *= (n - k) * (p + k * t) /
                ((k + 1) * (1 - p + (n - k - 1) * t))
            total += term
        end
    end
    log_p = convert(T, _betabinom(is_below ? y : y + 1, n, p, c) + log(total))
    # Rounding can take a probability of 1 just past it.
    one_tail = primal(log_p) > 0 ? zero(log_p) : log_p
    other = convert(T, _log1mexp(one_tail))
    return is_below ? (one_tail, other) : (other, one_tail)
end
for (f, g, tail) in (
        (:logcdf, :identity, :first), (:logccdf, :identity, :last),
        (:cdf, :exp, :first), (:ccdf, :exp, :last),
    )
    @eval function $f(d::_BetaBinomialWrapper, x::Real)
        c, p, trials = d.vals
        return _one_step((c, p)) do (c, p)
            return $g($tail(_betabinom_tails(x, trials, p, c)))
        end
    end
end

function quantile(d::_BetaBinomialWrapper, q::Real)
    _valid(d) || native(d)
    0 <= q <= 1 || throw(DomainError(q, "the quantile needs 0 <= q <= 1"))
    n, total = last(d.vals), zero(primal(first(d.vals)))
    for y in 0:(n - 1)
        total += primal(pdf(d, y))
        total >= q && return y
    end
    return n
end

# --- Support, moments and draws ----------------------------------------------

Base.minimum(::_BetaBinomialWrapper) = 0
Base.maximum(d::_BetaBinomialWrapper) = last(d.vals)
function insupport(d::_BetaBinomialWrapper, y::Real)
    return _is_count(y) && y <= last(d.vals)
end

function mean(d::_BetaBinomialWrapper)
    _valid(d) || native(d)
    _, p, n = d.vals
    return n * p
end
function var(d::_BetaBinomialWrapper)
    _valid(d) || native(d)
    c, p, n = d.vals
    return n * p * (1 - p) * (1 + (n - 1) * c)
end
function Base.rand(rng::AbstractRNG, d::_BetaBinomialWrapper)
    _valid(d) || native(d)
    c, p, n = map(primal, d.vals)
    holds = _native_betabinom_holds(c, p)
    s = (1 - c) / c
    chance = holds ? rand(rng, Beta(s * p, s * (1 - p))) : p
    return rand(rng, Binomial(n, chance))
end
sampler(d::_BetaBinomialWrapper) = d
