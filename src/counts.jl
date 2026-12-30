# Many counts with a mean each, and one overdispersion `a` or one each, or
# Poisson counts.

# --- The array of laws -------------------------------------------------------

@doc raw"""

The laws that [`reparameterise`](@ref) returns when a parameter is an array: one
per element, in the shape of that array.

It holds the parameters as they were given, so a number given once is known to
be shared by all of the laws.
`product_distribution` of it uses that where it is faster.
A selection, such as `laws[seen]` or `laws[:, 2]`, keeps it too.
"""
struct ReparameterisedArray{L, N, D, names, V <: Tuple} <: AbstractArray{L, N}
    "The parameters, each a number or an array."
    vals::V
    "The size of the arrays."
    size::Dims{N}
end

Base.size(laws::ReparameterisedArray) = laws.size
Base.IndexStyle(::Type{<:ReparameterisedArray}) = IndexLinear()
_entry(x::Real, i) = x
_entry(x::AbstractArray, i) = x[i]
function Base.getindex(
        laws::ReparameterisedArray{L, N, D, names}, i::Int
    ) where {L, N, D, names}
    vals = _floats(map(x -> _entry(x, i), laws.vals))
    return _reparameterised(D, names, vals)
end
function Base.getindex(
        laws::ReparameterisedArray{L, N, D, names}, inds...
    ) where {L, N, D, names}
    at = LinearIndices(laws)[inds...]
    at isa Int && return laws[at]
    return _law_array(D, Val(names), map(x -> _entry(x, at), laws.vals))
end

_sizes(x::Real, others...) = _sizes(others...)
_sizes(x::AbstractArray, others...) = (size(x), _sizes(others...)...)
_sizes() = ()
# Inlined, as is all from `_build` to `logpdf`. Enzyme needs runtime activity to
# differentiate a call that takes or returns constant data beside a fitted
# number in one struct.
@inline function _law_array(
        ::Type{D}, ::Val{names}, vals::Tuple
    ) where {D, names}
    sizes = _sizes(vals...)
    all(==(first(sizes)), sizes) || _throw_sizes(D, names, sizes)
    T = float(promote_type(map(eltype, vals)...))
    kept = typeof(_stored(D, Val(names), ntuple(_ -> one(T), length(names))))
    L = _wrapper_type(D, Val(names), T, kept)
    N, V = length(first(sizes)), typeof(vals)
    return ReparameterisedArray{L, N, D, names, V}(vals, first(sizes))
end

@noinline function _throw_sizes(D, names, sizes)
    throw(
        DimensionMismatch(
            "the arrays for $(join(names, ", ", " and ")) of a $(D) have " *
                "sizes $(join(sizes, ", ", " and "))"
        )
    )
end

# The construction of `reparameterise` where a parameter is an array.
@inline function _build(
        ::Type{D}, ::Val{names},
        vals::Tuple{Vararg{Union{Real, AbstractArray{<:Real}}}};
        check_args::Bool = true
    ) where {D, names}
    sorted, cvals = _canonical(Val(names), vals)
    laws = _law_array(D, sorted, cvals)
    check_args && _check_laws(D, sorted, length(laws), cvals...)
    return laws
end
# It works on plain numbers and has no derivative.
@noinline function _check_laws(
        ::Type{D}, names::Val, n, vals::Vararg{Any, N}
    ) where {D, N}
    for i in 1:n
        at = _floats(map(x -> primal(_entry(x, i)), vals))
        _check_args(D, names, at)
    end
    return nothing
end

# --- Their joint density -----------------------------------------------------

const _LawsWith{D, names} = ReparameterisedArray{<:Any, <:Any, D, names}
@inline function _joint_logpdf(laws::ReparameterisedArray, y)
    return _joint_logpdf(laws, vec(y), laws.vals...)
end
# Each law in turn, unless a method below scores them in one call.
_joint_logpdf(laws, y, vals...) = _each_logpdf(laws, y)
function _each_logpdf(
        laws::ReparameterisedArray{<:Reparameterised{D, names, N, T}}, y
    ) where {D, names, N, T}
    total = zero(promote_type(T, float(eltype(y))))
    for i in eachindex(y)
        total += logpdf(laws[i], y[i])
    end
    return total
end
@inline function _joint_logpdf(
        ::_LawsWith{Poisson, (:log_mean,)}, y, eta::AbstractArray
    )
    return _poisson_log(y, _flat(eta))
end
@inline function _joint_logpdf(
        ::_LawsWith{Poisson, (:mean,)}, y, means::AbstractArray
    )
    return _poisson_mean(y, _flat(means))
end
# The spread is one number or an array of them.
const _OneOrEach = Union{Real, AbstractArray{<:Real}}
# A parameter as the kernels take it: a number or a vector, with whole numbers
# and fractions made floating point, as they are for a single law.
_flat(x::Real) = float(x)
_flat(x::AbstractArray) = vec(x)
_flat(x::AbstractArray{<:Union{Integer, Rational}}) = vec(float(x))
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:mean, :overdispersion)}, y,
        means::AbstractArray, a::_OneOrEach
    )
    return _negbin_mean(y, _flat(means), _flat(a))
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:dispersion, :mean)}, y, r::_OneOrEach,
        means::AbstractArray
    )
    return _negbin_mean(y, _flat(means), _from_dispersion.(_flat(r)))
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:log_mean, :overdispersion)}, y,
        eta::AbstractArray, a::_OneOrEach
    )
    return _negbin_log(y, _flat(eta), _flat(a))
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:dispersion, :log_mean)}, y,
        r::_OneOrEach, eta::AbstractArray
    )
    return _negbin_log(y, _flat(eta), _from_dispersion.(_flat(r)))
end
# Checked first, as the derivative at 0 would be `NaN`. -1 is not valid either.
# One step for ReverseDiff, so that a replayed tape checks again.
@inline function _from_dispersion(r)
    return _one_step((float(r),)) do (r,)
        return _valid_dispersion(primal(r)) ? _inverse(r) : -one(r)
    end
end

# Distributions calls `_logpdf` for one set of counts out of several, and for
# arrays of three or more dimensions. It has methods of its own for a matrix, so
# this needs them too.
for f in (:logpdf, :_logpdf)
    @eval @inline function $f(
            d::Distributions.Product{S, T, V}, y::AbstractVector{<:Real}
        ) where {
            S <: ValueSupport, T <: Distributions.UnivariateDistribution{S},
            V <: ReparameterisedArray{T, 1},
        }
        return _checked_logpdf(d.v, y)
    end
    @eval @inline function $f(
            d::Distributions.ProductDistribution{2, 0, <:ReparameterisedArray},
            y::AbstractMatrix{<:Real}
        )
        return _checked_logpdf(d.dists, y)
    end
end
@inline function _logpdf(
        d::Distributions.ProductDistribution{N, 0, <:ReparameterisedArray},
        y::AbstractArray{<:Real, N}
    ) where {N}
    return _checked_logpdf(d.dists, y)
end
@inline function _checked_logpdf(laws, y)
    size(laws) == size(y) || _throw_counts(size(laws), size(y))
    return _joint_logpdf(laws, y)
end
@noinline function _throw_counts(laws, y)
    throw(DimensionMismatch("there are $(laws) laws and $(y) counts"))
end

# --- The kernel --------------------------------------------------------------

# Each count has `x`, its mean or the log of it, as `link` says.
_mean_of(::typeof(identity), x) = x
_mean_of(::typeof(log), x) = exp(x)
# y * (log(mean) - l), which is 0 at a count of 0.
function _rate(::typeof(identity), y, x, l)
    return iszero(y) ? zero(x * l) : y * (_log_mean_of(x) - l)
end
_rate(::typeof(log), y, x, l) = _y_eta(y, x - l)
# A mean whose product with `a` could overflow.
_is_extreme(::typeof(identity), x) = primal(x) > 1.0e15
_is_extreme(::typeof(log), x) = primal(x) > 34

# Poisson counts with a mean each (see `_poisson_mean` in negbin.jl).
function _poisson_mean(y, means::AbstractVector)
    total = zero(_neg_inf(y, means))
    _valid_counts(identity, y, means) || return _neg_inf(y, means)
    for i in eachindex(y, means)
        m = means[i]
        total += _rate(identity, y[i], m, zero(m)) - m -
            oftype(total, _log_factorial(y[i]))
    end
    return isfinite(primal(total)) ? total : _neg_inf(y, means)
end
function _poisson_mean_grad(y, means::AbstractVector)
    total = _poisson_mean(y, means)
    g = zeros(typeof(total), length(means))
    isfinite(total) || return total, g
    for (k, i) in enumerate(eachindex(y, means))
        g[k] = _slope(identity, y[i], means[i], one(eltype(g)))
    end
    return total, g
end

# One count by the saddle-point form, which holds everywhere.
function _saddle(::typeof(identity), y, x, a, start, ::Type{T}) where {T}
    return _negbin_logpdf(y, x, a, start, T)
end
function _saddle(::typeof(log), y, x, a, start, ::Type{T}) where {T}
    return convert(T, _negbin_log_term(y, x, a, start))
end
# Its derivatives by `x` and `a`.
function _saddle_slopes(::typeof(log), y, x, a, start_slope)
    return _negbin_log_slopes(y, x, a, start_slope)
end
function _saddle_slopes(::typeof(identity), y, x, a, start_slope)
    by_eta, by_a = _negbin_log_slopes(y, log(x), a, start_slope)
    return iszero(y) ? -inv(1 + a * x) : by_eta * _inverse_mean(x), by_a
end

# A count and its mean, in one pass. No mean is `NaN` or infinite, and a mean of
# 0 has no count above 0.
function _valid_count(::typeof(identity), y, x)
    m = primal(x)
    return _is_count(y) && isfinite(m) && (m > 0 || (iszero(m) && iszero(y)))
end
function _valid_count(::typeof(log), y, x)
    eta = primal(x)
    return _is_count(y) && eta < Inf && (eta > -Inf || iszero(y))
end
function _valid_counts(link, y, x)
    return all(i -> _valid_count(link, y[i], x[i]), eachindex(y, x))
end

# log(Γ(y + 1/a) a^y / (Γ(1/a) y!)) for y = 0, 1, ..., with no division by
# `a`, and its derivatives by `a`.
function _count_table(largest, a)
    table = zeros(typeof(a), largest + 1)
    for k in 1:largest
        table[k + 1] = table[k] + log((1 + a * (k - 1)) / k)
    end
    return table
end
function _count_table_slopes(largest, a)
    slopes = zeros(typeof(a), largest + 1)
    for k in 1:largest
        slopes[k + 1] = slopes[k] + (k - 1) / (1 + a * (k - 1))
    end
    return slopes
end

# A table is quicker while it is no longer than the number of counts. Its
# rounding grows with the largest count, which single precision cannot take far.
function _has_table(largest, n, ::Type{T}) where {T}
    return largest <= n && (eps(T) < 1.0e-10 || largest <= 20)
end

# log1p(u), log1p(u) / u, and (u - log1p(u)) / u^2, at u >= 0.
@inline function _log1p_parts(u)
    l = log1p(u)
    return l, u > 0.02 ? l / u : _log1p_ratio(u)
end
@inline _log1p_loss(u, l) = u < 0.1 ? _log1p_loss_ratio(u) : (u - l) / u^2

# One count, given log(Γ(y + 1/a) a^y / (Γ(1/a) y!)) as `rise`.
@inline function _from_rise(link::L, rise, y, x, a) where {L}
    m = _mean_of(link, x)
    l, ratio = _log1p_parts(a * m)
    return rise - m * ratio + _rate(link, y, x, l)
end
# With its derivatives by `x` and `a`, given the one of `rise`.
@inline function _from_rise_slopes(link::L, rise, slope, y, x, a) where {L}
    m = _mean_of(link, x)
    u = a * m
    l, ratio = _log1p_parts(u)
    s = inv(1 + u)
    return rise - m * ratio + _rate(link, y, x, l), _slope(link, y, m, s),
        slope + m * ((m - y) * s - m * _log1p_loss(u, l))
end

# The log-density, from the table, or by the usual formula away from a Poisson
# and the saddle-point form next to one. In the usual formula the terms in `a`
# alone are worked out once.
function _negbin_sum(link::L, y, x, par) where {L}
    T = _negbin_type(one(eltype(x)), par, eltype(y))
    (_valid_spread(par) && _valid_counts(link, y, x)) || return convert(T, -Inf)
    a, total, largest = convert(T, par), zero(T), maximum(y; init = 0)
    start, R = _stirling_error(a), typeof(primal(a))
    if _has_table(largest, length(y), R)
        table = _count_table(Int(largest), a)
        for i in eachindex(y, x)
            if _is_extreme(link, x[i])
                total += _saddle(link, y[i], x[i], a, start, T)
                continue
            end
            total += _from_rise(link, table[Int(y[i]) + 1], y[i], x[i], a)
        end
    elseif _far_from_poisson(largest, one(a), a)
        r, log_a = inv(a), log(a)
        start_gamma = loggamma(r)
        for i in eachindex(y, x)
            if _is_extreme(link, x[i])
                total += _saddle(link, y[i], x[i], a, start, T)
                continue
            end
            l = log1p(a * _mean_of(link, x[i]))
            log_p = loggamma(y[i] + r) - start_gamma -
                _log_factorial(y[i]) - r * l +
                _rate(link, y[i], x[i], l - log_a)
            total += convert(T, log_p)
        end
    else
        for i in eachindex(y, x)
            total += _saddle(link, y[i], x[i], a, start, T)
        end
    end
    return isfinite(primal(total)) ? total : convert(T, -Inf)
end

# The same with its derivatives by each `x` and by `a`, for the reverse rules.
function _negbin_sum_grad(link::L, y, x, par) where {L}
    T = _negbin_type(one(eltype(x)), par, eltype(y))
    g = zeros(T, length(x))
    (_valid_spread(par) && _valid_counts(link, y, x)) ||
        return convert(T, -Inf), g, zero(T)
    a, total, largest = convert(T, par), zero(T), maximum(y; init = 0)
    g_a = zero(T)
    start, start_slope = _stirling_error(a), _stirling_error_slope(a)
    if _has_table(largest, length(y), T)
        n = Int(largest)
        table, slopes = _count_table(n, a), _count_table_slopes(n, a)
        for (k, i) in enumerate(eachindex(y, x))
            if _is_extreme(link, x[i])
                total += _saddle(link, y[i], x[i], a, start, T)
                g[k], d_a = _saddle_slopes(link, y[i], x[i], a, start_slope)
                g_a += d_a
                continue
            end
            at = Int(y[i]) + 1
            log_p, g[k], d_a = _from_rise_slopes(
                link, table[at], slopes[at], y[i], x[i], a
            )
            total += log_p
            g_a += d_a
        end
    elseif _far_from_poisson(largest, one(a), a)
        r, log_a = inv(a), log(a)
        start_gamma, digamma_r = loggamma(r), digamma(r)
        for (k, i) in enumerate(eachindex(y, x))
            if _is_extreme(link, x[i])
                total += _saddle(link, y[i], x[i], a, start, T)
                g[k], d_a = _saddle_slopes(link, y[i], x[i], a, start_slope)
                g_a += d_a
                continue
            end
            m = _mean_of(link, x[i])
            u = a * m
            s, l = inv(1 + u), log1p(u)
            log_gamma, digamma_z = _gamma_pair(y[i] + r)
            log_p = log_gamma - start_gamma -
                _log_factorial(y[i]) - r * l +
                _rate(link, y[i], x[i], l - log_a)
            total += convert(T, log_p)
            g[k] = _slope(link, y[i], m, s)
            g_a += r * (y[i] - m) * s -
                r^2 * (digamma_z - digamma_r - l)
        end
    else
        for (k, i) in enumerate(eachindex(y, x))
            total += _saddle(link, y[i], x[i], a, start, T)
            g[k], d_a = _saddle_slopes(link, y[i], x[i], a, start_slope)
            g_a += d_a
        end
    end
    isfinite(total) || return convert(T, -Inf), zero(g), zero(T)
    return total, g, g_a
end

# With an overdispersion for each count there is no table. A count below 10 has
# `rise` as a short product, which divides by nothing that can be 0.
function _rise(y, a)
    up, down = one(a), 1
    for k in 1:Int(y)
        up *= 1 + a * (k - 1)
        down *= k
    end
    return log(up / down)
end
function _rise_slope(y, a)
    slope = zero(a)
    for k in 1:(Int(y) - 1)
        slope += k / (1 + a * k)
    end
    return slope
end

# A larger count, or one whose product could overflow, takes the usual formula
# away from the Poisson. Its derivatives by `x` and `a` share a log with it.
_is_small(y, a) = y < 10 && primal(a) * y <= 1.0e4
function _usual_slopes(link::L, y, m, a) where {L}
    (; r, start, zeros, each) = _gamma_terms(m, a)
    s, k = inv(1 + a * m), oftype(a, y)
    log_gamma, digamma_z = _gamma_pair(k + r)
    by_a = r * ((k - m) * s - zeros - r * (digamma_z - digamma(r)))
    return log_gamma - start - oftype(a, _log_factorial(y)) + zeros + k * each,
        _slope(link, y, m, s), by_a
end
# loggamma(z) and digamma(z), by Stirling's formula from 10 up.
function _gamma_pair(z)
    z < 10 && return loggamma(z), digamma(z)
    l, w = log(z), inv(z)
    return (z - one(z) / 2) * l - z + oftype(z, log(2pi) / 2) +
        _stirling_error(w), l - w / 2 - w^2 * _stirling_error_slope(w)
end

_valid_spreads(y, as) = length(as) == length(y) && all(_valid_spread, as)

function _saddle_and_slopes(link::L, y, x, a, ::Type{T}) where {L, T}
    log_p = _saddle(link, y, x, a, _stirling_error(a), T)
    return log_p, _saddle_slopes(link, y, x, a, _stirling_error_slope(a))...
end

function _negbin_sum(link::L, y, x, as::AbstractVector) where {L}
    T = _negbin_type(one(eltype(x)), one(eltype(as)), eltype(y))
    (_valid_spreads(y, as) && _valid_counts(link, y, x)) ||
        return convert(T, -Inf)
    total = zero(T)
    for i in eachindex(y, x, as)
        a, m = convert(T, as[i]), _mean_of(link, x[i])
        total += if _is_extreme(link, x[i])
            _saddle(link, y[i], x[i], a, _stirling_error(a), T)
        elseif _is_small(y[i], a)
            convert(T, _from_rise(link, _rise(y[i], a), y[i], x[i], a))
        elseif _far_from_poisson(y[i], m, a)
            convert(T, _negbin_logpdf_gamma(y[i], _gamma_terms(m, a)))
        else
            _saddle(link, y[i], x[i], a, _stirling_error(a), T)
        end
    end
    return isfinite(primal(total)) ? total : convert(T, -Inf)
end
function _negbin_sum_grad(link::L, y, x, as::AbstractVector) where {L}
    T = _negbin_type(one(eltype(x)), one(eltype(as)), eltype(y))
    g, g_a, total = zeros(T, length(x)), zeros(T, length(as)), zero(T)
    (_valid_spreads(y, as) && _valid_counts(link, y, x)) ||
        return convert(T, -Inf), g, g_a
    for (k, i) in enumerate(eachindex(y, x, as))
        a, m = convert(T, as[i]), convert(T, _mean_of(link, x[i]))
        log_p, g[k], g_a[k] = if _is_extreme(link, x[i])
            _saddle_and_slopes(link, y[i], x[i], a, T)
        elseif _is_small(y[i], a)
            _from_rise_slopes(
                link, _rise(y[i], a), _rise_slope(y[i], a), y[i], x[i], a
            )
        elseif _far_from_poisson(y[i], m, a)
            _usual_slopes(link, y[i], m, a)
        else
            _saddle_and_slopes(link, y[i], x[i], a, T)
        end
        total += convert(T, log_p)
    end
    isfinite(total) || return convert(T, -Inf), zero(g), zero(g_a)
    return total, g, g_a
end

# The derivative of one count by its log mean, and by its mean `m`, given
# s = 1 / (1 + a * m).
_slope(::typeof(log), y, m, s) = (y - m) * s
function _slope(::typeof(identity), y, m, s)
    return iszero(y) ? -s : (y * _inverse_mean(m) - 1) * s
end

# The two that the reverse rules are for.
_negbin_log(y, eta, a) = _negbin_sum(log, y, eta, a)
_negbin_log_grad(y, eta, a) = _negbin_sum_grad(log, y, eta, a)
_negbin_mean(y, mean, a) = _negbin_sum(identity, y, mean, a)
_negbin_mean_grad(y, mean, a) = _negbin_sum_grad(identity, y, mean, a)
