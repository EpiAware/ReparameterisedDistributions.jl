# Many counts with a mean each and one overdispersion `a`, or Poisson counts.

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
    vals = promote(map(x -> float(_entry(x, i)), laws.vals)...)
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
# differentiate a call that takes or returns constant data beside a fitted number
# in one struct.
@inline function _law_array(
        ::Type{D}, ::Val{names}, vals::Tuple
    ) where {D, names}
    sizes = _sizes(vals...)
    all(==(first(sizes)), sizes) || _throw_sizes(D, names, sizes)
    T = float(promote_type(map(eltype, vals)...))
    F, S = Distributions.variate_form(D), Distributions.value_support(D)
    L = Reparameterised{D, names, length(names), T, F, S}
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
        at = promote(map(x -> float(primal(_entry(x, i))), vals)...)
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
@inline _joint_logpdf(::_LawsWith{Poisson}, y, eta::AbstractArray) =
    _poisson_log(y, vec(eta))
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:mean, :overdispersion)}, y,
        means::AbstractArray, a::Real
    )
    return _negbin_mean(y, vec(means), a)
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:dispersion, :mean)}, y, r::Real,
        means::AbstractArray
    )
    return _negbin_mean(y, vec(means), _shared_overdispersion(float(r)))
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:log_mean, :overdispersion)}, y,
        eta::AbstractArray, a::Real
    )
    return _negbin_log(y, vec(eta), a)
end
@inline function _joint_logpdf(
        ::_LawsWith{NegativeBinomial, (:dispersion, :log_mean)}, y, r::Real,
        eta::AbstractArray
    )
    return _negbin_log(y, vec(eta), _shared_overdispersion(float(r)))
end
# Checked first, as the derivative at 0 would be `NaN`. -1 is not valid either.
# One step for ReverseDiff, so that a replayed tape checks again.
@inline function _shared_overdispersion(r)
    return _one_step((r,)) do (r,)
        return _positive(r) ? _inverse(r) : -one(r)
    end
end

# Distributions calls `_logpdf` for one set of counts out of several.
for f in (:logpdf, :_logpdf)
    @eval @inline function $f(
            d::Distributions.Product{S, T, V}, y::AbstractVector{<:Real}
        ) where {
            S <: ValueSupport, T <: Distributions.UnivariateDistribution{S},
            V <: ReparameterisedArray{T, 1},
        }
        size(d.v) == size(y) || _throw_counts(size(d.v), size(y))
        return _joint_logpdf(d.v, y)
    end
    @eval @inline function $f(
            d::Distributions.ProductDistribution{N, 0, <:ReparameterisedArray},
            y::AbstractArray{<:Real, N}
        ) where {N}
        size(d.dists) == size(y) || _throw_counts(size(d.dists), size(y))
        return _joint_logpdf(d.dists, y)
    end
end
# Distributions has its own for a matrix, which this has to be clearer than.
@inline function _logpdf(
        d::Distributions.ProductDistribution{2, 0, <:ReparameterisedArray},
        y::AbstractMatrix{<:Real}
    )
    size(d.dists) == size(y) || _throw_counts(size(d.dists), size(y))
    return _joint_logpdf(d.dists, y)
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
    return iszero(y) ? zero(x * l) : y * (log(x) - l)
end
_rate(::typeof(log), y, x, l) = _y_eta(y, x - l)
# A mean whose product with `a` could overflow.
_is_extreme(::typeof(identity), x) = primal(x) > 1.0e15
_is_extreme(::typeof(log), x) = primal(x) > 34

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
    return iszero(y) ? -inv(1 + a * x) : by_eta / x, by_a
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

# The log-density, from the table, or by the usual formula away from a Poisson
# and the saddle-point form next to one. In the usual formula the terms in `a`
# alone are worked out once.
function _negbin_sum(link::L, y, x, par) where {L}
    T = _negbin_type(one(eltype(x)), par, eltype(y))
    (_nonnegative(par) && _valid_counts(link, y, x)) || return convert(T, -Inf)
    a, total, largest = convert(T, par), zero(T), maximum(y; init = 0)
    start, R = _stirling_error(a), typeof(primal(a))
    if _has_table(largest, length(y), R)
        table = _count_table(Int(largest), a)
        for i in eachindex(y, x)
            if _is_extreme(link, x[i])
                total += _saddle(link, y[i], x[i], a, start, T)
                continue
            end
            m = _mean_of(link, x[i])
            u = a * m
            total += table[Int(y[i]) + 1] - m * _log1p_ratio(u) +
                _rate(link, y[i], x[i], log1p(u))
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
                loggamma(float(y[i]) + 1) - r * l +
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
    (_nonnegative(par) && _valid_counts(link, y, x)) ||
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
            m = _mean_of(link, x[i])
            u = a * m
            s, l = inv(1 + u), log1p(u)
            total += table[Int(y[i]) + 1] - m * _log1p_ratio(u) +
                _rate(link, y[i], x[i], l)
            g[k] = _slope(link, y[i], m, s)
            loss = u < 0.1 ? _log1p_loss_ratio(u) : (u - l) / u^2
            g_a += slopes[Int(y[i]) + 1] + m * ((m - y[i]) * s - m * loss)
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
            log_p = loggamma(y[i] + r) - start_gamma -
                loggamma(float(y[i]) + 1) - r * l +
                _rate(link, y[i], x[i], l - log_a)
            total += convert(T, log_p)
            g[k] = _slope(link, y[i], m, s)
            g_a += r * (y[i] - m) * s -
                r^2 * (digamma(y[i] + r) - digamma_r - l)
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

# The derivative of one count by its log mean, and by its mean `m`, given
# s = 1 / (1 + a * m).
_slope(::typeof(log), y, m, s) = (y - m) * s
_slope(::typeof(identity), y, m, s) = iszero(y) ? -s : (y / m - 1) * s

# The two that the reverse rules are for.
_negbin_log(y, eta, a) = _negbin_sum(log, y, eta, a)
_negbin_log_grad(y, eta, a) = _negbin_sum_grad(log, y, eta, a)
_negbin_mean(y, mean, a) = _negbin_sum(identity, y, mean, a)
_negbin_mean_grad(y, mean, a) = _negbin_sum_grad(identity, y, mean, a)
