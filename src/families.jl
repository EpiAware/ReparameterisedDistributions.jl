# Closed-form conversions from a family's alternative parameters to its
# native ones, built with `check_args = false`. `valid_moments` is checked
# at every call site before `to_native` runs, so an invalid point yields
# `-Inf` rather than an error raised mid-gradient.

# 1 / x, as a function so that the Enzyme extension can give it a rule.
_inverse(x) = inv(x)

# Any family registered by mean and standard deviation, given the variance
# instead. The check goes through the standard deviation too, and only for a
# positive variance. Enzyme in reverse mode runs its `sqrt` for a negative one
# all the same, so `max` keeps that from raising.
function to_native(::Type{D}, ::Val{(:mean, :var)}, vals) where {D}
    mean, var = vals
    return to_native(D, Val((:mean, :sd)), (mean, sqrt(var)))
end

function valid_moments(::Type{D}, ::Val{(:mean, :var)}, vals) where {D}
    mean, var = vals
    sd = sqrt(max(var, zero(var)))
    return var > 0 && valid_moments(D, Val((:mean, :sd)), (mean, sd))
end

function parameter_support(::Type{D}, ::Val{(:mean, :var)}) where {D}
    mean, _ = parameter_support(D, Val((:mean, :sd)))
    return mean, (0.0, Inf)
end

# LogNormal by the mean and standard deviation of the distribution itself,
# rather than of its logarithm. Inverting the log-normal moments,
#   mean = exp(mu + sigma^2 / 2),  var = mean^2 * (exp(sigma^2) - 1)
# gives sigma^2 = log1p((sd / mean)^2) and mu = log(mean) - sigma^2 / 2.
# `log1p` keeps the small-`sd / mean` case accurate.
function to_native(::Type{LogNormal}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    s2 = log1p((sd / mean)^2)
    return LogNormal(log(mean) - s2 / 2, sqrt(s2); check_args = false)
end

# The conversion squares `sd / mean`, so a negative `sd` would otherwise
# build exactly the same, valid native distribution as a positive one.
#
# Restates `to_native`'s `(sd / mean)^2`: if that overflows, `s2` follows
# it to `Inf` and `logpdf` gives `NaN`, not `-Inf`. If it rounds to 0, the
# native sigma is 0.
function valid_moments(::Type{LogNormal}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return isfinite(mean) && isfinite(sd) && mean > 0 && sd > 0 &&
        0 < (sd / mean)^2 < Inf
end

# Gamma by mean and standard deviation. A Gamma(shape, scale) has
#   mean = shape * scale,  var = shape * scale^2
# so scale = var / mean and shape = mean / scale = mean^2 / var.
function to_native(::Type{Gamma}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    scale = sd^2 / mean
    return Gamma(mean / scale, scale; check_args = false)
end

# Restates `scale = sd^2 / mean` then `shape = mean / scale`: either can
# overflow, or underflow to exactly zero, giving a degenerate Gamma whose
# `logpdf` is `NaN`, not `-Inf`.
function valid_moments(::Type{Gamma}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    (mean > 0 && sd > 0) || return false
    scale = sd^2 / mean
    (isfinite(scale) && scale > 0) || return false
    shape = mean / scale
    return isfinite(shape) && shape > 0
end

# Gamma by mean and shape: the shape is native, so only the scale is
# derived, `scale = mean / shape`.
function to_native(::Type{Gamma}, ::Val{(:mean, :shape)}, vals)
    mean, shape = vals
    return Gamma(shape, mean / shape; check_args = false)
end

# `scale = mean / shape` overflows or underflows the same way, from a
# non-squaring closed form (measured: `mean = 1.0, shape = 1e-320` gives
# `scale = Inf`).
function valid_moments(::Type{Gamma}, ::Val{(:mean, :shape)}, vals)
    mean, shape = vals
    (mean > 0 && shape > 0) || return false
    scale = mean / shape
    return isfinite(scale) && scale > 0
end

# NegativeBinomial by mean and overdispersion `a`, the excess variance
# relative to a Poisson: var = mean + a * mean^2. The native
# `NegativeBinomial(r, p)` has mean = r(1-p)/p, var = mean/p, giving
#   r = 1 / a,  p = mean / var = 1 / (1 + a * mean).
#
# The family is DISCRETE; the wrapper takes its value support from it, so
# this stays discrete rather than silently becoming continuous.
function to_native(
        ::Type{NegativeBinomial},
        ::Val{(:mean, :overdispersion)}, vals
    )
    mean, a = vals
    p = 1 / (1 + a * mean)
    return _native_negbin(1 / a, p, mean)
end

# `p` is rounded, so the native mean is off by up to about `r * eps`. That grows
# without limit close to a Poisson, so past `r * eps = sqrt(eps)` this raises
# instead of giving a wrong law. At a mean of 0, `p` is exactly 1 and nothing is
# lost. The density does not come through here (see negbin.jl).
function _native_negbin(r, p, mean)
    _native_holds(primal(r), primal(mean)) || _throw_near_poisson(r, mean)
    return NegativeBinomial(r, p; check_args = false)
end
function _native_holds(r, mean)
    return r * sqrt(eps(typeof(r))) <= 1 || (iszero(mean) && isfinite(r))
end
@noinline function _throw_near_poisson(r, mean)
    throw(
        DomainError(
            (; mean, dispersion = r),
            "this NegativeBinomial is too close to a Poisson for its native " *
                "parameters; use the reparameterised distribution itself, " *
                "whose density, cdf, quantile, moments and draws still work"
        )
    )
end

# `a = 0` is the Poisson limit, and a mean of 0 puts all the mass at 0.
function valid_moments(
        ::Type{NegativeBinomial},
        ::Val{(:mean, :overdispersion)}, vals
    )
    mean, a = vals
    return isfinite(mean) && mean >= 0 && _valid_overdispersion(a)
end
# Past the limit its square overflows, and the derivatives with it.
_overdispersion_limit(a) = sqrt(floatmax(typeof(float(a)))) / 10_000
_valid_overdispersion(a) = 0 <= a <= _overdispersion_limit(a)

# NegativeBinomial by its variance or standard deviation. The variance is
#   var = mean + a * mean^2
# so it cannot be below the mean. At the mean this is the Poisson. The Enzyme
# extension has a rule for it. At a tiny mean it can be past the limit above, or
# overflow, and the law is worked out without it (see negbin.jl).
_overdispersion(mean, var) = (var - mean) / mean / mean

function to_native(::Type{NegativeBinomial}, ::Val{(:mean, :var)}, vals)
    mean, var = vals
    a = _overdispersion(mean, var)
    return to_native(NegativeBinomial, Val((:mean, :overdispersion)), (mean, a))
end
function to_native(::Type{NegativeBinomial}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return to_native(NegativeBinomial, Val((:mean, :var)), (mean, sd^2))
end

function valid_moments(::Type{NegativeBinomial}, ::Val{(:mean, :var)}, vals)
    mean, var = vals
    return mean > 0 && var >= mean && isfinite(var)
end
function valid_moments(::Type{NegativeBinomial}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return sd > 0 &&
        valid_moments(NegativeBinomial, Val((:mean, :var)), (mean, sd^2))
end

const _NegBinSpread = Union{Val{(:mean, :sd)}, Val{(:mean, :var)}}
_requirement(::Type{NegativeBinomial}, ::_NegBinSpread) =
    ": the variance must be at least the mean"

# NegativeBinomial by mean and dispersion, the reciprocal of overdispersion:
#   var = mean + mean^2 / dispersion
# The native `NegativeBinomial(r, p)` is reached directly: `r` is the
# dispersion and `p = r / (r + mean)`.
#
# The canonical (sorted) name order is `(:dispersion, :mean)`, not
# `(:mean, :dispersion)`: `_canonical` sorts alphabetically, and 'd' < 'm'.
function to_native(
        ::Type{NegativeBinomial},
        ::Val{(:dispersion, :mean)}, vals
    )
    dispersion, mean = vals
    p = dispersion / (dispersion + mean)
    return _native_negbin(dispersion, p, mean)
end

function valid_moments(
        ::Type{NegativeBinomial},
        ::Val{(:dispersion, :mean)}, vals
    )
    dispersion, mean = vals
    return isfinite(mean) && mean >= 0 && _valid_dispersion(dispersion)
end
# An infinite dispersion is the Poisson.
_valid_dispersion(r) = r > 0 && _valid_overdispersion(1 / r)

# Counts by the log of their mean, which can be any real number, and -Inf for a
# mean of 0.
function to_native(
        ::Type{NegativeBinomial}, ::Val{(:log_mean, :overdispersion)}, vals
    )
    by_mean = (_capped_exp(vals[1]), vals[2])
    return to_native(NegativeBinomial, Val((:mean, :overdispersion)), by_mean)
end
function valid_moments(
        ::Type{NegativeBinomial}, ::Val{(:log_mean, :overdispersion)}, vals
    )
    log_mean, a = vals
    return log_mean < Inf && _valid_overdispersion(a)
end
function parameter_support(
        ::Type{NegativeBinomial}, ::Val{(:log_mean, :overdispersion)}
    )
    return (-Inf, Inf), (0.0, Inf)
end

function to_native(
        ::Type{NegativeBinomial}, ::Val{(:dispersion, :log_mean)}, vals
    )
    by_mean = (vals[1], _capped_exp(vals[2]))
    return to_native(NegativeBinomial, Val((:dispersion, :mean)), by_mean)
end
function valid_moments(
        ::Type{NegativeBinomial}, ::Val{(:dispersion, :log_mean)}, vals
    )
    dispersion, log_mean = vals
    return log_mean < Inf && _valid_dispersion(dispersion)
end
function parameter_support(
        ::Type{NegativeBinomial}, ::Val{(:dispersion, :log_mean)}
    )
    return (0.0, Inf), (-Inf, Inf)
end

function to_native(::Type{Poisson}, ::Val{(:log_mean,)}, vals)
    return Poisson(exp(only(vals)); check_args = false)
end
function valid_moments(::Type{Poisson}, ::Val{(:log_mean,)}, vals)
    return isfinite(exp(only(vals)))
end
parameter_support(::Type{Poisson}, ::Val{(:log_mean,)}) = ((-Inf, Inf),)

# By its mean, which is the native parameter. The density (src/negbin.jl) is
# finite with its slope at a mean of 0, unlike the native one.
function to_native(::Type{Poisson}, ::Val{(:mean,)}, vals)
    return Poisson(only(vals); check_args = false)
end
valid_moments(::Type{Poisson}, ::Val{(:mean,)}, vals) = _nonnegative(only(vals))
parameter_support(::Type{Poisson}, ::Val{(:mean,)}) = ((0.0, Inf),)

# Exponential by mean, which is its native scale.
function to_native(::Type{Exponential}, ::Val{(:mean,)}, vals)
    return Exponential(only(vals); check_args = false)
end

function valid_moments(::Type{Exponential}, ::Val{(:mean,)}, vals)
    return isfinite(only(vals)) && only(vals) > 0
end

# Exponential by rate: the native `Exponential(θ)` takes the scale, so
# θ = 1 / rate.
function to_native(::Type{Exponential}, ::Val{(:rate,)}, vals)
    rate, = vals
    return Exponential(1 / rate; check_args = false)
end

function valid_moments(::Type{Exponential}, ::Val{(:rate,)}, vals)
    rate, = vals
    return isfinite(rate) && rate > 0
end

# Gamma by shape and rate: the shape is native, and the rate inverts to a
# scale, `scale = 1 / rate`.
#
# The canonical (sorted) name order is `(:rate, :shape)`, not
# `(:shape, :rate)`: `_canonical` sorts alphabetically, and 'r' < 's'.
function to_native(::Type{Gamma}, ::Val{(:rate, :shape)}, vals)
    rate, shape = vals
    return Gamma(shape, _inverse(rate); check_args = false)
end

function valid_moments(::Type{Gamma}, ::Val{(:rate, :shape)}, vals)
    rate, shape = vals
    return isfinite(rate) && isfinite(shape) && rate > 0 && shape > 0
end

# SkewNormal by centre, scale and the probability mass below the centre, an
# elicitation form with an exact closed-form inversion.
#
# The native `SkewNormal(xi, omega, alpha)` has location `xi`, scale `omega`
# and shape `alpha`. For the untruncated family,
#   P(X < xi) = 1/2 - atan(alpha) / pi
# which inverts to
#   alpha = tan(pi * (1/2 - mass_below_centre)),  0 < mass_below_centre < 1.
#
# The canonical (sorted) name order is `(:centre, :mass_below_centre, :scale)`.
function to_native(
        ::Type{SkewNormal},
        ::Val{(:centre, :mass_below_centre, :scale)}, vals
    )
    centre, m, scale = vals
    alpha = tan(pi * (1 / 2 - m))
    return SkewNormal(centre, scale, alpha; check_args = false)
end

function valid_moments(
        ::Type{SkewNormal},
        ::Val{(:centre, :mass_below_centre, :scale)}, vals
    )
    centre, m, scale = vals
    return isfinite(centre) && isfinite(scale) && scale > 0 && 0 < m < 1
end

function parameter_support(
        ::Type{SkewNormal},
        ::Val{(:centre, :mass_below_centre, :scale)}
    )
    return ((-Inf, Inf), (0.0, 1.0), (0.0, Inf))
end

# A Beta mean is a probability. Its spread is bounded by the mean too, which
# `valid_moments` checks; as a box it is only positive.
function parameter_support(::Type{Beta}, ::Val{(:mean, :sd)})
    return ((0.0, 1.0), (0.0, Inf))
end

# Beta by mean and standard deviation. A Beta(alpha, beta) has
#   mean = alpha / (alpha + beta),  var = mean * (1 - mean) / (nu + 1)
# writing nu = alpha + beta. So
#   nu = mean * (1 - mean) / var - 1,
#   alpha = mean * nu,  beta = (1 - mean) * nu.
function to_native(::Type{Beta}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    nu = mean * (1 - mean) / sd^2 - 1
    return Beta(mean * nu, (1 - mean) * nu; check_args = false)
end

# `nu > 0` is exactly `var < mean * (1 - mean)`: the variance of any Beta is
# bounded above by that of a Bernoulli with the same mean, so a standard
# deviation elicited too wide for its mean has no Beta at all.
#
# Restated through `nu` directly, not that inequality: an `sd` small
# enough to underflow `sd^2` to exactly `0.0` still satisfies the
# inequality but overflows `nu` to `Inf` (measured: `sd = 1e-200` at
# `mean = 0.5`).
function valid_moments(::Type{Beta}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    (0 < mean < 1 && sd > 0) || return false
    nu = mean * (1 - mean) / sd^2 - 1
    return isfinite(nu) && nu > 0
end

# Normal by mean and standard deviation, its native parameters, so that a model
# can change family without a change of names.
function to_native(::Type{Normal}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return Normal(mean, sd; check_args = false)
end

function valid_moments(::Type{Normal}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return isfinite(mean) && isfinite(sd) && sd > 0
end

function parameter_support(::Type{Normal}, ::Val{(:mean, :sd)})
    return (-Inf, Inf), (0.0, Inf)
end

# InverseGaussian by mean and standard deviation. The native
# `InverseGaussian(mu, lambda)` already takes the mean as `mu`, so only the
# shape needs inverting: mean = mu, var = mu^3 / lambda gives
#   lambda = mean^3 / var.
function to_native(::Type{InverseGaussian}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    lambda = mean^3 / sd^2
    return InverseGaussian(mean, lambda; check_args = false)
end

# Restates `to_native`'s `lambda = mean^3 / sd^2`: `mean^3` can overflow
# independently of `sd` (measured: `mean = 1e155, sd = 1.0`).
function valid_moments(::Type{InverseGaussian}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    (mean > 0 && sd > 0) || return false
    lambda = mean^3 / sd^2
    return isfinite(lambda) && lambda > 0
end

# Weibull by mean and standard deviation. Unlike every family above, this has
# no exact closed form: a `Weibull(a, b)` (shape `a`, scale `b`) has raw
# moments `E[X^n] = b^n * Γ(1 + n/a)`, so
#
#   mean = b * Γ(1 + 1/a)
#   cv^2 = Γ(1 + 2/a) / Γ(1 + 1/a)^2 - 1
#
# The scale cancels out of the CV relation, so the shape is pinned by one
# bounded, monotone equation in the CV alone; the scale then follows in closed
# form.
#
# Solved in `s = log(a)` and `u = exp(-s) = 1/a`, taking logs of the CV
# relation to avoid `Γ(1 + 2/a)` overflowing at small shapes:
#
#   F(s) = logΓ(1 + 2u) - 2 logΓ(1 + u) - log1p(cv^2)
#
# `dF/ds = 2u * [digamma(1+u) - digamma(1+2u)] < 0` everywhere, since
# `digamma` is increasing and `1 + 2u > 1 + u` for `u > 0`: the CV is a
# strictly decreasing, bijective function of the shape, so there is one root.
function _weibull_residual(s, vals)
    mean, sd = vals
    u = exp(-s)
    return loggamma(1 + 2u) - 2 * loggamma(1 + u) - log1p((sd / mean)^2)
end

function _weibull_deriv(s, vals)
    u = exp(-s)
    return 2u * (digamma(1 + u) - digamma(1 + 2u))
end

# The shapes this supports. They are measured, not derived: both the scale
# completion in `to_native` and Distributions.jl's own `var(::Weibull)`
# overflow before the residual equation itself does, and near `shape_max`
# a residual within tolerance can still miss the requested CV by more than
# that tolerance implies.
_weibull_shape_min(::Type{T}) where {T} = T(0.0125)
_weibull_shape_max(::Type{T}) where {T} = T(5_000.0)

# Both CV bounds are the CV attained at those shapes.
function _weibull_cv_min(::Type{T}) where {T}
    return T(pi) / (sqrt(T(6)) * _weibull_shape_max(T))
end

# Computed via `exp(x / 2)` rather than `sqrt(expm1(x))`: `x` (~136 in
# Float64) makes `exp(x)` overflow a narrow type before `sqrt` could bring
# it back down.
function _weibull_cv_max(::Type{T}) where {T}
    a = _weibull_shape_min(T)
    x = loggamma(1 + 2 / a) - 2 * loggamma(1 + 1 / a)
    return exp(x / 2)
end

# The window where the shape is supported, so a request outside it is `-Inf`.
function valid_moments(::Type{Weibull}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    (mean > 0 && sd > 0) || return false
    cv = sd / mean
    T = typeof(cv)
    return _weibull_cv_min(T) < cv < _weibull_cv_max(T)
end

# The root for plain moments, to about 1.2e-4 over the whole window, which
# leaves little for `_differentiable_root` to do. This costs much less than
# `solve_moment`, which knows nothing about the equation.
#
# It starts from the `u` where (pi^2 / 6) u^2 / (1 + b u) equals log1p(cv^2).
# That is the left side of the equation at a small `u` and, for the `b` below,
# at a large one, and is within 7% of the root in between. A polynomial fitted
# to the exact roots takes off the rest.
const _WEIBULL_CORRECTION = (
    0.0001217, 0.0947389, 0.2663689, -1.2964912, 3.6095274, -4.8169036,
    2.1410568,
)

function _weibull_root(vals)
    k = log1p((last(vals) / first(vals))^2)
    a = pi^2 / 6
    bk = k * a / (2 * log(2))
    u = (bk + sqrt(bk^2 + 4 * a * k)) / (2 * a)
    q = sqrt(k)
    s = -log(u) - evalpoly(q / (1 + q), _WEIBULL_CORRECTION)
    return oftype(k, s)
end

# The shape follows from the solved root; the scale then follows in closed form,
# `b = mean / Γ(1 + 1/a) = mean * exp(-logΓ(1 + u))`. The solve is one step for
# ReverseDiff, as in `solve_moment`.
#
# Both `@inline`s are for Hessians by Enzyme in reverse mode. As calls of their
# own, the conversion or the solve crash it when several densities each convert.
@inline function to_native(
        ::Type{Weibull}, names::Val{(:mean, :sd)}, vals
    )
    s = _one_step(vals) do v
        return @inline _differentiable_root(
            Weibull, names, _weibull_residual, _weibull_deriv,
            _weibull_root(map(primal, v)), v
        )
    end
    u = exp(-s)
    return Weibull(
        exp(s), first(vals) * exp(-loggamma(1 + u)); check_args = false
    )
end

# Weibull by mean and shape, as in brms: the shape is native, and the scale is
# `mean / Γ(1 + 1/shape)`. The log keeps a small shape from overflowing `Γ`.
function to_native(::Type{Weibull}, ::Val{(:mean, :shape)}, vals)
    mean, shape = vals
    return Weibull(
        shape, mean * exp(-loggamma(1 + 1 / shape)); check_args = false
    )
end

# At a small shape the scale can underflow to 0.
function valid_moments(::Type{Weibull}, ::Val{(:mean, :shape)}, vals)
    mean, shape = vals
    (isfinite(mean) && isfinite(shape) && mean > 0 && shape > 0) || return false
    return mean * exp(-loggamma(1 + 1 / shape)) > 0
end
