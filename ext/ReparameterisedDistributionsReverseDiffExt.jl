# Two ways to keep a function as one step on the tape. Each time the tape is
# replayed ReverseDiff runs the step again, so branches that depend on the
# parameters are taken afresh.
module ReparameterisedDistributionsReverseDiffExt

using ReparameterisedDistributions: ReparameterisedDistributions,
    Reparameterised, _betabinom, _betabinom_grad, _poisson_log,
    _poisson_log_grad, _poisson_mean, _poisson_mean_grad, _negbin_log,
    _negbin_log_grad, _negbin_mean, _negbin_mean_grad, _normal_id,
    _normal_id_grad, _bernoulli_logit,
    _bernoulli_logit_grad
using ReverseDiff: ReverseDiff, ForwardDiff, SpecialInstruction, TrackedReal,
    capture, deriv, increment_deriv!, istracked, pull_value!, record!, tape,
    track, unseed!, value, value!
using Distributions: Univariate, logpdf
import Distributions: loglikelihood

# A function of a few numbers (see `_one_step` in src/negbin.jl), with
# ForwardDiff.
struct _Step{F}
    f::F
end

_tracked(args::Tuple) = filter(x -> x isa TrackedReal, args)

# `args` with each tracked one replaced by the next of `duals`.
_replace(::Tuple{}, duals) = ()
function _replace(args::Tuple{TrackedReal, Vararg}, duals)
    return (first(duals), _replace(Base.tail(args), Base.tail(duals))...)
end
function _replace(args::Tuple, duals)
    return (first(args), _replace(Base.tail(args), duals)...)
end

# The value of `f(args...)` and its derivative by each tracked argument.
function _value_and_grads(f::F, args) where {F}
    vals = promote(map(value, _tracked(args))...)
    N = length(vals)
    T = typeof(ForwardDiff.Tag(f, eltype(vals)))
    duals = ntuple(
        i -> ForwardDiff.Dual{T}(
            vals[i], ntuple(j -> oftype(vals[i], i == j), Val(N))
        ), Val(N)
    )
    out = f(_replace(args, duals)...)
    grads = ntuple(i -> ForwardDiff.partials(T, out, i), Val(N))
    return ForwardDiff.value(T, out), grads
end

function _step(f::F, tracked...) where {F}
    # A constant can arrive as a `TrackedReal` that is on no tape, which
    # `capture` turns into its value.
    args = map(capture, tracked)
    isempty(_tracked(args)) && return f(args...)
    val, grads = _value_and_grads(f, args)
    tp = tape(args...)
    out = track(val, tp)
    record!(tp, SpecialInstruction, _Step(f), args, out, Ref(grads))
    return out
end

const _Numbers = Tuple{Vararg{Real}}
const _TrackedNumbers = Tuple{TrackedReal, Vararg{TrackedReal}}

for (X, Y) in (
        (TrackedReal, TrackedReal), (TrackedReal, Real), (Real, TrackedReal),
    )
    @eval function ReparameterisedDistributions._one_step(
            f::F, x::$X, y::$Y
        ) where {F}
        return _step(f, x, y)
    end
end
function ReparameterisedDistributions._one_step(
        f::F, vals::_TrackedNumbers
    ) where {F}
    return _step((v...) -> f(promote(v...)), vals...)
end
for (V, X) in (
        (_TrackedNumbers, TrackedReal), (_TrackedNumbers, Real),
        (_Numbers, TrackedReal),
    )
    @eval function ReparameterisedDistributions._one_step(
            f::F, vals::$V, x::$X
        ) where {F}
        g(v...) = f(promote(Base.front(v)...), last(v))
        return _step(g, vals..., x)
    end
end

function ReparameterisedDistributions._steps(
        f::F, ::Val{N}, args::_TrackedNumbers
    ) where {F, N}
    return ntuple(i -> _step((v...) -> f(promote(v...))[i], args...), Val(N))
end

@noinline function ReverseDiff.special_forward_exec!(
        step::SpecialInstruction{<:_Step}
    )
    foreach(pull_value!, _tracked(step.input))
    val, step.cache[] = _value_and_grads(step.func.f, step.input)
    value!(step.output, val)
    return nothing
end

@noinline function ReverseDiff.special_reverse_exec!(
        step::SpecialInstruction{<:_Step}
    )
    d = deriv(step.output)
    foreach(_tracked(step.input), step.cache[]) do x, g
        increment_deriv!(x, d * g)
    end
    unseed!(step.output)
    return nothing
end

# Tracked observations are differentiated too, so they cannot be captured.
function loglikelihood(
        d::Reparameterised{D, names, N, T, Univariate},
        x::AbstractArray{<:TrackedReal, M}
    ) where {D, names, N, T, M}
    return sum(xi -> logpdf(d, xi), x)
end

# The fused GLM kernels, whose `_grad` companions give the derivatives, so no
# `loggamma` or `digamma` is recorded. `@grad_from_chainrules` would not do: it
# keeps the derivatives from the recording when the tape is replayed.

# A kernel's value and its derivative by each argument, with `nothing` for
# observations that are data.
function _value_and_grads(::typeof(_poisson_log), y, eta)
    val, g = _poisson_log_grad(y, eta)
    return val, (nothing, g)
end
function _value_and_grads(::typeof(_poisson_mean), y, means)
    val, g = _poisson_mean_grad(y, means)
    return val, (nothing, g)
end
function _value_and_grads(::typeof(_bernoulli_logit), y, eta)
    val, g = _bernoulli_logit_grad(y, eta)
    return val, (nothing, g)
end
function _value_and_grads(::typeof(_negbin_log), y, eta, a)
    val, g, g_a = _negbin_log_grad(y, eta, a)
    return val, (nothing, g, g_a)
end
function _value_and_grads(::typeof(_negbin_mean), y, mean, a)
    val, g, g_a = _negbin_mean_grad(y, mean, a)
    return val, (nothing, g, g_a)
end
function _value_and_grads(::typeof(_betabinom), y, trials, p, c)
    val, g, g_c = _betabinom_grad(y, trials, p, c)
    return val, (nothing, nothing, g, g_c)
end
function _value_and_grads(::typeof(_normal_id), y, eta, sd)
    val, g, g_y, g_sd = _normal_id_grad(y, eta, sd)
    return val, (g_y, g, g_sd)
end

function _record_kernel(f, args...)
    val, grads = _value_and_grads(f, map(value, args)...)
    tp = tape(args...)
    out = track(val, tp)
    record!(tp, SpecialInstruction, f, args, out, Ref(grads))
    return out
end

_add_deriv!(x, d, ::Nothing) = nothing
function _add_deriv!(x, d, g)
    istracked(x) && increment_deriv!(x, d .* g)
    return nothing
end

const _TrackedVector = AbstractVector{<:TrackedReal}

for f in (:_poisson_log, :_poisson_mean, :_bernoulli_logit)
    @eval function ReparameterisedDistributions.$f(
            y::AbstractVector{<:Real}, eta::_TrackedVector
        )
        return _record_kernel($f, y, eta)
    end
end
for f in (:_negbin_log, :_negbin_mean, :_normal_id), (E, P) in (
            (:_TrackedVector, :Real), (:_TrackedVector, :TrackedReal),
            (:(AbstractVector{<:Real}), :TrackedReal),
        )
    @eval function ReparameterisedDistributions.$f(
            y::AbstractVector{<:Real}, eta::$E, par::$P
        )
        return _record_kernel($f, y, eta, par)
    end
end
# An overdispersion for each count.
for f in (:_negbin_log, :_negbin_mean), (E, A) in (
            (:_TrackedVector, :_TrackedVector),
            (:_TrackedVector, :(AbstractVector{<:Real})),
            (:(AbstractVector{<:Real}), :_TrackedVector),
        )
    @eval function ReparameterisedDistributions.$f(
            y::AbstractVector{<:Real}, x::$E, a::$A
        )
        return _record_kernel($f, y, x, a)
    end
end
for (P, C) in (
        (:_TrackedVector, :Real), (:_TrackedVector, :TrackedReal),
        (:(AbstractVector{<:Real}), :TrackedReal),
    )
    @eval function ReparameterisedDistributions._betabinom(
            y::AbstractVector{<:Real}, trials, p::$P, c::$C
        )
        return _record_kernel(_betabinom, y, trials, p, c)
    end
end

for f in (
        :_poisson_log, :_poisson_mean, :_bernoulli_logit, :_negbin_log,
        :_negbin_mean,
        :_betabinom, :_normal_id,
    )
    @eval @noinline function ReverseDiff.special_forward_exec!(
            step::SpecialInstruction{typeof($f)}
        )
        foreach(pull_value!, step.input)
        val, step.cache[] = _value_and_grads($f, map(value, step.input)...)
        value!(step.output, val)
        return nothing
    end
    @eval @noinline function ReverseDiff.special_reverse_exec!(
            step::SpecialInstruction{typeof($f)}
        )
        d = deriv(step.output)
        foreach((x, g) -> _add_deriv!(x, d, g), step.input, step.cache[])
        unseed!(step.output)
        return nothing
    end
end

end
