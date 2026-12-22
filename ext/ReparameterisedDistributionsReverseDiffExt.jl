# Records a function of a few numbers as one step on the tape (see `_one_step`
# in src/negbin.jl). ReverseDiff runs it again, with ForwardDiff, each time the
# tape is replayed, so branches that depend on the parameters are taken afresh.
module ReparameterisedDistributionsReverseDiffExt

using ReparameterisedDistributions: ReparameterisedDistributions,
    Reparameterised
using ReverseDiff: ReverseDiff, ForwardDiff, SpecialInstruction, TrackedReal,
    capture, deriv, increment_deriv!, pull_value!, record!, tape, track,
    unseed!, value, value!
using Distributions: Univariate, logpdf
import Distributions: loglikelihood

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
        return _step((v...) -> f(promote(Base.front(v)...), last(v)), vals..., x)
    end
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

end
