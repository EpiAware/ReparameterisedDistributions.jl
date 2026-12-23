# Two ways to keep a function as one step on the tape. Each time the tape is
# replayed ReverseDiff runs the step again, so branches that depend on the
# parameters are taken afresh.
module ReparameterisedDistributionsReverseDiffExt

using ReparameterisedDistributions: ReparameterisedDistributions, _poisson_log,
    _poisson_log_grad, _negbin_log, _negbin_log_grad, _normal_id,
    _normal_id_grad, _bernoulli_logit, _bernoulli_logit_grad
using ReverseDiff: ReverseDiff, ForwardOptimize, SpecialInstruction,
    TrackedReal, deriv, increment_deriv!, istracked, pull_value!, record!, tape,
    track, unseed!, value, value!

# A function of two parameters (see `_one_step` in src/negbin.jl), with
# ForwardDiff.
function ReparameterisedDistributions._one_step(
        f::F, x::TrackedReal, y::TrackedReal
    ) where {F}
    return ForwardOptimize(f)(x, y)
end
function ReparameterisedDistributions._one_step(
        f::F, x::TrackedReal, y::Real
    ) where {F}
    return ForwardOptimize(f)(x, y)
end
function ReparameterisedDistributions._one_step(
        f::F, x::Real, y::TrackedReal
    ) where {F}
    return ForwardOptimize(f)(x, y)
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
function _value_and_grads(::typeof(_bernoulli_logit), y, eta)
    val, g = _bernoulli_logit_grad(y, eta)
    return val, (nothing, g)
end
function _value_and_grads(::typeof(_negbin_log), y, eta, a)
    val, g, g_a = _negbin_log_grad(y, eta, a)
    return val, (nothing, g, g_a)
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

for f in (:_poisson_log, :_bernoulli_logit)
    @eval function ReparameterisedDistributions.$f(
            y::AbstractVector{<:Real}, eta::_TrackedVector
        )
        return _record_kernel($f, y, eta)
    end
end
for f in (:_negbin_log, :_normal_id), (E, P) in (
            (:_TrackedVector, :Real), (:_TrackedVector, :TrackedReal),
            (:(AbstractVector{<:Real}), :TrackedReal),
        )
    @eval function ReparameterisedDistributions.$f(
            y::AbstractVector{<:Real}, eta::$E, par::$P
        )
        return _record_kernel($f, y, eta, par)
    end
end

for f in (:_poisson_log, :_bernoulli_logit, :_negbin_log, :_normal_id)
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
