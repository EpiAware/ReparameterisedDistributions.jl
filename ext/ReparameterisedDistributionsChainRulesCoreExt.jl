# Reverse rules for the fused GLM kernels (src/glm.jl) and the NegativeBinomial
# log density (src/negbin.jl). Each kernel has a
# `_grad` companion that returns the log-density and its derivatives in one
# pass, so a reverse pass reads the derivatives off it rather than
# differentiating `loggamma` and `digamma`. The observations of a count or
# binary family are data and get no tangent. Mooncake takes these rules through
# its own extension.
module ReparameterisedDistributionsChainRulesCoreExt

using ChainRulesCore: ChainRulesCore, NoTangent, unthunk
using ReparameterisedDistributions: _betabinom, _betabinom_grad,
    _poisson_log, _poisson_log_grad, _poisson_mean, _poisson_mean_grad,
    _negbin_log, _negbin_log_grad, _negbin_mean, _negbin_mean_grad,
    _negbin_loglik, _negbin_loglik_grad,
    _normal_id, _normal_id_grad, _bernoulli_logit, _bernoulli_logit_grad

function ChainRulesCore.rrule(
        ::typeof(_poisson_log), y::AbstractVector{<:Real},
        eta::AbstractVector{<:Real}
    )
    val, g = _poisson_log_grad(y, eta)
    pullback(dl) = (NoTangent(), NoTangent(), unthunk(dl) .* g)
    return val, pullback
end

function ChainRulesCore.rrule(
        ::typeof(_poisson_mean), y, mean::Union{Real, AbstractVector{<:Real}}
    )
    val, g = _poisson_mean_grad(y, mean)
    pullback(dl) = (NoTangent(), NoTangent(), unthunk(dl) .* g)
    return val, pullback
end

for (f, fg) in (
        (_negbin_log, _negbin_log_grad), (_negbin_mean, _negbin_mean_grad),
    )
    @eval function ChainRulesCore.rrule(
            ::typeof($f), y::AbstractVector{<:Real},
            x::AbstractVector{<:Real}, a::Union{Real, AbstractVector{<:Real}}
        )
        val, g, g_a = $fg(y, x, a)
        function pullback(dl)
            d = unthunk(dl)
            return NoTangent(), NoTangent(), d .* g, d .* g_a
        end
        return val, pullback
    end
end

function ChainRulesCore.rrule(
        ::typeof(_negbin_loglik), y::Union{Real, AbstractArray{<:Real}},
        mean::Real, a::Real
    )
    val, g, g_a = _negbin_loglik_grad(y, mean, a)
    function pullback(dl)
        d = unthunk(dl)
        return NoTangent(), NoTangent(), d * g, d * g_a
    end
    return val, pullback
end

function ChainRulesCore.rrule(
        ::typeof(_betabinom), y, trials,
        p::Union{Real, AbstractVector{<:Real}}, c::Real
    )
    val, g, g_c = _betabinom_grad(y, trials, p, c)
    function pullback(dl)
        d = unthunk(dl)
        return NoTangent(), NoTangent(), NoTangent(), d .* g, d * g_c
    end
    return val, pullback
end

function ChainRulesCore.rrule(
        ::typeof(_normal_id), y::AbstractVector{<:Real},
        eta::AbstractVector{<:Real}, sd::Real
    )
    val, g, g_y, g_sd = _normal_id_grad(y, eta, sd)
    function pullback(dl)
        d = unthunk(dl)
        return NoTangent(), d .* g_y, d .* g, d * g_sd
    end
    return val, pullback
end

function ChainRulesCore.rrule(
        ::typeof(_bernoulli_logit), y::AbstractVector{<:Real},
        eta::AbstractVector{<:Real}
    )
    val, g = _bernoulli_logit_grad(y, eta)
    pullback(dl) = (NoTangent(), NoTangent(), unthunk(dl) .* g)
    return val, pullback
end

end
