# `_solve_moment_equation`'s Mooncake counterpart to the Enzyme rule in
# `ReparameterisedDistributionsEnzymeExt`: Mooncake also traces into the
# root-find, so `@zero_derivative` holds it out of AD while `solve_moment`
# supplies the real derivative via its implicit-function-theorem
# correction. `Any` in the closure position matches every family's own
# closure type.
#
# Hessians are not supported through this path, and worse than Enzyme's
# failure: `SecondOrder(AutoForwardDiff(), AutoMooncake())` over the
# Weibull numeric path aborts the whole process rather than raising a
# catchable exception, so it is deliberately not covered by an automated
# test. Use `AutoForwardDiff` for a Hessian that touches a numeric
# (Weibull) conversion.
module ReparameterisedDistributionsMooncakeExt

using ReparameterisedDistributions: _betabinom, _check_args, _check_laws,
    _constant, _solve_moment_equation, _valid, _poisson_log, _poisson_mean,
    _negbin_log, _negbin_mean,
    _negbin_loglik, _normal_id, _bernoulli_logit
using Mooncake: Mooncake

Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_solve_moment_equation), Any, Real, Real,
}

# The checks of the parameters only compare them, so they have no derivative.
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_valid), Type, Val, Tuple,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_check_args), Type, Val, Tuple,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{
    typeof(_check_laws), Type, Val, Int, Vararg,
}
Mooncake.@zero_derivative Mooncake.DefaultCtx Tuple{typeof(_constant), Real}

# The fused GLM kernels (src/glm.jl) and the NegativeBinomial log density
# (src/negbin.jl) take their ChainRules reverse rules (see
# ReparameterisedDistributionsChainRulesCoreExt), which read the derivatives
# off each kernel's `_grad` companion. Forward mode differentiates the kernel.
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_poisson_log), AbstractVector{<:Real}, Vector{Float64},
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_poisson_mean), AbstractVector{<:Real}, Vector{Float64},
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_poisson_mean), Real, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_poisson_mean), AbstractArray{<:Real}, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_bernoulli_logit), AbstractVector{<:Real}, Vector{Float64},
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_log), AbstractVector{<:Real}, Vector{Float64}, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_log), AbstractVector{<:Real}, Vector{Float64},
    Vector{Float64},
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_mean), AbstractVector{<:Real}, Vector{Float64}, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_mean), AbstractVector{<:Real}, Vector{Float64},
    Vector{Float64},
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_loglik), Real, Float64, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_negbin_loglik), AbstractArray{<:Real}, Float64, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_betabinom), Any, Any, Vector{Float64}, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_betabinom), Any, Any, Float64, Float64,
}
Mooncake.@from_rrule Mooncake.DefaultCtx Tuple{
    typeof(_normal_id), Vector{Float64}, Vector{Float64}, Float64,
}

end
