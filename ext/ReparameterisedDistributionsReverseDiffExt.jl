# ReverseDiff takes the ChainRules reverse rules for the fused GLM kernels
# (see ReparameterisedDistributionsChainRulesCoreExt) instead of recording
# each `loggamma` and `digamma` on the tape. One method per combination of
# tracked arguments; an untracked call keeps the plain kernel.
module ReparameterisedDistributionsReverseDiffExt

using ReverseDiff: ReverseDiff, TrackedArray, TrackedReal
using ChainRulesCore: ChainRulesCore
using ReparameterisedDistributions: _poisson_log, _negbin_log, _normal_id,
    _bernoulli_logit

ReverseDiff.@grad_from_chainrules _poisson_log(
    y::AbstractVector{<:Real}, eta::TrackedArray
)
ReverseDiff.@grad_from_chainrules _bernoulli_logit(
    y::AbstractVector{<:Real}, eta::TrackedArray
)

ReverseDiff.@grad_from_chainrules _negbin_log(
    y::AbstractVector{<:Real}, eta::TrackedArray, phi::Real
)
ReverseDiff.@grad_from_chainrules _negbin_log(
    y::AbstractVector{<:Real}, eta::TrackedArray, phi::TrackedReal
)
ReverseDiff.@grad_from_chainrules _negbin_log(
    y::AbstractVector{<:Real}, eta::AbstractVector{<:Real},
    phi::TrackedReal
)

ReverseDiff.@grad_from_chainrules _normal_id(
    y::AbstractVector{<:Real}, eta::TrackedArray, sd::Real
)
ReverseDiff.@grad_from_chainrules _normal_id(
    y::AbstractVector{<:Real}, eta::TrackedArray, sd::TrackedReal
)
ReverseDiff.@grad_from_chainrules _normal_id(
    y::AbstractVector{<:Real}, eta::AbstractVector{<:Real},
    sd::TrackedReal
)

end
