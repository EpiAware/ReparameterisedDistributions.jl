# Enzyme traces into `_solve_moment_equation`'s root-find by dataflow, so
# this rule marks it `inactive` while `solve_moment` (`src/numeric.jl`)
# supplies the real derivative via an implicit-function-theorem
# correction; this rule must stay paired with that correction or the
# gradient goes silently wrong.
#
# Hessians are not supported through this path under Enzyme; use
# ForwardDiff for a Hessian that touches a numeric (Weibull) conversion.
module ReparameterisedDistributionsEnzymeExt

using ReparameterisedDistributions: _solve_moment_equation, _Data,
    _poisson_log,
    _poisson_log_grad, _negbin_log, _negbin_log_grad, _normal_id,
    _normal_id_grad, _bernoulli_logit, _bernoulli_logit_grad
using Enzyme: Enzyme, Active, Annotation, Const
using Enzyme.EnzymeRules: EnzymeRules, AugmentedReturn, RevConfigWidth,
    needs_primal

EnzymeRules.inactive(::typeof(_solve_moment_equation), args...) = nothing

# A GLM's covariates are data: never differentiated.
EnzymeRules.inactive_type(::Type{<:_Data}) = true

# Reverse rules for the fused GLM kernels (src/glm.jl). The augmented primal
# runs each kernel's `_grad` companion and keeps the derivatives on the tape;
# the reverse pass scales them by the incoming adjoint. A `Const` argument
# gets no derivative, and forward mode differentiates the kernel itself.

_primal(config, val) = needs_primal(config) ? val : nothing

# Add `d .* g` into a duplicated vector's shadow.
_accumulate!(::Const, d, g) = nothing
_accumulate!(x, d, g) = (x.dval .+= d .* g; nothing)

# The derivative returned for a scalar argument.
_scalar(::Active, d, g) = d * g
_scalar(::Annotation, d, g) = nothing

_adjoint(dret::Active) = dret.val
_adjoint(::Type{<:Const}) = nothing

for (f, fg) in (
        (_poisson_log, _poisson_log_grad),
        (_bernoulli_logit, _bernoulli_logit_grad),
    )
    @eval function EnzymeRules.augmented_primal(
            config::RevConfigWidth{1}, ::Const{typeof($f)}, ::Type,
            y::Annotation, eta::Annotation
        )
        val, g = $fg(y.val, eta.val)
        return AugmentedReturn(_primal(config, val), nothing, g)
    end
    @eval function EnzymeRules.reverse(
            ::RevConfigWidth{1}, ::Const{typeof($f)}, dret, g,
            y::Annotation, eta::Annotation
        )
        d = _adjoint(dret)
        d === nothing || _accumulate!(eta, d, g)
        return (nothing, nothing)
    end
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_negbin_log)}, ::Type,
        y::Annotation, eta::Annotation, phi::Annotation
    )
    val, g, g_phi = _negbin_log_grad(y.val, eta.val, phi.val)
    return AugmentedReturn(_primal(config, val), nothing, (g, g_phi))
end

function EnzymeRules.reverse(
        ::RevConfigWidth{1}, ::Const{typeof(_negbin_log)}, dret, tape,
        y::Annotation, eta::Annotation, phi::Annotation
    )
    g, g_phi = tape
    d = _adjoint(dret)
    d === nothing && return (nothing, nothing, nothing)
    _accumulate!(eta, d, g)
    return (nothing, nothing, _scalar(phi, d, g_phi))
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_normal_id)}, ::Type,
        y::Annotation, eta::Annotation, sd::Annotation
    )
    val, g, g_y, g_sd = _normal_id_grad(y.val, eta.val, sd.val)
    return AugmentedReturn(_primal(config, val), nothing, (g, g_y, g_sd))
end

function EnzymeRules.reverse(
        ::RevConfigWidth{1}, ::Const{typeof(_normal_id)}, dret, tape,
        y::Annotation, eta::Annotation, sd::Annotation
    )
    g, g_y, g_sd = tape
    d = _adjoint(dret)
    d === nothing && return (nothing, nothing, nothing)
    _accumulate!(eta, d, g)
    _accumulate!(y, d, g_y)
    return (nothing, nothing, _scalar(sd, d, g_sd))
end

end
