# Enzyme traces into `_solve_moment_equation`'s root-find by dataflow, so
# this rule marks it `inactive` while `solve_moment` (`src/numeric.jl`)
# supplies the real derivative via an implicit-function-theorem
# correction; this rule must stay paired with that correction or the
# gradient goes silently wrong.
module ReparameterisedDistributionsEnzymeExt

using ReparameterisedDistributions: _at_invalid, _betabinom,
    _betabinom_grad, _check_laws,
    _solve_moment_equation,
    _constant, _Data, _linear_predictor, _poisson_log, _poisson_log_grad,
    _poisson_mean, _poisson_mean_grad, _negbin_log,
    _negbin_log_grad, _negbin_mean, _negbin_mean_grad, _negbin_loglik,
    _negbin_loglik_grad, _normal_id,
    _normal_id_grad, _bernoulli_logit, _bernoulli_logit_grad, _inverse,
    _overdispersion
using Enzyme: Enzyme, Active, Annotation, BatchDuplicated, Const, Duplicated
using Enzyme.EnzymeRules: EnzymeRules, AugmentedReturn, FwdConfigWidth,
    RevConfigWidth, needs_primal, needs_shadow, runtime_activity

EnzymeRules.inactive(::typeof(_solve_moment_equation), args...) = nothing
EnzymeRules.inactive(::typeof(_at_invalid), args...) = nothing
EnzymeRules.inactive(::typeof(_check_laws), args...) = nothing
EnzymeRules.inactive(::typeof(_constant), args...) = nothing

# The GLM linear predictor `eta = X * beta .+ intercept .+ offset`, with `X`
# wrapped as `_Data`. A sparse `X` is passed by reference, and Enzyme needs
# runtime activity to differentiate the call that copies it unless the call has
# a rule. These rules handle a constant `X` and an active one alike.

_data(x::_Data) = x.data

# What the reverse rules take: plain numbers, not those of ForwardDiff. A rule
# multiplies the adjoint by a derivative, which for ForwardDiff's numbers would
# lose the second derivatives, so there Enzyme differentiates the function
# itself. The linear predictor is linear in all but `X`, so only `X` is limited
# there. A forward rule has no such limit.
const _Number = Union{AbstractFloat, Integer}
const _Numbers = AbstractArray{<:_Number}

# The tangent of an argument, or `nothing` for a constant. With runtime
# activity, Enzyme also marks constant data by passing the data itself as its
# tangent, which must be neither read as one nor written to. Without it, data
# passed as its own tangent is a direction like any other.
function _tangent(config, val, dval)
    constant = runtime_activity(config) && !isbits(val) && val === dval
    return constant ? nothing : dval
end
_shadow(config, ::Const) = nothing
_shadow(config, x::Annotation) = _tangent(config, x.val, x.dval)

# The tangents of an argument as a tuple of `N`, one per batch lane.
_lanes(config, ::Const, ::Val{1}) = (nothing,)
_lanes(config, ::Const, ::Val{N}) where {N} = ntuple(_ -> nothing, Val(N))
_lanes(config, x, ::Val{1}) = (_shadow(config, x),)
function _lanes(config, x, ::Val{N}) where {N}
    return map(d -> _tangent(config, x.val, d), x.dval)
end

# The tangent of `eta` in one forward lane.
function _eta_tangent(X, beta, dX, dbeta, dintercept, doffset, n)
    deta = zeros(promote_type(eltype(_data(X)), eltype(beta)), n)
    dbeta === nothing || (deta .+= _data(X) * dbeta)
    dX === nothing || (deta .+= _data(dX) * beta)
    dintercept === nothing || (deta .+= dintercept)
    doffset === nothing || (deta .+= doffset)
    return deta
end

function EnzymeRules.forward(
        config::FwdConfigWidth{N}, ::Const{typeof(_linear_predictor)},
        ::Type, X::Annotation{<:_Data}, beta::Annotation,
        intercept::Annotation, offset::Annotation
    ) where {N}
    eta = _linear_predictor(X.val, beta.val, intercept.val, offset.val)
    needs_shadow(config) || return needs_primal(config) ? eta : nothing
    dX, dbeta, dintercept, doffset = map(
        x -> _lanes(config, x, Val(N)), (X, beta, intercept, offset)
    )
    # `ntuple`, because a `map` over four tuples is not inferred.
    lanes = ntuple(Val(N)) do k
        _eta_tangent(
            X.val, beta.val, dX[k], dbeta[k], dintercept[k], doffset[k],
            length(eta)
        )
    end
    shadow = N == 1 ? only(lanes) : lanes
    needs_primal(config) || return shadow
    return N == 1 ? Duplicated(eta, shadow) : BatchDuplicated(eta, shadow)
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_linear_predictor)},
        ::Type, X::Annotation{<:_Data{<:_Numbers}},
        beta::Annotation, intercept::Annotation, offset::Annotation
    )
    eta = _linear_predictor(X.val, beta.val, intercept.val, offset.val)
    deta = zero(eta)
    # The reverse pass needs `X` for the derivative of `beta` and the other way
    # round. They are copied because the caller may overwrite them before then,
    # and Enzyme's `overwritten` does not always report it.
    X_kept = _shadow(config, beta) === nothing ? nothing : copy(_data(X.val))
    beta_kept = _shadow(config, X) === nothing ? nothing : copy(beta.val)
    return AugmentedReturn(
        needs_primal(config) ? eta : nothing,
        needs_shadow(config) ? deta : nothing, (deta, X_kept, beta_kept)
    )
end

# Add `deta * beta'` into the shadow of an active `X`. Only a dense `X` can be
# active in reverse mode: a structured one, such as a sparse matrix, would need
# the outer product on its own stored entries.
function _add_outer!(dX::DenseMatrix, deta, beta)
    dX .+= deta * beta'
    return nothing
end
function _add_outer!(dX, deta, beta)
    throw(
        ArgumentError(
            "Enzyme reverse mode can differentiate a GLMDistribution with " *
                "respect to X only when X is a dense Matrix; got a " *
                "$(typeof(dX))"
        )
    )
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, ::Const{typeof(_linear_predictor)}, ::Type,
        tape, X::Annotation{<:_Data{<:_Numbers}},
        beta::Annotation, intercept::Annotation, offset::Annotation
    )
    deta, X_kept, beta_kept = tape
    dX, dbeta, doffset = map(x -> _shadow(config, x), (X, beta, offset))
    dbeta === nothing || (dbeta .+= X_kept' * deta)
    dX === nothing || _add_outer!(_data(dX), deta, beta_kept)
    doffset === nothing || (doffset .+= deta)
    d_intercept = _scalar(intercept, sum(deta), true)
    fill!(deta, 0)
    return (nothing, nothing, d_intercept, nothing)
end

# Reverse rules for the fused GLM kernels (src/glm.jl) and the NegativeBinomial
# log density of one count (src/negbin.jl). The augmented primal
# runs each kernel's `_grad` companion and keeps the derivatives on the tape;
# the reverse pass scales them by the incoming adjoint. A `Const` argument
# gets no derivative, and forward mode differentiates the kernel itself.

_primal(config, val) = needs_primal(config) ? val : nothing

# Add `d .* g` into a duplicated vector's shadow, if it has one (see `_shadow`).
function _accumulate!(config, x, d, g)
    dx = _shadow(config, x)
    dx === nothing || (dx .+= d .* g)
    return nothing
end

# The derivative returned for a scalar argument, in its own type.
_scalar(::Active{T}, d, g) where {T} = convert(T, d * g)
_scalar(::Annotation, d, g) = nothing

# The incoming adjoint: zero when the kernel's value is not differentiated.
_adjoint(dret::Active) = dret.val
_adjoint(::Type{<:Const}) = false

for (f, fg) in (
        (_poisson_log, _poisson_log_grad),
        (_bernoulli_logit, _bernoulli_logit_grad),
    )
    @eval function EnzymeRules.augmented_primal(
            config::RevConfigWidth{1}, ::Const{typeof($f)}, ::Type,
            y::Annotation{<:_Numbers}, eta::Annotation{<:_Numbers}
        )
        val, g = $fg(y.val, eta.val)
        return AugmentedReturn(_primal(config, val), nothing, g)
    end
    @eval function EnzymeRules.reverse(
            config::RevConfigWidth{1}, ::Const{typeof($f)}, dret, g,
            y::Annotation{<:_Numbers}, eta::Annotation{<:_Numbers}
        )
        _accumulate!(config, eta, _adjoint(dret), g)
        return (nothing, nothing)
    end
end

# Poisson counts, with a mean for each or one for all.
const _OneOrMore = Union{_Number, _Numbers}
function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_poisson_mean)}, ::Type,
        y::Annotation{<:_OneOrMore}, mean::Annotation{<:_OneOrMore}
    )
    val, g = _poisson_mean_grad(y.val, mean.val)
    return AugmentedReturn(_primal(config, val), nothing, g)
end
function EnzymeRules.reverse(
        config::RevConfigWidth{1}, ::Const{typeof(_poisson_mean)}, dret, g,
        y::Annotation{<:_OneOrMore}, mean::Annotation{<:_OneOrMore}
    )
    d = _adjoint(dret)
    mean isa Annotation{<:_Numbers} && _accumulate!(config, mean, d, g)
    return (_scalar(y, d, false), _scalar(mean, d, g))
end

# Two conversions that divide. Without a rule they are compiled into their
# caller and can run before the check on the parameters, which gives a `NaN`
# gradient at 0 or at an infinite value.
function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_inverse)}, ::Type,
        x::Annotation{<:_Number}
    )
    val = _inverse(x.val)
    return AugmentedReturn(_primal(config, val), nothing, -val^2)
end
function EnzymeRules.reverse(
        ::RevConfigWidth{1}, ::Const{typeof(_inverse)}, dret, g,
        x::Annotation{<:_Number}
    )
    return (_scalar(x, _adjoint(dret), g),)
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_overdispersion)}, ::Type,
        mean::Annotation{<:_Number}, var::Annotation{<:_Number}
    )
    a, by_var = _overdispersion(mean.val, var.val), inv(mean.val)^2
    grads = (-by_var - 2 * a / mean.val, by_var)
    return AugmentedReturn(_primal(config, a), nothing, grads)
end
function EnzymeRules.reverse(
        ::RevConfigWidth{1}, ::Const{typeof(_overdispersion)}, dret, grads,
        mean::Annotation{<:_Number}, var::Annotation{<:_Number}
    )
    d = _adjoint(dret)
    return (_scalar(mean, d, grads[1]), _scalar(var, d, grads[2]))
end

# Many counts, by their log means or their means, with one overdispersion or one
# each (src/counts.jl).
for (f, fg) in (
        (_negbin_log, _negbin_log_grad), (_negbin_mean, _negbin_mean_grad),
    )
    @eval function EnzymeRules.augmented_primal(
            config::RevConfigWidth{1}, ::Const{typeof($f)}, ::Type,
            y::Annotation{<:_Numbers}, x::Annotation{<:_Numbers},
            a::Annotation{<:_OneOrMore}
        )
        val, g, g_a = $fg(y.val, x.val, a.val)
        return AugmentedReturn(_primal(config, val), nothing, (g, g_a))
    end

    @eval function EnzymeRules.reverse(
            config::RevConfigWidth{1}, ::Const{typeof($f)}, dret, tape,
            y::Annotation{<:_Numbers}, x::Annotation{<:_Numbers},
            a::Annotation{<:_OneOrMore}
        )
        g, g_a = tape
        d = _adjoint(dret)
        _accumulate!(config, x, d, g)
        a isa Annotation{<:_Numbers} && _accumulate!(config, a, d, g_a)
        return (nothing, nothing, _scalar(a, d, g_a))
    end
end

# Successes out of trials, with a probability for each count or one for all
# (src/betabinom.jl).
function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_betabinom)}, ::Type,
        y::Annotation{<:_OneOrMore}, trials::Annotation{<:_OneOrMore},
        p::Annotation{<:_OneOrMore}, c::Annotation{<:_Number}
    )
    val, g, g_c = _betabinom_grad(y.val, trials.val, p.val, c.val)
    return AugmentedReturn(_primal(config, val), nothing, (g, g_c))
end
function EnzymeRules.reverse(
        config::RevConfigWidth{1}, ::Const{typeof(_betabinom)}, dret, tape,
        y::Annotation{<:_OneOrMore}, trials::Annotation{<:_OneOrMore},
        p::Annotation{<:_OneOrMore}, c::Annotation{<:_Number}
    )
    g, g_c = tape
    d = _adjoint(dret)
    p isa Annotation{<:_Numbers} && _accumulate!(config, p, d, g)
    return (
        _scalar(y, d, false), _scalar(trials, d, false), _scalar(p, d, g),
        _scalar(c, d, g_c),
    )
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_negbin_loglik)}, ::Type,
        y::Annotation{<:_Number}, mean::Annotation{<:_Number},
        a::Annotation{<:_Number}
    )
    val, g, g_a = _negbin_loglik_grad(y.val, mean.val, a.val)
    return AugmentedReturn(_primal(config, val), nothing, (g, g_a))
end

function EnzymeRules.reverse(
        ::RevConfigWidth{1}, ::Const{typeof(_negbin_loglik)}, dret, tape,
        y::Annotation{<:_Number}, mean::Annotation{<:_Number},
        a::Annotation{<:_Number}
    )
    g, g_a = tape
    d = _adjoint(dret)
    return (_scalar(y, d, zero(g)), _scalar(mean, d, g), _scalar(a, d, g_a))
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_normal_id)}, ::Type,
        y::Annotation{<:_Numbers}, eta::Annotation{<:_Numbers},
        sd::Annotation{<:_Number}
    )
    val, g, g_y, g_sd = _normal_id_grad(y.val, eta.val, sd.val)
    return AugmentedReturn(_primal(config, val), nothing, (g, g_y, g_sd))
end

function EnzymeRules.reverse(
        config::RevConfigWidth{1}, ::Const{typeof(_normal_id)}, dret, tape,
        y::Annotation{<:_Numbers}, eta::Annotation{<:_Numbers},
        sd::Annotation{<:_Number}
    )
    g, g_y, g_sd = tape
    d = _adjoint(dret)
    _accumulate!(config, eta, d, g)
    _accumulate!(config, y, d, g_y)
    return (nothing, nothing, _scalar(sd, d, g_sd))
end

end
