# Enzyme traces into `_solve_moment_equation`'s root-find by dataflow, so
# this rule marks it `inactive` while `solve_moment` (`src/numeric.jl`)
# supplies the real derivative via an implicit-function-theorem
# correction; this rule must stay paired with that correction or the
# gradient goes silently wrong.
#
# Hessians are not supported through this path under Enzyme; use
# ForwardDiff for a Hessian that touches a numeric (Weibull) conversion.
module ReparameterisedDistributionsEnzymeExt

using ReparameterisedDistributions: _Data, _linear_predictor,
    _solve_moment_equation
using Enzyme: Enzyme, Active, Annotation, BatchDuplicated, Const, Duplicated
using Enzyme.EnzymeRules: EnzymeRules, AugmentedReturn, FwdConfigWidth,
    RevConfigWidth, needs_primal, needs_shadow

EnzymeRules.inactive(::typeof(_solve_moment_equation), args...) = nothing

# The GLM linear predictor `eta = X * beta .+ intercept .+ offset`, with `X`
# wrapped as `_Data`. A sparse `X` is passed by reference, and Enzyme needs
# runtime activity to differentiate the call that copies it unless the call has
# a rule. These rules handle a constant `X` and an active one alike.

_data(x::_Data) = x.data

# The tangent of an argument, or `nothing` for a constant. With runtime
# activity, Enzyme also marks constant data by passing the data itself as its
# tangent, which must be neither read as one nor written to.
_tangent(val, dval) = !isbits(val) && val === dval ? nothing : dval
_shadow(::Const) = nothing
_shadow(x::Annotation) = _tangent(x.val, x.dval)

# The tangents of an argument as a tuple of `N`, one per batch lane.
_lanes(::Const, ::Val{1}) = (nothing,)
_lanes(::Const, ::Val{N}) where {N} = ntuple(_ -> nothing, Val(N))
_lanes(x, ::Val{1}) = (_shadow(x),)
_lanes(x, ::Val{N}) where {N} = map(d -> _tangent(x.val, d), x.dval)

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
    lanes = map(
        _lanes(X, Val(N)), _lanes(beta, Val(N)), _lanes(intercept, Val(N)),
        _lanes(offset, Val(N))
    ) do dX, dbeta, dintercept, doffset
        _eta_tangent(
            X.val, beta.val, dX, dbeta, dintercept, doffset, length(eta)
        )
    end
    shadow = N == 1 ? only(lanes) : lanes
    needs_primal(config) || return shadow
    return N == 1 ? Duplicated(eta, shadow) : BatchDuplicated(eta, shadow)
end

function EnzymeRules.augmented_primal(
        config::RevConfigWidth{1}, ::Const{typeof(_linear_predictor)},
        ::Type, X::Annotation{<:_Data}, beta::Annotation,
        intercept::Annotation, offset::Annotation
    )
    eta = _linear_predictor(X.val, beta.val, intercept.val, offset.val)
    deta = zero(eta)
    # The reverse pass needs `X` for the derivative of `beta` and the other way
    # round. They are copied because the caller may overwrite them before then,
    # and Enzyme's `overwritten` does not always report it.
    X_kept = _shadow(beta) === nothing ? nothing : copy(_data(X.val))
    beta_kept = _shadow(X) === nothing ? nothing : copy(beta.val)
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
        ::RevConfigWidth{1}, ::Const{typeof(_linear_predictor)}, ::Type,
        tape, X::Annotation{<:_Data}, beta::Annotation,
        intercept::Annotation, offset::Annotation
    )
    deta, X_kept, beta_kept = tape
    dX, dbeta, doffset = _shadow(X), _shadow(beta), _shadow(offset)
    dbeta === nothing || (dbeta .+= X_kept' * deta)
    dX === nothing || _add_outer!(_data(dX), deta, beta_kept)
    doffset === nothing || (doffset .+= deta)
    d_intercept = intercept isa Active ? sum(deta) : nothing
    fill!(deta, 0)
    return (nothing, nothing, d_intercept, nothing)
end

end
