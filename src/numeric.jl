# Families with no exact formula. They register `valid_moments` and `to_native`
# like any other, and call `solve_moment` in `to_native` to solve their moment
# equation. `valid_moments` must also exclude moments the solver cannot reach.
#
# The root-find itself comes from a package extension
# (`_solve_moment_equation` below), so this package ships no solver.

# --- Stripping AD wrapper types for the solve itself ------------------------
#
# The solve runs on plain numbers, because a solver's convergence checks can
# fail on a `Dual` and use up the iterations. This loses nothing: the correction
# in `solve_moment` gives the exact derivative whatever the solver returned.

@doc raw"""

Solve a family's moment equation for a scalar `s`, with an exact derivative.

Call this inside a [`to_native`](@ref) method, with three functions of your own.

- `residual(s, vals)` is the moment equation, zero at the solution.
- `deriv(s, vals)` is its derivative with respect to `s`.
- `bracket(pvals) -> (lo, hi)` is a sign-changing interval for `residual`,
  evaluated on `vals` stripped to its primal type.

The root-find runs on plain numbers. Two steps of `s - residual / deriv` then
leave the value unchanged and give the derivative from the implicit function
theorem. One step is enough for a gradient, and a Hessian needs both.

# Arguments
- the native family being converted to.
- `Val(names)`: the alternative parameter names.
- `residual`, `deriv`, `bracket`: the family's own moment equation.
- `vals`: the alternative parameter values, in `names` order.

# Examples
The `to_native` method that calls this must be registered under the
parameter names sorted alphabetically, as `reparameterise` canonicalises
its keywords that way before dispatching.

`solve_moment` is public but not exported, so import it by name.

```jldoctest
julia> using ReparameterisedDistributions, Distributions, Roots

julia> using ReparameterisedDistributions: solve_moment

julia> s = solve_moment(
           Gamma, Val((:shape,)), (s, vals) -> exp(s) - vals[1],
           (s, vals) -> exp(s), pvals -> (-10.0, 10.0), (2.0,)
       );

julia> isapprox(s, log(2.0))
true
```

# See also
- [`to_native`](@ref): the conversion a numeric family calls this from.
"""
function solve_moment(
        ::Type{D}, ::Val{names}, residual::R, deriv::G,
        bracket::B, vals
    ) where {D, names, R, G, B}
    # One step for ReverseDiff (see negbin.jl), because a compiled tape would
    # otherwise keep the root of the point it was recorded at.
    return _one_step(vals) do v
        _solve_moment(D, Val(names), residual, deriv, bracket, v)
    end
end

function _solve_moment(
        ::Type{D}, ::Val{names}, residual::R, deriv::G,
        bracket::B, vals
    ) where {D, names, R, G, B}
    pvals = map(primal, vals)
    lo, hi = bracket(pvals)
    f = s -> residual(s, pvals)
    _check_bracket(D, Val(names), vals, f(lo), f(hi))
    # The Enzyme and Mooncake extensions treat this call as constant, so
    # `_differentiable_root` must follow it. Without that they would silently
    # return a wrong gradient.
    s = _solve_moment_equation(f, lo, hi)
    return _differentiable_root(D, Val(names), residual, deriv, s, vals)
end

# The root `s`, found on plain numbers, with its derivatives by `vals`.
function _differentiable_root(
        ::Type{D}, ::Val{names}, residual::R, deriv::G, s, vals
    ) where {D, names, R, G}
    for _ in 1:2
        s = s - residual(s, vals) / deriv(s, vals)
    end
    _check_solved(D, Val(names), residual, s, vals)
    return s
end

# --- The solver seam ---------------------------------------------------------
#
# The package extension on Roots adds a more specific method (`lo::Real,
# hi::Real`), which then replaces this one.
function _solve_moment_equation(f, lo, hi)
    throw(
        ArgumentError(
            "this parameterisation is converted by a scalar root-find, " *
                "and no solver backend is loaded; add Roots.jl to your " *
                "project and `using Roots` to load " *
                "ReparameterisedDistributionsRootsExt, which supplies it"
        )
    )
end

# --- The three ways a numeric conversion fails cleanly -----------------------
#
# (a), moments outside a family's numerically solvable window, is handled by
# `valid_moments` reporting `false` before the solve runs — the same
# guard-first contract as an analytical family. (b) and (c) are below.

# (b) The moment equation does not change sign over the registered bracket:
# throw before the solver runs, so the message names the family and the
# working type rather than surfacing Roots' generic bracketing complaint.
function _check_bracket(
        ::Type{D}, ::Val{names}, vals, flo,
        fhi
    ) where {D, names}
    (isfinite(flo) && isfinite(fhi) && flo * fhi < 0) && return nothing
    throw(
        DomainError(
            vals,
            "the moment equation for $(D) by $(collect(names)) does not " *
                "change sign over the registered bracket, so these moments " *
                "are outside the numerically solvable region for " *
                "$(eltype(vals))"
        )
    )
end

# (c) The solve ran, but the corrected root misses tolerance: throw rather
# than return a distribution whose moments differ from what was asked for.
_moment_atol(::Type{T}) where {T} = sqrt(eps(T))

function _check_solved(
        ::Type{D}, ::Val{names}, residual::R, s,
        vals
    ) where {D, names, R}
    r = residual(s, vals)
    abs(r) <= _moment_atol(float(typeof(r))) && return nothing
    throw(
        DomainError(
            vals,
            "the numeric conversion of $(D) by $(collect(names)) did not " *
                "converge: residual $(r) at solved value $(s), " *
                "tolerance $(_moment_atol(float(typeof(r))))"
        )
    )
end
