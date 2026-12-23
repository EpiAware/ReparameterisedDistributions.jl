@doc raw"""

Supertype for a distribution that stands in for a native family under a
different parameterisation.

A subtype stores the alternative parameters and reports them as its own. Its
variate form and value support are those of the family it wraps, so a wrapper
around a discrete family stays discrete.

# See also
- [`reparameterise`](@ref): the public constructor.
- [`Reparameterised`](@ref): the concrete wrapper.
"""
abstract type AbstractReparameterisedDistribution{
    F <: VariateForm,
    S <: ValueSupport,
} <: Distribution{F, S} end
