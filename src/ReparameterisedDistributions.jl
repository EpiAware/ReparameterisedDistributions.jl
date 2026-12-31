@doc raw"""
    ReparameterisedDistributions

Parameter-convention switches for Distributions.jl: wrap a distribution so that
it is parameterised by the quantities a modeller reasons about — its moments —
rather than by its native parameters.

Distributions.jl parameterises each family by its native parameters: a `Gamma`
by shape and scale, a `LogNormal` by the mean and standard deviation of its
logarithm. A delay distribution, though, is elicited as a mean and a standard
deviation, and a prior belongs on the mean. Independent priors on shape and
scale do not give a chosen prior on the mean.

[`reparameterise`](@ref) returns a `Distribution` whose parameters are the
moments. It can be used on the right of a `~` in a probabilistic model, and it
is differentiable, so the moments can be sampled. [`native`](@ref) gives the
native distribution, and through it the native parameters. [`rescale`](@ref)
scales one parameter and holds the others fixed.

# Examples
```jldoctest
julia> using ReparameterisedDistributions, Distributions

julia> d = reparameterise(LogNormal; mean = 8.0, sd = 2.0);

julia> (params(d), round(mean(d); digits = 4), round(std(d); digits = 4))
((8.0, 2.0), 8.0, 2.0)
```
"""
module ReparameterisedDistributions

using Random: AbstractRNG
using PrecompileTools: @compile_workload, @setup_workload
# Docstring-template machinery used by src/docstrings.jl (imports are
# centralised here per the kit's import-centralisation gate).
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS, TYPEDEF,
    TYPEDFIELDS, TYPEDSIGNATURES
# The Weibull numeric conversion's own mathematics (src/families.jl):
# already in this package's dependency closure through Distributions, so
# this costs no new install and no new transitive package.
using SpecialFunctions: digamma, expintx, loggamma

# AD-safe density/CDF hooks and rebuilding a law from its numbers (which also
# ensures EpiAwareADTools' Enzyme extension is loaded alongside this package).
import EpiAwareADTools: map_params, truncated_ad_safe
using EpiAwareADTools: cdf_ad_safe, logcdf_ad_safe, ccdf_ad_safe,
    logccdf_ad_safe, pdf_ad_safe, primal

# Functions we extend for the wrapper.
import Distributions: params, insupport, pdf, logpdf, cdf, logcdf, ccdf,
    logccdf, quantile, mean, var, sampler, mode, modes,
    skewness, kurtosis, entropy, mgf, cf, loglikelihood, logdiffcdf, truncated
# Types and constructors we use without extending.
using Distributions: Distributions, Distribution, Bernoulli, Beta,
    BetaBinomial, Binomial, ContinuousUnivariateDistribution, Exponential,
    Gamma, InverseGaussian, LogNormal, Multivariate, NegativeBinomial, Normal,
    Poisson, SkewNormal, Truncated, Univariate, VariateForm, ValueSupport,
    Weibull
# The multivariate interface `GLMDistribution` implements, as Distributions.jl
# documents for a new multivariate distribution.
import Distributions: _logpdf, _rand!
# The links and stable log-sum terms of the GLM kernels (src/glm.jl).
using LogExpFunctions: log1mexp, log1pexp, logaddexp, logistic, logit,
    logsubexp
# The root-find of the conversions with no formula (src/numeric.jl).
using Roots: A42, ZeroProblem, solve

# Register the standard EpiAware docstring conventions before any docstrings
# are defined (see src/docstrings.jl).
include("docstrings.jl")

# The verbs a caller types directly — `reparameterise`, `rescale` and the
# `native` accessor — are exported. The family-registration hooks
# (`to_native` and its guard `valid_moments`), the wrapper type and its
# supertype, are public but not exported (see public.jl), following the
# ecosystem convention that verbs are exported and everything else is
# public.
export reparameterise, rescale, native

# The abstract supertype, then the concrete wrapper and its front door, then
# the numeric fallback the front door dispatches to when no closed form is
# registered, then the per-family conversions themselves (closed-form and
# numeric alike).
include("interface.jl")
include("Reparameterised.jl")
include("numeric.jl")
include("families.jl")
# The NegativeBinomial density in its own parameters, accurate near a Poisson.
include("negbin.jl")
# Generalised linear model likelihoods over an observation vector.
include("glm.jl")
# Many counts with a mean each and one overdispersion.
include("counts.jl")
# Successes out of a number of trials, more spread than a Binomial.
include("betabinom.jl")
# The interface test suite's stub; its implementation is a package extension
# on Test, so a test suite reaches it with `using Test`.
include("testing.jl")

@static if VERSION >= v"1.11"
    include("public.jl")
end

# Compile the common calls ahead, so the first ones in a session are quick.
include("precompile.jl")

end # module ReparameterisedDistributions
