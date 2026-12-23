# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Benchmark suite definition. Build a BenchmarkTools `BenchmarkGroup` named
# `SUITE`; the managed `run.jl` / `compare.jl` consume it. Keep the AD gradients
# under `"AD gradients"`, because `compare.jl` folds that group into a matrix.

using BenchmarkTools
using ReparameterisedDistributions
using Distributions
# Loads the solver extension that the Weibull conversion needs.
using Roots: Roots

const SUITE = BenchmarkGroup()

# The suite is also run against older versions, for the history and to compare a
# pull request with its base. Those may lack something it times, which gives
# `other`. On the current version an error stops the run.
function allow_missing(f, name, other)
    return try
        f()
    catch err
        pkgversion(ReparameterisedDistributions) < v"0.4.0" || rethrow()
        @warn "Skipping $name" err
        other
    end
end

include("src/evaluation.jl")
include("src/ad_gradients.jl")
