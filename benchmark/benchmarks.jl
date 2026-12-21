# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Benchmark suite definition. Build a BenchmarkTools `BenchmarkGroup` named
# `SUITE`; the managed `run.jl` / `compare.jl` consume it.
#
# `"Evaluation"` times each registered parameterisation, and `"AD gradients"`
# times the gradient of each `ADFixtures` scenario on each backend.

using BenchmarkTools
using ReparameterisedDistributions
using Distributions
# Loads the solver extension that the Weibull conversion needs.
using Roots: Roots

const SUITE = BenchmarkGroup()

include("src/evaluation.jl")
include("src/ad_gradients.jl")
