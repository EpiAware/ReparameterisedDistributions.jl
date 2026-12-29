# [Mooncake extension](@id extension-mooncake)

`ReparameterisedDistributionsMooncakeExt` is loaded automatically when Mooncake is available alongside ReparameterisedDistributions.

## Scope

It adds a rule that keeps Mooncake out of the root-find behind a family that calls `solve_moment`.
The package gives the derivative of the root itself, from the implicit function theorem.
Load Mooncake to get it.

It also takes the reverse rules for `NegativeBinomial`, `Poisson` and `BetaBinomial` counts, arrays of them included, and for the fast log-densities of a `GLMDistribution`, from the ChainRulesCore extension.
