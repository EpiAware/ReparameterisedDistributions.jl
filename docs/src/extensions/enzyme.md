# [Enzyme extension](@id extension-enzyme)

`ReparameterisedDistributionsEnzymeExt` is loaded automatically when Enzyme is available alongside ReparameterisedDistributions.

## Scope

It adds a rule that keeps Enzyme out of the root-find behind a family that calls `solve_moment`.
The package gives the derivative of the root itself, from the implicit function theorem.
Load Enzyme to get it.

It also adds rules for `NegativeBinomial`, `Poisson` and `BetaBinomial` counts, arrays of them included, and for the linear predictor and the fast log-densities of a `GLMDistribution`, so Enzyme differentiates them without runtime activity.
