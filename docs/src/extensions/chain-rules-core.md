# [ChainRulesCore extension](@id extension-chain-rules-core)

`ReparameterisedDistributionsChainRulesCoreExt` is loaded automatically when ChainRulesCore is available alongside ReparameterisedDistributions.

## Scope

It adds a reverse rule for each `GLMDistribution` that has a fast log-density: Poisson and NegativeBinomial with the log link, Normal with the identity link and Bernoulli with the logit link.
It does the same for the log-density of `NegativeBinomial`, `Poisson` and `BetaBinomial` counts, arrays of them included.
Each rule gets the log-density and its derivatives in one pass.
Mooncake uses these rules through its own extension.
