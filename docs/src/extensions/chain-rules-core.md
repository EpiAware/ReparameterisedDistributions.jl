# [ChainRulesCore extension](@id extension-chain-rules-core)

`ReparameterisedDistributionsChainRulesCoreExt` is loaded automatically when ChainRulesCore is available alongside ReparameterisedDistributions.

## Scope

It adds a reverse rule for each `GLMDistribution` that has a fast log-density: Poisson and NegativeBinomial with the log link, Normal with the identity link and Bernoulli with the logit link.
It does the same for the log-density of one `NegativeBinomial` count, of an array of counts that share one overdispersion, and of `BetaBinomial` counts.
Each rule gets the log-density and its derivatives in one pass.
Mooncake uses these rules through its own extension.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsChainRulesCoreExt)]
```
