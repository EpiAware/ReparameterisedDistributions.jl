# [Mooncake extension](@id extension-mooncake)

`ReparameterisedDistributionsMooncakeExt` is loaded automatically when Mooncake is available alongside ReparameterisedDistributions.

## Scope

It adds a rule that keeps Mooncake out of the root-find behind a numeric conversion, such as `Weibull` by mean and standard deviation.
The package gives the derivative of the root itself, from the implicit function theorem.
Load Mooncake to get it.

It also takes the reverse rules for one `NegativeBinomial` count, and for the fast log-densities of a `GLMDistribution`, from the ChainRulesCore extension.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsMooncakeExt)]
```
