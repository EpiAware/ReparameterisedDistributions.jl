# [Mooncake extension](@id extension-mooncake)

`ReparameterisedDistributionsMooncakeExt` is loaded automatically when Mooncake is available alongside ReparameterisedDistributions.

## Scope

It adds a rule that keeps Mooncake out of the root-find behind a numeric conversion, such as `Weibull` by mean and standard deviation.
The package gives the derivative of the root itself, from the implicit function theorem.
Load Mooncake to get it.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsMooncakeExt)]
```
