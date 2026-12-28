# [ConvolvedDistributions extension](@id extension-convolved-distributions)

`ReparameterisedDistributionsConvolvedDistributionsExt` is loaded automatically when ConvolvedDistributions is available alongside ReparameterisedDistributions.

## Scope

A sum, difference, product or ratio of delays has a closed form for some families.
The extension lets a reparameterised law use the closed form of its family, so this is as fast and as exact as with the native `Gamma`:

```julia
using ReparameterisedDistributions, ConvolvedDistributions, Distributions

delay = reparameterise(Gamma; mean = 5.0, sd = 2.0)
cdf(convolved(delay, Uniform(0.0, 1.0)), 4.0)
```

The sum still holds the law by its own parameters.
A `NegativeBinomial` is computed by its own density, which holds next to a Poisson, where the native parameters do not.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsConvolvedDistributionsExt)]
```
