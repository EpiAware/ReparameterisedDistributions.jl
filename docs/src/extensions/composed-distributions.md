# [ComposedDistributions extension](@id extension-composed-distributions)

`ReparameterisedDistributionsComposedDistributionsExt` is loaded automatically when ComposedDistributions is available alongside ReparameterisedDistributions.

## Scope

It lets a composed tree use a reparameterised law under its own parameter names.
A prior then goes on the mean and the standard deviation of a step, and the fitted values are read back under the same names.
The names, values and ranges appear in `composed_to_table`, and two steps can share a law's parameters.

```julia
using ReparameterisedDistributions, ComposedDistributions, Distributions

delay = reparameterise(Gamma; mean = 5.0, sd = 2.0)
tree = sequential(
    :onset_admit => uncertain(
        delay; mean = LogNormal(1.6, 0.2), sd = LogNormal(0.7, 0.2)
    ),
    :admit_death => LogNormal(1.5, 0.4)
)
composed_to_table(tree)
```

`compose` cannot rebuild a tree from the table of one with a reparameterised law, because the table does not list the law's family.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsComposedDistributionsExt)]
```
