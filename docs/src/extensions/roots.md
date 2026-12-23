# [Roots extension](@id extension-roots)

`ReparameterisedDistributionsRootsExt` is loaded automatically when Roots is available alongside ReparameterisedDistributions.

## Scope

It adds the root-find for conversions that have no closed form, when a family you register calls `solve_moment`.
No family in this package needs it.
Without it, the conversion raises an error that asks for Roots.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsRootsExt)]
```
