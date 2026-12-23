# [ReverseDiff extension](@id extension-reverse-diff)

`ReparameterisedDistributionsReverseDiffExt` is loaded automatically when ReverseDiff is available alongside ReparameterisedDistributions.

## Scope

It records each log-density and cdf as one step on the ReverseDiff tape.
The step runs again each time the tape is replayed, so a compiled tape gives the right value and gradient at a point other than the one it was recorded at.
It also makes ReverseDiff faster.

## Public API

The extension's docstrings render here.

```@autodocs
Modules = [Base.get_extension(ReparameterisedDistributions, :ReparameterisedDistributionsReverseDiffExt)]
```
