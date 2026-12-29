# Internal Documentation

Documentation for `ReparameterisedDistributions`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`ReparameterisedDistributions.ReparameterisedArray`](#ReparameterisedDistributions.ReparameterisedArray)

## Internal API

ReparameterisedDistributions.ReparameterisedArray

```julia
struct ReparameterisedArray{L, N, D, names, V<:Tuple} <: AbstractArray{L, N}
```

The laws that [`reparameterise`](/lib/public#ReparameterisedDistributions.reparameterise) returns when a parameter is an array: one per element, in the shape of that array.

It holds the parameters as they were given, so a number given once is known to be shared by all of the laws. `product_distribution` of it uses that where it is faster. A selection, such as `laws[seen]` or `laws[:, 2]`, keeps it too.

---

**Fields**
- `vals::Tuple`: The parameters, each a number or an array.

- `size::NTuple{N, Int64} where N`: The size of the arrays.
