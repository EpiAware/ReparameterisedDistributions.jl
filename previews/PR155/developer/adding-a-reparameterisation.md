# Adding a reparameterisation

A parameterisation is registered by two methods. There is no registry to append to, no trait to opt into and no macro to call.

```julia
using ReparameterisedDistributions, Distributions
```

## The two hooks

|                                                                      Hook |                         Signature |        Returns |                               Runs |
| -------------------------------------------------------------------------:| ---------------------------------:| --------------:| ----------------------------------:|
| [`valid_moments`](/lib/public#ReparameterisedDistributions.valid_moments) | `(::Type{D}, ::Val{names}, vals)` |         `Bool` |          first, at every call site |
|         [`to_native`](/lib/public#ReparameterisedDistributions.to_native) | `(::Type{D}, ::Val{names}, vals)` | a concrete `D` | only once the predicate has passed |

Both are public, not exported, and both take the same three arguments. A third public hook, [`parameter_support`](/lib/public#ReparameterisedDistributions.parameter_support), gives each parameter's `(lo, hi)` interval for fitting packages, and needs a method only when a parameter is not positive.

The first, `D`, is the distribution type being converted to, any subtype of `Distributions.Distribution` defined in this package, in Distributions.jl, or in your own. The second, `names`, is the tuple of alternative parameter names, carried as a `Val` so the pair is resolved at compile time rather than by comparing symbols at run time. The third, `vals`, holds the alternative parameter values, in `names` order, already promoted to a common floating-point type.

Every call site in the package (`reparameterise`, `native`, `logpdf`, `pdf`, `loglikelihood` and the REPL `show` method) checks the predicate and then, separately, calls the conversion. Nothing calls the conversion without checking first.

Add methods through `import`, or by qualifying them:

```julia
import ReparameterisedDistributions: to_native, valid_moments
# or write `function ReparameterisedDistributions.to_native(...)` in full
```

## What `valid_moments` must guarantee

It answers whether the given values describe a member of the family, without converting and without throwing. It decides this in the alternative parameters' own coordinates: a negative `sd` in the `LogNormal`/`Gamma` conversions builds the same, valid native distribution as a positive one, so the conversion cannot recover the answer from the native type. It must cover jointly unattainable combinations: a `Beta`'s variance cannot exceed `mean * (1 - mean)`, so a positive mean and a positive standard deviation can still describe no `Beta` at all. For a numerically converted family, it must state the window the root-find can actually solve. Return `Bool`. The three-argument fallback returns `true`, so register both methods together.

## What `to_native` must guarantee

It performs the conversion, unconditionally, and returns a concretely-typed distribution of the family. It must not guard its own input: the predicate has already run at every call site. It must not return `nothing`, and must not contain a branch whose two arms return different types. Build the native distribution with `check_args = false`. Construction still runs the native family's own checks once, so a moment that is individually valid but not representable (`mean = Inf`, say) is still caught.

## Parameter names are sorted before dispatch

Keyword arguments are order-insensitive everywhere else in Julia, and `reparameterise` keeps them that way by sorting its keyword names alphabetically before dispatching.

Register both methods under the **sorted** names. `Val((:mean, :sd))` is found; `Val((:sd, :mean))` is never reached. For `NegativeBinomial` by dispersion and mean the canonical order is `(:dispersion, :mean)`, and for `Gamma` by shape and rate it is `(:rate, :shape)`, however the user types the keywords.

`params` reports the values in that same sorted order.

A family registered by `(:mean, :sd)` can also be given by `mean` and `var`, with no further methods.

## A worked example

`Laplace` is not registered by this package. A `Laplace(mu, theta)` has mean `mu` and variance `2 * theta^2`, so the location is native and `theta = sd / sqrt(2)`. The location is unconstrained, so only the scale needs guarding.

The predicate first:

```julia
import ReparameterisedDistributions: to_native, valid_moments

function valid_moments(::Type{Laplace}, ::Val{(:mean, :sd)}, vals)
    _, sd = vals
    return sd > 0
end
```

```ansi
valid_moments (generic function with 15 methods)
```

Then the conversion, which assumes the predicate has passed:

```julia
function to_native(::Type{Laplace}, ::Val{(:mean, :sd)}, vals)
    mean, sd = vals
    return Laplace(mean, sd / sqrt(oftype(sd, 2)); check_args = false)
end
```

```ansi
to_native (generic function with 15 methods)
```

`oftype(sd, 2)` rather than a bare `2` keeps a `Float32`, or a dual number under automatic differentiation, from being widened by the division.

```julia
d = reparameterise(Laplace; mean = 3.0, sd = 2.0)
```

```ansi
reparameterise(Laplace; mean = 3.0, sd = 2.0)
  native: Laplace(3.0, 1.414213562373095)
```

```julia
(params(d), mean(d), std(d), logpdf(d, 2.5))
```

```ansi
((3.0, 2.0), 3.0, 1.9999999999999998, -1.3932741614331916)
```

An invalid scale is rejected at construction, and gives a zero density without the construction check rather than raising inside a gradient:

```julia
bad = reparameterise(Laplace; mean = 3.0, sd = -2.0, check_args = false)

logpdf(bad, 2.5)
```

```ansi
-Inf
```

## Families with no closed form

A family whose conversion has no exact algebra registers exactly the same two methods. Its `to_native` calls [`solve_moment`](/lib/public#ReparameterisedDistributions.solve_moment) inside its own body, passing its moment equation, that equation's derivative, and a bracket as ordinary functions.

```julia
function to_native(::Type{MyFamily}, ::Val{(:mean, :sd)}, vals)
    s = solve_moment(MyFamily, Val((:mean, :sd)), residual, deriv,
        bracket, vals)
    return MyFamily(...; check_args = false)
end
```

The root-find runs on the parameters stripped to their primal type, and the exact derivative is recovered afterwards by an implicit-function-theorem correction, so the conversion stays differentiable whatever the solver returns. The predicate `valid_moments` carries an extra duty here: it must also exclude requests the bracket cannot answer, so the solver is never reached with them.

The solver is supplied by a package extension, so a family that calls `solve_moment` needs `Roots` loaded. `Weibull` by mean and standard deviation (`src/families.jl`) gets its derivative in the same way, but starts from a formula close to the root, so it needs no solver and is faster.

## Testing a registration

[`test_reparameterisation`](/lib/public#ReparameterisedDistributions.test_reparameterisation) checks a registered pair against the whole contract above in one call. It is public but not exported, and `Test` supplies it through a package extension, so reach it with `using Test` and an explicit import.

```julia
using Test
using ReparameterisedDistributions: test_reparameterisation

test_reparameterisation(Laplace, (:mean, :sd), (3.0, 2.0);
    invalid = ((3.0, -2.0), (3.0, 0.0)))
```

```ansi
[0m[1mTest Summary:                                   | [22m[32m[1mPass  [22m[39m[36m[1mTotal  [22m[39m[0m[1mTime[22m
reparameterise(Distributions.Laplace; mean, sd) | [32m  32  [39m[36m   32  [39m[0m0.2s
```

It checks that:
- the pair is registered at all, rather than falling through to the error-raising fallback, and is registered under the canonical sorted names;

- `valid_moments` returns a `Bool`, and returns `true` at the point given;

- `to_native` is inferred to a single, concrete distribution type of the family, and never admits `nothing`;

- the wrapper builds, reports the given values as its `params`, and keeps the family's variate form and value support, so a discrete family stays discrete;

- `native`, `logpdf` and `pdf` are type-inferred, and the densities and draws agree with the native distribution;

- any parameter named `mean`, `sd` or `var` comes back out of the built distribution, which is what checks the conversion's algebra rather than only its types;

- each `invalid` tuple is refused by the predicate, raises a `DomainError` at construction, and gives `logpdf == -Inf` and `pdf == 0` with `check_args = false`.

Pass at least one `invalid` tuple. Without one, nothing checks that the guard guards, and a family that registered no predicate at all would pass. `rtol` loosens the `mean`/`sd`/`var` round-trip for a numerically converted family.

### From your own package

Add `Test` to your test environment, and call the suite from your own testset. A registration that needs a root-find also needs `Roots` there.

```julia
using Test, Distributions, ReparameterisedDistributions
using ReparameterisedDistributions: test_reparameterisation

@testset "MyPackage reparameterisations" begin
    test_reparameterisation(Laplace, (:mean, :sd), (3.0, 2.0);
        invalid = ((3.0, -2.0), (3.0, 0.0)))
end
```

The suite goes through the public surface only, so it holds your registration to exactly the contract this package holds its own to. It is not a substitute for testing your conversion's algebra against values worked by hand, which is what catches a formula that is self-consistent but wrong.

## Contributing a family to this package

The same two methods, plus what a shipped family owes its users.
1. Add both methods to `src/families.jl`, next to the family they are closest to, with a comment deriving the algebra.

2. Add a case to the table of registered pairs in `test/interface.jl`, and update the count assertion beside it.

3. Add a testset to `test/families.jl` checking the conversion against native parameters worked out by hand.

4. Add a row to the table of supported parameterisations in the [getting started](/tutorials/index#getting-started) page.

A numeric family also belongs in the AD scenarios under `test/ad/`, since a root-find is where a gradient is most likely to go wrong.
