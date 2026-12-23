# Getting started

`reparameterise` wraps a distribution family so that its moments are its parameters, whichever package the family is defined in.

```julia
using ReparameterisedDistributions, Distributions
```

## A first example

A delay can be elicited as a mean and a standard deviation. A prior belongs on that mean, not on a shape parameter that only implies it. `reparameterise` wraps a native family so that the moments are its parameters.

```julia
d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
```

```ansi
reparameterise(LogNormal; mean = 8.0, sd = 2.0)
  native: LogNormal(2.0491292307716185, 0.24622067706923975)
```

`params` reports the moments, not the native `(mu, sigma)`. Every other method works exactly as it would on the native distribution.

```julia
params(d), mean(d), std(d), logpdf(d, 7.5)
```

```ansi
((8.0, 2.0), 7.999999999999998, 1.9999999999999996, -1.5419758370451855)
```

The wrapper takes its variate form and value support from the family it wraps, so a wrapped discrete family stays discrete.

```julia
nb = reparameterise(NegativeBinomial; mean = 10.0, overdispersion = 0.5)

(mean(nb), var(nb))
```

```ansi
(10.0, 60.0)
```

## Invalid moments

Constraining each moment on its own does not always keep the combination attainable. A `Beta` needs `sd^2 < mean * (1 - mean)`, so a positive mean and a positive standard deviation can still describe no `Beta` at all. `check_args = false` turns the constructor check off, so a proposal like that gives `logpdf == -Inf` rather than raising mid-gradient.

```julia
bad = reparameterise(Beta; mean = 0.2, sd = 0.5, check_args = false)

logpdf(bad, 0.3)
```

```ansi
-Inf
```

Every other method still converts, so an invalid distribution has no mean, no quantile and no draw. Asking for one raises.

## Supported parameterisations

|             Family |                             Parameters |                                                                                  Conversion |
| ------------------:| --------------------------------------:| -------------------------------------------------------------------------------------------:|
|        `LogNormal` |                           `mean`, `sd` |                                       the moments of the distribution, not of its logarithm |
|        `LogNormal` |                          `mean`, `var` |                                                                as above, given the variance |
|            `Gamma` |                           `mean`, `sd` |                                                 `scale = var / mean`, `shape = mean² / var` |
|            `Gamma` |                          `mean`, `var` |                                                                as above, given the variance |
|            `Gamma` |                        `mean`, `shape` |                                                 `scale = mean / shape`; the shape is native |
|            `Gamma` |                        `shape`, `rate` |                                                     `scale = 1 / rate`; the shape is native |
| `NegativeBinomial` |               `mean`, `overdispersion` |                                                       `var = mean + overdispersion · mean²` |
| `NegativeBinomial` |                   `mean`, `dispersion` |                                `var = mean + mean² / dispersion`, the reciprocal convention |
|      `Exponential` |                                 `mean` |                                                                the mean is the native scale |
|      `Exponential` |                                 `rate` |                                                                          `scale = 1 / rate` |
|       `SkewNormal` | `centre`, `scale`, `mass_below_centre` |                                                `alpha = tan(π · (1/2 − mass_below_centre))` |
|             `Beta` |                           `mean`, `sd` |                       `nu = mean·(1−mean)/var − 1`; `alpha = mean·nu`, `beta = (1−mean)·nu` |
|             `Beta` |                          `mean`, `var` |                                                                as above, given the variance |
|  `InverseGaussian` |                           `mean`, `sd` |                                                  `lambda = mean³ / var`; the mean is native |
|  `InverseGaussian` |                          `mean`, `var` |                                                                as above, given the variance |
|          `Weibull` |                           `mean`, `sd` | numeric: the CV pins the shape by a scalar root-find; the scale then follows in closed form |
|          `Weibull` |                          `mean`, `var` |                                                                as above, given the variance |

`Weibull(mean, sd)` has no exact closed form. Its gradient stays exact under automatic differentiation.

`NegativeBinomial` computes its density, distribution function, moments and draws from the mean and overdispersion directly. They stay accurate as the overdispersion falls to zero, where the distribution is the Poisson. `native` raises an error close to a Poisson, because the native parameters cannot hold the distribution there.

`SkewNormal` cannot be truncated or censored and has no quantile, because Distributions has no distribution function for it.

A family is registered with two methods, documented in [Adding a reparameterisation](/developer/adding-a-reparameterisation#adding-a-reparameterisation), with the reference in [Public API](/lib/public#public-api).

## Rescaling a moment

`rescale(d, factor)` scales one of `d`'s registered moments by `factor`, holding the others fixed. It routes through whichever parameterisation `d` was built under.

```julia
g = reparameterise(Gamma; mean = 8.0, shape = 2.0)

(mean(g), mean(rescale(g, 2.0)))
```

```ansi
(8.0, 16.0)
```

The shape stays at 2.0 and only the mean moves. A discrete family scales in moment coordinates rather than by an affine transform of the native support.

```julia
mean(rescale(nb, 3.0))
```

```ansi
30.0
```

`parameter` defaults to `:mean` and can name any of `d`'s registered parameters. Naming one that is not registered for `d`'s family raises a `DomainError` rather than applying the factor under different semantics.

## GLM likelihoods

`GLMDistribution` is the likelihood of a generalised linear model: the distribution of an observation vector given covariates `X`. It can sit on the left of `~` in a Turing model.

```julia
using ReparameterisedDistributions: GLMDistribution

X = [0.5; -0.5; 0.0; 1.0;;]
glm = GLMDistribution(
    NegativeBinomial, X, [0.3]; intercept = 1.0, dispersion = 5.0
)

logpdf(glm, [3, 2, 4, 5])
```

```ansi
-7.548485592069589
```

Poisson and NegativeBinomial with the log link, Normal with the identity link and Bernoulli with the logit link are fast. `Exponential`, `Gamma`, `LogNormal`, `Beta`, `InverseGaussian` and `Weibull` also work, given a `link`.

## Learning more
- Work through [Priors on moments](/tutorials/priors-on-moments#priors-on-moments) to see what a prior on a moment implies in native coordinates, and how to fit one.

- Want the full interface? See the [Public API](/lib/public#public-api).

- Registering a family of your own? See [Adding a reparameterisation](/developer/adding-a-reparameterisation#adding-a-reparameterisation).

- Want to report a problem or ask a question? Open an issue or start a discussion on the [GitHub repository](https://github.com/EpiAware/ReparameterisedDistributions.jl).

The layout, navigation, and infrastructure of this site are generated by [EpiAwarePackageTools](https://epiawarepackagetools.epiaware.org). Its docs cover customising the generated pages and how template sync keeps this repository current.
