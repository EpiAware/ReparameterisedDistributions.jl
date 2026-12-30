# Getting started

`reparameterise` wraps a distribution family so that its moments are its parameters, whichever package the family is defined in. This page also uses Distributions.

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

A wrapped discrete family stays discrete.

```julia
nb = reparameterise(NegativeBinomial; mean = 10.0, overdispersion = 0.5)

(mean(nb), var(nb))
```

```ansi
(10.0, 60.0)
```

## Invalid moments

Each moment can be valid on its own when the combination is not. A `Beta` needs `sd^2 < mean * (1 - mean)`, so a positive mean and standard deviation can still describe no `Beta` at all. `check_args = false` turns off the check at construction, and `logpdf` is then `-Inf` at such a point. Use it in a model you fit: a sampler can try such a point, or a mean that has overflowed to `Inf`, and the error would stop the fit.

```julia
bad = reparameterise(Beta; mean = 0.2, sd = 0.5, check_args = false)

logpdf(bad, 0.3)
```

```ansi
-Inf
```

An invalid distribution has no mean, quantile or draw, so asking for one raises an error. Truncating or censoring one also gives `-Inf`.

A mean of 0 with an `sd` or `var` of 0 is the exception for `Gamma`, `LogNormal`, `Weibull` and `InverseGaussian`. It is a point mass at 0, as for an expected concentration of 0, and it can be censored at a detection limit. Its `logpdf` is `0` at 0 and `-Inf` elsewhere, and its mean, quantiles and draws are 0. A mean of 0 with a positive `sd` is still invalid.

```julia
empty = reparameterise(Gamma; mean = 0.0, sd = 0.0)

logpdf(censored(empty; lower = 0.5), 0.5)
```

```ansi
0.0
```

## Supported parameterisations

|             Family |                                       Parameters |                                                                                  Conversion |
| ------------------:| ------------------------------------------------:| -------------------------------------------------------------------------------------------:|
|        `LogNormal` |                                     `mean`, `sd` |                                       the moments of the distribution, not of its logarithm |
|        `LogNormal` |                                    `mean`, `var` |                                                                as above, given the variance |
|            `Gamma` |                                     `mean`, `sd` |                                                 `scale = var / mean`, `shape = mean² / var` |
|            `Gamma` |                                    `mean`, `var` |                                                                as above, given the variance |
|            `Gamma` |                                  `mean`, `shape` |                                                 `scale = mean / shape`; the shape is native |
|            `Gamma` |                                  `shape`, `rate` |                                                     `scale = 1 / rate`; the shape is native |
| `NegativeBinomial` |                         `mean`, `overdispersion` |                                                       `var = mean + overdispersion · mean²` |
| `NegativeBinomial` |                             `mean`, `dispersion` |                                `var = mean + mean² / dispersion`, the reciprocal convention |
| `NegativeBinomial` |                                     `mean`, `sd` |             `overdispersion = (var − mean) / mean²`; the variance must be at least the mean |
| `NegativeBinomial` |                                    `mean`, `var` |                                                                as above, given the variance |
| `NegativeBinomial` | `log_mean`, and `overdispersion` or `dispersion` |                                                         as above, given the log of the mean |
|          `Poisson` |                                       `log_mean` |                                                          the native mean is `exp(log_mean)` |
|          `Poisson` |                                           `mean` |                                                            the mean is native, and can be 0 |
|     `BetaBinomial` |           `probability`, `correlation`, `trials` | `alpha = s·probability`, `beta = s·(1−probability)`, with `s = (1−correlation)/correlation` |
|           `Normal` |                                     `mean`, `sd` |                                                                             both are native |
|           `Normal` |                                    `mean`, `var` |                                                                as above, given the variance |
|      `Exponential` |                                           `mean` |                                                                the mean is the native scale |
|      `Exponential` |                                           `rate` |                                                                          `scale = 1 / rate` |
|       `SkewNormal` |           `centre`, `scale`, `mass_below_centre` |                                                `alpha = tan(π · (1/2 − mass_below_centre))` |
|             `Beta` |                                     `mean`, `sd` |                       `nu = mean·(1−mean)/var − 1`; `alpha = mean·nu`, `beta = (1−mean)·nu` |
|             `Beta` |                                    `mean`, `var` |                                                                as above, given the variance |
|  `InverseGaussian` |                                     `mean`, `sd` |                                                  `lambda = mean³ / var`; the mean is native |
|  `InverseGaussian` |                                    `mean`, `var` |                                                                as above, given the variance |
|          `Weibull` |                                     `mean`, `sd` |       numeric: the CV pins the shape by one equation; the scale then follows in closed form |
|          `Weibull` |                                    `mean`, `var` |                                                                as above, given the variance |
|          `Weibull` |                                  `mean`, `shape` |                                        `scale = mean / Γ(1 + 1/shape)`; the shape is native |

`Weibull(mean, sd)` has no exact closed form. Its gradient stays exact under automatic differentiation.

`NegativeBinomial` computes its density, distribution function, moments and draws from the mean and overdispersion directly. They stay accurate as the overdispersion falls to zero, where the distribution is the Poisson. `native` raises an error close to a Poisson, because the native parameters cannot hold the distribution there.

`BetaBinomial` is a number of successes out of `trials`, with the same `probability` in each trial. The trials of one record are correlated, so the counts vary more than a `Binomial`: the variance is `1 + (trials − 1)·correlation` times as large. A correlation of 0 is the `Binomial`. `trials` is data: it stays a whole number, and a fit should leave it as it is.

`SkewNormal` cannot be truncated or censored and has no quantile, because Distributions has no distribution function for it.

A family is registered with two methods, documented in [Adding a reparameterisation](/developer/adding-a-reparameterisation#adding-a-reparameterisation), with the reference in [Public API](/lib/public#public-api).

## Rescaling a moment

`rescale(d, factor)` scales one of `d`'s parameters by `factor` and holds the others fixed.

```julia
g = reparameterise(Gamma; mean = 8.0, shape = 2.0)

(mean(g), mean(rescale(g, 2.0)))
```

```ansi
(8.0, 16.0)
```

The shape stays at 2.0 and only the mean moves. A discrete family stays discrete.

```julia
mean(rescale(nb, 3.0))
```

```ansi
30.0
```

The keyword `parameter` names the one to scale, `:mean` by default. It must be one that `d` was built with, or `rescale` raises an `ArgumentError`.

## Many counts at once

Give a vector or matrix of means and the result is an array of distributions, one for each mean. `product_distribution` makes one distribution of them, which goes on the right of `~` in a Turing model.

```julia
means = [4.0, 6.5, 9.0, 12.0]
laws = reparameterise(NegativeBinomial; mean = means, overdispersion = 0.1)
counts = [3, 8, 7, 15]

logpdf(product_distribution(laws), counts)
```

```ansi
-9.288107701809336
```

The overdispersion here is one number, so all the counts share it and are scored together. Its gradient is then much faster than with one distribution for each count. This holds for `overdispersion` or `dispersion`, with `mean` or `log_mean`, and for a `Poisson` with either. This is the quick way to score a series of counts, whether they share an overdispersion or have one each, given as an array. Use `log_mean` if the model has the log of the mean, as it is faster still. Any other parameters, such as an `sd` or a `var`, give the same answer as one distribution for each count, at its speed.

A `BetaBinomial` works the same way for successes out of trials. Give the probabilities and the trials as arrays, with one `correlation`. A record with no trials adds nothing.

```julia
positives = reparameterise(
    BetaBinomial; probability = [0.1, 0.2, 0.4], correlation = 0.05,
    trials = [120, 0, 85]
)

logpdf(product_distribution(positives), [9, 0, 41])
```

```ansi
-6.518202997444462
```

To leave out missing counts, pick the ones that were seen:

```julia
partly = [3, missing, 7, 15]
seen = .!ismissing.(partly)

logpdf(product_distribution(laws[seen]), Int.(partly[seen]))
```

```ansi
-6.926532257955057
```

For an overdispersion that differs by group, such as by weekday, give each count the one of its group. With many counts in each group it is faster to build an array for each group and add up their log-densities.

## GLM likelihoods

`GLMDistribution` is the likelihood of a generalised linear model: the distribution of an observation vector given covariates `X`. It goes on the right of `~` in a Turing model.

```julia
using ReparameterisedDistributions: GLMDistribution

X = [0.5; -0.5; 0.0; 1.0;;]
glm = GLMDistribution(
    NegativeBinomial, X, [0.3]; intercept = 1.0, dispersion = 5.0
)

logpdf(glm, [3, 2, 4, 5])
```

```ansi
-7.5484855920695795
```

Poisson and NegativeBinomial with the log link, Normal with the identity link and Bernoulli with the logit link are fast. `Exponential`, `Gamma`, `LogNormal`, `Beta`, `InverseGaussian` and `Weibull` also work, given a `link`.

## Learning more
- Work through [Priors on moments](/tutorials/priors-on-moments#priors-on-moments) to see what a prior on a moment implies for the native parameters, and how to fit one.

- For the full interface, see the [Public API](/lib/public#public-api).

- To register a family of your own, see [Adding a reparameterisation](/developer/adding-a-reparameterisation#adding-a-reparameterisation).

- To report a problem or ask a question, open an issue or start a discussion on the [GitHub repository](https://github.com/EpiAware/ReparameterisedDistributions.jl).

This site is generated by [EpiAwarePackageTools](https://epiawarepackagetools.epiaware.org).
