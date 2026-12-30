# ReparameterisedDistributions.jl

Write a distribution in the parameters you think in, such as its mean and standard deviation.

## Why ReparameterisedDistributions?
- A delay can be elicited as a mean and a standard deviation, but Distributions.jl names each family by its native parameters, so those are not the coordinates a model has to be written in.

- Independent priors on a shape and a scale imply a prior on the mean that was never chosen, and is usually not the one that was meant.

- `reparameterise` makes the moments a distribution's parameters, so a prior can be put on the mean directly.

- The wrapper is an ordinary `Distribution` and stays differentiable, so the moments can be sampled directly inside a model.

## Getting started

See the [Getting started documentation](https://reparameteriseddistributions.epiaware.org/dev/tutorials/) for every supported parameterisation.

```jl
using Pkg
Pkg.add("ReparameterisedDistributions")
```

The example below also uses Distributions and Turing, and its figure uses CairoMakie, AlgebraOfGraphics and DataFramesMeta.

`reparameterise` returns a distribution whose parameters _are_ the moments, so a prior goes on the mean rather than on a shape that only implies one.

```julia
using ReparameterisedDistributions, Distributions, Turing, Random

Random.seed!(1)

truth = reparameterise(Gamma; mean = 8.0, sd = 3.0)
y = rand(truth, 200)

@model function delay(y)
    delay_mean ~ truncated(Normal(8.0, 4.0); lower = 0.0)
    delay_sd ~ truncated(Normal(3.0, 2.0); lower = 0.0)
    y .~ reparameterise(
        Gamma; mean = delay_mean, sd = delay_sd, check_args = false
    )
end

chain = sample(delay(y), NUTS(), 500; progress = false)

Turing.FlexiChains.summarystats(chain)
```

```ansi
[90m╭─[39m[0m[1mFlexiSummary (9 statistics)[22m[90m ─────────────────────────────────────────────────[39m[90m╮[39m
[90m│[39m [37m  iter    collapsed[39m                                                          [90m│[39m
[90m│[39m [37m  chain   collapsed[39m                                                          [90m│[39m
[90m│[39m [38;5;209m↓ stat  = [mean, std, mcse, ess_bulk, ess_tail, rhat, q5, q50, q95][39m          [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mParameters (2)[22m[90m ── AbstractPPL.VarName[39m                                        [90m│[39m
[90m│[39m  [32mFloat64[39m  delay_mean, delay_sd                                               [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mExtras (14)[22m                                                                  [90m│[39m
[90m│[39m  [32mFloat64[39m  n_steps, is_accept, acceptance_rate, log_density                   [90m│[39m
[90m│[39m           hamiltonian_energy, hamiltonian_energy_error                       [90m│[39m
[90m│[39m           max_hamiltonian_energy_error, tree_depth, numerical_error          [90m│[39m
[90m│[39m           step_size, nom_step_size, logprior, loglikelihood, logjoint        [90m│[39m
[90m│[39m                                                                              [90m│[39m
[90m│[39m [0m[1mSummary[22m                                                                      [90m│[39m
[90m│[39m  param       mean    std     mcse    …  rhat    q5      q50     q95          [90m│[39m
[90m│[39m  delay_mean  8.0778  0.2407  0.0142     1.0011  7.6810  8.0668  8.4687       [90m│[39m
[90m│[39m  delay_sd    3.2642  0.1846  0.0115     1.0012  2.9857  3.2569  3.5577       [90m│[39m
[90m╰──────────────────────────────────────────────────────────────────────────────╯[39m
```

The chain comes back in a mean and a standard deviation, the coordinates the delay was elicited in, rather than in native parameters that only imply them.

```julia
using CairoMakie, AlgebraOfGraphics, DataFramesMeta

CairoMakie.activate!(type = "png", px_per_unit = 2)

draws = DataFrame(
    value = vcat(vec(chain[:delay_mean]), vec(chain[:delay_sd])),
    moment = vcat(fill("mean", length(chain[:delay_mean])),
        fill("sd", length(chain[:delay_sd])))
)
actual = DataFrame(moment = ["mean", "sd"], value = [8.0, 3.0])

draw(
    data(draws) * mapping(:value, layout = :moment) *
    AlgebraOfGraphics.density() +
    data(actual) * mapping(:value, layout = :moment) *
    visual(VLines, color = :black, linestyle = :dash);
    facet = (; linkxaxes = :none)
)
```

![](tbwimxp.png){width=600px height=450px}

## Related packages
- [ComposedDistributions.jl](https://composeddistributions.epiaware.org/dev/) builds delay distributions by composing leaves; a reparameterised leaf carries its moments as its parameters, so a prior sits on a component's mean rather than on a native shape.

- [ConvolvedDistributions.jl](https://convolveddistributions.epiaware.org/dev/), [ModifiedDistributions.jl](https://modifieddistributions.epiaware.org/dev/) and [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/) build the convolved, transformed and censored distributions this package can wrap in moment coordinates for fitting.

- [DistributionsInference.jl](https://github.com/EpiAware/DistributionsInference.jl) estimates the parameters of a model from data.

- [Distributions.jl](https://juliastats.org/Distributions.jl/stable/) supplies the native families whose parameterisation this package switches.

## Where to learn more
- [Getting started](https://reparameteriseddistributions.epiaware.org/dev/tutorials/), for a step-by-step introduction.

- [Documentation](https://reparameteriseddistributions.epiaware.org/dev/)

- [EpiAware](https://github.com/EpiAware), the wider ecosystem this package belongs to.

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/ReparameterisedDistributions.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use ReparameterisedDistributions in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/ReparameterisedDistributions.jl).

## Code of conduct

Please note that the ReparameterisedDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
