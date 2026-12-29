# Add a new parameterisation to `cases` when it is registered.

SUITE["Evaluation"] = BenchmarkGroup()

# A `Val` keeps the family out of dynamic dispatch, which would be timed too.
_construct(::Val{D}, moments) where {D} = reparameterise(D; moments...)

let
    reals = collect(range(0.1, 20.0, length = 100))
    counts = collect(1:100)
    props = collect(range(0.01, 0.99, length = 100))

    cases = (
        (LogNormal, (mean = 8.0, sd = 2.0), reals),
        (LogNormal, (mean = 8.0, var = 4.0), reals),
        (Gamma, (mean = 8.0, sd = 3.0), reals),
        (Gamma, (mean = 8.0, var = 9.0), reals),
        (Gamma, (mean = 8.0, shape = 3.0), reals),
        (Gamma, (rate = 0.5, shape = 3.0), reals),
        (NegativeBinomial, (mean = 10.0, overdispersion = 0.1), counts),
        (NegativeBinomial, (dispersion = 2.0, mean = 10.0), counts),
        (NegativeBinomial, (log_mean = 2.3, overdispersion = 0.1), counts),
        (Poisson, (log_mean = 2.3,), counts),
        (Poisson, (mean = 10.0,), counts),
        (
            BetaBinomial,
            (correlation = 0.1, probability = 0.3, trials = 100), counts,
        ),
        (Exponential, (rate = 0.5,), reals),
        (Exponential, (mean = 2.0,), reals),
        (
            SkewNormal,
            (centre = 8.0, mass_below_centre = 0.3, scale = 2.0), reals,
        ),
        (Beta, (mean = 0.3, sd = 0.1), props),
        (Beta, (mean = 0.3, var = 0.01), props),
        (InverseGaussian, (mean = 3.0, sd = 2.0), reals),
        (InverseGaussian, (mean = 3.0, var = 4.0), reals),
        (Weibull, (mean = 8.0, sd = 3.0), reals),
        (Weibull, (mean = 8.0, var = 9.0), reals),
        (Weibull, (mean = 8.0, shape = 3.0), reals),
    )

    for (family, moments, xs) in cases
        name = "$(nameof(family))($(join(keys(moments), ", ")))"
        d = allow_missing(name, nothing) do
            d = reparameterise(family; moments...)
            logpdf(d, first(xs))
            d
        end
        d === nothing && continue
        SUITE["Evaluation"][name] = BenchmarkGroup()
        group = SUITE["Evaluation"][name]
        group["construction"] = @benchmarkable _construct(
            $(Val(family)), $moments
        )
        group["logpdf"] = @benchmarkable sum(
            x -> logpdf($d, x), $xs
        )
        group["rand"] = @benchmarkable rand($d, $(length(xs)))
    end

    # Many counts with one overdispersion, scored in one call.
    means = collect(range(2.0, 8.0; length = 100))
    for (name, y) in (
            "small" => [i % 12 for i in 1:100], "large" => 2 .* counts,
        )
        d = allow_missing("many $name counts", nothing) do
            product_distribution(
                reparameterise(
                    NegativeBinomial; mean = means, overdispersion = 0.1
                )
            )
        end
        d === nothing && continue
        SUITE["Evaluation"]["many $name counts"] =
            @benchmarkable logpdf($d, $y)
    end
end
