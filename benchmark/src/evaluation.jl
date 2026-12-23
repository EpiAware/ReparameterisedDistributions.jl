# Construction, `logpdf` and `rand` for each registered parameterisation.
# Construction checks the moments; `logpdf` and `rand` also convert them to the
# native family.

SUITE["Evaluation"] = BenchmarkGroup()

# The family travels as a `Val`, so the timing leaves out the dynamic dispatch
# that interpolating a type into `@benchmarkable` would add.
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
    )

    for (family, moments, xs) in cases
        name = "$(nameof(family))($(join(keys(moments), ", ")))"
        # The benchmark history also runs this suite on older releases, which
        # may not have every parameterisation.
        d = try
            d = reparameterise(family; moments...)
            logpdf(d, first(xs))
            d
        catch err
            @warn "Skipping $name" err
            continue
        end
        SUITE["Evaluation"][name] = BenchmarkGroup()
        group = SUITE["Evaluation"][name]
        group["construction"] = @benchmarkable _construct(
            $(Val(family)), $moments
        )
        group["logpdf"] = @benchmarkable logpdf.($d, $xs)
        group["rand"] = @benchmarkable rand($d, 100)
    end
end
