# A reparameterised law as a part of a sum, difference, product or ratio.

@testitem "a combination uses the closed forms of the native family" begin
    using ConvolvedDistributions, Distributions
    using ConvolvedDistributions: evaluation_path, has_native_law, mass

    window = Uniform(0.0, 1.0)
    laws = (
        reparameterise(LogNormal; mean = 8.0, sd = 2.0),
        reparameterise(LogNormal; mean = 8.0, var = 4.0),
        reparameterise(Gamma; mean = 8.0, sd = 3.0),
        reparameterise(Gamma; mean = 8.0, var = 9.0),
        reparameterise(Gamma; mean = 8.0, shape = 3.0),
        reparameterise(Gamma; rate = 0.5, shape = 3.0),
        reparameterise(Exponential; mean = 8.0),
        reparameterise(Exponential; rate = 0.5),
        reparameterise(Beta; mean = 0.3, sd = 0.1),
        reparameterise(Normal; mean = 8.0, sd = 3.0),
        reparameterise(InverseGaussian; mean = 3.0, sd = 2.0),
        reparameterise(Weibull; mean = 8.0, sd = 3.0),
        reparameterise(Weibull; mean = 8.0, shape = 3.0),
    )
    @testset "$d" for d in laws
        @test @inferred(has_native_law(d))
        makes = (
            d -> convolved(d, window), d -> convolved(d, d),
            d -> convolved(truncated(d; upper = 20.0), window),
            d -> difference(d, window),
        )
        x = quantile(native(d), 0.6)
        for make in makes
            sum_, family = make(d), make(native(d))
            @test evaluation_path(sum_) == evaluation_path(family)
            for f in (pdf, cdf, ccdf, logpdf, logcdf, logccdf)
                @test f(sum_, x) == f(family, x)
            end
            @test logpdf(sum_, [x, x / 2]) == logpdf(family, [x, x / 2])
            @test mass(sum_, x / 2, x) ≈ mass(family, x / 2, x)
        end
        # The law that is stored keeps its own parameters.
        @test first(convolved(d, window).components) === d
    end
end

@testitem "a combination of a law with no native one" begin
    using ConvolvedDistributions, Distributions
    using ConvolvedDistributions: has_native_law

    window = Uniform(0.0, 1.0)
    for (D, vals) in (
            (Gamma, (; mean = -8.0, sd = 3.0)),
            (LogNormal, (; mean = Inf, sd = 2.0)),
            (Weibull, (; mean = 8.0, sd = 0.0)),
            (Weibull, (; mean = 8.0, shape = -0.3)),
            (Beta, (; mean = 0.5, sd = 0.5)),
        )
        bad = reparameterise(D; vals..., check_args = false)
        @test !has_native_law(bad)
        @test logpdf(convolved(bad, window), 0.7) == -Inf
        @test logpdf(convolved(bad, window), [0.7, 0.9]) == [-Inf, -Inf]
    end
    # All the mass is at 0, so the sum is the other part.
    for D in (Gamma, LogNormal, Weibull, InverseGaussian)
        @test !has_native_law(reparameterise(D; mean = 0.0, sd = 0.0))
    end

    # The negative binomial is computed by its own methods, also next to a
    # Poisson, where it has no native law.
    for a in (0.0, 1.0e-20, 0.5)
        d = reparameterise(NegativeBinomial; mean = 8.0, overdispersion = a)
        @test @inferred(has_native_law(d)) === nothing
        by_hand = sum(k -> pdf(d, k) * pdf(Poisson(2.0), 7 - k), 0:7)
        @test pdf(convolved(d, Poisson(2.0)), 7) ≈ by_hand
    end
end
