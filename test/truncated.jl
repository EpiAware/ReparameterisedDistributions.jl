@testitem "truncated agrees with the truncated native law" begin
    using ReparameterisedDistributions, Distributions
    for d in (
                reparameterise(Gamma; mean = 8.0, sd = 3.0),
                reparameterise(NegativeBinomial; mean = 8.0, dispersion = 2.0),
            ), (lower, upper) in ((2, nothing), (nothing, 12), (2, 12))
        t = truncated(d; lower, upper)
        nt = truncated(native(d); lower, upper)
        for x in (0, 2, 5, 12, 20)
            @test logpdf(t, x) ≈ logpdf(nt, x)
            @test cdf(t, x) ≈ cdf(nt, x)
        end
        @test (@inferred truncated(d, lower, upper)) isa Truncated
    end
end

@testitem "truncated at invalid parameters has no density" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    families = (
        p -> reparameterise(
            Gamma; mean = p[1], sd = p[2], check_args = false
        ),
        p -> reparameterise(
            NegativeBinomial; mean = p[1], dispersion = p[2],
            check_args = false
        ),
        p -> reparameterise(
            Weibull; mean = p[1], sd = p[2], check_args = false
        ),
    )
    for f in families, (lower, upper) in ((2, nothing), (nothing, 12), (2, 12))
        t(p) = truncated(f(p); lower, upper)
        bad = [-8.0, 3.0]
        for x in (0, 5, 20)
            @test logpdf(t(bad), x) == -Inf
            @test pdf(t(bad), x) == 0
            g = ForwardDiff.gradient(p -> logpdf(t(p), x), bad)
            @test iszero(g)
        end
        @test loglikelihood(t(bad), [3, 5]) == -Inf
        @test typeof(t(bad)) == typeof(t([8.0, 3.0]))
        @test_throws DomainError rand(t(bad))
    end
end
