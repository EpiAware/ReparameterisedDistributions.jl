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
            @test !isnan(cdf(t(bad), x)) && !isnan(logcdf(t(bad), x))
            @test logpdf(t(Float32.(bad)), Float32(x)) === -Inf32
            g = ForwardDiff.gradient(p -> logpdf(t(p), x), bad)
            @test iszero(g)
        end
        @test loglikelihood(t(bad), [3, 5]) == -Inf
        @test typeof(t(bad)) == typeof(t([8.0, 3.0]))
        @test_throws DomainError rand(t(bad))
    end
end

@testitem "truncated and censored score many observations at once" begin
    using ReparameterisedDistributions, Distributions, Roots
    using ReparameterisedDistributions: Reparameterised
    distributions = (
        reparameterise(Gamma; mean = 8.0, sd = 3.0),
        reparameterise(Weibull; mean = 8.0, sd = 3.0),
        reparameterise(Beta; mean = 0.3, sd = 0.1),
        reparameterise(NegativeBinomial; mean = 8.0, dispersion = 2.0),
    )
    bounds = ((2, nothing), (nothing, 12), (2, 12), (0, 12), (0, nothing))
    for d in distributions, cut in (truncated, censored), bound in bounds
        # The Beta has its support between 0 and 1.
        scale = d isa Reparameterised{Beta} ? 20 : 1
        l, u = map(b -> b === nothing ? nothing : b / scale, bound)
        x = d isa Reparameterised{Beta} ? [0.1, 0.25, 0.6] : [2, 5, 12]
        t = cut(d, l, u)
        native_t = cut(native(d), l, u)
        for obs in (x, x[2:2], x[1:1], x[[3, 3, 1]], [x; 100])
            @test loglikelihood(t, obs) ≈ sum(xi -> logpdf(native_t, xi), obs)
        end
    end
    # Bounds at the same point leave one value, which has all the probability.
    d = first(distributions)
    @test loglikelihood(censored(d, 5, 5), [5, 5]) == 0
    @test_throws ErrorException truncated(d, 12, 2)
    @test_throws ErrorException truncated(d, 0, -2)
end

@testitem "A bound at the edge of the support has a finite gradient" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    cases = (
        (Exponential, (:rate,), [0.5], (0, 20), 3.0),
        (InverseGaussian, (:mean, :sd), [4.0, 2.0], (0, 20), 3.0),
        (Beta, (:mean, :sd), [0.3, 0.1], (0, 1), 0.4),
        (Beta, (:mean, :sd), [0.3, 0.1], (0.1, 1), 0.4),
        (NegativeBinomial, (:mean, :overdispersion), [4.0, 0.5], (0, 20), 3),
        (NegativeBinomial, (:mean, :overdispersion), [4.0, 0.5], (-1, 20), 3),
        (Gamma, (:mean, :sd), [8.0, 3.0], (-Inf, Inf), 3.0),
    )
    for (D, names, p, (l, u), x) in cases
        build(p) = reparameterise(D; NamedTuple{names}(Tuple(p))...)
        # The same law written without the bound that cuts nothing off.
        l_kept = l > minimum(build(p)) ? l : nothing
        u_kept = u < maximum(build(p)) ? u : nothing
        with(p) = logpdf(truncated(build(p), l, u), x)
        without(p) = logpdf(truncated(build(p), l_kept, u_kept), x)
        @test with(p) ≈ without(p)
        g = ForwardDiff.gradient(with, p)
        @test all(isfinite, g)
        @test g ≈ ForwardDiff.gradient(without, p)
    end
end

@testitem "truncated far in the upper tail is finite" begin
    using ReparameterisedDistributions, Distributions, EpiAwareADTools
    d = reparameterise(Gamma; mean = 8.0, sd = 2.0)
    # The mass is below the last digit of the cdf, which is 1 there.
    right = logpdf(d, 45.0) - logdiffcdf(d, 50.0, 40.0)
    @test logpdf(truncated(d, 40.0, 50.0), 45.0) ≈ right
    @test logpdf(truncated(d; lower = 40.0), 45.0) ≈
        logpdf(d, 45.0) - logccdf(d, 40.0)
    # A count, where the lower bound is inside the interval.
    c = reparameterise(NegativeBinomial; mean = 8.0, overdispersion = 0.1)
    for (l, u) in ((9, 20), (9, nothing), (60, 90), (200, 210))
        inside = l:something(u, l + 300)
        @test sum(x -> pdf(truncated(c, l, u), x), inside) ≈ 1 rtol = 1.0e-8
    end
    # The EpiAwareADTools version is the same law, at invalid parameters too.
    bad = reparameterise(Gamma; mean = -8.0, sd = 2.0, check_args = false)
    for law in (d, bad), (l, u) in ((2.0, nothing), (nothing, 12.0), (2, 12.0))
        @test truncated_ad_safe(law, l, u) == truncated(law, l, u)
    end
    @test logpdf(truncated_ad_safe(bad, 2.0, 12.0), 5.0) == -Inf
end
