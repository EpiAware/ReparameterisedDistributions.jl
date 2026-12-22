@testsnippet Tails begin
    using ReparameterisedDistributions, Distributions, Roots
    laws = (
        reparameterise(Gamma; mean = 8.0, sd = 2.0),
        reparameterise(InverseGaussian; mean = 8.0, sd = 2.0),
        reparameterise(LogNormal; mean = 8.0, sd = 2.0),
        reparameterise(Weibull; mean = 8.0, sd = 3.0),
        reparameterise(Exponential; rate = 0.5),
        reparameterise(Beta; mean = 0.3, sd = 0.1),
        reparameterise(NegativeBinomial; mean = 8.0, overdispersion = 0.5),
        reparameterise(NegativeBinomial; mean = 8.0, overdispersion = 1.0e-12),
    )
end

@testitem "The upper tail keeps its digits" setup = [Tails] begin
    # From an integral of each density in BigFloat.
    @test logccdf(first(laws), 40.0) ≈ -41.96465039397658
    @test logdiffcdf(first(laws), 100.0, 90.0) ≈ -129.91845093260932
    @test cquantile(first(laws), 1.0e-20) ≈ 42.48995031360908
    # The Distributions `cquantile` gives 41.6 here.
    @test cquantile(laws[2], 1.0e-20) ≈ 56.368856769914345
    @test ccdf(first(laws), 40.0) ≈ 5.9564006026470275e-19
    # The Weibull's log survival is -(x / scale)^shape.
    w = native(laws[4])
    log_tail(x) = -(x / scale(w))^shape(w)
    @test logccdf(laws[4], 90.0) ≈ log_tail(90.0)
    @test logdiffcdf(laws[4], 100.0, 90.0) ≈ log_tail(90.0)
end

@testitem "cquantile and invlogccdf invert the upper tail" setup = [Tails] begin
    for d in laws, q in (0.9, 0.5, 1.0e-3, 1.0e-10)
        x = cquantile(d, q)
        @test invlogccdf(d, log(q)) ≈ x
        if d isa ContinuousDistribution
            @test ccdf(d, x) ≈ q rtol = 1.0e-4
        else
            @test x isa Int
            @test ccdf(d, x) <= q
            @test x == 0 || ccdf(d, x - 1) > q
        end
    end
    for d in laws[7:8]
        x = invlogccdf(d, -500.0)
        @test logccdf(d, x) <= -500 < logccdf(d, x - 1)
    end
    near_poisson = last(laws)
    for q in (0.0, 1.5, NaN)
        @test_throws DomainError cquantile(near_poisson, q)
    end
    for lq in (-Inf, 0.5, NaN)
        @test_throws DomainError invlogccdf(near_poisson, lq)
    end
end

@testitem "logdiffcdf is the probability between two points" setup = [
    Tails,
] begin
    for d in laws
        a, b = d == laws[6] ? (0.2, 0.5) : (3, 9)
        @test logdiffcdf(d, b, a) ≈ log(cdf(d, b) - cdf(d, a))
        @test logdiffcdf(d, a, a) == -Inf
        @test_throws ArgumentError logdiffcdf(d, a, b)
    end
    invalid = reparameterise(Gamma; mean = -8.0, sd = 2.0, check_args = false)
    @test logdiffcdf(invalid, 9.0, 3.0) == -Inf
    @test_throws DomainError cquantile(invalid, 0.1)
    d = reparameterise(Gamma; mean = 8.0f0, sd = 2.0f0)
    @test logdiffcdf(d, 9.0f0, 3.0f0) isa Float32
end
