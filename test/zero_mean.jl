# A mean of 0 with a spread of 0 is a point mass at 0 for a positive family.

@testitem "A mean and sd of 0 are a point mass at 0" begin
    using ReparameterisedDistributions, Distributions, Random

    for D in (Gamma, LogNormal, Weibull, InverseGaussian),
            kw in ((; mean = 0.0, sd = 0.0), (; mean = 0.0, var = 0.0))
        d = reparameterise(D; kw...)
        @test typeof(d) == typeof(reparameterise(D; map(x -> 1.0, kw)...))
        @test logpdf.(d, [-1.0, 0.0, 1.0]) == [-Inf, 0.0, -Inf]
        @test pdf.(d, [-1.0, 0.0, 1.0]) == [0.0, 1.0, 0.0]
        @test cdf.(d, [-1.0, 0.0, 1.0]) == [0.0, 1.0, 1.0]
        @test logcdf.(d, [-1.0, 0.0, 1.0]) == [-Inf, 0.0, 0.0]
        @test ccdf.(d, [-1.0, 0.0, 1.0]) == [1.0, 0.0, 0.0]
        @test logccdf.(d, [-1.0, 0.0, 1.0]) == [0.0, -Inf, -Inf]
        @test logdiffcdf(d, 1.0, -1.0) == 0
        @test logdiffcdf(d, 2.0, 1.0) == -Inf
        @test loglikelihood(d, [0.0, 0.0]) == 0
        @test loglikelihood(d, [0.0, 1.0]) == -Inf
        @test quantile.(d, [0.0, 0.5, 1.0]) == [0.0, 0.0, 0.0]
        @test_throws DomainError quantile(d, 1.5)
        @test (mean(d), var(d), std(d)) == (0.0, 0.0, 0.0)
        @test rand(Xoshiro(1), d) === 0.0
        @test rand(Xoshiro(1), d, 3) == zeros(3)
        @test insupport(d, 0.0) && !insupport(d, 1.0)
        @test_throws "point mass at 0" native(d)
        @test @inferred(logpdf(d, 1.0)) == -Inf
        @test @inferred(rand(Xoshiro(1), d)) == 0
    end
end

@testitem "A point mass at 0, censored and truncated" begin
    using ReparameterisedDistributions, Distributions, Random

    d = reparameterise(Gamma; mean = 0.0, sd = 0.0)
    limit = censored(d; lower = 0.5)
    @test logpdf.(limit, [0.5, 1.0]) == [0.0, -Inf]
    @test loglikelihood(limit, [0.5, 0.5]) == 0
    @test loglikelihood(limit, [0.5, 1.0]) == -Inf
    @test rand(Xoshiro(1), limit) == 0.5
    @test quantile(limit, 0.3) == 0.5

    inside = truncated(d; upper = 5.0)
    @test logpdf.(inside, [0.0, 1.0]) == [0.0, -Inf]
    @test cdf(inside, 1.0) == 1
    @test rand(Xoshiro(1), inside) == 0
    # No draw lies above the lower bound.
    outside = truncated(d; lower = 1.0)
    @test logpdf(outside, 2.0) == -Inf
    @test_throws DomainError rand(Xoshiro(1), outside)
end

@testitem "A mean on its way down to 0" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff

    # Below a limit of 1 the law is one of the family and then a point mass.
    # Neither its cdf nor the gradient may break where one becomes the other.
    for D in (Gamma, InverseGaussian), T in (Float64, Float32),
            cv in T[0.1, 0.4, 2]
        d(m) = reparameterise(D; mean = m, sd = cv * m, check_args = false)
        means = [T(2)^-k for k in 20:(-exponent(nextfloat(zero(T))))]
        @test all(m -> logcdf(d(m), one(T)) === zero(T), means)
        @test all(m -> logpdf(d(m), one(T)) < -1.0e4, means)
        slope(m) = ForwardDiff.derivative(m -> logcdf(d(m), one(T)), m)
        @test all(iszero ∘ slope, means)
    end
    # A mean that is small but valid keeps its law.
    small = reparameterise(LogNormal; mean = 1.0e-200, sd = 1.0e-200)
    @test 0 < quantile(small, 0.5) < 1.0e-200
end

@testitem "Other zeros are still invalid" begin
    using ReparameterisedDistributions, Distributions

    for (D, kw) in (
            (Gamma, (; mean = 0.0, sd = 1.0)),
            (Gamma, (; mean = 1.0, sd = 0.0)),
            (Gamma, (; mean = 0.0, shape = 0.0)),
            (LogNormal, (; mean = 0.0, var = 1.0)),
            (Normal, (; mean = 0.0, sd = 0.0)),
            (Beta, (; mean = 0.0, sd = 0.0)),
        )
        @test_throws DomainError reparameterise(D; kw...)
        d = reparameterise(D; kw..., check_args = false)
        @test logpdf(d, 0.5) == -Inf
        @test_throws DomainError rand(d)
    end
end
