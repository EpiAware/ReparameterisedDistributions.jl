@testsnippet NegBinExact begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    using SpecialFunctions: loggamma

    # The log-density by mean and overdispersion in 600-bit arithmetic.
    function exact(y, m, a)
        k = inv(a)
        return loggamma(y + k) - loggamma(big(y) + 1) - loggamma(k) +
            k * log(k) + y * log(m) - (y + k) * log(m + k)
    end
    # Its derivatives, from a relative step small enough to be exact there.
    step = big(10.0)^-70
    function exact_dm(y, m, a)
        h = m * step
        return (exact(y, m + h, a) - exact(y, m - h, a)) / 2h
    end
    function exact_da(y, m, a)
        h = a * step
        return (exact(y, m, a + h) - exact(y, m, a - h)) / 2h
    end
    by_a(m, a) = reparameterise(
        NegativeBinomial; mean = m, overdispersion = a, check_args = false
    )
    by_k(m, k) = reparameterise(
        NegativeBinomial; mean = m, dispersion = k, check_args = false
    )
end

@testitem "NegativeBinomial density and gradient against BigFloat" setup = [
    NegBinExact,
] begin
    close(x, y) = isapprox(x, Float64(y); rtol = 1.0e-10, atol = 1.0e-10)
    setprecision(BigFloat, 600) do
        for m in (1.0e-6, 0.3, 5.0, 100.0, 8000.0),
                y in (0, 1, 5, 50, 1000), a in 10.0 .^ (-22:3)
            M, A = big(m), big(a)
            value, dm, da = exact(y, M, A), exact_dm(y, M, A), exact_da(y, M, A)

            @test close(logpdf(by_a(m, a), y), value)
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
            @test close(g[1], dm)
            @test close(g[2], da)

            # By dispersion k = 1 / a, on the log scale a sampler works on.
            k = 1 / a
            K = inv(big(k))
            @test close(logpdf(by_k(m, k), y), exact(y, M, K))
            slope = ForwardDiff.derivative(log(k)) do l
                logpdf(by_k(m, exp(l)), y)
            end
            @test close(slope, -K * exact_da(y, M, K))
        end
    end
end

@testitem "NegativeBinomial tends to the Poisson" setup = [NegBinExact] begin
    for m in (0.3, 5.0, 100.0), y in (0, 1, 5, 50)
        poisson = logpdf(Poisson(m), y)
        @test logpdf(by_a(m, 1.0e-18), y) ≈ poisson
        @test logpdf(by_k(m, 1.0e18), y) ≈ poisson
        # The slope in the overdispersion tends to ((y - m)^2 - y) / 2.
        slope = ForwardDiff.derivative(a -> logpdf(by_a(m, a), y), 1.0e-16)
        @test slope ≈ ((y - m)^2 - y) / 2 atol = 1.0e-8
    end
    # Moments and draws hold there too.
    d = by_a(5.0, 1.0e-18)
    @test mean(d) == 5.0
    @test var(d) ≈ 5.0
    draws = rand(d, 20_000)
    @test mean(draws) ≈ 5.0 atol = 0.1
    @test var(draws) ≈ 5.0 atol = 0.3
end

@testitem "NegativeBinomial agrees with the native law" setup = [
    NegBinExact,
] begin
    using Random
    for d in (by_a(10.0, 0.1), by_a(4.0, 2.5), by_k(10.0, 5.0))
        nd = native(d)
        ys = 0:30
        @test logpdf.(d, ys) ≈ logpdf.(nd, ys)
        @test pdf.(d, ys) ≈ pdf.(nd, ys)
        @test loglikelihood(d, collect(ys)) ≈ sum(logpdf.(nd, ys))
        @test mean(d) ≈ mean(nd)
        @test var(d) ≈ var(nd)
        @test rand(Xoshiro(1), d) isa Integer
        @test (@inferred logpdf(d, 3)) isa Float64
        @test (@inferred loglikelihood(d, [3, 4])) isa Float64
    end
end

@testitem "NegativeBinomial outside its support or parameters" setup = [
    NegBinExact,
] begin
    d = by_a(10.0, 0.1)
    for y in (-1, 2.5)
        @test logpdf(d, y) == -Inf
        @test pdf(d, y) == 0
        @test loglikelihood(d, [3, y]) == -Inf
    end
    for bad in (by_a(-1.0, 0.1), by_a(10.0, 0.0), by_k(10.0, 1.0e-320))
        @test logpdf(bad, 3) == -Inf
        @test pdf(bad, 3) == 0
        @test loglikelihood(bad, [3, 4]) == -Inf
        @test_throws DomainError mean(bad)
        @test_throws DomainError var(bad)
        @test_throws DomainError rand(bad)
    end
    # A mean whose exponential overflows still has a finite log-density.
    @test isfinite(logpdf(by_a(1.0e300, 0.5), 3))
end
