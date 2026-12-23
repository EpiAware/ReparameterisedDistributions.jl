@testsnippet NegBinExact begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    using SpecialFunctions: loggamma

    # The log-density by mean and overdispersion in arbitrary precision, and its
    # derivatives from a relative step small enough to be exact there.
    function exact(y, m, a)
        iszero(a) && return y * log(m) - m - loggamma(big(y) + 1)
        k = inv(a)
        return loggamma(y + k) - loggamma(big(y) + 1) - loggamma(k) +
            k * log(k) + y * log(m) - (y + k) * log(m + k)
    end
    step = big(10.0)^-80
    function exact_gradient(y, m, a)
        dm = (exact(y, m * (1 + step), a) - exact(y, m * (1 - step), a)) /
            (2 * m * step)
        iszero(a) && return dm, ((y - m)^2 - y) / 2
        da = (exact(y, m, a * (1 + step)) - exact(y, m, a * (1 - step))) /
            (2 * a * step)
        return dm, da
    end
    by_a(m, a) = reparameterise(
        NegativeBinomial; mean = m, overdispersion = a, check_args = false
    )
    by_k(m, k) = reparameterise(
        NegativeBinomial; mean = m, dispersion = k, check_args = false
    )
    counts = (0, 1, 5, 50, 1000, 8000, 1_000_000)
    means = (1.0e-30, 1.0e-6, 0.3, 5.0, 104.0, 8000.0, 1.0e6, 1.0e8)
    overdispersions = [0.0; 10.0 .^ (-22:4); 0.0999; 0.1001]
end

@testitem "NegativeBinomial density and gradient against BigFloat" setup = [
    NegBinExact,
] begin
    setprecision(BigFloat, 1000) do
        for (T, tol) in ((Float64, 1.0e-12), (Float32, 1.0e-4)),
                y in counts, m in T.(means), a in T.(overdispersions)
            value = exact(y, big(m), big(a))
            dm, da = exact_gradient(y, big(m), big(a))
            # Relative to the answer, or absolute when it is below 1.
            close(x, ref) = abs(x - ref) <= tol * max(1, abs(ref))

            f(p) = logpdf(by_a(p[1], p[2]), y)
            g = ForwardDiff.gradient(f, [m, a])
            @test f([m, a]) isa T
            @test eltype(g) == T
            @test close(f([m, a]), value)
            @test close(g[1], dm)
            @test close(g[2], da)

            # By dispersion k = 1 / a, on the log scale a sampler works on.
            iszero(a) && continue
            K = big(inv(a))
            slope = ForwardDiff.derivative(log(inv(a))) do l
                logpdf(by_k(m, exp(l)), y)
            end
            @test close(logpdf(by_k(m, inv(a)), y), exact(y, big(m), inv(K)))
            T == Float64 && @test abs(slope + da / K) <=
                1.0e-10 * max(1, abs(da / K))
        end
    end
end

@testitem "NegativeBinomial in Float32 at a large count" setup = [
    NegBinExact,
] begin
    setprecision(BigFloat, 1000) do
        for (m, a) in ((1.0f6, 0.1f0), (1.0f8, 0.0999f0))
            y = 1_000_000
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
            value = Float32(exact(y, big(m), big(a)))
            dm, da = Float32.(exact_gradient(y, big(m), big(a)))
            @test logpdf(by_a(m, a), y) ≈ value rtol = 1.0f-6
            @test g[1] ≈ dm rtol = 1.0f-5 atol = 1.0f-9
            @test g[2] ≈ da rtol = 1.0f-5
            @test loglikelihood(by_a(m, a), [y, y]) ≈ 2 * value rtol = 1.0f-6
        end
    end
end

@testitem "NegativeBinomial at no overdispersion is the Poisson" setup = [
    NegBinExact,
] begin
    for m in (0.3, 5.0, 100.0)
        for d in (by_a(m, 0.0), by_k(m, Inf), by_a(m, 1.0e-320)),
                y in (0, 1, 5, 50)
            @test logpdf(d, y) ≈ logpdf(Poisson(m), y)
            @test pdf(d, y) ≈ pdf(Poisson(m), y)
        end
        for y in (0, 1, 5, 50)
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, 0.0])
            @test g ≈ [y / m - 1, ((y - m)^2 - y) / 2]
        end
    end
    for d in (by_a(5.0, 0.0), by_a(5.0, 1.0e-18), by_k(5.0, Inf))
        @test mean(d) == 5.0
        @test var(d) ≈ 5.0
        draws = rand(d, 20_000)
        @test mean(draws) ≈ 5.0 atol = 0.1
        @test var(draws) ≈ 5.0 atol = 0.3
    end
end

@testitem "NegativeBinomial at a mean of zero" setup = [NegBinExact] begin
    for d in (by_a(0.0, 0.5), by_a(0.0, 0.0), by_k(0.0, 2.0))
        @test logpdf(d, 0) == 0
        @test pdf(d, 0) == 1
        @test logpdf(d, 3) == -Inf
        @test mean(d) == var(d) == 0
        @test rand(d) == 0
    end
    @test cdf(by_a(0.0, 0.5), 0) == 1
    @test ForwardDiff.derivative(m -> logpdf(by_a(m, 0.5), 0), 0.0) == -1
end

@testitem "NegativeBinomial at a very large mean" setup = [NegBinExact] begin
    setprecision(BigFloat, 2000) do
        for m in (1.0e16, 1.0e200, 1.0e300), a in (1.0e-3, 1.0, 1.0e10),
                y in (0, 3, 1000)
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
            dm, da = exact_gradient(y, big(m), big(a))
            @test logpdf(by_a(m, a), y) ≈ Float64(exact(y, big(m), big(a)))
            @test g[1] * m ≈ Float64(dm * m)
            @test g[2] ≈ Float64(da)
        end
    end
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
        @test extrema(d) == extrema(nd)
        @test rand(Xoshiro(1), d) isa Integer
        @test (@inferred logpdf(d, 3)) isa Float64
        @test (@inferred loglikelihood(d, [3, 4])) isa Float64
    end
end

@testitem "NegativeBinomial raises where the native law fails" setup = [
    NegBinExact,
] begin
    for d in (by_a(10.0, 0.0), by_a(10.0, 1.0e-9), by_k(10.0, 1.0e18))
        @test_throws "too close to a Poisson" native(d)
        @test_throws "too close to a Poisson" cdf(d, 3)
        @test_throws "too close to a Poisson" quantile(d, 0.5)
        @test_throws "too close to a Poisson" truncated(d, 1, 5)
        @test insupport(d, 3)
        @test !insupport(d, 2.5)
    end
    # A tiny mean on its own loses nothing that matters.
    @test cdf(by_a(1.0e-20, 0.5), 0) == 1
    @test cdf(by_a(10.0, 1.0e-6), 7) ≈ cdf(Poisson(10.0), 7) rtol = 1.0e-4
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
    for bad in (
            by_a(-1.0, 0.1), by_a(10.0, -0.1), by_a(10.0, Inf),
            by_a(Inf, 0.1), by_k(10.0, 0.0), by_k(10.0, 1.0e-320),
        )
        @test logpdf(bad, 3) == -Inf
        @test pdf(bad, 3) == 0
        @test loglikelihood(bad, [3, 4]) == -Inf
        @test_throws DomainError mean(bad)
        @test_throws DomainError var(bad)
        @test_throws DomainError rand(bad)
    end
end

# ForwardDiff breaks a tie by the derivative, so at exactly zero the checks must
# not compare its numbers directly.
@testitem "A NegativeBinomial at zero has its gradient for either sign" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    for check_args in (true, false), slope in (-1.0, 1.0)
        by_a(t) = reparameterise(
            NegativeBinomial; mean = 8.0, overdispersion = slope * t, check_args
        )
        by_mean(t) = reparameterise(
            NegativeBinomial; mean = slope * t, overdispersion = 0.5, check_args
        )
        # d/da at a = 0 is ((y - mean)^2 - y) / 2.
        @test ForwardDiff.derivative(t -> logpdf(by_a(t), 7), 0.0) ≈ -3 * slope
        @test ForwardDiff.derivative(0.0) do t
            loglikelihood(by_a(t), [7, 9])
        end ≈ -7 * slope
        # At a mean of 0 only a count of 0 is possible.
        @test ForwardDiff.derivative(t -> logpdf(by_mean(t), 0), 0.0) ≈ -slope
        @test logpdf(by_mean(0.0), 0) == 0
        @test logpdf(by_mean(0.0), 1) == -Inf
    end
end
