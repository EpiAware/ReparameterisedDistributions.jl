# Successes out of a number of trials, by probability and correlation.

@testsnippet Successes begin
    using ReparameterisedDistributions, Distributions, Random
    using ReparameterisedDistributions: _betabinom, _betabinom_grad
    law(c, p, n; kw...) = reparameterise(
        BetaBinomial; correlation = c, probability = p, trials = n, kw...
    )
    # The log-density written out, which holds at any correlation.
    function exact(y, n, p, c)
        t = c / (1 - c)
        rise(k, x) = sum(
            j -> log((x + j * t) / big(j + 1)), 0:(k - 1); init = zero(t * x)
        )
        return rise(y, p) + rise(n - y, 1 - p) - rise(n, one(p))
    end
end

@testitem "BetaBinomial by probability and correlation" setup = [
    Successes,
] begin
    d = law(0.1, 0.3, 10)
    @test params(d) === (0.1, 0.3, 10)
    @test params(law(0.1f0, 0.3f0, 10)) === (0.1f0, 0.3f0, 10)
    @test native(d) ≈ BetaBinomial(10, 2.7, 6.3)
    nd = native(d)
    @test 0.1 ≈ 1 / (nd.α + nd.β + 1)
    # A fit leaves the trials alone.
    @test ReparameterisedDistributions.parameter_support(d) ===
        ((0.0, 1.0), (0.0, 1.0), nothing)
    @test mean(d) ≈ 3
    @test var(d) ≈ 10 * 0.3 * 0.7 * (1 + 9 * 0.1)
    for f in (mean, var, median, mode, skewness, kurtosis, entropy)
        @test f(d) ≈ f(native(d))
    end
    for f in (logpdf, pdf, cdf, ccdf, logcdf, logccdf)
        @test (@inferred f(d, 3)) isa Float64
        for y in (-1, 0, 2, 2.5, 3, 9, 10, 11)
            @test f(d, y) ≈ f(native(d), y) atol = 1.0e-13
        end
    end
    @test logpdf(d, NaN) == -Inf
    @test isnan(cdf(d, NaN))
    @test loglikelihood(d, [0, 3, 10]) ≈ sum(logpdf.(d, [0, 3, 10]))
    @test quantile.(d, [0.0, 0.01, 0.4, 0.99, 1.0]) ==
        quantile.(native(d), [0.0, 0.01, 0.4, 0.99, 1.0])
    @test_throws DomainError quantile(d, 1.1)
    @test (minimum(d), maximum(d)) == (0, 10)
    @test insupport(d, 10) && !insupport(d, 11) && !insupport(d, 1.5)
    y = rand(Xoshiro(1), d, 200_000)
    @test mean(y) ≈ mean(d) rtol = 0.01
    @test var(y) ≈ var(d) rtol = 0.02
    @test logpdf(truncated(d; lower = 1), 3) ≈
        logpdf(truncated(native(d); lower = 1), 3)
    @test logdiffcdf(d, 5, 2) ≈ logdiffcdf(native(d), 5, 2)
    @test params(rescale(d, 2; parameter = :trials)) === (0.1, 0.3, 20)
    @test params(rescale(d, 2; parameter = :probability)) === (0.1, 0.6, 10)
end

@testitem "BetaBinomial at the edges" setup = [Successes] begin
    # A correlation of 0 is the Binomial.
    d, b = law(0.0, 0.3, 12), Binomial(12, 0.3)
    for f in (logpdf, cdf, ccdf, logcdf, logccdf), y in 0:12
        @test f(d, y) ≈ f(b, y) atol = 1.0e-12
    end
    @test quantile(d, 0.7) == quantile(b, 0.7)
    @test var(d) ≈ var(b)
    @test mean(rand(Xoshiro(1), d, 100_000)) ≈ mean(b) rtol = 0.01
    # At a probability of 0 or 1 only one count is possible.
    for c in (0.0, 1.0e-6, 0.4), (p, y) in ((0.0, 0), (1.0, 12))
        d = law(c, p, 12)
        @test logpdf(d, y) ≈ 0 atol = 1.0e-12
        @test logpdf(d, 5) == -Inf
        @test (mean(d), var(d)) == (y, 0)
        @test rand(Xoshiro(1), d) == y
        @test cdf(d, 5) == (y == 0)
        @test_throws DomainError native(d)
    end
    # No trials.
    d = law(0.1, 0.3, 0)
    @test logpdf(d, 0) == 0
    @test logpdf(d, 1) == -Inf
    @test rand(Xoshiro(1), d) == 0
    # Impossible values.
    for vals in ((1.0, 0.3, 9), (-0.1, 0.3, 9), (0.1, -0.1, 9), (0.1, 0.3, -1))
        @test_throws DomainError law(vals...)
        bad = law(vals...; check_args = false)
        for f in (logpdf, logcdf, logccdf)
            @test f(bad, 0) == -Inf
        end
        @test loglikelihood(bad, [0, 0]) == -Inf
        @test_throws DomainError mean(bad)
        @test_throws DomainError quantile(bad, 0.5)
        @test_throws DomainError rand(bad)
    end
    @test_throws DomainError law(0.1, 0.3, 9.5)
end

@testitem "BetaBinomial values and derivatives" setup = [Successes] begin
    using ForwardDiff
    # The formula changes at a correlation of 1e-4.
    for c in (1.0e-12, 1.0e-6, 9.9e-5, 1.01e-4, 0.01, 0.3, 0.95),
            p in (1.0e-8, 0.02, 0.6, 0.999),
            (y, n) in ((0, 1), (1, 1), (3, 8), (8, 8), (0, 40), (700, 1000))

        want = exact(y, n, big(p), big(c))
        want_grad = ForwardDiff.gradient(
            x -> exact(y, n, x[1], x[2]), [big(p), big(c)]
        )
        score(x) = _betabinom(y, n, x[1], x[2])
        total, by_p, by_c = _betabinom_grad(y, n, p, c)
        @test total ≈ want rtol = 1.0e-9 atol = 1.0e-10
        @test score([p, c]) ≈ want rtol = 1.0e-9 atol = 1.0e-10
        @test by_p ≈ want_grad[1] rtol = 1.0e-7
        @test by_c ≈ want_grad[2] rtol = 1.0e-6 atol = 1.0e-6
        @test ForwardDiff.gradient(score, [p, c]) ≈ [by_p, by_c] rtol = 1.0e-6
    end
    # In single precision.
    for c in (0.0f0, 0.05f0, 0.3f0)
        got = _betabinom([3, 40], [8, 90], 0.4f0, c)
        @test got isa Float32
        @test got ≈ _betabinom([3, 40], [8, 90], 0.4, Float64(c)) rtol = 1.0e-4
    end
end

@testitem "many records score as one law for each" setup = [Successes] begin
    using ReparameterisedDistributions: _joint_logpdf
    # Enough records for a table, or too few.
    for n in (0, 1, 60), largest in (12, 500), c in (0.0, 5.0e-5, 0.2)
        rng = Xoshiro(2)
        trials = rand(rng, 0:largest, n)
        p = rand(rng, n)
        y = [rand(rng, Binomial(k, x)) for (k, x) in zip(trials, p)]
        laws = law(c, p, trials)
        @test eltype(laws) == typeof(law(c, 0.1, 3))
        each = sum(logpdf.(laws, y); init = 0.0)
        d = product_distribution(laws)
        @test (@inferred logpdf(d, y)) ≈ each rtol = 1.0e-11
        in_turn = which(_joint_logpdf, Tuple{Any, Any, Vararg})
        @test which(_joint_logpdf, typeof((laws, y, laws.vals...))) != in_turn
    end
    # One number of trials, one probability, a matrix, and a correlation each.
    y = [1 0; 4 2]
    for laws in (
            law(0.1, [0.3 0.2; 0.5 0.1], 6),
            law(0.1, 0.3, [6 4; 9 5]),
            law(0.1, [0.3 0.2; 0.5 0.1], [6 4; 9 5]),
            law([0.1 0.2; 0.0 0.1], 0.3, 6),
        )
        @test logpdf(product_distribution(laws), y) ≈ sum(logpdf.(laws, y))
        @test logpdf(product_distribution(laws[:, 1]), y[:, 1]) ≈
            sum(logpdf.(laws[:, 1], y[:, 1]))
    end
    # Whole numbers and fractions as parameters.
    for c in (0, 1 // 10), p in ([0, 1], [1 // 2, 1 // 3], 1 // 2)
        laws = law(c, p, [2, 3])
        @test (@inferred logpdf(product_distribution(laws), [0, 3])) ≈
            sum(logpdf.(laws, [0, 3]))
    end
    # A record with no trials adds nothing, and has no slope.
    @test _betabinom([2, 0], [5, 0], [0.3, 0.8], 0.1) ==
        _betabinom([2], [5], [0.3], 0.1)
    @test _betabinom_grad([2, 0], [5, 0], [0.3, 0.8], 0.1)[2][2] == 0
    # One impossible value.
    for (c, p, y) in (
            (0.1, [0.3, 1.2], [1, 2]), (0.1, [0.3, NaN], [1, 2]),
            (1.0, [0.3, 0.2], [1, 2]), (NaN, [0.3, 0.2], [1, 2]),
            (0.1, [0.3, 0.2], [1, 7]), (0.1, [0.3, 0.2], [1, -1]),
            (0.1, [0.3, 0.2], [1, 1.5]), (0.1, [0.3, 0.0], [1, 2]),
        )
        laws = law(c, p, [6, 6]; check_args = false)
        @test logpdf(product_distribution(laws), y) == -Inf
        @test sum(logpdf.(laws, y)) == -Inf
    end
    @test_throws DomainError law(0.1, [0.3, 1.2], [6, 6])
    @test_throws DomainError law(0.1, [0.3, 0.2], [6, 6.5])
end
