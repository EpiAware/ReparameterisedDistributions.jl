# Many counts with a mean each, scored in one call.

@testsnippet ManyCounts begin
    using ReparameterisedDistributions, Distributions, Random
    using ReparameterisedDistributions: ReparameterisedArray, _each_logpdf

    # Means and counts small enough for a table, or too large for one.
    function means_and_counts(n, large)
        rng = Xoshiro(20261229)
        means = exp.(randn(rng, n) ./ 2 .+ (large ? 5 : 1))
        return means, [rand(rng, Poisson(m)) for m in means]
    end
    # The same laws under each pair of names.
    function same_laws(means, a)
        by_a = (; overdispersion = a)
        by_r = (; dispersion = inv(a))
        spreads = iszero(a) ? (by_a,) : (by_a, by_r)
        return [
            reparameterise(NegativeBinomial; m..., spread...)
                for m in ((; mean = means), (; log_mean = log.(means)))
                for spread in spreads
        ]
    end
end

@testitem "many counts score as one law for each" setup = [ManyCounts] begin
    one(m, a) = reparameterise(NegativeBinomial; mean = m, overdispersion = a)
    for n in (0, 1, 40), large in (false, true)
        means, y = means_and_counts(n, large)
        for a in (0.0, 1.0e-9, 9.0e-5, 1.1e-4, 0.3, 8.0)
            each = sum(logpdf.(one.(means, a), y); init = 0.0)
            for laws in same_laws(means, a)
                d = product_distribution(laws)
                @test (@inferred logpdf(d, y)) ≈ each rtol = 1.0e-10
                @test loglikelihood(d, y) == logpdf(d, y)
                @test sum(logpdf.(laws, y); init = 0.0) ≈ each rtol = 1.0e-10
            end
        end
        each = sum(logpdf.(Poisson.(means), y); init = 0.0)
        for laws in (
                reparameterise(Poisson; log_mean = log.(means)),
                reparameterise(Poisson; mean = means),
            )
            @test (@inferred logpdf(product_distribution(laws), y)) ≈ each
            @test sum(logpdf.(laws, y); init = 0.0) ≈ each
        end
    end
end

@testitem "many counts with a spread each" setup = [ManyCounts] begin
    one(m, a) = reparameterise(NegativeBinomial; mean = m, overdispersion = a)
    # Both sides of 1e-4, and too large for a short product.
    spreads = [0.0, 1.0e-9, 9.0e-5, 1.1e-4, 0.3, 8.0, 5.0e3]
    for n in (1, 42), large in (false, true)
        means, y = means_and_counts(n, large)
        as = [spreads[mod1(i, 7)] for i in 1:n]
        each = sum(logpdf.(one.(means, as), y))
        for m in ((; mean = means), (; log_mean = log.(means)))
            laws = reparameterise(NegativeBinomial; m..., overdispersion = as)
            value = @inferred logpdf(product_distribution(laws), y)
            @test value ≈ each rtol = 1.0e-10
            seen = as .> 0
            y_seen, a_seen = y[seen], as[seen]
            picked = product_distribution(laws[seen])
            by_r = reparameterise(
                NegativeBinomial; map(x -> x[seen], m)...,
                dispersion = inv.(a_seen)
            )
            wanted = sum(
                logpdf.(one.(means[seen], a_seen), y_seen); init = 0.0
            )
            @test logpdf(picked, y_seen) ≈ wanted rtol = 1.0e-10
            @test logpdf(product_distribution(by_r), y_seen) ≈ wanted rtol =
                1.0e-10
            # The same number for each is the shared one.
            same = map((as, 0.3)) do a
                a = a isa Real ? a : fill(0.3, n)
                laws = reparameterise(
                    NegativeBinomial; m..., overdispersion = a
                )
                logpdf(product_distribution(laws), y)
            end
            @test same[1] ≈ same[2] rtol = 1.0e-10
        end
    end

    # Impossible values, and a mean of 0.
    y = [2, 0, 1]
    laws(m, a) = reparameterise(
        NegativeBinomial; mean = m, overdispersion = a, check_args = false
    )
    for bad in (-0.5, Inf, NaN)
        @test_throws DomainError reparameterise(
            NegativeBinomial; mean = [3.0, 1.0, 2.0],
            overdispersion = [0.5, bad, 0.1]
        )
        d = product_distribution(laws([3.0, 1.0, 2.0], [0.5, bad, 0.1]))
        @test logpdf(d, y) == -Inf
        d = product_distribution(laws([3.0, bad, 2.0], [0.5, 0.2, 0.1]))
        @test logpdf(d, y) == -Inf
    end
    edge = laws([3.0, 0.0, 2.0], [0.5, 0.2, 0.0])
    d = product_distribution(edge)
    @test logpdf(d, y) ≈ sum(logpdf.(edge, y))
    @test isfinite(logpdf(d, y))
    @test logpdf(d, [2, 1, 1]) == logpdf(d, [2, 0, 1.5]) == -Inf

    # Very large means and counts.
    for (m, a, k) in ((1.0e17, 0.3, 10^17), (5.0e7, 1.0e-3, 5 * 10^7))
        d = product_distribution(laws([m, 2.0], [a, 0.1]))
        @test logpdf(d, [k, 1]) ≈
            logpdf(one(m, a), k) + logpdf(one(2.0, 0.1), 1)
    end

    # In single precision.
    means, y = means_and_counts(40, true)
    as = repeat([0.3, 1.0e-3], 20)
    score(T) = logpdf(product_distribution(laws(T.(means), T.(as))), y)
    @test score(Float32) isa Float32
    @test score(Float32) ≈ score(Float64) rtol = 1.0e-4
end

# A method of Distributions that was the more specific one would give the same
# answer slowly.
@testitem "many counts are scored in one call" setup = [ManyCounts] begin
    using ReparameterisedDistributions: _joint_logpdf
    in_turn = which(_joint_logpdf, Tuple{Any, Any, Vararg})
    for shape in ((4,), (2, 2)), laws in [
                same_laws(fill(3.0, shape), 0.5);
                [
                    reparameterise(NegativeBinomial; m..., spread...)
                    for m in (
                        (; mean = fill(3.0, shape)),
                        (; log_mean = fill(1.0, shape)),
                    )
                    for spread in (
                        (; overdispersion = fill(0.5, shape)),
                        (; dispersion = fill(2.0, shape)),
                    )
                ];
                [
                    reparameterise(Poisson; m...) for m in (
                        (; log_mean = fill(1.0, shape)),
                        (; mean = fill(3.0, shape)),
                    )
                ];
            ]
        d, y = product_distribution(laws), ones(Int, shape)
        for f in (logpdf, Distributions._logpdf)
            @test which(f, typeof((d, y))).module ===
                ReparameterisedDistributions
        end
        used = which(_joint_logpdf, typeof((laws, y, laws.vals...)))
        @test used != in_turn
    end
end

@testitem "an array of laws" setup = [ManyCounts] begin
    means = [3.0 4.0; 2.0 1.0]
    laws = @inferred reparameterise(
        NegativeBinomial; mean = means, overdispersion = 0.5
    )
    one(m) = reparameterise(NegativeBinomial; mean = m, overdispersion = 0.5)
    @test laws == one.(means)
    @test eltype(laws) == typeof(one(1.0))
    # A selection still knows that the spread is shared.
    seen = [true false; true true]
    for picked in (laws[seen], laws[:, 2], laws[1:2, 1:1], laws[[4, 1]])
        @test picked isa ReparameterisedArray
        @test last(picked.vals) == 0.5
    end
    @test laws[seen] == one.(means[seen])
    @test laws[:, 2] == one.(means[:, 2])
    @test laws[2, 1] == laws[CartesianIndex(2, 1)] == one(2.0)

    d = product_distribution(laws)
    @test mean(d) == means
    @test var(d) == var.(laws)
    @test size(rand(Xoshiro(1), d)) == (2, 2)
    y = [1 2; 0 5]
    @test logpdf(d, y) ≈ sum(logpdf.(laws, y))
    @test_throws DimensionMismatch logpdf(d, [1 2 3; 4 5 6])

    # Three dimensions.
    laws3 = reparameterise(
        NegativeBinomial; mean = fill(2.0, 2, 2, 2), overdispersion = 0.5
    )
    y3 = reshape(0:7, 2, 2, 2)
    @test logpdf(product_distribution(laws3), y3) ≈ sum(logpdf.(laws3, y3))

    # Several sets of counts, one in each column.
    first_column = product_distribution(laws[:, 1])
    @test logpdf(first_column, y) ≈
        [logpdf(first_column, y[:, 1]), logpdf(first_column, y[:, 2])]
    @test loglikelihood(first_column, y) ≈ sum(logpdf(first_column, y))
    @test_throws DimensionMismatch logpdf(first_column, [1, 2, 3])
end

@testitem "an array of laws of any family" setup = [ManyCounts] begin
    y = [1.0, 1.5]
    for laws in (
            reparameterise(Gamma; mean = [1, 2], sd = 0.5),
            reparameterise(Gamma; mean = [1.0, 2.0], sd = [0.5, 1.0]),
            reparameterise(LogNormal; mean = 2.0, sd = [0.5, 1.0]),
        )
        @test eltype(params(laws[1])) == Float64
        @test (@inferred logpdf(product_distribution(laws), y)) ≈
            sum(logpdf.(laws, y))
    end
    # A whole number does not widen the others.
    laws = reparameterise(Gamma; mean = Float32[1, 2], sd = 1)
    @test eltype(laws) == typeof(laws[1])
    @test params(laws[1]) === (1.0f0, 1.0f0)
    @test params(reparameterise(Gamma; mean = 1.0f0, sd = 1)) ===
        (1.0f0, 1.0f0)
    # A spread for each count.
    laws = reparameterise(
        NegativeBinomial; mean = [3.0, 4.0], overdispersion = [0.5, 0.1]
    )
    y = [2, 6]
    @test logpdf(product_distribution(laws), y) ≈ sum(logpdf.(laws, y))
    @test_throws DimensionMismatch reparameterise(
        Gamma; mean = [1.0, 2.0], sd = [1.0]
    )
end

@testitem "many counts at whole-number parameters" setup = [ManyCounts] begin
    y = [1, 2]
    whole = ([3, 4], [3 // 1, 4 // 1])
    for name in (:mean, :log_mean), at in (whole..., [3.0, 4.0])
        for spread in (:overdispersion, :dispersion),
                s in (0, 1, 1 // 2, 0.5, [1, 2], [1 // 2, 2 // 1], [0.5, 2.0])
            spread == :dispersion && s === 0 && continue
            laws = reparameterise(NegativeBinomial; name => at, spread => s)
            @test (@inferred logpdf(product_distribution(laws), y)) ≈
                sum(logpdf.(laws, y))
        end
        laws = reparameterise(Poisson; name => at)
        @test (@inferred logpdf(product_distribution(laws), y)) ≈
            sum(logpdf.(laws, y))
    end
end

@testitem "an infinite dispersion is a Poisson" setup = [ManyCounts] begin
    y, means = [1, 2], [3.0, 4.0]
    for m in ((; mean = means), (; log_mean = log.(means)))
        for r in (Inf, [Inf, Inf], [Inf, 1.0])
            laws = reparameterise(NegativeBinomial; m..., dispersion = r)
            poisson = logpdf.(Poisson.(means), y)
            r isa Real || isinf(r[2]) || (poisson[2] = logpdf(laws[2], y[2]))
            @test logpdf(product_distribution(laws), y) ≈ sum(poisson)
            @test sum(logpdf.(laws, y)) ≈ sum(poisson)
        end
        # Not valid: a negative one, and one whose reciprocal overflows.
        for r in (-Inf, 1.0e-320)
            @test_throws DomainError reparameterise(
                NegativeBinomial; m..., dispersion = r
            )
            laws = reparameterise(
                NegativeBinomial; m..., dispersion = r, check_args = false
            )
            @test logpdf(product_distribution(laws), y) == -Inf
            @test sum(logpdf.(laws, y)) == -Inf
        end
    end
end

@testitem "many counts at impossible values" setup = [ManyCounts] begin
    y = [2, 0, 1]
    for kw in (
            (; mean = [3.0, -1.0, 2.0], overdispersion = 0.5),
            (; mean = [3.0, Inf, 2.0], overdispersion = 0.5),
            (; mean = [3.0, NaN, 2.0], overdispersion = 0.5),
            (; mean = [3.0, 1.0, 2.0], overdispersion = -0.5),
            (; mean = [3.0, 1.0, 2.0], overdispersion = NaN),
            (; mean = [3.0, 1.0, 2.0], dispersion = 0.0),
            (; log_mean = [3.0, Inf, 2.0], overdispersion = 0.5),
            (; log_mean = [3.0, NaN, 2.0], dispersion = 0.5),
        )
        @test_throws DomainError reparameterise(NegativeBinomial; kw...)
        laws = reparameterise(NegativeBinomial; kw..., check_args = false)
        @test logpdf(product_distribution(laws), y) == -Inf
        @test sum(logpdf.(laws, y)) == -Inf
    end
    for bad in (Inf, NaN, 800.0)
        @test_throws DomainError reparameterise(Poisson; log_mean = [1.0, bad])
        laws = reparameterise(
            Poisson; log_mean = [1.0, bad], check_args = false
        )
        @test logpdf(product_distribution(laws), [2, 0]) == -Inf
    end

    for bad in (-1.0, Inf, NaN)
        @test_throws DomainError reparameterise(Poisson; mean = [1.0, bad])
        laws = reparameterise(Poisson; mean = [1.0, bad], check_args = false)
        @test logpdf(product_distribution(laws), [2, 0]) == -Inf
        @test logpdf(laws[2], 0) == -Inf
    end

    # Counts that are not counts, and a count at a mean of 0.
    for laws in (
            same_laws([3.0, 0.0, 2.0], 0.5)...,
            reparameterise(Poisson; log_mean = [1.0, -Inf, 0.5]),
            reparameterise(Poisson; mean = [3.0, 0.0, 2.0]),
        )
        d = product_distribution(laws)
        @test logpdf(d, y) ≈ sum(logpdf.(laws, y))
        @test isfinite(logpdf(d, y))
        for wrong in ([2, 0, -1], [2, 1, 1], [2, 0, 1.5], [2, 0, NaN])
            @test logpdf(d, wrong) == -Inf
        end
    end
end

@testitem "counts by the log of their mean" setup = [ManyCounts] begin
    for a in (0.0, 1.0e-6, 0.5), eta in (-3.0, 0.0, 2.5, 20.0), y in (0, 3, 50)
        by_log = reparameterise(
            NegativeBinomial; log_mean = eta, overdispersion = a
        )
        by_mean = reparameterise(
            NegativeBinomial; mean = exp(eta), overdispersion = a
        )
        for f in (logpdf, pdf, cdf, ccdf, logcdf, logccdf)
            @test f(by_log, y) ≈ f(by_mean, y)
        end
        @test loglikelihood(by_log, [y, 1]) ≈ loglikelihood(by_mean, [y, 1])
        @test mean(by_log) ≈ exp(eta)
        @test var(by_log) ≈ var(by_mean)
    end
    # Where the mean overflows or underflows, or is 0.
    for a in (0.0, 1.0e-6, 0.5), eta in (-Inf, -800.0, 40.0, 800.0), y in (0, 3)
        a == 0 && eta == 800 && continue
        d = reparameterise(
            NegativeBinomial; log_mean = eta, overdispersion = a
        )
        many = product_distribution(
            reparameterise(
                NegativeBinomial; log_mean = [eta], overdispersion = a
            )
        )
        @test logpdf(d, y) ≈ logpdf(many, [y]) rtol = 1.0e-12 atol = 1.0e-300
        @test loglikelihood(d, [y, y]) ≈ 2 * logpdf(d, y)
        y == 3 && eta == -800 && @test logpdf(d, y) ≈
            logpdf(d, 0) + 3 * eta + log((1 + a) * (1 + 2a) / 6)
    end
    d = reparameterise(Poisson; log_mean = 1.2)
    @test native(d) == Poisson(exp(1.2))
    @test logpdf(d, 4) ≈ logpdf(Poisson(exp(1.2)), 4)
end

@testitem "a Poisson by its mean" begin
    using ReparameterisedDistributions, Distributions
    for m in (0.0, 1.0e-310, 0.3, 7.0, 1.0e6), y in (0, 3, 40)
        d = reparameterise(Poisson; mean = m)
        by_mean = product_distribution(reparameterise(Poisson; mean = [m, 2.0]))
        for f in (logpdf, cdf, logccdf)
            @test f(d, y) ≈ f(Poisson(m), y) rtol = 1.0e-10
        end
        @test loglikelihood(d, [y, 0]) ≈ loglikelihood(Poisson(m), [y, 0])
        @test logpdf(by_mean, [y, 1]) ≈ logpdf(d, y) + logpdf(Poisson(2.0), 1)
        @test mean(d) == var(d) == m
    end
end

@testitem "many counts in Float32" setup = [ManyCounts] begin
    for (large, n) in ((false, 40), (true, 40), (false, 3))
        means, y = means_and_counts(n, large)
        for a in (0.0, 0.3), names in (:mean, :log_mean)
            vals = names == :mean ? means : log.(means)
            score(T) = logpdf(
                product_distribution(
                    reparameterise(
                        NegativeBinomial; (; names => T.(vals))...,
                        overdispersion = T(a)
                    )
                ), y
            )
            @test score(Float32) isa Float32
            @test score(Float32) ≈ score(Float64) rtol = 1.0e-4
        end
    end
end

@testitem "Turing: many counts on the right of ~" tags = [:turing] setup = [
    ManyCounts,
] begin
    using Turing
    x = collect(range(-1.0, 1.0; length = 200))
    rng = Xoshiro(3)
    truth = reparameterise(
        NegativeBinomial; log_mean = 1.5 .+ 0.8 .* x, overdispersion = 0.2
    )
    y = rand(rng, product_distribution(truth))
    @model function counts(x, y)
        level ~ Normal(0.0, 2.0)
        slope ~ Normal(0.0, 2.0)
        a ~ truncated(Normal(0.0, 1.0); lower = 0.0)
        laws = reparameterise(
            NegativeBinomial; log_mean = level .+ slope .* x,
            overdispersion = a, check_args = false
        )
        return y ~ product_distribution(laws)
    end
    model = counts(x, y)
    by_hand = logpdf(Normal(0.0, 2.0), 1.4) + logpdf(Normal(0.0, 2.0), 0.7) +
        logpdf(truncated(Normal(0.0, 1.0); lower = 0.0), 0.3) +
        sum(
        logpdf.(
            reparameterise(
                NegativeBinomial; log_mean = 1.4 .+ 0.7 .* x,
                overdispersion = 0.3
            ), y
        )
    )
    @test logjoint(model, (level = 1.4, slope = 0.7, a = 0.3)) ≈ by_hand
    chain = sample(rng, model, NUTS(), 300; progress = false)
    @test mean(chain[:level]) ≈ 1.5 atol = 0.3
    @test mean(chain[:slope]) ≈ 0.8 atol = 0.4
end

@testitem "derivatives of many counts" setup = [ManyCounts] begin
    using ForwardDiff
    using ReparameterisedDistributions: _negbin_log, _negbin_log_grad,
        _negbin_mean, _negbin_mean_grad
    # The log-density written out, which holds in BigFloat for a > 0.
    function exact(means, y, a)
        return sum(zip(means, y); init = zero(a)) do (m, yi)
            up = sum(k -> log((1 + a * (k - 1)) / big(k)), 1:yi; init = zero(a))
            up - log1p(a * m) / a +
                (yi == 0 ? zero(m) : yi * (log(m) - log1p(a * m)))
        end
    end
    for (large, n) in ((false, 40), (true, 40), (false, 3))
        means, y = means_and_counts(n, large)
        # The switch to the form for a near-Poisson is at 1e-4.
        for a in (1.0e-9, 9.99e-5, 1.01e-4, 0.3, 8.0)
            by_mean(p) = _negbin_mean(y, p[2:end], p[1])
            by_log(p) = _negbin_log(y, p[2:end], p[1])
            true_mean = ForwardDiff.gradient([big(a); big.(means)]) do p
                exact(p[2:end], y, p[1])
            end
            true_log = [true_mean[1]; means .* true_mean[2:end]]
            for (f, f_grad, x, want) in (
                    (by_mean, _negbin_mean_grad, means, true_mean),
                    (by_log, _negbin_log_grad, log.(means), true_log),
                )
                value, g, g_a = f_grad(y, x, a)
                @test value ≈ f([a; x]) ≈ exact(big.(means), y, big(a))
                @test [g_a; g] ≈ want rtol = 1.0e-7
                @test ForwardDiff.gradient(f, [a; x]) ≈ want rtol = 1.0e-7
            end
        end
        # An overdispersion for each count.
        spreads = (0.3, 1.01e-4, 9.0e-5, 1.0e-9, 8.0, 5.0e3)
        as = [spreads[mod1(i, 6)] for i in 1:n]
        true_grad = ForwardDiff.gradient([big.(as); big.(means)]) do p
            sum(i -> exact(p[n + i], y[i], p[i]), 1:n)
        end
        true_log = [true_grad[1:n]; means .* true_grad[(n + 1):end]]
        for (f, f_grad, x, want) in (
                (_negbin_mean, _negbin_mean_grad, means, true_grad),
                (_negbin_log, _negbin_log_grad, log.(means), true_log),
            )
            value, g, g_a = f_grad(y, x, as)
            @test value ≈ f(y, x, as)
            @test [g_a; g] ≈ want rtol = 1.0e-7
            @test ForwardDiff.gradient(
                p -> f(y, p[(n + 1):end], p[1:n]), [as; x]
            ) ≈ want rtol = 1.0e-7
            zeros_a = last(f_grad(y, x, zero(as)))
            @test sum(zeros_a) ≈ last(f_grad(y, x, 0.0))
            @test ForwardDiff.gradient(a -> f(y, x, a), zero(as)) ≈ zeros_a
        end
        # At a = 0 the derivative by it is the limit from above.
        near = _negbin_mean_grad(y, means, 1.0e-12)
        at_zero = _negbin_mean_grad(y, means, 0.0)
        @test last(at_zero) ≈ last(near) rtol = 1.0e-6
        @test at_zero[2] ≈ y ./ means .- 1
        @test ForwardDiff.derivative(a -> _negbin_mean(y, means, a), 0.0) ≈
            last(at_zero)
    end
end
