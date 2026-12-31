@testitem "reparameterise: the moments are the parameters" begin
    using Distributions

    d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)

    # The whole point: `params` reports the moments, not the native (mu, sigma).
    @test params(d) == (8.0, 2.0)
    @test params(d) != params(native(d))

    # And the wrapper is a Distribution, so it can stand where one is expected.
    @test d isa Distribution
    @test d isa ReparameterisedDistributions.AbstractReparameterisedDistribution
end

@testitem "reparameterise: LogNormal(mean, sd) is the exact closed form" begin
    using Distributions

    m, s = 8.0, 2.0
    d = reparameterise(LogNormal; mean = m, sd = s)

    # Against the closed form worked by hand from the log-normal moments.
    s2 = log1p((s / m)^2)
    expected = LogNormal(log(m) - s2 / 2, sqrt(s2))
    @test native(d) ≈ expected

    # The conversion is exact, so the moments come back out.
    @test mean(d) ≈ m
    @test std(d) ≈ s
    @test var(d) ≈ s^2
end

@testitem "reparameterise: var and sd agree" begin
    using Distributions

    by_sd = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    by_var = reparameterise(LogNormal; mean = 8.0, var = 4.0)

    @test mean(by_var) ≈ mean(by_sd)
    @test var(by_var) ≈ var(by_sd)
    # The names differ, so the reported parameters differ: `var` is kept as the
    # parameter when that is how the distribution was specified.
    @test params(by_var) == (8.0, 4.0)
end

@testitem "reparameterise: the full Distributions interface delegates" begin
    using Distributions

    d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    nd = native(d)
    x = 7.5

    @test logpdf(d, x) ≈ logpdf(nd, x)
    @test pdf(d, x) ≈ pdf(nd, x)
    @test cdf(d, x) ≈ cdf(nd, x)
    @test logcdf(d, x) ≈ logcdf(nd, x)
    @test ccdf(d, x) ≈ ccdf(nd, x)
    @test logccdf(d, x) ≈ logccdf(nd, x)
    @test quantile(d, 0.4) ≈ quantile(nd, 0.4)
    @test insupport(d, x) == insupport(nd, x)
    @test minimum(d) == minimum(nd)
    @test maximum(d) == maximum(nd)
end

@testitem "reparameterise: rand draws from the native distribution" begin
    using Distributions, Random, Statistics

    d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    draws = rand(Xoshiro(1), d, 20_000)

    # The moments the distribution is named by are the moments it draws with.
    @test Statistics.mean(draws) ≈ 8.0 rtol = 0.05
    @test Statistics.std(draws) ≈ 2.0 rtol = 0.1
    @test all(>(0), draws)
end

@testitem "reparameterise: a single rand(rng, d) draw matches native" begin
    using Distributions, Random

    # The batched `rand(rng, d, n)` test above goes through Distributions.jl's
    # own n-sample machinery, which draws via `sampler(d)` rather than this
    # single-draw method. This exercises `Base.rand(rng::AbstractRNG, d)`
    # itself: reproducible for a seeded RNG, and identical to drawing from
    # the native distribution with the same seed, since it is exactly a
    # delegation to `rand(rng, native(d))`.
    d = reparameterise(Gamma; mean = 8.0, sd = 3.0)
    nd = native(d)

    @test rand(Xoshiro(1), d) == rand(Xoshiro(1), d)
    @test rand(Xoshiro(1), d) == rand(Xoshiro(1), nd)
    @test rand(Xoshiro(2), d) == rand(Xoshiro(2), nd)
    # A different seed gives a different draw, so the match above is not
    # merely because the distribution's density is trivial to draw from.
    @test rand(Xoshiro(1), d) != rand(Xoshiro(2), d)
end

@testitem "reparameterise: accepts an instance, taking only its family" begin
    using Distributions

    from_type = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    # The instance's own parameter values are irrelevant; only its family is
    # taken.
    from_instance = reparameterise(LogNormal(99.0, 99.0); mean = 8.0, sd = 2.0)

    @test from_instance == from_type
end

@testitem "reparameterise: rejects an unregistered parameterisation" begin
    using Distributions

    @test_throws ArgumentError reparameterise(
        LogNormal; shape = 2.0, rate = 1.0
    )
    @test_throws ArgumentError reparameterise(LogNormal)
end

@testitem "reparameterise: check_args validates the moments themselves" begin
    using Distributions

    # The conversion squares `sd / mean`, so a negative standard deviation maps
    # onto exactly the same VALID native LogNormal as its positive counterpart.
    # Checking only the native distribution would therefore let this through,
    # and the wrapper would report an `sd` of -1.0 while behaving as +1.0. The
    # moments have to be checked in their own coordinates.
    @test_throws DomainError reparameterise(LogNormal; mean = 8.0, sd = -1.0)
    @test_throws DomainError reparameterise(LogNormal; mean = -8.0, sd = 2.0)
    @test_throws DomainError reparameterise(LogNormal; mean = 8.0, sd = 0.0)
    @test_throws DomainError reparameterise(LogNormal; mean = 8.0, var = -4.0)
end

@testitem "reparameterise: an invalid point is -Inf, not an error and not a lie" begin
    using Distributions

    # `check_args = false` exists so a sampler exploring an unconstrained
    # parameter gets a density back at an invalid proposal rather than an
    # exception raised mid-gradient. That is a contract, so it is tested.
    for bad in (
            reparameterise(
                LogNormal; mean = 8.0, sd = -1.0,
                check_args = false
            ),
            reparameterise(
                LogNormal; mean = -8.0, sd = 2.0, check_args = false
            ),
            reparameterise(Gamma; mean = 8.0, sd = -1.0, check_args = false),
            reparameterise(Gamma; mean = 8.0, shape = -1.0, check_args = false),
            reparameterise(
                NegativeBinomial; mean = 10.0, overdispersion = -0.1,
                check_args = false
            ),
            reparameterise(
                NegativeBinomial; mean = -10.0, overdispersion = 0.1,
                check_args = false
            ),
        )
        @test logpdf(bad, 4.0) == -Inf
        @test pdf(bad, 4.0) == 0.0
    end

    # And the density must not merely be finite-but-wrong. A negative standard
    # deviation converts to a native distribution that is not just valid but
    # IDENTICAL to the one a positive standard deviation gives — so without the
    # guard the density would be finite, equal to the density at +sd, and the
    # sign would be unidentifiable. `valid_moments` guards before `native`
    # reaches that algebra, so it throws instead of returning the aliased
    # distribution; the wrapper refuses the invalid point either way.
    bad = reparameterise(LogNormal; mean = 8.0, sd = -1.0, check_args = false)
    good = reparameterise(LogNormal; mean = 8.0, sd = 1.0, check_args = false)
    @test_throws DomainError native(bad)
    @test logpdf(bad, 7.5) == -Inf
    @test isfinite(logpdf(good, 7.5))
end

@testitem "reparameterise: an overflowing moment does not throw either" begin
    using Distributions
    using ReparameterisedDistributions: valid_moments

    # Both are positive, but `scale = sd^2 / mean` overflows and
    # `shape = mean / scale` is 0, so `valid_moments` rejects the point.
    overflowed = reparameterise(
        Gamma; mean = 1.0e150, sd = 1.0e200,
        check_args = false
    )
    @test valid_moments(Gamma, Val((:mean, :sd)), (1.0e150, 1.0e200)) == false
    @test logpdf(overflowed, 4.0) == -Inf
    @test pdf(overflowed, 4.0) == 0.0
end

@testitem "valid_moments: false means no member of the family, checked first" begin
    using Distributions
    using ReparameterisedDistributions: to_native, valid_moments

    # `valid_moments` is checked before `to_native` ever runs, so `to_native`
    # itself never needs to guard: it is called only on parameters already
    # known valid, and always returns a concrete distribution, never
    # `nothing`.
    @test valid_moments(LogNormal, Val((:mean, :sd)), (8.0, -1.0)) == false
    @test valid_moments(LogNormal, Val((:mean, :sd)), (8.0, 1.0)) == true
    @test to_native(LogNormal, Val((:mean, :sd)), (8.0, 1.0)) isa LogNormal

    # The delegating `(mean, var)` methods must guard `var > 0` themselves,
    # before the `sqrt` inside the delegated `(mean, sd)` check — a negative
    # variance must come back `false`, not throw from inside `sqrt`.
    @test valid_moments(LogNormal, Val((:mean, :var)), (8.0, -4.0)) == false
    @test valid_moments(Gamma, Val((:mean, :var)), (8.0, -4.0)) == false
    @test valid_moments(Beta, Val((:mean, :var)), (0.3, -0.01)) == false
    @test valid_moments(InverseGaussian, Val((:mean, :var)), (3.0, -4.0)) ==
        false
    @test valid_moments(Weibull, Val((:mean, :var)), (8.0, -9.0)) == false
end

@testitem "loglikelihood: an invalid wrapper is guarded, not silently wrong" begin
    using Distributions

    # A negative sd gives the same native distribution as a positive one, so
    # without its own check `loglikelihood` would be finite and wrong.
    bad = reparameterise(LogNormal; mean = 8.0, sd = -1.0, check_args = false)
    obs = [7.5, 8.0, 9.0]

    @test loglikelihood(bad, obs) == -Inf
    @test loglikelihood(bad, obs) == sum(x -> logpdf(bad, x), obs)
end

@testitem "reparameterise: keyword order does not change the meaning" begin
    using Distributions

    # Julia keywords are order-insensitive everywhere else, and the package's
    # only public entry point must not be the exception.
    @test reparameterise(LogNormal; sd = 2.0, mean = 8.0) ==
        reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    @test reparameterise(Gamma; shape = 3.0, mean = 8.0) ==
        reparameterise(Gamma; mean = 8.0, shape = 3.0)
    @test reparameterise(NegativeBinomial; overdispersion = 0.1, mean = 10.0) ==
        reparameterise(NegativeBinomial; mean = 10.0, overdispersion = 0.1)
end

@testitem "reparameterise: the moment summaries are reported" begin
    using Distributions

    # A package sold on moments should be able to report its moments, rather
    # than reaching a Base generic and failing with an opaque `iterate` error.
    d = reparameterise(Gamma; mean = 8.0, sd = 3.0)
    nd = native(d)

    @test mode(d) ≈ mode(nd)
    @test modes(d) ≈ modes(nd)
    @test skewness(d) ≈ skewness(nd)
    @test kurtosis(d) ≈ kurtosis(nd)
    @test entropy(d) ≈ entropy(nd)
    @test mgf(d, 0.1) ≈ mgf(nd, 0.1)
    @test cf(d, 0.1) ≈ cf(nd, 0.1)
    @test cf(d, -0.3) ≈ cf(nd, -0.3)
    @test cf(d, 0.0) ≈ cf(nd, 0.0)
    @test median(d) ≈ median(nd)
    @test std(d) ≈ std(nd)
end

@testitem "reparameterise: parameters promote to a common type" begin
    using Distributions

    d = reparameterise(LogNormal; mean = 8, sd = 2.0)
    @test params(d) == (8.0, 2.0)
    @test eltype(params(d)) == Float64
end

@testitem "reparameterise: show round-trips the parameterisation" begin
    using Distributions

    d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    # Pinned to the exact string, not just a substring, so a fallback to
    # verbose default printing is caught even if it still happens to
    # contain "mean = 8.0" somewhere in the noise.
    @test sprint(show, d) == "reparameterise(LogNormal; mean = 8.0, sd = 2.0)"
end

@testitem "reparameterise: MIME text/plain show also reports the native distribution" begin
    using Distributions

    d = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    out = sprint(show, MIME("text/plain"), d)
    @test out ==
        "reparameterise(LogNormal; mean = 8.0, sd = 2.0)\n" *
        "  native: " * sprint(show, native(d))
    @test occursin("LogNormal", out)

    invalid = reparameterise(
        LogNormal; mean = 8.0, sd = -1.0, check_args = false
    )
    @test occursin(
        "invalid parameters", sprint(
            show, MIME("text/plain"),
            invalid
        )
    )
end

@testitem "reparameterise: the error for invalid values helps in a fit" begin
    using Distributions

    for D in (Gamma, NegativeBinomial)
        err = try
            reparameterise(D; mean = 4.0, sd = -1.0)
        catch e
            e
        end
        @test err isa DomainError
        @test err.val == (4.0, -1.0)
        @test occursin("`check_args = false`", err.msg)
    end
end

@testitem "reparameterise: the rebuild hook promotes like the front door" begin
    using Distributions

    # `_build` is the ecosystem's leaf-rebuild entry point, so a leaf rebuilt
    # from a mixed Int/Float tuple must not end up with an abstract
    # `NTuple{2, Real}` field — that would be boxed, type-unstable and hostile
    # to a gradient.
    d = ReparameterisedDistributions._build(
        LogNormal, Val((:mean, :sd)), (8, 2.0)
    )
    @test params(d) === (8.0, 2.0)
    @test eltype(params(d)) === Float64
    @test d == reparameterise(LogNormal; mean = 8.0, sd = 2.0)

    # And it canonicalises the names, so the hook cannot smuggle in an order the
    # front door would reject.
    @test ReparameterisedDistributions._build(
        LogNormal, Val((:sd, :mean)),
        (2.0, 8.0)
    ) == reparameterise(LogNormal; mean = 8.0, sd = 2.0)
end

@testitem "reparameterise: construction is fully inferred" begin
    using Distributions, Test

    # The names are type parameters of the result, so they must be inferred even
    # where the compiler cannot fold constants, as inside an AD tape.
    @noinline build(m::Float64, s::Float64) = reparameterise(
        LogNormal; mean = m, sd = s
    )
    @inferred build(8.0, 2.0)

    d = build(8.0, 2.0)
    @inferred native(d)
    @inferred logpdf(d, 7.5)
    @inferred mean(d)
end

@testitem "cdf/logcdf/ccdf/logccdf guard invalid moments without throwing or NaN partials" begin
    using Distributions, ForwardDiff

    finite_invalid = reparameterise(
        LogNormal; mean = -1.0, sd = -0.1, check_args = false
    )
    inf_invalid = reparameterise(
        LogNormal; mean = Inf, sd = 2.0, check_args = false
    )
    f32_invalid = reparameterise(
        LogNormal; mean = -1.0f0, sd = 2.0f0, check_args = false
    )

    for (d, T) in (
            (finite_invalid, Float64),
            (inf_invalid, Float64),
            (f32_invalid, Float32),
        )
        x = T(5.0)
        @test cdf(d, x) === zero(T)
        @test ccdf(d, x) === zero(T)
        @test logcdf(d, x) === T(-Inf)
        @test logccdf(d, x) === T(-Inf)
    end

    cens_finite = censored(finite_invalid, 50.0, Inf)
    cens_inf = censored(inf_invalid, 50.0, Inf)
    for cd in (cens_finite, cens_inf), x in (25.0, 50.0, 100.0)
        @test logpdf(cd, x) === -Inf
    end

    for θ in ([-1.0, 2.0], [Inf, 2.0])
        g_cdf = ForwardDiff.gradient(
            p -> cdf(
                reparameterise(
                    LogNormal; mean = p[1], sd = p[2], check_args = false
                ),
                5.0
            ),
            θ
        )
        g_logcdf = ForwardDiff.gradient(
            p -> logcdf(
                reparameterise(
                    LogNormal; mean = p[1], sd = p[2], check_args = false
                ),
                5.0
            ),
            θ
        )
        g_cens = ForwardDiff.gradient(
            p -> logpdf(
                censored(
                    reparameterise(
                        LogNormal; mean = p[1], sd = p[2], check_args = false
                    ),
                    5.0, Inf
                ),
                5.0
            ),
            θ
        )
        @test g_cdf == [0.0, 0.0]
        @test g_logcdf == [0.0, 0.0]
        @test g_cens == [0.0, 0.0]
    end
end

@testitem "Gamma and Beta cdf/ccdf/censored logpdf differentiate under ForwardDiff" begin
    using Distributions, ForwardDiff

    g_gamma = ForwardDiff.gradient(
        p -> cdf(
            reparameterise(Gamma; mean = p[1], sd = p[2], check_args = false),
            5.0
        ),
        [8.0, 3.0]
    )
    @test all(isfinite, g_gamma)
    @test all(!=(0), g_gamma)

    g_cens = ForwardDiff.gradient(
        p -> sum(
            x -> logpdf(
                censored(
                    reparameterise(
                        Gamma; mean = p[1], sd = p[2], check_args = false
                    ),
                    5.0, 11.0
                ),
                x
            ),
            [4.2, 7.1, 12.4]
        ),
        [8.0, 3.0]
    )
    @test all(isfinite, g_cens)
    @test all(!=(0), g_cens)

    g_beta = ForwardDiff.gradient(
        p -> logccdf(
            reparameterise(Beta; mean = p[1], sd = p[2], check_args = false),
            0.35
        ),
        [0.3, 0.1]
    )
    @test all(isfinite, g_beta)
    @test all(!=(0), g_beta)
end

@testitem "primal_distribution strips AD wrappers through map_params" begin
    using Distributions, ForwardDiff
    using EpiAwareADTools: primal_distribution as primal_dist

    d_dual = reparameterise(
        Gamma;
        sd = ForwardDiff.Dual(3.0, 0.0, 1.0),
        mean = ForwardDiff.Dual(8.0, 1.0, 0.0)
    )
    d_plain = primal_dist(d_dual)
    @test d_plain == reparameterise(Gamma; mean = 8.0, sd = 3.0)
    @test params(d_plain) === (8.0, 3.0)

    nested_mean = ForwardDiff.Dual(
        ForwardDiff.Dual(8.0, 1.0), ForwardDiff.Dual(0.0, 0.0)
    )
    nested_sd = ForwardDiff.Dual(
        ForwardDiff.Dual(3.0, 0.0), ForwardDiff.Dual(1.0, 0.0)
    )
    d_nested = reparameterise(Gamma; mean = nested_mean, sd = nested_sd)
    @test primal_dist(d_nested) === d_plain

    d_f32 = reparameterise(LogNormal; mean = 8.0f0, sd = 2.0f0)
    @test primal_dist(d_f32) === d_f32

    d_invalid = reparameterise(
        LogNormal; mean = ForwardDiff.Dual(-1.0, 1.0),
        sd = ForwardDiff.Dual(2.0, 0.0), check_args = false
    )
    @test params(primal_dist(d_invalid)) === (-1.0, 2.0)
end

@testitem "The support is known without a conversion" begin
    using Distributions
    # With invalid parameters, which have no native distribution.
    laws = (
        (Beta, (; mean = 2.0, sd = 0.1)), (Exponential, (; rate = -1.0)),
        (Gamma, (; mean = -1.0, sd = 1.0)),
        (InverseGaussian, (; mean = -1.0, sd = 1.0)),
        (LogNormal, (; mean = -1.0, sd = 1.0)),
        (SkewNormal, (; centre = 0.0, mass_below_centre = 2.0, scale = 1.0)),
        (Weibull, (; mean = -1.0, sd = 1.0)),
        (NegativeBinomial, (; mean = -1.0, overdispersion = 0.5)),
    )
    for (D, vals) in laws
        d = reparameterise(D; vals..., check_args = false)
        @test extrema(d) == extrema(D())
    end
end

@testitem "map_params rebuilds a law by its own parameters" begin
    using Distributions
    using EpiAwareADTools: map_params
    d = reparameterise(Gamma; sd = 3.0, mean = 8.0)
    seen = Float64[]
    @test map_params(x -> (push!(seen, x); x), d) === d
    @test seen == collect(params(d))
    @test (@inferred map_params(x -> 2x, d)) ==
        reparameterise(Gamma; mean = 16.0, sd = 6.0)
    # Mixed number types are promoted to one.
    mixed = map_params(x -> x == 3 ? big(x) : x, d)
    @test eltype(params(mixed)) == BigFloat
    @test params(mixed) == params(d)
    # A sampler can propose invalid values, which must not raise.
    @test params(map_params(-, d)) == (-8.0, -3.0)
    for cut in (truncated, censored)
        t = cut(d, 2.0, 12.0)
        @test map_params(identity, t) == t
    end
end

# ForwardDiff breaks a tie by the derivative, so the checks must not compare its
# numbers directly.
@testitem "Validity at exactly zero does not depend on the derivative" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    cases = (
        (LogNormal, (; mean = 8.0, sd = 0.0)),
        (Gamma, (; mean = 0.0, shape = 2.0)),
        (Gamma, (; rate = 0.0, shape = 2.0)),
        (Weibull, (; mean = 0.0, shape = 2.0)),
        (Weibull, (; mean = 8.0, shape = 0.0)),
        (Exponential, (; rate = 0.0)),
        (SkewNormal, (; centre = 0.0, mass_below_centre = 0.0, scale = 1.0)),
    )
    for (D, vals) in cases, slope in (-1.0, 1.0)
        at(t) = map(v -> iszero(v) ? slope * t : one(t) * v, vals)
        f(t) = logpdf(reparameterise(D; at(t)..., check_args = false), 0.7)
        out = ForwardDiff.derivative!(
            ForwardDiff.DiffResults.DiffResult(0.0, 0.0), f, 0.0
        )
        @test ForwardDiff.DiffResults.value(out) == -Inf
        @test ForwardDiff.DiffResults.derivative(out) == 0
        @test_throws DomainError ForwardDiff.derivative(0.0) do t
            logpdf(reparameterise(D; at(t)...), 0.7)
        end
    end
    # No overdispersion is valid: it is the Poisson.
    for slope in (-1.0, 1.0)
        f(t) = logpdf(
            reparameterise(
                NegativeBinomial; mean = 5.0, overdispersion = slope * t
            ), 3
        )
        # d/da at a = 0 is ((y - mean)^2 - y) / 2.
        @test ForwardDiff.derivative(f, 0.0) ≈ slope * 0.5
    end
end
