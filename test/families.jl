@testitem "Gamma(mean, sd): exact closed form" begin
    using Distributions

    m, s = 8.0, 3.0
    d = reparameterise(Gamma; mean = m, sd = s)

    # A Gamma(shape, scale) has mean = shape * scale and var = shape * scale^2,
    # so scale = var / mean and shape = mean^2 / var.
    scale = s^2 / m
    shape = m^2 / s^2
    @test native(d) ≈ Gamma(shape, scale)

    # The conversion is exact, so the moments come back out.
    @test params(d) == (m, s)
    @test mean(d) ≈ m
    @test std(d) ≈ s
    @test var(d) ≈ s^2
end

@testitem "Gamma(mean, var) agrees with Gamma(mean, sd)" begin
    using Distributions

    by_sd = reparameterise(Gamma; mean = 8.0, sd = 3.0)
    by_var = reparameterise(Gamma; mean = 8.0, var = 9.0)

    @test native(by_var) ≈
        native(by_sd)
    @test params(by_var) == (8.0, 9.0)
end

@testitem "Gamma(mean, shape): only the scale is derived" begin
    using Distributions

    m, shape = 8.0, 3.0
    d = reparameterise(Gamma; mean = m, shape = shape)

    # The shape is native; the scale is mean / shape.
    @test native(d) ≈ Gamma(shape, m / shape)
    @test params(d) == (m, shape)
    @test mean(d) ≈ m
    # The implied standard deviation follows from the shape.
    @test std(d) ≈ m / sqrt(shape)
end

@testitem "Weibull(mean, shape): only the scale is derived" begin
    using Distributions

    # Shapes where Γ(1 + 1 / shape) is known: 1, sqrt(π) / 2 and 2.
    for (shape, scale) in ((1.0, 8.0), (2.0, 16 / sqrt(pi)), (0.5, 4.0))
        d = reparameterise(Weibull; mean = 8.0, shape)
        @test native(d) ≈ Weibull(shape, scale)
        @test params(d) == (8.0, shape)
    end
    # The same law as by the standard deviation.
    d = reparameterise(Weibull; mean = 8.0, sd = 3.0)
    by_shape = reparameterise(Weibull; mean = 8.0, shape = shape(native(d)))
    @test std(by_shape) ≈ 3.0
    @test logpdf(by_shape, 5.0) ≈ logpdf(d, 5.0)
    d = reparameterise(Weibull; mean = 8.0f0, shape = 3.0f0)
    @test logpdf(d, 5.0f0) isa Float32

    # Γ overflows here, and its log does not.
    d = reparameterise(Weibull; mean = 1.0e300, shape = 0.0058)
    @test isfinite(logpdf(d, 1.0))
    # The scale is 0 at these, or the shape is not finite.
    for vals in ((1.0, 0.001), (1.0, 1.0e-320), (1.0, Inf), (Inf, 2.0))
        bad(; kw...) = reparameterise(
            Weibull; mean = vals[1], shape = vals[2], kw...
        )
        @test_throws DomainError bad()
        @test logpdf(bad(; check_args = false), 5.0) == -Inf
    end
end

@testitem "Exponential(rate): the native scale inverted" begin
    using Distributions

    rate = 0.5
    d = reparameterise(Exponential; rate = rate)

    # The native Exponential(θ) takes the scale, θ = 1 / rate.
    @test native(d) ≈ Exponential(1 / rate)
    @test params(d) == (rate,)
    @test mean(d) ≈ 1 / rate
end

@testitem "Gamma(rate, shape): the reciprocal of (mean, shape)" begin
    using Distributions

    rate, shape = 0.5, 2.0
    d = reparameterise(Gamma; shape = shape, rate = rate)

    # The shape is native; the scale is 1 / rate.
    @test native(d) ≈ Gamma(shape, 1 / rate)
    # The names sort alphabetically ('r' < 's'), so `params` reports
    # (rate, shape) regardless of the keyword order at the call site.
    @test params(d) == (rate, shape)
    @test mean(d) ≈ shape / rate
end

@testitem "SkewNormal(centre, scale, mass_below_centre): the tail-probability form" begin
    using Distributions

    centre, scale, m = 0.0, 1.0, 0.3
    d = reparameterise(
        SkewNormal; centre = centre, scale = scale,
        mass_below_centre = m
    )

    # alpha = tan(pi * (1/2 - m)) is the exact inverse of
    # P(X < centre) = 1/2 - atan(alpha) / pi for the untruncated family.
    alpha = tan(pi * (1 / 2 - m))
    @test native(d) ≈ SkewNormal(centre, scale, alpha)

    # Names sort alphabetically ('c' < 'm' < 's'), so `params` reports
    # (centre, mass_below_centre, scale) regardless of call-site order.
    @test params(d) == (centre, m, scale)

    # Distributions.jl has no `cdf` for SkewNormal (Owen's T is not
    # implemented there), so the elicited mass is checked against the closed
    # form directly rather than via `cdf(d, centre)`, which would MethodError
    # for a native SkewNormal too.
    @test 1 / 2 - atan(alpha) / pi ≈ m rtol = 1.0e-12
end

@testitem "SkewNormal: a symmetric (m = 1/2) elicitation gives alpha = 0" begin
    using Distributions

    # Half the mass below the centre is the symmetric case: no skew.
    d = reparameterise(
        SkewNormal; centre = 1.0, scale = 2.0,
        mass_below_centre = 0.5
    )
    _, _, alpha = params(native(d))
    @test alpha ≈ 0.0 atol = 1.0e-12
    @test mean(d) ≈ 1.0
end

@testitem "SkewNormal: the closed form validates its moments" begin
    using Distributions

    @test_throws DomainError reparameterise(
        SkewNormal; centre = 0.0,
        scale = -1.0, mass_below_centre = 0.3
    )
    @test_throws DomainError reparameterise(
        SkewNormal; centre = 0.0,
        scale = 1.0, mass_below_centre = 0.0
    )
    @test_throws DomainError reparameterise(
        SkewNormal; centre = 0.0,
        scale = 1.0, mass_below_centre = 1.0
    )
end

@testitem "SkewNormal is usable through the density/sampling Distributions interface" begin
    using Distributions, Random, Statistics

    d = reparameterise(
        SkewNormal; centre = 0.0, scale = 1.0,
        mass_below_centre = 0.3
    )
    nd = native(d)

    # cdf/quantile are not exercised here: Distributions.jl does not
    # implement them for SkewNormal at all, native or wrapped.
    @test logpdf(d, 0.5) ≈ logpdf(nd, 0.5)
    @test pdf(d, 0.5) ≈ pdf(nd, 0.5)
    @test mean(d) ≈ mean(nd)
    @test var(d) ≈ var(nd)

    draws = rand(Xoshiro(1), d, 20_000)
    @test Statistics.mean(draws) ≈ mean(d) rtol = 0.05
end

@testitem "Beta(mean, sd): exact closed form" begin
    using Distributions

    m, s = 0.3, 0.1
    d = reparameterise(Beta; mean = m, sd = s)

    # nu = mean * (1 - mean) / var - 1; alpha = mean * nu, beta = (1-mean)*nu.
    nu = m * (1 - m) / s^2 - 1
    @test native(d) ≈ Beta(m * nu, (1 - m) * nu)

    # The conversion is exact, so the moments come back out.
    @test params(d) == (m, s)
    @test mean(d) ≈ m
    @test std(d) ≈ s rtol = 1.0e-10
    @test var(d) ≈ s^2 rtol = 1.0e-10
end

@testitem "Beta(mean, var) agrees with Beta(mean, sd)" begin
    using Distributions

    by_sd = reparameterise(Beta; mean = 0.3, sd = 0.1)
    by_var = reparameterise(Beta; mean = 0.3, var = 0.01)

    @test native(by_var) ≈ native(by_sd)
    @test params(by_var) == (0.3, 0.01)
end

@testitem "Beta: the closed form validates its moments" begin
    using Distributions

    # Out of (0, 1).
    @test_throws DomainError reparameterise(Beta; mean = 0.0, sd = 0.1)
    @test_throws DomainError reparameterise(Beta; mean = 1.0, sd = 0.1)
    @test_throws DomainError reparameterise(Beta; mean = -0.1, sd = 0.1)
    @test_throws DomainError reparameterise(Beta; mean = 0.3, sd = -0.1)

    # A Beta's variance cannot exceed mean * (1 - mean), the variance of a
    # Bernoulli with the same mean: mean = 0.5 caps the variance at 0.25, so a
    # standard deviation of 0.5 is too wide for any Beta to have this mean.
    @test_throws DomainError reparameterise(Beta; mean = 0.5, sd = 0.5)
    @test_throws DomainError reparameterise(Beta; mean = 0.5, var = 0.3)

    # Just inside the bound is valid.
    @test reparameterise(Beta; mean = 0.5, sd = 0.49) isa
        ReparameterisedDistributions.Reparameterised
end

@testitem "Beta is usable through the density/sampling Distributions interface" begin
    using Distributions, Random, Statistics

    d = reparameterise(Beta; mean = 0.3, sd = 0.1)
    nd = native(d)

    @test logpdf(d, 0.4) ≈ logpdf(nd, 0.4)
    @test cdf(d, 0.4) ≈ cdf(nd, 0.4)
    @test quantile(d, 0.4) ≈ quantile(nd, 0.4)
    @test mean(d) ≈ mean(nd)
    @test var(d) ≈ var(nd)

    draws = rand(Xoshiro(1), d, 20_000)
    @test Statistics.mean(draws) ≈ mean(d) rtol = 0.05
end

@testitem "InverseGaussian(mean, sd): exact closed form" begin
    using Distributions

    m, s = 3.0, 2.0
    d = reparameterise(InverseGaussian; mean = m, sd = s)

    # The native `InverseGaussian(mu, lambda)` is already keyed on the mean;
    # var = mu^3 / lambda gives lambda = mean^3 / var.
    lambda = m^3 / s^2
    @test native(d) ≈ InverseGaussian(m, lambda)

    @test params(d) == (m, s)
    @test mean(d) ≈ m
    @test std(d) ≈ s rtol = 1.0e-10
    @test var(d) ≈ s^2 rtol = 1.0e-10
end

@testitem "InverseGaussian(mean, var) agrees with InverseGaussian(mean, sd)" begin
    using Distributions

    by_sd = reparameterise(InverseGaussian; mean = 3.0, sd = 2.0)
    by_var = reparameterise(InverseGaussian; mean = 3.0, var = 4.0)

    @test native(by_var) ≈ native(by_sd)
    @test params(by_var) == (3.0, 4.0)
end

@testitem "InverseGaussian: the closed form validates its moments" begin
    using Distributions

    @test_throws DomainError reparameterise(
        InverseGaussian; mean = -3.0,
        sd = 2.0
    )
    @test_throws DomainError reparameterise(
        InverseGaussian; mean = 0.0,
        sd = 2.0
    )
    @test_throws DomainError reparameterise(
        InverseGaussian; mean = 3.0,
        sd = -2.0
    )
    @test_throws DomainError reparameterise(
        InverseGaussian; mean = 3.0,
        var = -4.0
    )
end

@testitem "InverseGaussian is usable through the density/sampling Distributions interface" begin
    using Distributions, Random, Statistics

    d = reparameterise(InverseGaussian; mean = 3.0, sd = 2.0)
    nd = native(d)

    @test logpdf(d, 2.0) ≈ logpdf(nd, 2.0)
    @test cdf(d, 2.0) ≈ cdf(nd, 2.0)
    @test quantile(d, 0.4) ≈ quantile(nd, 0.4)
    @test mean(d) ≈ mean(nd)
    @test var(d) ≈ var(nd)

    draws = rand(Xoshiro(1), d, 20_000)
    @test Statistics.mean(draws) ≈ mean(d) rtol = 0.05
end

@testitem "NegativeBinomial(mean, overdispersion): the epi parameterisation" begin
    using Distributions

    m, a = 10.0, 0.1
    d = reparameterise(NegativeBinomial; mean = m, overdispersion = a)

    # The defining relation is var = mean + a * mean^2, so a is the excess
    # variance relative to a Poisson.
    @test mean(d) ≈ m
    @test var(d) ≈ m + a * m^2 rtol = 1.0e-10

    # Against the native parameters worked by hand: r = 1/a, p = 1/(1 + a*mean).
    @test native(d) ≈
        NegativeBinomial(1 / a, 1 / (1 + a * m))

    @test params(d) == (m, a)
end

@testitem "NegativeBinomial(mean, dispersion): the reciprocal convention" begin
    using Distributions

    m, k = 10.0, 2.0
    d = reparameterise(NegativeBinomial; mean = m, dispersion = k)

    # The defining relation is var = mean + mean^2 / dispersion, the reciprocal
    # of the overdispersion convention's var = mean + overdispersion * mean^2.
    @test mean(d) ≈ m
    @test var(d) ≈ m + m^2 / k rtol = 1.0e-10

    # Against the native parameters worked by hand: r = dispersion,
    # p = dispersion / (dispersion + mean).
    @test native(d) ≈ NegativeBinomial(k, k / (k + m))

    # The two conventions are reciprocals, so equal spread comes from
    # `dispersion = 1 / overdispersion`.
    a = 1 / k
    @test native(d) ≈
        native(reparameterise(NegativeBinomial; mean = m, overdispersion = a))

    # The names sort alphabetically ('d' < 'm'), so `params` reports
    # (dispersion, mean) regardless of the keyword order at the call site.
    @test params(d) == (k, m)
    @test params(reparameterise(NegativeBinomial; dispersion = k, mean = m)) ==
        (k, m)
end

@testitem "NegativeBinomial: larger dispersion approaches the Poisson" begin
    using Distributions

    m = 10.0
    # As dispersion -> Inf the variance falls to the mean, the Poisson limit —
    # the opposite direction from the overdispersion convention, where the
    # limit is `a -> 0`.
    @test var(
        reparameterise(
            NegativeBinomial; mean = m,
            dispersion = 1.0e6
        )
    ) ≈ m rtol = 1.0e-4
    @test var(
        reparameterise(
            NegativeBinomial; mean = m,
            dispersion = 2.0
        )
    ) > m

    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = m,
        dispersion = 0.0
    )
    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = m,
        dispersion = -1.0
    )
end

@testitem "NegativeBinomial stays DISCRETE" begin
    using Distributions

    d = reparameterise(NegativeBinomial; mean = 10.0, overdispersion = 0.1)

    # The wrapper takes its value support from the family it wraps, so a
    # discrete family does not silently become continuous.
    @test d isa DiscreteUnivariateDistribution
    @test Distributions.value_support(typeof(d)) == Discrete
    @test insupport(d, 3)
    @test !insupport(d, 3.5)

    # And a continuous family stays continuous.
    c = reparameterise(LogNormal; mean = 8.0, sd = 2.0)
    @test c isa ContinuousUnivariateDistribution
end

@testitem "NegativeBinomial(mean, sd) and (mean, var)" begin
    using ReparameterisedDistributions, Distributions

    m, s = 8.0, 5.0
    ref = reparameterise(
        NegativeBinomial; mean = m, overdispersion = (s^2 - m) / m^2
    )
    ys = [0, 3, 8, 40]
    for d in (
            reparameterise(NegativeBinomial; mean = m, sd = s),
            reparameterise(NegativeBinomial; mean = m, var = s^2),
        )
        @test mean(d) == m
        @test std(d) ≈ s
        @test logpdf.(d, ys) ≈ logpdf.(ref, ys)
        @test loglikelihood(d, ys) ≈ loglikelihood(ref, ys)
        @test logccdf.(d, ys) ≈ logccdf.(ref, ys)
        @test quantile(d, 0.9) == quantile(ref, 0.9)
        @test rand(d) isa Integer
    end
    # A variance at the mean is the Poisson, and one below it is no
    # NegativeBinomial.
    limit = reparameterise(NegativeBinomial; mean = 3.0, var = 3.0)
    @test logpdf.(limit, ys) ≈ logpdf.(Poisson(3.0), ys)
    for kw in ((; sd = 2.0), (; var = 4.0))
        @test_throws "variance must be at least the mean" reparameterise(
            NegativeBinomial; mean = m, kw...
        )
    end
    for (mean, sd) in ((m, 2.0), (m, -5.0), (0.0, 1.0), (-m, 5.0), (m, Inf))
        d = reparameterise(NegativeBinomial; mean, sd, check_args = false)
        @test logpdf(d, 3) == -Inf
        @test loglikelihood(d, ys) == -Inf
        @test cdf(d, 3) == 0
    end
end

@testitem "Normal(mean, sd) and (mean, var)" begin
    using ReparameterisedDistributions, Distributions

    ref = Normal(-8.0, 3.0)
    for d in (
            reparameterise(Normal; mean = -8.0, sd = 3.0),
            reparameterise(Normal; mean = -8.0, var = 9.0),
        )
        @test native(d) == ref
        @test logpdf(d, -4.0) == logpdf(ref, -4.0)
        @test logcdf(d, -4.0) ≈ logcdf(ref, -4.0)
        @test extrema(d) == (-Inf, Inf)
        cut = truncated(d; lower = -9.0)
        @test logpdf(cut, -4.0) ≈ logpdf(truncated(ref; lower = -9.0), -4.0)
    end
    for (mean, sd) in ((0.0, 0.0), (0.0, -1.0), (Inf, 1.0), (0.0, Inf))
        d = reparameterise(Normal; mean, sd, check_args = false)
        @test logpdf(d, 1.0) == -Inf
    end
end

@testitem "NegativeBinomial: smaller overdispersion approaches the Poisson" begin
    using Distributions

    m = 10.0
    # As a -> 0 the variance falls to the mean, which is the Poisson limit.
    @test var(
        reparameterise(
            NegativeBinomial; mean = m,
            overdispersion = 1.0e-6
        )
    ) ≈ m rtol = 1.0e-4
    @test var(
        reparameterise(
            NegativeBinomial; mean = m,
            overdispersion = 0.5
        )
    ) > m

    # The limit itself is the Poisson.
    limit = reparameterise(NegativeBinomial; mean = m, overdispersion = 0.0)
    @test logpdf(limit, 7) ≈ logpdf(Poisson(m), 7)
end

@testitem "the closed forms validate their moments" begin
    using Distributions

    @test_throws DomainError reparameterise(Gamma; mean = 8.0, sd = -1.0)
    @test_throws DomainError reparameterise(Gamma; mean = -8.0, sd = 1.0)
    @test_throws DomainError reparameterise(Gamma; mean = 8.0, shape = -1.0)
    @test_throws DomainError reparameterise(Gamma; mean = 8.0, var = -1.0)
    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = -1.0,
        overdispersion = 0.1
    )
    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = 10.0,
        overdispersion = -0.1
    )
    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = -1.0,
        dispersion = 2.0
    )
    @test_throws DomainError reparameterise(
        NegativeBinomial; mean = 10.0,
        dispersion = -2.0
    )
    @test_throws DomainError reparameterise(Exponential; rate = -0.5)
    @test_throws DomainError reparameterise(Exponential; rate = 0.0)
    @test_throws DomainError reparameterise(Gamma; shape = 2.0, rate = -0.5)
    @test_throws DomainError reparameterise(Gamma; shape = -2.0, rate = 0.5)
    @test_throws DomainError reparameterise(Beta; mean = 0.5, sd = 0.5)
    @test_throws DomainError reparameterise(Beta; mean = 1.5, sd = 0.1)
    @test_throws DomainError reparameterise(
        InverseGaussian; mean = -3.0,
        sd = 2.0
    )
    @test_throws DomainError reparameterise(
        InverseGaussian; mean = 3.0,
        sd = -2.0
    )
end

@testitem "the closed forms are usable through the Distributions interface" begin
    using Distributions, Random, Statistics

    for d in (
            reparameterise(Gamma; mean = 8.0, sd = 3.0),
            reparameterise(Gamma; mean = 8.0, shape = 3.0),
            reparameterise(NegativeBinomial; mean = 10.0, overdispersion = 0.1),
            reparameterise(NegativeBinomial; mean = 10.0, dispersion = 5.0),
            reparameterise(Exponential; rate = 0.5),
            reparameterise(Gamma; shape = 3.0, rate = 0.5),
            reparameterise(Beta; mean = 0.3, sd = 0.1),
            reparameterise(InverseGaussian; mean = 3.0, sd = 2.0),
            reparameterise(Weibull; mean = 8.0, shape = 3.0),
        )
        nd = native(d)
        x = minimum(d) == 0 ? 4 : 4.0

        @test logpdf(d, x) ≈ logpdf(nd, x)
        @test cdf(d, x) ≈ cdf(nd, x)
        @test quantile(d, 0.4) ≈ quantile(nd, 0.4)
        @test mean(d) ≈ mean(nd)
        @test var(d) ≈ var(nd)

        # And it draws with the moments it is named by.
        draws = rand(Xoshiro(1), d, 20_000)
        @test Statistics.mean(draws) ≈ mean(d) rtol = 0.05
    end
end

@testitem "Beta and InverseGaussian: construction is fully inferred" begin
    using Distributions, Test

    # As for LogNormal in test/reparameterise.jl, behind a function boundary so
    # that the compiler cannot fold constants through it.
    @noinline build_beta(m::Float64, s::Float64) = reparameterise(
        Beta; mean = m, sd = s
    )
    @inferred build_beta(0.3, 0.1)
    db = build_beta(0.3, 0.1)
    @inferred native(db)
    @inferred logpdf(db, 0.4)
    @inferred mean(db)

    @noinline build_ig(m::Float64, s::Float64) = reparameterise(
        InverseGaussian; mean = m, sd = s
    )
    @inferred build_ig(3.0, 2.0)
    dig = build_ig(3.0, 2.0)
    @inferred native(dig)
    @inferred logpdf(dig, 2.0)
    @inferred mean(dig)
end

@testitem "every registered to_native is concrete, never a Nothing union" begin
    using Distributions, Test
    import ReparameterisedDistributions as RD

    # A `to_native` that can return `nothing` gives Enzyme reverse mode a
    # silently wrong gradient on x86_64. `@inferred` on the density does not
    # catch it, because the outer return type is still concrete, so this checks
    # the return type of every registered `to_native`.
    #
    # A signature with a `where` is not one registered pair, so it is skipped,
    # and the number of them is checked below. The family and names are read by
    # dispatch, because on Julia 1.14 `Type{LogNormal}` is no longer a
    # `DataType` to filter on.
    _family(::Type{Type{D}}) where {D} = D
    _family(_) = nothing
    _names(::Type{Val{names}}) where {names} = names
    _names(_) = nothing
    function _registered_pairs(f)
        pairs = Tuple{Any, Any}[]
        for m in methods(f)
            # Skip any test-only registration made from another test item.
            m.module === RD || continue
            m.sig isa UnionAll && continue
            D = _family(m.sig.parameters[2])
            names = _names(m.sig.parameters[3])
            D isa Type && names isa Tuple{Vararg{Symbol}} || continue
            push!(pairs, (D, names))
        end
        return pairs
    end

    registered = _registered_pairs(RD.to_native)

    # Only the fallback and the method for a variance have a `where`. The
    # NegativeBinomial has its own method for a variance.
    for f in (RD.to_native, RD.valid_moments)
        @test count(m -> m.module === RD && m.sig isa UnionAll, methods(f)) == 2
    end

    # Guard the guard: if the extraction above silently matched nothing, the
    # loop below would pass vacuously.
    @test length(registered) == 16

    # A `to_native` registered with no matching `valid_moments` compiles and
    # passes every check above: the 3-arg fallback reports it always valid,
    # so the omission is silent rather than caught here or at construction.
    @test issetequal(registered, _registered_pairs(RD.valid_moments))

    # One method gives a family with a `(:mean, :sd)` form its variance form.
    by_sd = [D for (D, names) in registered if names == (:mean, :sd)]
    @test length(by_sd) == 7
    union!(registered, [(D, (:mean, :var)) for D in by_sd])

    for (D, names) in registered
        args = (Type{D}, Val{names}, NTuple{length(names), Float64})
        rts = Base.return_types(RD.to_native, args)
        @test length(rts) == 1
        rt = only(rts)
        @test !(Nothing <: rt)
        @test rt <: D
        @test isconcretetype(rt)
    end

    # `to_native`'s own return type is not the whole invariant: a call site
    # could still re-check `valid_moments` and bind a `Union{Nothing, D}`
    # itself before converting, with `to_native` staying concrete throughout.
    # For example, this passes the check above while reinstating the bug:
    #
    #   nd = valid_moments(D, Val(names), d.vals) ?
    #        to_native(D, Val(names), d.vals) : nothing
    #   nd === nothing && return -Inf
    #
    # so scan the differentiated call sites' own typed IR directly for any
    # slot or SSA value whose type is a `Union` containing `Nothing`.
    # `optimize = false` is load-bearing: optimised IR union-splits the same
    # way `@inferred` does and would miss exactly this.
    function _nothing_unions(f, tt)
        ci, = only(code_typed(f, tt; optimize = false))
        ts = vcat(
            collect(something(ci.slottypes, [])),
            collect(ci.ssavaluetypes)
        )
        return filter(t -> t isa Union && Nothing <: t, ts)
    end

    for d in (
            reparameterise(
                NegativeBinomial; mean = 10.0,
                overdispersion = 0.1
            ),
            reparameterise(LogNormal; mean = 8.0, sd = 2.0),
            reparameterise(Weibull; mean = 8.0, sd = 3.0),
        )
        @test isempty(_nothing_unions(logpdf, (typeof(d), Float64)))
        @test isempty(_nothing_unions(pdf, (typeof(d), Float64)))
        @test isempty(
            _nothing_unions(
                loglikelihood,
                (typeof(d), Vector{Float64})
            )
        )
        @test isempty(_nothing_unions(native, (typeof(d),)))
    end
end
