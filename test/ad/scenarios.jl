# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Per-backend AD gradient test items. Each backend is its own `@testitem`,
# tagged so the per-backend CI can select it with a tag filter (e.g.
# `julia test/ad/runtests.jl enzyme_reverse`). The harness wiring lives in the
# managed `setup.jl`; the SCENARIOS come from the package's own `ADFixtures`
# registry. This starter seed is generated from `_AD_BACKENDS` (the kit's
# single source of truth for the AD infra) at scaffold time, so it covers
# every backend the kit knows about; add/trim backends and categories to
# match the package afterwards (this file is write-once).

@testitem "ForwardDiff gradients (marginal)" tags = [:ad, :forwarddiff] setup = [ADHelpers] begin
    test_working_backend("ForwardDiff")
end

@testitem "ReverseDiff (tape) gradients (marginal)" tags = [:ad, :reversediff] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (tape)")
end

@testitem "ReverseDiff (compiled) gradients (marginal)" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    test_working_backend("ReverseDiff (compiled)")
end

@testitem "Enzyme forward gradients (marginal)" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    test_working_backend("Enzyme forward")
end

@testitem "Enzyme reverse gradients (marginal)" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    test_working_backend("Enzyme reverse")
end

@testitem "Mooncake reverse gradients (marginal)" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    test_working_backend("Mooncake reverse")
end

@testitem "Mooncake forward gradients (marginal)" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    test_working_backend("Mooncake forward")
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags=[:ad, :forwarddiff] setup=[ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end

# Regression check for second-order differentiation through the Weibull numeric
# path under `EnzymeRules.inactive` (`ReparameterisedDistributionsEnzymeExt`).
# Forward-over-forward Enzyme now computes the exact Hessian; reverse-mode
# Enzyme still hits an upstream `EnzymeInternalError`. Covers both modes in one
# item so either per-backend CI job (`enzyme_forward`/`enzyme_reverse`) runs it.
#
# Deliberately NOT testing the Mooncake side here or anywhere else in
# this package: `SecondOrder(AutoForwardDiff(), AutoMooncake())` over
# this same path does not raise a catchable Julia exception — it
# ABORTS THE WHOLE PROCESS (`Abort trap: 6`, an LLVM assertion inside
# Mooncake's Enzyme-derived rule compiler; see
# `ReparameterisedDistributionsMooncakeExt`'s comment). `@test_broken`
# cannot catch a process abort, so exercising that combination here
# would take down this CI job with no diagnostic. It is documented,
# never executed.
@testitem "Weibull(mean, sd) Hessian under Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    f(θ) = ADFixtures._weibull_meansd_loglik(θ, ADFixtures._OBS)
    θ = [8.0, 3.0]
    H_ref = DifferentiationInterface.hessian(f, ADTypes.AutoForwardDiff(), θ)
    fwd = ADTypes.AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Forward))
    @test DifferentiationInterface.hessian(f, fwd, θ) ≈ H_ref rtol = 1.0e-6 atol = 1.0e-6
    rev = ADTypes.AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    @test_broken DifferentiationInterface.hessian(f, rev, θ) isa AbstractMatrix
end

# A tape recorded at one point and replayed at others. ReverseDiff keeps the
# branches it recorded, so a density that chooses its formula from the parameters
# has to be one step on the tape. The points take different formulas.
@testitem "NegativeBinomial on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: reparameterise
    counts = [0, 3, 100]
    by_a(x) = reparameterise(
        ADFixtures.NegativeBinomial; mean = x[1], overdispersion = x[2],
        check_args = false
    )
    by_k(x) = reparameterise(
        ADFixtures.NegativeBinomial; mean = x[1], dispersion = 1 / x[2],
        check_args = false
    )
    points = (
        [101.0, 0.005], [5.0, 0.5], [1000.0, 0.1], [300.0, 0.1], [150.0, 0.005],
        [100.0, 1.0e-12], [1.0e16, 2.0], [0.01, 3.0], [-1.0, 0.5], [3.0, -0.5],
    )
    @testset "$(name)" for (name, f) in (
            ("logpdf", x -> sum(y -> ADFixtures.logpdf(by_a(x), y), counts)),
            ("dispersion", x -> ADFixtures.logpdf(by_k(x), 100)),
            ("loglikelihood", x -> ADFixtures.loglikelihood(by_a(x), counts)),
            ("one parameter", x -> ADFixtures.logpdf(by_a((x[1], 0.3)), 100)),
        )
        for start in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
            for x in points
                g = ReverseDiff.gradient!(similar(x), tape, x)
                @test g ≈ ForwardDiff.gradient(f, x)
            end
        end
    end
    # The Poisson limit, where a parameter is at the edge of its range. At
    # a = 0 the slope in `a` is ((y - mean)^2 - y) / 2.
    @testset "Poisson limit" begin
        by_dispersion(x) = reparameterise(
            ADFixtures.NegativeBinomial; mean = x[1], dispersion = x[2],
            check_args = false
        )
        by_minus_a(x) = by_a((x[1], -x[2]))
        for (build, start, x, slope) in (
                (by_a, [8.0, 0.5], [8.0, 0.0], -3.0),
                (by_minus_a, [8.0, -0.5], [8.0, 0.0], 3.0),
                (by_dispersion, [8.0, 2.0], [8.0, Inf], 0.0),
            )
            f = x -> ADFixtures.logpdf(build(x), 7)
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
            out = ReverseDiff.DiffResults.GradientResult(x)
            ReverseDiff.gradient!(out, tape, x)
            @test ReverseDiff.DiffResults.value(out) ≈ f(x)
            @test ReverseDiff.DiffResults.gradient(out) ≈ [-0.125, slope]
            @test ForwardDiff.gradient(f, x) ≈ [-0.125, slope]
        end
    end
end

# The same for Weibull, whose shape comes from a root-find.
@testitem "Weibull on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: reparameterise
    by_sd(x) = reparameterise(ADFixtures.Weibull; mean = x[1], sd = x[2])
    by_var(x) = reparameterise(ADFixtures.Weibull; mean = x[1], var = x[2])
    points = ([8.0, 3.0], [8.0, 1.0], [5.0, 4.0], [1.0, 6.0], [74.9, 1.08])
    @testset "$(name)" for (name, f) in (
            ("sd", x -> ADFixtures.logpdf(by_sd(x), 7.0)),
            ("var", x -> ADFixtures.logpdf(by_var(x), 7.0)),
            ("cdf", x -> ADFixtures.cdf(by_sd(x), 7.0)),
        )
        for start in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
            for x in points
                g = ReverseDiff.gradient!(similar(x), tape, x)
                @test g ≈ ForwardDiff.gradient(f, x) rtol = 1.0e-6
            end
        end
    end
end

# Float32 also changes formula at a small sd, near 0.0257 times the mean.
@testitem "Weibull in Float32 on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: reparameterise
    f(x) = ADFixtures.logpdf(
        reparameterise(ADFixtures.Weibull; mean = x[1], sd = x[2]), 1.0f0
    )
    points = ([1.0f0, 0.02f0], [1.0f0, 0.03f0], [1.0f0, 0.5f0], [1.1f0, 0.2f0])
    for start in points
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
        for x in points
            g = ReverseDiff.gradient!(similar(x), tape, x)
            @test g ≈ ForwardDiff.gradient(f, x) rtol = 1.0f-3
        end
    end
end

# Every family and function: a tape replayed at invalid points, where the answer
# is -Inf or 0, and one recorded at an invalid point and replayed at valid ones.
@testitem "Every family on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: Distributions, reparameterise
    using .Distributions
    cases = (
        (LogNormal, (:mean, :sd), [8.0, 2.0], [3.0, 1.0], [-8.0, 2.0]),
        (LogNormal, (:mean, :var), [8.0, 2.0], [3.0, 1.0], [8.0, -2.0]),
        (Gamma, (:mean, :sd), [8.0, 2.0], [3.0, 1.0], [8.0, -2.0]),
        (Gamma, (:mean, :shape), [8.0, 2.0], [3.0, 1.0], [-8.0, 2.0]),
        (Gamma, (:rate, :shape), [0.5, 2.0], [1.0, 3.0], [-0.5, 2.0]),
        (Exponential, (:rate,), [0.5], [2.0], [-0.5]),
        (Beta, (:mean, :sd), [0.3, 0.1], [0.6, 0.2], [0.5, 0.9]),
        (InverseGaussian, (:mean, :sd), [3.0, 2.0], [1.0, 1.0], [3.0, -2.0]),
        (Weibull, (:mean, :sd), [8.0, 3.0], [8.0, 1.0], [-8.0, 3.0]),
        (
            NegativeBinomial, (:mean, :overdispersion),
            [8.0, 0.5], [3.0, 1.0], [-8.0, 0.5],
        ),
        (
            SkewNormal, (:centre, :mass_below_centre, :scale),
            [0.0, 0.3, 1.0], [1.0, 0.6, 2.0], [0.0, 0.3, -1.0],
        ),
    )
    @testset "$(D) by $(names)" for (D, names, valid, other, invalid) in cases
        # Each parameter at zero is a boundary, where ForwardDiff's comparisons
        # look at the derivative.
        zeroed = map(i -> setindex!(copy(valid), 0.0, i), eachindex(valid))
        points = (valid, other, invalid, zeroed...)
        x = D == Beta ? 0.4 : D == NegativeBinomial ? 3 : 0.7
        build(p) = reparameterise(
            D; NamedTuple{names}(Tuple(p))..., check_args = false
        )
        # Distributions has no cdf for SkewNormal, and the native one for
        # NegativeBinomial cannot be differentiated.
        fs = D in (SkewNormal, NegativeBinomial) ? (logpdf, pdf) :
            (logpdf, pdf, cdf, logcdf, ccdf, logccdf)
        for f in (fs..., loglikelihood)
            at = f == loglikelihood ? [x, x] : x
            target(p) = f(build(p), at)
            for start in points
                tape = ReverseDiff.compile(
                    ReverseDiff.GradientTape(target, start)
                )
                for p in points
                    out = ReverseDiff.DiffResults.GradientResult(p)
                    ReverseDiff.gradient!(out, tape, p)
                    @test ReverseDiff.DiffResults.value(out) ≈ target(p)
                    # A valid mean of zero can have an undefined slope.
                    @test isapprox(
                        ReverseDiff.DiffResults.gradient(out),
                        ForwardDiff.gradient(target, p); nans = true
                    )
                end
            end
        end
    end
    # The point being scored can be tracked as well.
    joint(p) = logpdf(
        reparameterise(Gamma; mean = p[1], sd = p[2], check_args = false), p[3]
    )
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(joint, [8.0, 2.0, 7.0]))
    for p in ([3.0, 1.0, 2.0], [-8.0, 2.0, 7.0])
        @test ReverseDiff.gradient!(similar(p), tape, p) ≈
            ForwardDiff.gradient(joint, p)
    end
    d = reparameterise(Gamma; mean = 8.0, sd = 2.0)
    @test ReverseDiff.gradient(x -> loglikelihood(d, x), [7.0, 9.0]) ≈
        ForwardDiff.gradient(x -> loglikelihood(d, x), [7.0, 9.0])
end
