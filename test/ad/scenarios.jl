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

# A GLM whose sparse X depends on a parameter: Enzyme reverse mode cannot add
# into a sparse shadow of X, so it raises a clear error rather than returning a
# zero derivative for X. Forward mode differentiates it.
@testitem "GLM with an active sparse X under Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    using SparseArrays: sparse
    using ReparameterisedDistributions: GLMDistribution
    f(θ) = ADFixtures.logpdf(
        GLMDistribution(
            ADFixtures.Poisson, sparse(ADFixtures._GLM_X .* [1.0 θ[4]]),
            θ[1:2]; intercept = θ[3]
        ),
        ADFixtures._GLM_COUNTS
    )
    θ = [0.3, -0.2, 0.5, 1.5]
    ref = DifferentiationInterface.gradient(f, ADTypes.AutoForwardDiff(), θ)
    fwd = ADTypes.AutoEnzyme(mode = Enzyme.Forward)
    @test DifferentiationInterface.gradient(f, fwd, θ) ≈ ref
    rev = ADTypes.AutoEnzyme(mode = Enzyme.Reverse)
    @test_throws ArgumentError DifferentiationInterface.gradient(f, rev, θ)
end

# The fixtures differentiate every parameter at once and use the result. These
# cover the other two ways Enzyme calls the GLM rules: one forward direction,
# and a log-density that is computed but does not affect the gradient.
@testitem "GLM, one direction or unused value, under Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    fwd = ADTypes.AutoEnzyme(mode = Enzyme.Forward)
    rev = ADTypes.AutoEnzyme(mode = Enzyme.Reverse)
    glms = filter(s -> startswith(s.name, "GLM"), ADFixtures.scenarios())
    @test !isempty(glms)
    @testset "$(s.name)" for s in glms
        f, θ, contexts = s.f, s.x, s.contexts
        v = collect(range(1.0, -2.0; length = length(θ)))
        ref = DifferentiationInterface.gradient(
            f, ADTypes.AutoForwardDiff(), θ, contexts...
        )
        dir = DifferentiationInterface.pushforward(
            f, fwd, θ, (v,), contexts...
        )
        @test only(dir) ≈ sum(ref .* v)
        unused(θ, c...) = f(θ, c...) > -Inf ? sum(abs2, θ) : zero(eltype(θ))
        @test DifferentiationInterface.gradient(
            unused, rev, θ, contexts...
        ) ≈ 2 .* θ
    end
end

# Every GLM under Enzyme with and without runtime activity, whatever the
# fixtures' backends use, and with the sd or dispersion held constant. Runtime
# activity marks constant data by reusing it as its own shadow, so the data must
# come back unchanged.
@testitem "GLM gradients under Enzyme's activity modes" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    modes = (
        Enzyme.Forward, Enzyme.Reverse,
        Enzyme.set_runtime_activity(Enzyme.Forward),
        Enzyme.set_runtime_activity(Enzyme.Reverse),
    )
    gradient = DifferentiationInterface.gradient
    glms = filter(s -> startswith(s.name, "GLM"), ADFixtures.scenarios())
    @test !isempty(glms)
    @testset "$(s.name)" for s in glms
        ref = gradient(s.f, ADTypes.AutoForwardDiff(), s.x, s.contexts...)
        data = deepcopy([c.data for c in s.contexts])
        for mode in modes
            backend = ADTypes.AutoEnzyme(; mode)
            @test gradient(s.f, backend, s.x, s.contexts...) ≈ ref
            @test [c.data for c in s.contexts] == data
        end
    end

    fixed_sd(θ, X, y, sd) = ADFixtures._glm_normal([θ; sd], X, y)
    fixed_dispersion(θ, X, y, k) = ADFixtures._glm_negbin([θ; k], X, y)
    @testset "constant $(name)" for (name, f, y) in (
            ("sd", fixed_sd, ADFixtures._GLM_REALS),
            ("dispersion", fixed_dispersion, ADFixtures._GLM_COUNTS),
        )
        θ = [0.3, -0.2, 0.5]
        data = DifferentiationInterface.Constant.((ADFixtures._GLM_X, y, 0.8))
        ref = gradient(f, ADTypes.AutoForwardDiff(), θ, data...)
        for mode in modes
            backend = ADTypes.AutoEnzyme(; mode)
            @test gradient(f, backend, θ, data...) ≈ ref
        end
    end
end

# The coefficients and covariates are overwritten after the log-density, so a
# reverse pass that read them again would get the wrong values.
@testitem "GLM with overwritten inputs under Enzyme" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ReparameterisedDistributions: GLMDistribution
    function f(θ)
        X = ADFixtures._GLM_X .* θ[4]
        beta = θ[1:2]
        offset = ADFixtures._GLM_OFFSET .* θ[3]
        d = GLMDistribution(ADFixtures.Poisson, X, beta; offset)
        value = ADFixtures.logpdf(d, ADFixtures._GLM_COUNTS)
        X .= 0
        beta .= 0
        offset .= 0
        return value
    end
    θ = [0.3, -0.2, 0.5, 1.5]
    ref = DifferentiationInterface.gradient(f, ADTypes.AutoForwardDiff(), θ)
    for mode in (Enzyme.Reverse, Enzyme.set_runtime_activity(Enzyme.Reverse))
        backend = ADTypes.AutoEnzyme(; mode)
        @test DifferentiationInterface.gradient(f, backend, θ) ≈ ref
    end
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
        [100.0, 1.0e-12], [100.0, 0.9e-4], [100.0, 1.1e-4], [1.0e16, 2.0],
        [0.01, 3.0], [-1.0, 0.5], [3.0, -0.5],
    )
    @testset "$(name)" for (name, f) in (
            ("logpdf", x -> sum(y -> ADFixtures.logpdf(by_a(x), y), counts)),
            ("dispersion", x -> ADFixtures.logpdf(by_k(x), 100)),
            ("loglikelihood", x -> ADFixtures.loglikelihood(by_a(x), counts)),
            ("cdf", x -> sum(y -> ADFixtures.cdf(by_a(x), y), counts)),
            ("logcdf", x -> ADFixtures.logcdf(by_a(x), 100)),
            ("logccdf", x -> ADFixtures.logccdf(by_a(x), 100)),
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

# The same for the GLMs, whose kernels also choose a formula from the parameters.
@testitem "GLM on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: GLMDistribution
    X = ADFixtures._GLM_X
    glm(D, x; kw...) = GLMDistribution(
        D, X, x[1:2]; intercept = x[3], check_args = false, kw...
    )
    function by_a(x)
        d = glm(ADFixtures.NegativeBinomial, x; overdispersion = x[4])
        return ADFixtures.logpdf(d, ADFixtures._GLM_COUNTS)
    end
    function by_k(x)
        d = glm(ADFixtures.NegativeBinomial, x; dispersion = x[4])
        return ADFixtures.logpdf(d, ADFixtures._GLM_COUNTS)
    end
    function normal(x)
        d = glm(ADFixtures.Normal, x; sd = x[4])
        return ADFixtures.logpdf(d, ADFixtures._GLM_REALS)
    end
    poisson(x) = ADFixtures.logpdf(
        glm(ADFixtures.Poisson, x), ADFixtures._GLM_COUNTS
    )
    points = (
        [0.3, -0.2, 0.5, 0.005], [0.3, -0.2, 0.5, 3.0], [1.0, 0.4, 5.0, 0.2],
        [0.1, 0.1, 40.0, 0.5], [0.3, -0.2, -20.0, 1.0e3], [0.3, 0.2, 1.0, -1.0],
    )
    for f in (by_a, by_k, normal, poisson), start in points
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
        for x in points
            g = ReverseDiff.gradient!(similar(x), tape, x)
            @test g ≈ ForwardDiff.gradient(f, x)
        end
    end
end
