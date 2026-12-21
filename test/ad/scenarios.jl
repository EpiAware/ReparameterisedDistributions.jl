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
