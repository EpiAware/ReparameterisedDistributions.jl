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
# @testitem "ForwardDiff gradients (latent)" tags = [
#     :ad, :forwarddiff,
# ] setup = [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end

# Regression check for second-order differentiation through the Weibull numeric
# path under `EnzymeRules.inactive` (`ReparameterisedDistributionsEnzymeExt`).
# Forward-over-forward Enzyme computes the exact Hessian. Reverse-mode Enzyme
# does too through `loglikelihood`, which converts to the native Weibull once.
# Summing per-observation `logpdf` calls re-runs the conversion (and its
# root-find) once per observation, and there reverse-mode Enzyme still hits an
# upstream `EnzymeInternalError`. Covers both modes in one item so either
# per-backend CI job (`enzyme_forward`/`enzyme_reverse`) runs it.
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
    H_fwd = DifferentiationInterface.hessian(f, fwd, θ)
    @test H_fwd ≈ H_ref rtol = 1.0e-6 atol = 1.0e-6
    rev = ADTypes.AutoEnzyme(mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
    g(θ) = ADFixtures._weibull_meansd_loglikelihood(θ, ADFixtures._OBS)
    H_rev = DifferentiationInterface.hessian(g, rev, θ)
    @test H_rev ≈ H_ref rtol = 1.0e-6 atol = 1.0e-6
    # Compared with the right answer, because Enzyme can also return a wrong
    # matrix here without an error.
    @test_broken isapprox(
        DifferentiationInterface.hessian(f, rev, θ), H_ref; rtol = 1.0e-6
    )
end
