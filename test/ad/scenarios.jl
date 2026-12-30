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

@testitem "ForwardDiff gradients" tags = [:ad, :forwarddiff] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("ForwardDiff"; category)
    end
end

@testitem "ReverseDiff (tape) gradients" tags = [:ad, :reversediff] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("ReverseDiff (tape)"; category)
    end
end

@testitem "ReverseDiff (compiled) gradients" tags = [:ad, :reversediff_compiled] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("ReverseDiff (compiled)"; category)
    end
end

@testitem "Enzyme forward gradients" tags = [:ad, :enzyme, :enzyme_forward] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("Enzyme forward"; category)
    end
end

@testitem "Enzyme reverse gradients" tags = [:ad, :enzyme, :enzyme_reverse] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("Enzyme reverse"; category)
    end
end

@testitem "Mooncake reverse gradients" tags = [:ad, :mooncake, :mooncake_reverse] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("Mooncake reverse"; category)
    end
end

@testitem "Mooncake forward gradients" tags = [:ad, :mooncake, :mooncake_forward] setup = [ADHelpers] begin
    for category in ADFixtures.CATEGORIES
        test_working_backend("Mooncake forward"; category)
    end
end

# Add latent (or other) scenario groups as the package needs, e.g.:
# @testitem "ForwardDiff gradients (latent)" tags = [
#     :ad, :forwarddiff,
# ] setup = [ADHelpers] begin
#     test_working_backend("ForwardDiff"; category = :latent)
# end

# Second-order Enzyme through the Weibull conversion, in reverse mode both
# through `loglikelihood`, which converts once, and for a sum of log densities,
# which convert one at a time. Both modes are in one item so that either Enzyme
# job runs it.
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
    # One conversion for each observation.
    H_each = DifferentiationInterface.hessian(f, rev, θ)
    @test H_each ≈ H_ref rtol = 1.0e-6 atol = 1.0e-6
end

# ForwardDiff's numbers inside Enzyme reverse. A rule that took them would lose
# the second derivatives without an error.
@testitem "Enzyme rules: Hessians, and gradients with runtime activity" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ADFixtures: Bernoulli, NegativeBinomial, Normal, Poisson, logpdf
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: GLMDistribution, reparameterise
    X, counts = ADFixtures._GLM_X, ADFixtures._GLM_COUNTS
    reals, n = ADFixtures._GLM_REALS, length(ADFixtures._GLM_COUNTS)
    glm(D, X, beta; pars...) = GLMDistribution(
        D, X, beta; check_args = false, pars...
    )
    cases = (
        "one count" => (
            θ -> logpdf(
                reparameterise(
                    NegativeBinomial; mean = θ[1], overdispersion = θ[2],
                    check_args = false
                ), 3
            ), [2.0, 0.5],
        ),
        "one count, by dispersion" => (
            θ -> logpdf(
                reparameterise(
                    NegativeBinomial; mean = θ[1], dispersion = θ[2],
                    check_args = false
                ), 3
            ), [2.0, 0.5],
        ),
        "one count, by sd" => (
            θ -> logpdf(
                reparameterise(
                    NegativeBinomial; mean = θ[1], sd = θ[2],
                    check_args = false
                ), 3
            ), [2.0, 2.5],
        ),
        "Gamma by rate" => (
            θ -> logpdf(
                reparameterise(
                    ADFixtures.Gamma; rate = θ[1], shape = θ[2],
                    check_args = false
                ), 3.0
            ), [0.5, 3.0],
        ),
        "Poisson" => (θ -> logpdf(glm(Poisson, X, θ), counts), [0.3, -0.2]),
        "NegativeBinomial" => (
            θ -> logpdf(
                glm(NegativeBinomial, X, θ[1:2]; overdispersion = θ[3]), counts
            ), [0.3, -0.2, 0.5],
        ),
        "many counts" => (
            θ -> ADFixtures._counts_by_mean(
                θ, ADFixtures._MANY_X, ADFixtures._MANY_COUNTS
            ), [1.0, 0.3, 0.4],
        ),
        "many large counts by log mean" => (
            θ -> ADFixtures._counts_by_log_mean(
                θ, ADFixtures._MANY_X, ADFixtures._LARGE_COUNTS
            ), [3.0, 0.3, 2.5],
        ),
        "a spread for each count" => (
            θ -> ADFixtures._each_by_mean(
                θ, ADFixtures._MANY_X, ADFixtures._MANY_COUNTS
            ), [1.0, 0.3, 0.4, 0.4],
        ),
        "a spread for each large count by log mean" => (
            θ -> ADFixtures._each_by_log_mean(
                θ, ADFixtures._MANY_X, ADFixtures._LARGE_COUNTS
            ), [3.0, 0.3, 2.5, 0.4],
        ),
        "BetaBinomial" => (
            θ -> ADFixtures._betabinom_loglik(θ, ADFixtures._FEW), [0.1, 0.3],
        ),
        "many records" => (
            θ -> ADFixtures._records(
                θ, ADFixtures._MANY_X, ADFixtures._TRIALS,
                ADFixtures._SUCCESSES
            ), [-0.4, 0.7, 0.2],
        ),
        "many records near a Binomial" => (
            θ -> ADFixtures._records(
                θ, ADFixtures._MANY_X, ADFixtures._TRIALS,
                ADFixtures._SUCCESSES
            ), [-0.4, 0.7, 5.0e-5],
        ),
        "many Poisson counts" => (
            θ -> ADFixtures._poisson_counts(
                θ, ADFixtures._MANY_X, ADFixtures._MANY_COUNTS
            ), [1.0, 0.3],
        ),
        "Normal, with fitted observations" => (
            θ -> logpdf(glm(Normal, X, θ[1:2]; sd = θ[3]), θ[4:end]),
            [0.3, -0.2, 0.8, reals...],
        ),
        "Bernoulli" => (
            θ -> logpdf(glm(Bernoulli, X, θ), isodd.(1:n)), [0.3, -0.2],
        ),
        "every input of the linear predictor" => (
            θ -> logpdf(
                glm(
                    Poisson, reshape(θ[1:(2n)], n, 2), θ[(2n + 1):(2n + 2)];
                    intercept = θ[2n + 3], offset = θ[(2n + 4):end]
                ), counts
            ), [vec(X); 0.3; -0.2; 0.5; ADFixtures._GLM_OFFSET],
        ),
    )
    slope(θ, v, f) = ForwardDiff.derivative(h -> f(θ .+ h .* v), 0.0)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    @testset "$(name)" for (name, (f, θ)) in cases
        g, = Enzyme.gradient(mode, Enzyme.Const(f), θ)
        @test g ≈ ForwardDiff.gradient(f, θ)
        H = ForwardDiff.hessian(f, θ)
        for j in eachindex(θ)
            v = float(eachindex(θ) .== j)
            col, = Enzyme.gradient(
                mode, Enzyme.Const(slope), θ, Enzyme.Const(v), Enzyme.Const(f)
            )
            @test col ≈ H[:, j]
        end
    end
end

# The other parameter in a smaller type than the covariates.
@testitem "GLM with a Float32 sd or dispersion under Enzyme" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    X, θ = ADFixtures._GLM_X, Float32[0.3, -0.2, 0.5, 0.8]
    rev = ADTypes.AutoEnzyme(mode = Enzyme.Reverse)
    for (f, y) in (
            (ADFixtures._glm_normal, ADFixtures._GLM_REALS),
            (ADFixtures._glm_negbin, ADFixtures._GLM_COUNTS),
        )
        data = DifferentiationInterface.Constant.((X, y))
        got = DifferentiationInterface.gradient(f, rev, θ, data...)
        ref = DifferentiationInterface.gradient(
            f, ADTypes.AutoForwardDiff(), Float64.(θ), data...
        )
        @test eltype(got) == Float32
        @test got ≈ ref rtol = 1.0e-5
    end
end

# The scenarios take their data as an argument. Enzyme compiles data that the
# function refers to in other ways, which can crash it.
@testitem "Data in a constant, a local and an argument under Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ADFixtures: Bernoulli, Beta, Exponential, Gamma, GLMDistribution,
        InverseGaussian, LogNormal, NegativeBinomial, Normal, Poisson,
        SkewNormal, Weibull, loglikelihood, logpdf, reparameterise, truncated

    const COUNTS = [0, 3, 12, 5, 21]
    const BINARY = [0, 1, 1, 0, 1]
    const TIMES = [0.5, 3.0, 12.0, 5.0, 8.0]
    const SHARES = [0.1, 0.3, 0.7, 0.5, 0.2]
    const COVARIATES = [0.5 -0.2; -0.5 0.3; 0.1 0.8; 1.2 -0.4; -0.3 0.6]
    data(::Type{<:Union{NegativeBinomial, Poisson}}) = COUNTS
    data(::Type{Bernoulli}) = BINARY
    data(::Type{Beta}) = SHARES
    data(::Type) = TIMES

    struct Whole{D, names} end
    struct Cut{D, names} end
    struct Regression{D, names} end
    named(::Val{names}, p, skip) where {names} =
        NamedTuple{names}(ntuple(i -> p[skip + i], Val(length(names))))
    law(::Type{D}, ::Val{names}, p) where {D, names} =
        reparameterise(D; named(Val(names), p, 0)..., check_args = false)
    (::Whole{D, names})(p, y) where {D, names} =
        loglikelihood(law(D, Val(names), p), y)
    function (::Cut{D, names})(p, y) where {D, names}
        d = truncated(law(D, Val(names), p); upper = 1.2 * maximum(y))
        return loglikelihood(d, y)
    end
    function (::Regression{D, names})(p, y) where {D, names}
        others = named(Val(names), p, 2)
        return logpdf(GLMDistribution(D, COVARIATES, p[1:2]; others...), y)
    end

    function check(score, ::Type{D}, p) where {D}
        constant(p) = score(p, data(D))
        y = copy(data(D))
        captured(p) = score(p, y)
        ref = ForwardDiff.gradient(captured, p)
        @test all(isfinite, ref)
        for mode in (Enzyme.Forward, Enzyme.Reverse)
            @test only(Enzyme.gradient(mode, constant, p)) ≈ ref
            @test only(Enzyme.gradient(mode, Enzyme.Const(captured), p)) ≈ ref
            @test first(Enzyme.gradient(mode, score, p, Enzyme.Const(y))) ≈ ref
        end
        return nothing
    end

    ms = (:mean, :sd)
    @testset "$D $names" for (D, names, p) in (
            (NegativeBinomial, (:mean, :overdispersion), [8.0, 0.5]),
            (NegativeBinomial, ms, [8.0, 5.0]),
            (NegativeBinomial, (:mean, :var), [8.0, 25.0]),
            (Normal, ms, [8.0, 3.0]),
            (Gamma, ms, [8.0, 3.0]), (Gamma, (:mean, :shape), [8.0, 3.0]),
            (Gamma, (:rate, :shape), [0.5, 3.0]),
            (LogNormal, ms, [8.0, 3.0]), (Weibull, ms, [8.0, 3.0]),
            (Weibull, (:mean, :shape), [8.0, 3.0]),
            (InverseGaussian, ms, [8.0, 3.0]), (Beta, ms, [0.3, 0.1]),
            (
                SkewNormal, (:centre, :mass_below_centre, :scale),
                [8.0, 0.3, 3.0],
            ),
            (Exponential, (:mean,), [8.0]), (Exponential, (:rate,), [0.2]),
        )
        check(Whole{D, names}(), D, p)
        # Distributions has no SkewNormal cdf.
        D == SkewNormal || check(Cut{D, names}(), D, p)
    end
    @testset "GLM $D" for (D, names, p) in (
            (Poisson, (), [0.3, -0.2]), (Bernoulli, (), [0.3, -0.2]),
            (Normal, (:sd,), [0.3, -0.2, 1.5]),
            (NegativeBinomial, (:overdispersion,), [0.3, -0.2, 0.5]),
        )
        check(Regression{D, names}(), D, p)
    end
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

# Several forward directions at once, with every input of the linear predictor
# active.
@testitem "GLM with all inputs active under batched Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward,
] setup = [ADHelpers] begin
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: GLMDistribution
    function loglik(X, beta, intercept, offset)
        d = GLMDistribution(ADFixtures.Poisson, X, beta; intercept, offset)
        return ADFixtures.logpdf(d, ADFixtures._GLM_COUNTS)
    end
    X, offset = Matrix(ADFixtures._GLM_X), ADFixtures._GLM_OFFSET
    x = (X, [0.3, -0.2], 0.5, offset)
    @testset "$(n) directions" for n in 1:4
        dirs = ntuple(k -> map(z -> z .* (0.1 * k) .+ 0.2, x), n)
        dual = n == 1 ? Enzyme.Duplicated : Enzyme.BatchDuplicated
        args = ntuple(4) do i
            tangents = map(d -> d[i], dirs)
            dual(x[i], n == 1 ? only(tangents) : tangents)
        end
        got = only(Enzyme.autodiff(Enzyme.Forward, loglik, args...))
        for (g, d) in zip(n == 1 ? (only(got),) : values(got), dirs)
            @test g ≈ ForwardDiff.derivative(0.0) do t
                loglik(map((z, dz) -> z .+ t .* dz, x, d)...)
            end
        end
    end
end

# An array passed as its own tangent. With runtime activity that is how Enzyme
# marks a constant, so it adds no slope and is not written to. Without it, it is
# a direction.
@testitem "GLM inputs passed as their own tangent under Enzyme" tags = [
    :ad, :enzyme, :enzyme_forward, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ADFixtures: Bernoulli, NegativeBinomial, Normal, Poisson, logpdf
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: GLMDistribution
    using Enzyme: Active, Const, Duplicated
    function score(::Type{D}, X, beta, offset, y, pars) where {D}
        return logpdf(
            GLMDistribution(D, X, beta; offset, check_args = false, pars...), y
        )
    end
    normal(X, beta, offset, y) = score(Normal, X, beta, offset, y, (; sd = 0.8))
    negbin(X, beta, offset, y) =
        score(NegativeBinomial, X, beta, offset, y, (; overdispersion = 0.5))
    poisson(X, beta, offset, y) = score(Poisson, X, beta, offset, y, (;))
    bernoulli(X, beta, offset, y) = score(Bernoulli, X, beta, offset, y, (;))

    # The slope in the directions `dirs`, where `nothing` is a constant.
    function slope(f, x, dirs)
        return ForwardDiff.derivative(0.0) do t
            f(map((z, d) -> d === nothing ? z : z .+ t .* d, x, dirs)...)
        end
    end
    fwd = Enzyme.set_runtime_activity(Enzyme.Forward)
    rev = Enzyme.set_runtime_activity(Enzyme.Reverse)
    counts, binary = Float64.(ADFixtures._GLM_COUNTS), ADFixtures._GLM_BINARY
    @testset "$f, input $i" for (f, y, n) in (
                (normal, ADFixtures._GLM_REALS, 4), (negbin, counts, 3),
                (poisson, counts, 3), (bernoulli, Float64.(binary), 3),
            ), i in 1:n
        x = (copy(ADFixtures._GLM_X), [0.3, -0.2], copy(ADFixtures._GLM_OFFSET))
        x = (x..., copy(y))
        kept = deepcopy(x)
        # The other inputs have tangents of their own. The counts are constant.
        dirs = ntuple(k -> k > n ? nothing : 0.1 .* x[k] .+ 0.2, 4)
        function args(tangents)
            return ntuple(4) do k
                tangents[k] === nothing ? Const(x[k]) :
                    Duplicated(x[k], tangents[k])
            end
        end
        itself = Base.setindex(dirs, x[i], i)
        others = Base.setindex(dirs, nothing, i)

        got = only(Enzyme.autodiff(fwd, Const(f), args(itself)...))
        @test got ≈ slope(f, x, others)
        got = only(Enzyme.autodiff(Enzyme.Forward, Const(f), args(itself)...))
        @test got ≈ slope(f, x, itself)
        @test x == kept

        grads = map(d -> d === nothing ? nothing : zero(d), dirs)
        shadows = Base.setindex(grads, x[i], i)
        Enzyme.autodiff(rev, Const(f), Active, args(shadows)...)
        @test x == kept
        for k in 1:n
            k == i && continue
            alone = ntuple(j -> j == k ? dirs[k] : nothing, 4)
            @test sum(grads[k] .* dirs[k]) ≈ slope(f, x, alone)
        end
    end
end

# A tape recorded at one point and replayed at others. ReverseDiff keeps the
# branches it recorded, so a density that chooses its formula from the
# parameters has to be one step on the tape. The points take different formulas.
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

# The same for Weibull, whose shape comes from an equation, and for a family
# that uses `solve_moment`.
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
            (
                "solve_moment",
                x -> ADFixtures._weibull_cvmean_loglik(
                    [x[2] / x[1], x[1]], [7.0]
                ),
            ),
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
        (Weibull, (:mean, :shape), [8.0, 3.0], [3.0, 0.8], [8.0, -0.3]),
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
        # Distributions has no cdf for SkewNormal.
        fs = D == SkewNormal ? (logpdf, pdf) :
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
    # The probability between two points, which uses the smaller tail.
    between(p) = logdiffcdf(
        reparameterise(Gamma; mean = p[1], sd = p[2], check_args = false),
        9.0, 7.0
    )
    points = ([20.0, 2.0], [3.0, 1.0], [8.0, 0.0])
    for start in points
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(between, start))
        for p in points
            @test ReverseDiff.gradient!(similar(p), tape, p) ≈
                ForwardDiff.gradient(between, p)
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

# The same for the GLMs, whose kernels also choose a formula by the parameters.
# The table is chosen from the counts alone. For counts too large for one, the
# formula changes where the overdispersion passes 1e-4, so the points lie on
# both sides of it.
@testitem "Many counts on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    x = ADFixtures._MANY_X
    small, large = ADFixtures._MANY_COUNTS, ADFixtures._LARGE_COUNTS
    by_a = (
        [3.0, 0.3, 0.3], [2.5, -0.2, 9.0e-5], [3.0, 0.3, 1.1e-4],
        [2.0, 0.1, 0.0], [40.0, 0.3, 0.5], [3.0, 0.3, -1.0],
    )
    by_r = map(p -> [p[1], p[2], p[3] > 0 ? inv(p[3]) : p[3]], by_a)
    # A spread for each count, some on each side of 1e-4 or all on one.
    each_a = (
        [3.0, 0.3, 0.4, 0.4], [2.5, -0.2, 1.0e-4, 1.0],
        [2.0, 0.1, 1.0e-6, 0.1], [40.0, 0.3, 0.4, 0.2], [3.0, 0.3, -1.0, 0.1],
    )
    each_r = map(p -> [p[1], p[2], inv(p[3]), -p[4]], each_a)
    for (f, points) in (
                (ADFixtures._counts_by_mean, by_a),
                (ADFixtures._counts_by_log_mean, by_r),
                (ADFixtures._each_by_mean, each_a),
                (ADFixtures._each_by_log_mean, each_r),
                (ADFixtures._poisson_counts, map(p -> p[1:2], by_a)),
                (
                    ADFixtures._poisson_by_mean,
                    ([3.0, 0.4], [0.1, 9.0], [-1.0, 0.4]),
                ),
            ), y in (small, large)
        target(θ) = f(θ, x, y)
        for start in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(target, start))
            for p in points
                out = ReverseDiff.DiffResults.GradientResult(p)
                ReverseDiff.gradient!(out, tape, p)
                @test ReverseDiff.DiffResults.value(out) ≈ target(p)
                @test ReverseDiff.DiffResults.gradient(out) ≈
                    ForwardDiff.gradient(target, p)
            end
        end
    end
end

# The slope of a count above 0 overflows below a mean of 1e-300, where it is
# held at a finite value. The others are right.
@testitem "Counts at a mean just above 0" tags = [
    :ad, :forwarddiff, :enzyme, :enzyme_forward, :mooncake, :mooncake_forward,
] setup = [ADHelpers] begin
    using ADFixtures: NegativeBinomial, Poisson, logpdf, product_distribution,
        reparameterise
    by_mean(D; kw...) = (m, y) -> logpdf(
        product_distribution(
            reparameterise(D; mean = m, kw..., check_args = false)
        ), y
    )
    backends = (
        ADTypes.AutoForwardDiff(), ADTypes.AutoReverseDiff(),
        ADTypes.AutoEnzyme(mode = Enzyme.Forward),
        ADTypes.AutoEnzyme(mode = Enzyme.Reverse),
        ADTypes.AutoMooncake(), ADTypes.AutoMooncakeForward(),
    )
    for f in (
                by_mean(Poisson),
                by_mean(NegativeBinomial; overdispersion = 0.0),
                by_mean(NegativeBinomial; overdispersion = [0.0, 0.3, 0.0]),
            ), y in ([3, 0, 4], [30, 0, 4]), backend in backends
        gradient(m) = DifferentiationInterface.gradient(
            f, backend, [m, 0.0, 2.0], Constant(y)
        )
        @test gradient(1.0e-300) ≈ [y[1] / 1.0e-300, -1.0, 1.0]
        near = gradient(1.0e-310)
        @test 1.0e300 < near[1] < Inf
        @test near[2:3] ≈ [-1.0, 1.0]
        # No count at a mean of 0, and one there.
        at_zero(k) = DifferentiationInterface.gradient(
            f, backend, [0.0, 0.0, 2.0], Constant([k, 0, 4])
        )
        @test at_zero(0) ≈ [-1.0, -1.0, 1.0]
        @test all(iszero, at_zero(1))
    end
end

# The formula changes where the correlation passes 1e-4, and the smaller tail
# where the mean passes the count.
@testitem "BetaBinomial on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    one = (
        [0.3, 0.2], [9.0e-5, 0.7], [1.1e-4, 0.2], [0.9, 0.5], [-0.1, 0.4],
        [1.0, 0.4], [0.2, 1.3],
    )
    many = map(p -> [log(abs(p[2] / (1 - p[2]))), 0.3, p[1]], one)
    many = (many..., [800.0, 0.3, 0.2])
    records(trials, y) = θ -> ADFixtures._records(
        θ, ADFixtures._MANY_X, trials, y
    )
    @testset "$name" for (name, f, points) in (
            ("density", θ -> ADFixtures._betabinom_loglik(θ, [1, 8]), one),
            ("tails", θ -> ADFixtures._betabinom_tails(θ, [1, 8]), one),
            ("cut", θ -> ADFixtures._betabinom_cut(θ, [1, 8]), one),
            (
                "one probability", θ -> ADFixtures._records_one_chance(
                    θ, ADFixtures._TRIALS, ADFixtures._SUCCESSES
                ), one,
            ),
            (
                "records",
                records(ADFixtures._TRIALS, ADFixtures._SUCCESSES), many,
            ),
            (
                "many trials", records(
                    ADFixtures._LARGE_TRIALS, ADFixtures._LARGE_SUCCESSES
                ), many,
            ),
        )
        for start in points
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
            for p in points
                out = ReverseDiff.DiffResults.GradientResult(p)
                ReverseDiff.gradient!(out, tape, p)
                @test ReverseDiff.DiffResults.value(out) ≈ f(p)
                @test ReverseDiff.DiffResults.gradient(out) ≈
                    ForwardDiff.gradient(f, p)
            end
        end
    end
end

# The first gradient of a session, where nothing is compiled yet and Enzyme sees
# the overdispersion as a constant.
@testitem "The means of many counts, fitted in a new session" tags = [
    :ad, :enzyme, :enzyme_reverse,
] setup = [ADHelpers] begin
    using ForwardDiff: ForwardDiff
    θ = [1.0, 0.3]
    want = ForwardDiff.gradient(θ) do θ
        ADFixtures._counts_means_only(
            θ, ADFixtures._MANY_X, ADFixtures._MANY_COUNTS
        )
    end
    script = """
    using ReparameterisedDistributions, Enzyme
    using ReparameterisedDistributions.Distributions
    function score(θ, x, y)
        laws = reparameterise(
            NegativeBinomial; mean = exp.(θ[1] .+ θ[2] .* x),
            overdispersion = 0.5, check_args = false
        )
        return logpdf(product_distribution(laws), y)
    end
    x, y = $(ADFixtures._MANY_X), $(ADFixtures._MANY_COUNTS)
    print(first(gradient(Reverse, score, $θ, Const(x), Const(y))))
    """
    path = join(Base.load_path(), Sys.iswindows() ? ";" : ":")
    cmd = `$(Base.julia_cmd()) --startup-file=no -e $script`
    out = read(addenv(cmd, "JULIA_LOAD_PATH" => path), String)
    got = parse.(Float64, split(strip(out, ['[', ']']), ","))
    @test got ≈ want
end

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

    # A link without a fast kernel. The last point gives an invalid mean, where
    # the log-density is -Inf.
    identity_link(D, y; kw...) = x -> ADFixtures.logpdf(
        glm(D, x; link = identity, map(i -> x[i], values(kw))...), y
    )
    NegBin = ADFixtures.NegativeBinomial
    counts, positive = ADFixtures._GLM_COUNTS, abs.(ADFixtures._GLM_REALS) .+ 1
    points = (
        [0.3, -0.2, 9.0, 0.5], [-0.1, 0.1, 5.0, 2.0], [0.1, 0.1, -9.0, 0.5],
    )
    for f in (
                identity_link(ADFixtures.Poisson, counts),
                identity_link(NegBin, counts; dispersion = 4),
                identity_link(ADFixtures.Gamma, positive; sd = 4),
                identity_link(ADFixtures.Weibull, positive; sd = 4),
            ), start in points
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(f, start))
        for x in points
            out = ReverseDiff.DiffResults.GradientResult(x)
            ReverseDiff.gradient!(out, tape, x)
            @test ReverseDiff.DiffResults.value(out) ≈ f(x)
            @test ReverseDiff.DiffResults.gradient(out) ≈
                ForwardDiff.gradient(f, x)
        end
        @test f(last(points)) == -Inf
    end
    # The observations can be tracked as well, beside a constant predictor.
    function by_y(z)
        d = GLMDistribution(
            ADFixtures.Gamma, X, [0.1, 0.1]; intercept = 5.0, link = identity,
            sd = z[end], check_args = false
        )
        return ADFixtures.logpdf(d, z[1:(end - 1)])
    end
    points = ([positive; 2.0], [positive .+ 1; 3.0], [positive; -1.0])
    for start in points
        tape = ReverseDiff.compile(ReverseDiff.GradientTape(by_y, start))
        for z in points
            @test ReverseDiff.gradient!(similar(z), tape, z) ≈
                ForwardDiff.gradient(by_y, z)
        end
    end
end

# Parameters of exactly zero, where ForwardDiff's comparisons look at the sign
# of the derivative. Some of these zeros are valid and some are not.
@testitem "Parameters at zero on a replayed compiled tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: Distributions, GLMDistribution,
        reparameterise
    using .Distributions
    negbin(; kw...) = reparameterise(
        NegativeBinomial; check_args = false, kw...
    )
    gamma(; kw...) = reparameterise(Gamma; check_args = false, kw...)
    glm(D, y, eta, link; kw...) = logpdf(
        GLMDistribution(D, ones(1, 1), [eta]; link, check_args = false, kw...),
        [y]
    )
    # Each case: a function of one parameter, and its value and slope at zero.
    # The slope of a NegativeBinomial by the overdispersion a at a = 0 is
    # ((y - mean)^2 - y) / 2 times the Poisson's density.
    poisson = Poisson(5.0)
    cases = (
        "overdispersion, density" => (
            t -> logpdf(negbin(; mean = 5.0, overdispersion = t), 3),
            logpdf(poisson, 3), 0.5,
        ),
        "overdispersion, cdf" => (
            t -> cdf(negbin(; mean = 5.0, overdispersion = t), 3),
            cdf(poisson, 3),
            sum(((y - 5)^2 - y) / 2 * pdf(poisson, y) for y in 0:3),
        ),
        "mean of a count, density" => (
            t -> logpdf(negbin(; mean = t, overdispersion = 0.5), 0), 0.0, -1.0,
        ),
        "mean of a count, cdf" => (
            t -> cdf(negbin(; mean = t, overdispersion = 0.5), 0), 1.0, -1.0,
        ),
        "invalid mean, density" => (
            t -> logpdf(gamma(; mean = t, shape = 2.0), 0.7), -Inf, 0.0,
        ),
        "invalid mean, ccdf" => (
            t -> ccdf(gamma(; mean = t, shape = 2.0), 0.7), 0.0, 0.0,
        ),
        "GLM overdispersion" => (
            t -> glm(NegativeBinomial, 3, log(5.0), log; overdispersion = t),
            logpdf(poisson, 3), 0.5,
        ),
        "GLM sd" => (
            t -> glm(Normal, 0.3, 0.1, identity; sd = t), -Inf, 0.0,
        ),
        "GLM sd, log link" => (
            t -> glm(Normal, 0.3, 0.1, log; sd = t), -Inf, 0.0,
        ),
        "GLM mean" => (
            t -> glm(NegativeBinomial, 0, t, identity; overdispersion = 0.5),
            0.0, -1.0,
        ),
    )
    @testset "$(name), sign $(sign)" for (name, (f, at_zero, slope)) in cases,
            sign in (-1.0, 1.0)
        target(x) = f(sign * x[1])
        @test ForwardDiff.gradient(target, [0.0]) ≈ [sign * slope]
        for start in ([sign], [0.0])
            tape = ReverseDiff.compile(ReverseDiff.GradientTape(target, start))
            out = ReverseDiff.DiffResults.GradientResult([0.0])
            ReverseDiff.gradient!(out, tape, [0.0])
            @test ReverseDiff.DiffResults.value(out) ≈ at_zero atol = 1.0e-12
            @test ReverseDiff.DiffResults.gradient(out) ≈ [sign * slope]
            @test ReverseDiff.gradient!([0.0], tape, [sign]) ≈
                ForwardDiff.gradient(target, [sign])
        end
    end
end

# `truncated` works out the probability of its interval when it is built, so a
# tape must work it out again, and check the parameters again, on each replay.
@testitem "Truncated and censored families on a replayed tape" tags = [
    :ad, :reversediff_compiled,
] setup = [ADHelpers] begin
    using ReverseDiff: ReverseDiff
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: Distributions, reparameterise
    using EpiAwareADTools: forward_differentiated, logpdf_ad_safe
    using .Distributions
    # This rebuilds the law with `map_params` on each replay.
    total(d, x) = sum(xi -> logpdf_ad_safe(d, xi), x)
    rebuilt(d, x) = forward_differentiated(total, d, (x, x + 1.0))
    cases = (
        (Gamma, (:mean, :sd), [8.0, 3.0], [5.0, 1.0], [-8.0, 3.0]),
        (LogNormal, (:mean, :sd), [8.0, 3.0], [5.0, 1.0], [8.0, 0.0]),
        (Weibull, (:mean, :sd), [8.0, 3.0], [5.0, 1.0], [8.0, -3.0]),
        (
            NegativeBinomial, (:mean, :overdispersion),
            [8.0, 0.5], [5.0, 0.0], [-8.0, 0.5],
        ),
    )
    @testset "$(cut)($(D)) in $((lower, upper))" for cut in
            (truncated, censored), (D, names, points...) in cases,
            (lower, upper) in ((2.0, nothing), (nothing, 12.0), (2.0, 12.0))
        build(p) = cut(
            reparameterise(
                D; NamedTuple{names}(Tuple(p))..., check_args = false
            ); lower, upper
        )
        for f in (logpdf, pdf, cdf, rebuilt)
            target(p) = f(build(p), 5)
            for start in points
                tape = ReverseDiff.compile(
                    ReverseDiff.GradientTape(target, start)
                )
                for p in points
                    out = ReverseDiff.DiffResults.GradientResult(p)
                    ReverseDiff.gradient!(out, tape, p)
                    @test ReverseDiff.DiffResults.value(out) ≈ target(p)
                    @test ReverseDiff.DiffResults.gradient(out) ≈
                        ForwardDiff.gradient(target, p)
                end
            end
        end
        @test logpdf(build(last(points)), 5) == -Inf
    end
    # The bounds can be tracked as well.
    by_bounds(b) = logpdf(
        truncated(reparameterise(Gamma; mean = 8.0, sd = 3.0), b[1], b[2]), 5.0
    )
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(by_bounds, [2.0, 12.0]))
    @test ReverseDiff.gradient!([0.0, 0.0], tape, [1.0, 20.0]) ≈
        ForwardDiff.gradient(by_bounds, [1.0, 20.0])
end
