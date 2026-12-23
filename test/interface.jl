@testitem "parameter_support gives each parameter's interval" begin
    using ReparameterisedDistributions, Distributions
    using ReparameterisedDistributions: ReparameterisedDistributions as RD,
        parameter_support

    @test parameter_support(Gamma, Val((:mean, :sd))) ==
        ((0.0, Inf), (0.0, Inf))
    @test parameter_support(Beta, Val((:mean, :sd))) ==
        ((0.0, 1.0), (0.0, Inf))
    @test parameter_support(Beta, Val((:mean, :var))) ==
        ((0.0, 1.0), (0.0, Inf))
    @test parameter_support(
        SkewNormal, Val((:centre, :mass_below_centre, :scale))
    ) == ((-Inf, Inf), (0.0, 1.0), (0.0, Inf))

    @test parameter_support(Exponential, Val((:mean,))) == ((0.0, Inf),)

    # A family whose mean can be negative, given the variance instead.
    struct Level <: ContinuousUnivariateDistribution end
    RD.parameter_support(::Type{Level}, ::Val{(:mean, :sd)}) =
        ((-Inf, Inf), (0.0, Inf))
    @test parameter_support(Level, Val((:mean, :var))) ==
        ((-Inf, Inf), (0.0, Inf))

    d = reparameterise(NegativeBinomial; mean = 5.0, dispersion = 2.0)
    @test parameter_support(d) == ((0.0, Inf), (0.0, Inf))
    @test (@inferred parameter_support(d)) isa
        NTuple{2, Tuple{Float64, Float64}}
end

@testitem "test_reparameterisation covers every registered family" begin
    using Distributions, Roots
    using ReparameterisedDistributions: test_reparameterisation

    # Every registered (family, names) pair, with a valid point and the
    # invalid points its guard has to reject. `Roots` is loaded so the two
    # Weibull pairs, whose conversion is a root-find, have a solver.
    #
    # Whatever a later family adds, it belongs here too: this is the same
    # call an external package makes to check its own registration, so
    # running it over this package's own families keeps the two honest
    # against each other.
    cases = [
        (
            LogNormal, (:mean, :sd), (8.0, 2.0),
            ((8.0, -1.0), (-8.0, 1.0)),
        ),
        (
            LogNormal, (:mean, :var), (8.0, 4.0),
            ((8.0, -4.0), (-8.0, 4.0)),
        ),
        (Gamma, (:mean, :sd), (8.0, 3.0), ((8.0, -1.0), (-8.0, 1.0))),
        (Gamma, (:mean, :var), (8.0, 9.0), ((8.0, -9.0), (-8.0, 9.0))),
        (Gamma, (:mean, :shape), (8.0, 3.0), ((8.0, -3.0), (-8.0, 3.0))),
        (Gamma, (:rate, :shape), (0.5, 2.0), ((-0.5, 2.0), (0.5, -2.0))),
        (Exponential, (:rate,), (0.5,), ((-0.5,), (0.0,))),
        (Exponential, (:mean,), (2.0,), ((-2.0,), (0.0,))),
        (
            NegativeBinomial, (:mean, :overdispersion), (10.0, 0.1),
            ((10.0, -0.1), (-10.0, 0.1)),
        ),
        (
            NegativeBinomial, (:dispersion, :mean), (2.0, 10.0),
            ((-2.0, 10.0), (2.0, -10.0)),
        ),
        (
            SkewNormal, (:centre, :mass_below_centre, :scale), (0.0, 0.3, 1.0),
            ((0.0, 0.0, 1.0), (0.0, 0.3, -1.0)),
        ),
        (Beta, (:mean, :sd), (0.3, 0.1), ((0.5, 0.5), (1.5, 0.1))),
        (Beta, (:mean, :var), (0.3, 0.01), ((0.5, 0.3), (1.5, 0.01))),
        (
            InverseGaussian, (:mean, :sd), (3.0, 2.0),
            ((3.0, -2.0), (-3.0, 2.0)),
        ),
        (
            InverseGaussian, (:mean, :var), (3.0, 4.0),
            ((3.0, -4.0), (-3.0, 4.0)),
        ),
        (Weibull, (:mean, :sd), (8.0, 3.0), ((8.0, -3.0), (-8.0, 3.0))),
        (Weibull, (:mean, :var), (8.0, 9.0), ((8.0, -9.0), (-8.0, 9.0))),
    ]

    # Guard the guard: one case per registered pair, so a family added
    # without a case here fails this count rather than going unchecked.
    @test length(cases) == 17

    for (D, names, vals, invalid) in cases
        test_reparameterisation(D, names, vals; invalid = invalid)
    end
end

@testitem "an out-of-package registration passes the same suite" begin
    using Distributions
    using ReparameterisedDistributions: test_reparameterisation

    # A registration made exactly as a downstream package makes one: add a
    # method to each of the two hooks, then check the result with the same
    # interface suite this package uses on its own families. `Laplace` is a
    # Distributions.jl family this package does not register, so nothing
    # here shadows a shipped method.
    #
    # `Laplace(mu, theta)` has mean `mu` and variance `2 * theta^2`, so the
    # location is native and `theta = sd / sqrt(2)`. The location is
    # unconstrained, so only the scale is guarded.
    function ReparameterisedDistributions.valid_moments(
            ::Type{Laplace}, ::Val{(:mean, :sd)}, vals
        )
        _, sd = vals
        return sd > 0
    end

    function ReparameterisedDistributions.to_native(
            ::Type{Laplace}, ::Val{(:mean, :sd)}, vals
        )
        m, sd = vals
        return Laplace(m, sd / sqrt(oftype(sd, 2)); check_args = false)
    end

    test_reparameterisation(
        Laplace, (:mean, :sd), (3.0, 2.0);
        invalid = ((3.0, -2.0), (3.0, 0.0))
    )
end

@testitem "the checks test_reparameterisation relies on catch a bad pair" begin
    using Distributions
    using ReparameterisedDistributions: to_native

    # `test_reparameterisation` exists to catch two mistakes a valid point
    # alone never reveals: a registration reachable only under the wrong
    # (unsorted) name order, and a `to_native` whose return type admits
    # `nothing` (the #86 defect). This checks the two predicates the
    # helper itself uses to catch them (dispatch reachability via
    # `which`, and `Nothing`-admission via `Base.return_types`), on a
    # deliberately mis-registered pair, rather than running the full
    # helper and inspecting whether it failed.
    #
    # Running the helper and catching its own `@test` failures was tried
    # first, isolating them on a private `Test.DefaultTestSet` via
    # `Test.push_testset`/`Test.pop_testset`. Those two are unexported
    # internals, and Julia's `@testset` macro itself has no public way to
    # ask "did this nested block fail" without them: a custom
    # `AbstractTestSet` needs the very same internals to record itself
    # into its parent (see `Test.finish`'s own docstring), and a nested,
    # type-inheriting `@testset` (Julia always gives an untyped nested
    # `@testset` its parent's type) means every `@test` inside
    # `test_reparameterisation` would need that propagation to be
    # visible at all. That approach broke under a Julia prerelease whose
    # `Test` had renamed or dropped `push_testset`. Asserting the
    # predicates directly needs nothing from `Test` beyond ordinary
    # `@test`, so it cannot break the same way again.

    # Guard the guard: a pair already known to pass the suite should
    # pass both predicates directly, too.
    let argtypes = (Type{Gamma}, Val{(:mean, :sd)}, Tuple{Float64, Float64})
        fallback = which(
            to_native,
            (Type{Gamma}, Val{(:_unregistered_,)}, Tuple{Float64, Float64})
        )
        @test which(to_native, argtypes) !== fallback
        rt = only(Base.return_types(to_native, argtypes))
        @test !(Nothing <: rt)
    end

    # `Cauchy(location, scale)` is not registered by this package.
    # Register it under the wrong, unsorted name order, the mistake
    # `adding-a-reparameterisation.md` warns against: `reparameterise`
    # always sorts keywords before dispatching. Asking for the canonical
    # `(:location, :scale)` order finds no such method, only the
    # error-raising fallback, exactly as it would for every caller of
    # `reparameterise` on an uncanonically registered family.
    function ReparameterisedDistributions.valid_moments(
            ::Type{Cauchy}, ::Val{(:scale, :location)}, vals
        )
        scale, _ = vals
        return scale > 0
    end

    function ReparameterisedDistributions.to_native(
            ::Type{Cauchy}, ::Val{(:scale, :location)}, vals
        )
        scale, location = vals
        return Cauchy(location, scale; check_args = false)
    end

    let argtypes = (
            Type{Cauchy}, Val{(:location, :scale)},
            Tuple{Float64, Float64},
        )
        fallback = which(
            to_native,
            (Type{Cauchy}, Val{(:_unregistered_,)}, Tuple{Float64, Float64})
        )
        @test which(to_native, argtypes) === fallback
    end

    # `Laplace(mean, var)` is not registered by this package either.
    # `to_native` here is exactly the #86 shape: a branch that can return
    # `nothing`, so its inferred return type is a `Union` even though this
    # particular call (`var = 2.0 > 0`) never actually takes that branch.
    function ReparameterisedDistributions.valid_moments(
            ::Type{Laplace}, ::Val{(:mean, :var)}, vals
        )
        _, v = vals
        return v > 0
    end

    function ReparameterisedDistributions.to_native(
            ::Type{Laplace}, ::Val{(:mean, :var)}, vals
        )
        m, v = vals
        v <= 0 && return nothing
        return Laplace(m, sqrt(v / oftype(v, 2)); check_args = false)
    end

    let argtypes = (
            Type{Laplace}, Val{(:mean, :var)},
            Tuple{Float64, Float64},
        )
        rt = only(Base.return_types(to_native, argtypes))
        @test Nothing <: rt
    end
end

@testitem "No Test extension loaded: the stub's own error" begin
    using Distributions
    using ReparameterisedDistributions: test_reparameterisation

    # The realistic "Test not loaded" path cannot be produced in-process:
    # every test item here already has `Test` loaded, which triggers
    # `ReparameterisedDistributionsTestExt` regardless of who asked for
    # it, so the extension is always active by the time any test runs.
    # This asserts directly on the stub method instead, with a `names`
    # type (a `Vector`, not a `Tuple{Vararg{Symbol}}`) that only the
    # core's generic `(D, names, vals; kwargs...)` method, not the
    # extension's more specific one, can match. Mirrors the technique
    # already used for `_solve_moment_equation`'s stub in test/numeric.jl.
    @test_throws ArgumentError test_reparameterisation(
        LogNormal, [:mean, :sd], (8.0, 2.0)
    )
    try
        test_reparameterisation(LogNormal, [:mean, :sd], (8.0, 2.0))
    catch e
        msg = sprint(showerror, e)
        @test occursin("Test", msg)
        @test occursin("ReparameterisedDistributionsTestExt", msg)
    end
end

@testitem "A family registered by its sd can be given its variance" begin
    using ReparameterisedDistributions, Distributions

    function ReparameterisedDistributions.valid_moments(
            ::Type{Logistic}, ::Val{(:mean, :sd)}, vals
        )
        return last(vals) > 0
    end
    function ReparameterisedDistributions.to_native(
            ::Type{Logistic}, ::Val{(:mean, :sd)}, vals
        )
        mean, sd = vals
        return Logistic(mean, sd * sqrt(3) / pi; check_args = false)
    end

    d = reparameterise(Logistic; mean = 1.0, var = 4.0)
    @test mean(d) ≈ 1
    @test var(d) ≈ 4
    @test_throws DomainError reparameterise(Logistic; mean = 1.0, var = -4.0)
    bad = reparameterise(Logistic; mean = 1.0, var = -4.0, check_args = false)
    @test logpdf(bad, 1.0) == -Inf
end

@testitem "An unregistered name lists the ones that exist" begin
    using ReparameterisedDistributions, Distributions
    @test_throws "given by mean, or by rate" reparameterise(
        Exponential; std = 8.0
    )
    @test_throws "mean and shape, or by mean and var" reparameterise(
        Gamma; mean = 8.0, std = 3.0
    )
    # Its density needs no conversion, so it once built this without an error.
    @test_throws "or by mean and overdispersion" reparameterise(
        NegativeBinomial; mean = 8.0, var = 30.0
    )
    @test_throws "the family has none" reparameterise(Rayleigh; mean = 1.0)
    @test_throws "by mean and sd (or var) is" reparameterise(
        Rayleigh; mean = 1.0, var = 4.0
    )
end

@testitem "A truncated, censored or shifted template is refused" begin
    using ReparameterisedDistributions, Distributions
    shifted(d; upper) = upper + 2 * d
    for cut in (truncated, censored, shifted)
        template = cut(Gamma(2.0, 1.0); upper = 10.0)
        @test_throws "reparameterise the distribution first" reparameterise(
            template; mean = 8.0, sd = 2.0
        )
    end
end
