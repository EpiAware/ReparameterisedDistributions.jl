# A reparameterised law as a leaf of a composed tree.

@testsnippet ComposedChains begin
    using ComposedDistributions, Distributions, Random
    using ComposedDistributions: event, flat_dimension, flatten, group_records,
        reconstruct, unflatten

    # Every registered family and its parameters.
    const LAWS = (
        reparameterise(LogNormal; mean = 8.0, sd = 2.0),
        reparameterise(LogNormal; mean = 8.0, var = 4.0),
        reparameterise(Gamma; mean = 8.0, sd = 3.0),
        reparameterise(Gamma; mean = 8.0, var = 9.0),
        reparameterise(Gamma; mean = 8.0, shape = 3.0),
        reparameterise(Gamma; rate = 0.5, shape = 3.0),
        reparameterise(NegativeBinomial; mean = 8.0, overdispersion = 0.5),
        reparameterise(NegativeBinomial; mean = 8.0, dispersion = 2.0),
        reparameterise(NegativeBinomial; mean = 8.0, sd = 5.0),
        reparameterise(NegativeBinomial; mean = 8.0, var = 25.0),
        reparameterise(NegativeBinomial; log_mean = 2.0, overdispersion = 0.5),
        reparameterise(NegativeBinomial; log_mean = 2.0, dispersion = 2.0),
        reparameterise(Poisson; log_mean = 2.0),
        reparameterise(Exponential; mean = 8.0),
        reparameterise(Exponential; rate = 0.5),
        reparameterise(
            SkewNormal; centre = 8.0, mass_below_centre = 0.3, scale = 2.0
        ),
        reparameterise(Beta; mean = 0.3, sd = 0.1),
        reparameterise(Beta; mean = 0.3, var = 0.01),
        reparameterise(Normal; mean = 8.0, sd = 3.0),
        reparameterise(Normal; mean = 8.0, var = 9.0),
        reparameterise(InverseGaussian; mean = 3.0, sd = 2.0),
        reparameterise(InverseGaussian; mean = 3.0, var = 4.0),
        reparameterise(Weibull; mean = 8.0, sd = 3.0),
        reparameterise(Weibull; mean = 8.0, var = 9.0),
        reparameterise(Weibull; mean = 8.0, shape = 3.0),
    )
    const PRIOR = LogNormal(0.0, 0.2)
    # `d` with a prior on each of `names`.
    fitted(d, names) = uncertain(
        d; NamedTuple{names}(map(_ -> PRIOR, names))...
    )

    # A fitted law, a fitted Gamma and a fixed copy of the law.
    function one_fitted(d)
        first_name = (first(ComposedDistributions.param_names(d)),)
        return sequential(
            :a_b => fitted(d, first_name),
            :b_c => fitted(Gamma(2.0, 1.0), (:alpha,)), :c_d => d
        )
    end
    function all_fitted(d)
        names = ComposedDistributions.param_names(d)
        return sequential(
            :a_b => fitted(d, names),
            :b_c => fitted(Gamma(2.0, 1.0), (:alpha, :theta)),
            :c_d => fitted(d, names)
        )
    end

    # Dated events, two of them the same.
    function chain_records(d)
        rng = Xoshiro(1)
        rows = map(1:3) do _
            b = float(rand(rng, native(d)))
            c = b + 2.0
            (a = 0.0, b = b, c = c, d = c + rand(rng, native(d)))
        end
        return [rows; rows[1:1]]
    end
end

@testitem "a composed tree uses a law's own parameter names" setup = [
    ComposedChains,
] begin
    @testset "$d" for d in LAWS
        names = typeof(d).parameters[2]
        @test @inferred(ComposedDistributions.param_names(d)) == names
        for tree in (one_fitted(d), all_fitted(d))
            t = composed_to_table(tree)
            at = findall((t.edge .== :c_d) .& (t.role .== :param))
            found = collect(zip(t.param, t.value, t.support, t.prior))[at]
            priors = tree.components[3] === d ? nothing : PRIOR
            @test isequal(
                found, [
                    (n, v, s, priors) for (n, v, s) in zip(
                            names, params(d),
                            ReparameterisedDistributions.parameter_support(d)
                        )
                ]
            )
        end
    end
end

@testitem "a composed tree rebuilds and scores a law" setup = [
    ComposedChains,
] begin
    @testset "$d" for d in LAWS
        data = chain_records(d)
        vals = collect(params(d))
        cases = (
            one_fitted(d) => [1.02 * vals[1], 2.2],
            all_fitted(d) => [1.02 .* vals; 2.2; 1.1; 0.98 .* vals],
        )
        for (tree, x) in cases
            @test flat_dimension(tree) == length(x)
            @test flatten(tree, unflatten(tree, x)) == x
            new = @inferred reconstruct(tree, x)
            first_law = event(new, :a_b)
            @test typeof(first_law) == typeof(d)
            @test params(first_law)[1] == x[1]
            by_step = sum(data) do r
                logpdf(first_law, r.b - r.a) +
                    logpdf(event(new, :b_c), r.c - r.b) +
                    logpdf(event(new, :c_d), r.d - r.c)
            end
            @test logpdf(new, data) ≈ by_step
            @test logpdf(new, group_records(new, data)) ≈ by_step
        end
        # An impossible value scores as such, and does not raise.
        bad = reconstruct(one_fitted(d), [NaN, 2.0])
        @test logpdf(bad, data) == -Inf
    end
end

@testitem "a law shared between steps has one set of parameters" setup = [
    ComposedChains,
] begin
    @testset "$d" for d in LAWS
        names = ComposedDistributions.param_names(d)
        step = shared(:both, fitted(d, names))
        tree = sequential(:a_b => step, :b_c => step)
        x = 1.02 .* collect(params(d))
        @test flat_dimension(tree) == length(x)
        @test unflatten(tree, x) == (both = NamedTuple{names}(Tuple(x)),)
        new = reconstruct(tree, x)
        @test params(event(new, :a_b).dist) == Tuple(x)
        @test params(event(new, :b_c).dist) == Tuple(x)
    end
    # Laws tie when they have the same family and names.
    d = reparameterise(Gamma; mean = 8.0, sd = 3.0)
    same_group(d1, d2) = ComposedDistributions.leaf_signature(d1) ==
        ComposedDistributions.leaf_signature(d2)
    @test same_group(d, reparameterise(Gamma; mean = 2.0, sd = 1.0))
    @test !same_group(d, reparameterise(Gamma; mean = 2.0, var = 1.0))
    @test !same_group(d, reparameterise(Weibull; mean = 2.0, sd = 1.0))
end

@testitem "a composed tree is rebuilt from its table" setup = [
    ComposedChains,
] begin
    rebuilt(tree) = compose(composed_to_table(tree))
    @testset "$d" for d in LAWS
        names = ComposedDistributions.param_names(d)
        forms = [
            d, fitted(d, names), fitted(d, names[1:1]), shared(:both, d),
            shared(:both, fitted(d, names)),
        ]
        # Distributions has no SkewNormal cdf, and so no truncated one.
        if !(native(d) isa SkewNormal)
            push!(forms, truncated(d; upper = 50))
            push!(forms, truncated(fitted(d, names); upper = 50))
        end
        for form in forms
            tree = sequential(:a_b => form, :b_c => Gamma(2.0, 1.0))
            @test rebuilt(tree) == tree
        end
    end
    # Impossible values raise, as when a law is built.
    d = reparameterise(Gamma; mean = -8.0, sd = 3.0, check_args = false)
    tree = sequential(:a_b => d, :b_c => Gamma(2.0, 1.0))
    @test_throws DomainError rebuilt(tree)
end

# The number of trials is data, so it has no prior.
@testitem "a BetaBinomial in a composed tree keeps its trials whole" setup = [
    ComposedChains,
] begin
    d = reparameterise(
        BetaBinomial; correlation = 0.2, probability = 0.3, trials = 10
    )
    tree = one_fitted(d)
    @test compose(composed_to_table(tree)) == tree
    for (names, x) in (
            (:correlation,) => [0.1],
            (:correlation, :probability) => [0.1, 0.4],
        )
        chain = sequential(:a_b => fitted(d, names), :b_c => d)
        @test compose(composed_to_table(chain)) == chain
        new = @inferred reconstruct(chain, x)
        @test params(event(new, :a_b)) ===
            (0.1, length(x) == 1 ? 0.3 : 0.4, 10)
        @test logpdf(new, (a = 0.0, b = 3.0, c = 7.0)) ≈
            logpdf(event(new, :a_b), 3) + logpdf(d, 4)
    end
end

@testitem "Turing: a composed tree is fitted by a mean" tags = [:turing] setup = [
    ComposedChains,
] begin
    using Turing

    truth = sequential(
        :a_b => reparameterise(Gamma; mean = 5.0, sd = 2.0),
        :b_c => Gamma(2.0, 1.0)
    )
    data = map(1:200) do i
        rng = Xoshiro(i)
        b = rand(rng, native(event(truth, :a_b)))
        (a = 0.0, b = b, c = b + rand(rng, event(truth, :b_c)))
    end
    tree = sequential(
        :a_b => uncertain(
            reparameterise(Gamma; mean = 3.0, sd = 2.0);
            mean = LogNormal(1.0, 1.0)
        ),
        :b_c => uncertain(Gamma(2.0, 1.0); theta = LogNormal(0.0, 1.0))
    )
    @model function fit(tree, data)
        a_mean ~ LogNormal(1.0, 1.0)
        b_theta ~ LogNormal(0.0, 1.0)
        return Turing.@addlogprob! logpdf(
            reconstruct(tree, [a_mean, b_theta]), data
        )
    end
    chain = sample(
        Xoshiro(1), fit(tree, data), NUTS(), 300; progress = false
    )
    @test mean(chain[:a_mean]) ≈ 5.0 atol = 0.5
    @test mean(chain[:b_theta]) ≈ 1.0 atol = 0.2
end
