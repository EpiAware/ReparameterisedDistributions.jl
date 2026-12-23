# The point of the wrapper: the moments are the estimable parameters, so a model
# can put priors on them directly and a sampler moves in moment coordinates. A
# reparameterised distribution has to work on the right of a `~` for that, which
# is what these check. Tagged so they can be skipped during fast local
# iteration — Turing is a heavy load.

@testitem "Turing: a reparameterised distribution works on the right of ~" tags = [:turing] begin
    using Distributions, Turing, Random

    @model function delays(x)
        m ~ LogNormal(2.0, 0.5)
        s ~ truncated(Normal(2.0, 1.0); lower = 0.1)
        for i in eachindex(x)
            x[i] ~ reparameterise(
                LogNormal; mean = m, sd = s, check_args = false
            )
        end
    end

    obs = [4.2, 7.1, 9.8, 12.4, 6.0]
    model = delays(obs)

    # The `~` scores exactly as the moments imply, with the priors on top: the
    # wrapper is transparent to the likelihood.
    m, s = 8.0, 2.0
    nd = native(
        reparameterise(LogNormal; mean = m, sd = s)
    )
    expected = logpdf(LogNormal(2.0, 0.5), m) +
        logpdf(truncated(Normal(2.0, 1.0); lower = 0.1), s) +
        sum(x -> logpdf(nd, x), obs)
    @test logjoint(model, (m = m, s = s)) ≈ expected
end

@testitem "Turing: the moments are what gets sampled" tags = [:turing] begin
    using Distributions, Turing, Random

    @model function delays(x)
        m ~ LogNormal(2.0, 0.5)
        s ~ truncated(Normal(2.0, 1.0); lower = 0.1)
        for i in eachindex(x)
            x[i] ~ reparameterise(
                LogNormal; mean = m, sd = s, check_args = false
            )
        end
    end

    obs = rand(
        Xoshiro(1),
        native(
            reparameterise(LogNormal; mean = 8.0, sd = 2.0)
        ), 200
    )

    chain = sample(Xoshiro(2), delays(obs), NUTS(), 200; progress = false)

    # The chain is in MOMENT coordinates — `m` and `s`, not a native
    # `mu`/`sigma` that only implies them. That is the whole point of the
    # package.
    pnames = Symbol.(Turing.FlexiChains.parameters(chain))
    @test :m in pnames
    @test :s in pnames
    @test :mu ∉ pnames
    @test :sigma ∉ pnames

    # And the sampler, moving in those coordinates, recovers the moments the
    # data were generated with. This only works if the gradient with respect to
    # the moments is right, so it exercises the closed form under AD end to end.
    @test mean(chain[:m]) ≈ 8.0 rtol = 0.15
    @test mean(chain[:s]) ≈ 2.0 rtol = 0.3
end

@testitem "Turing: the numeric fallback works on the right of ~" tags = [
    :turing,
] begin
    using Distributions, Turing, Random

    # The same shape as the LogNormal tests above, but through the
    # solver-backed Weibull conversion rather than a closed form — the
    # gradient with respect to the moments has to be right for NUTS to
    # sample at all.
    @model function delays(x)
        m ~ LogNormal(2.0, 0.5)
        s ~ truncated(Normal(2.0, 1.0); lower = 0.1)
        for i in eachindex(x)
            x[i] ~ reparameterise(
                Weibull; mean = m, sd = s,
                check_args = false
            )
        end
    end

    obs = rand(
        Xoshiro(1),
        native(
            reparameterise(Weibull; mean = 8.0, sd = 2.0)
        ), 200
    )

    chain = sample(Xoshiro(2), delays(obs), NUTS(), 200; progress = false)

    pnames = Symbol.(Turing.FlexiChains.parameters(chain))
    @test :m in pnames
    @test :s in pnames
    @test mean(chain[:m]) ≈ 8.0 rtol = 0.15
    @test mean(chain[:s]) ≈ 2.0 rtol = 0.3
end

@testitem "Turing: a GLM scores the data in a model" tags = [:turing] begin
    using Distributions, Turing, Random
    using ReparameterisedDistributions: GLMDistribution

    @model function counts(y, X)
        beta ~ filldist(Normal(), size(X, 2))
        a ~ Exponential(1.0)
        y ~ GLMDistribution(
            NegativeBinomial, X, beta; overdispersion = a, check_args = false
        )
    end

    X = [0.5 1.0; -0.5 1.0; 0.0 1.0; 1.0 1.0]
    y = [3, 2, 4, 5]
    beta, a = [0.3, 1.0], 0.2
    glm = GLMDistribution(NegativeBinomial, X, beta; overdispersion = a)
    prior = sum(logpdf.(Normal(), beta)) + logpdf(Exponential(1.0), a)
    @test logjoint(counts(y, X), (; beta, a)) ≈ prior + logpdf(glm, y)
    chain = sample(Xoshiro(3), counts(y, X), NUTS(), 50; progress = false)
    @test all(isfinite, chain[:a])
end
