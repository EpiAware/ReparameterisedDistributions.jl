@testsnippet GLMData begin
    using ReparameterisedDistributions, Distributions, Random
    using ReparameterisedDistributions: GLMDistribution
    using LogExpFunctions: logit

    rng = Xoshiro(20261221)
    n = 30
    X = randn(rng, n, 3)
    beta = [0.3, -0.2, 0.5]
    offset = 0.1 .* randn(rng, n)
    # Each case: family, link, other parameters, observations, and the
    # distribution of one observation with mean `mu`.
    cases = (
        (
            Poisson, log, (;), rand(rng, 0:6, n),
            mu -> Poisson(mu),
        ),
        (
            NegativeBinomial, log, (; dispersion = 3.0), rand(rng, 0:6, n),
            mu -> reparameterise(
                NegativeBinomial; mean = mu, dispersion = 3.0
            ),
        ),
        (
            Normal, identity, (; sd = 0.7), randn(rng, n),
            mu -> Normal(mu, 0.7),
        ),
        (
            Bernoulli, logit, (;), rand(rng, 0:1, n),
            mu -> Bernoulli(mu),
        ),
        (
            Gamma, log, (; shape = 2.0), 0.5 .+ rand(rng, n),
            mu -> reparameterise(Gamma; mean = mu, shape = 2.0),
        ),
    )
end

@testitem "GLM log-density is the sum over observations" setup = [GLMData] begin
    for (D, link, others, y, obs) in cases
        d = GLMDistribution(
            D, X, beta; link, intercept = 1.2, offset, others...
        )
        @test length(d) == n
        @test logpdf(d, y) ≈ sum(logpdf.(obs.(mean(d)), y))
        @test (@inferred logpdf(d, y)) isa Float64
        @test insupport(d, y)
        @test var(d) ≈ var.(obs.(mean(d)))
    end
end

@testitem "GLM mean is the inverse link of eta" setup = [GLMData] begin
    d = GLMDistribution(Poisson, X, beta; intercept = 1.2, offset)
    @test mean(d) ≈ exp.(1.2 .+ X * beta .+ offset)
    @test params(d) == (1.2, beta)

    d = GLMDistribution(Bernoulli, X, beta)
    @test mean(d) ≈ 1 ./ (1 .+ exp.(-(X * beta)))
end

@testitem "GLM with a sparse X gives the same answer" setup = [GLMData] begin
    using SparseArrays: sparse

    for (D, link, others, y, obs) in cases
        dense = GLMDistribution(D, X, beta; link, offset, others...)
        sp = GLMDistribution(D, sparse(X), beta; link, offset, others...)
        @test logpdf(sp, y) ≈ logpdf(dense, y)
    end
end

@testitem "GLM ForwardDiff gradients match differences" setup = [GLMData] begin
    using ForwardDiff: ForwardDiff

    for (D, link, others, y, obs) in cases
        # The coefficients, the intercept and, where there is one, the
        # family's other parameter.
        k = length(others)
        f = function (theta)
            o = NamedTuple{keys(others)}(Tuple(theta[5:(4 + k)]))
            d = GLMDistribution(
                D, X, theta[1:3]; link, intercept = theta[4], offset, o...
            )
            return logpdf(d, y)
        end
        theta = vcat(beta, 0.4, collect(Float64, values(others)))
        g = ForwardDiff.gradient(f, theta)
        h = 1.0e-6
        fd = map(eachindex(theta)) do j
            e = (1:length(theta)) .== j
            (f(theta .+ h .* e) - f(theta .- h .* e)) / (2h)
        end
        @test g ≈ fd rtol = 1.0e-5
    end
end

@testitem "GLM log-density is -Inf at an invalid point" setup = [GLMData] begin
    y = rand(rng, 0:4, n)
    nb = GLMDistribution(NegativeBinomial, X, beta; dispersion = -1.0)
    @test logpdf(nb, y) == -Inf
    @test logpdf(GLMDistribution(Poisson, X, beta), fill(-1, n)) == -Inf
    @test logpdf(GLMDistribution(Poisson, X, beta), fill(0.5, n)) == -Inf
    @test logpdf(GLMDistribution(Bernoulli, X, beta), fill(2, n)) == -Inf
    @test logpdf(GLMDistribution(Normal, X, beta; sd = 0.0), randn(n)) == -Inf
    # The identity link can give a negative Poisson mean.
    @test logpdf(GLMDistribution(Poisson, X, beta; link = identity), y) == -Inf
end

@testitem "GLM draws come from each observation's law" setup = [GLMData] begin
    d = GLMDistribution(Poisson, X, beta; intercept = 1.0)
    draws = rand(Xoshiro(1), d, 4000)
    @test size(draws) == (n, 4000)
    @test vec(sum(draws; dims = 2) ./ 4000) ≈ mean(d) rtol = 0.1
    @test insupport(d, draws[:, 1])
end

@testitem "GLM argument checks" setup = [GLMData] begin
    @test_throws DimensionMismatch GLMDistribution(Poisson, X, [1.0, 2.0])
    @test_throws DimensionMismatch GLMDistribution(
        Poisson, X, beta; offset = zeros(n + 1)
    )
    @test_throws ArgumentError GLMDistribution(Poisson, X, beta; link = sqrt)
    @test_throws ArgumentError GLMDistribution(Gamma, X, beta; shape = 2.0)
    @test_throws ArgumentError GLMDistribution(NegativeBinomial, X, beta)
    @test_throws ArgumentError GLMDistribution(
        Poisson, X, beta; dispersion = 1.0
    )
    @test sprint(show, GLMDistribution(Poisson, X, beta)) ==
        "GLMDistribution{Poisson}(n = 30, p = 3, link = log)"
end

@testitem "GLM fused kernels stay finite at extreme eta" setup = [GLMData] begin
    # The per-observation laws round the mean to 0 or 1 here, where
    # Distributions gives -Inf; the fused kernels work on eta directly.
    X1 = ones(2, 1)
    @test logpdf(GLMDistribution(Bernoulli, X1, [40.0]), [0, 1]) ≈ -40.0
    @test logpdf(GLMDistribution(Bernoulli, X1, [-40.0]), [1, 0]) ≈ -40.0
    nb = GLMDistribution(NegativeBinomial, X1, [-40.0]; dispersion = 2.0)
    @test isfinite(logpdf(nb, [0, 1]))
end

@testitem "GLM wrong-length y" setup = [GLMData] begin
    d = GLMDistribution(Poisson, X, beta)
    err = try
        logpdf(d, zeros(Int, n - 1))
    catch e
        e
    end
    @test err isa DimensionMismatch
    @test occursin("observations", sprint(showerror, err))
end

@testitem "GLM other links use the per-observation sum" setup = [GLMData] begin
    # The four fast families with a link other than their usual one sum each
    # observation's log-density, and a mean outside the family's range gives
    # -Inf.
    Xp = abs.(X) ./ 4
    normal = GLMDistribution(Normal, Xp, beta; link = log, sd = 0.7)
    y = randn(rng, n)
    @test logpdf(normal, y) ≈ sum(logpdf.(Normal.(mean(normal), 0.7), y))
    bern = GLMDistribution(Bernoulli, -Xp, abs.(beta); link = log)
    yb = rand(rng, 0:1, n)
    @test logpdf(bern, yb) ≈ sum(logpdf.(Bernoulli.(mean(bern)), yb))
    @test logpdf(GLMDistribution(Bernoulli, Xp, abs.(beta); link = log), yb) ==
        -Inf
end
