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
        (
            NegativeBinomial, log, (; overdispersion = 0.4), rand(rng, 0:6, n),
            mu -> reparameterise(
                NegativeBinomial; mean = mu, overdispersion = 0.4
            ),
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
    @test params(GLMDistribution(Poisson, X, beta)) === (0.0, beta)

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
    nb = GLMDistribution(
        NegativeBinomial, X, beta; dispersion = -1.0, check_args = false
    )
    @test logpdf(nb, y) == -Inf
    @test logpdf(GLMDistribution(Poisson, X, beta), fill(-1, n)) == -Inf
    @test logpdf(GLMDistribution(Poisson, X, beta), fill(0.5, n)) == -Inf
    @test logpdf(GLMDistribution(Bernoulli, X, beta), fill(2, n)) == -Inf
    normal = GLMDistribution(Normal, X, beta; sd = 0.0, check_args = false)
    @test logpdf(normal, randn(n)) == -Inf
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

@testitem "GLM NegativeBinomial is accurate at any dispersion" setup = [
    GLMData,
] begin
    using SpecialFunctions: loggamma
    using ForwardDiff
    y = [0, 1, 3, 10, 100, 5000]
    eta = [-20.0, 0.0, 1.5, 2.0, 5.0, 9.0]
    Z = zeros(length(y), 1)
    glm(eta, k) = GLMDistribution(
        NegativeBinomial, Z, [0.0]; offset = eta, dispersion = k
    )
    glm_a(eta, a) = GLMDistribution(
        NegativeBinomial, Z, [0.0]; offset = eta, overdispersion = a
    )
    # The same log-density in 400-bit arithmetic, and its derivative with
    # respect to log(k) from a difference small enough to be exact there.
    function exact(k)
        return sum(zip(y, big.(eta))) do (yi, ei)
            loggamma(yi + k) - loggamma(big(yi) + 1) - loggamma(k) +
                k * log(k) + yi * ei - (yi + k) * log(exp(ei) + k)
        end
    end
    setprecision(BigFloat, 400) do
        h = big(10.0)^-50
        for k in 10.0 .^ (-3:20)
            value = Float64(exact(big(k)))
            @test logpdf(glm(eta, k), y) ≈ value rtol = 1.0e-11
            slope = (exact(k * exp(h)) - exact(k * exp(-h))) / 2h
            ad = ForwardDiff.derivative(log(k)) do l
                logpdf(glm(eta, exp(l)), y)
            end
            @test ad ≈ Float64(slope) rtol = 1.0e-9 atol = 1.0e-9
            # By overdispersion, whose own gradient stays finite as it falls.
            by_a = ForwardDiff.derivative(a -> logpdf(glm_a(eta, a), y), 1 / k)
            @test by_a / k ≈ -Float64(slope) rtol = 1.0e-9
        end
    end
    pois = GLMDistribution(Poisson, Z, [0.0]; offset = eta)
    @test logpdf(glm(eta, 1.0e20), y) ≈ logpdf(pois, y)
end

@testitem "GLM takes a family as an instance" setup = [GLMData] begin
    y = rand(rng, 0:4, n)
    @test logpdf(GLMDistribution(Poisson(), X, beta), y) ==
        logpdf(GLMDistribution(Poisson, X, beta), y)
end

@testitem "GLM with each family registered by mean" setup = [GLMData] begin
    y = fill(0.4, n)
    for D in (Gamma, LogNormal, Beta, InverseGaussian, Weibull)
        link = D == Beta ? logit : log
        d = GLMDistribution(D, X, beta; link, sd = 0.2)
        each = [reparameterise(D; mean = mu, sd = 0.2) for mu in mean(d)]
        @test isfinite(logpdf(d, y))
        @test logpdf(d, y) ≈ sum(logpdf.(each, y))
    end
end

@testitem "GLM keeps a Float32 element type" setup = [GLMData] begin
    X32, beta32 = Float32.(X), Float32.(beta)
    for (D, link, others, y, _) in cases
        d = GLMDistribution(D, X32, beta32; link, map(Float32, others)...)
        @test (@inferred logpdf(d, Float32.(y))) isa Float32
    end
end

@testitem "GLM at an infinite linear predictor" setup = [GLMData] begin
    at(D, eta, y; kw...) = logpdf(
        GLMDistribution(D, zeros(1, 1), [0.0]; intercept = eta, kw...), [y]
    )
    for (D, kw) in ((Poisson, (;)), (NegativeBinomial, (; dispersion = 2.0)))
        @test at(D, -Inf, 0; kw...) == 0
        @test at(D, -Inf, 1; kw...) == -Inf
        @test at(D, Inf, 0; kw...) == -Inf
        @test at(D, Inf, 1; kw...) == -Inf
    end
    @test at(Bernoulli, -Inf, 0) == at(Bernoulli, Inf, 1) == 0
    @test at(Bernoulli, -Inf, 1) == at(Bernoulli, Inf, 0) == -Inf
    @test at(Normal, Inf, 0.0; sd = 1.0) == -Inf
end

@testitem "GLM rejects bad parameters when built" setup = [GLMData] begin
    @test_throws "drop `mean`" GLMDistribution(
        Gamma, X, beta; link = log, shape = 2.0, mean = 5.0
    )
    @test_throws "drop `mean`" GLMDistribution(Poisson, X, beta; mean = 5.0)
    @test_throws "is registered" GLMDistribution(Gamma, X, beta; link = log)
    @test_throws DomainError GLMDistribution(Normal, X, beta; sd = -1.0)
    @test_throws DomainError GLMDistribution(
        NegativeBinomial, X, beta; dispersion = 0.0
    )
end

@testitem "GLM rand rejects invalid parameters" setup = [GLMData] begin
    normal = GLMDistribution(Normal, X, beta; sd = -1.0, check_args = false)
    @test_throws DomainError rand(normal)
    # Some of these means are negative.
    @test_throws DomainError rand(
        GLMDistribution(Poisson, X, beta; link = identity)
    )
    gamma = GLMDistribution(Gamma, X, beta; link = log, shape = -1.0)
    @test_throws DomainError rand(gamma)
end
