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
            Weibull, log, (; shape = 2.0), 0.5 .+ rand(rng, n),
            mu -> reparameterise(Weibull; mean = mu, shape = 2.0),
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
        # Distributions scores each column of a matrix through `_logpdf`.
        @test logpdf(d, [y y]) ≈ fill(logpdf(d, y), 2)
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
    # The same with a link that has no fast kernel.
    for sd in (0.0, -1.0, NaN)
        by_log = GLMDistribution(
            Normal, X, beta; link = log, sd, check_args = false
        )
        @test logpdf(by_log, randn(n)) == -Inf
    end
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

@testitem "GLM kernel derivatives match ForwardDiff" setup = [GLMData] begin
    using ForwardDiff: ForwardDiff
    using ReparameterisedDistributions: _poisson_log, _poisson_log_grad,
        _negbin_log, _negbin_log_grad, _bernoulli_logit, _bernoulli_logit_grad
    y = [0, 1, 3, 10, 100, 5000, 2, 0]
    for eta in (
            [-20.0, 0.0, 1.5, 2.0, 5.0, 9.0, 0.7, 3.0],
            [-300.0, 33.9, 34.1, 80.0, 300.0, 800.0, 8.0, 40.0],
        )
        for a in [0.0; 10.0 .^ (-20:4); 0.099; 0.101]
            iszero(a) && maximum(eta) > 700 && continue
            f(p) = _negbin_log(y, p[2:end], p[1])
            ref = ForwardDiff.gradient(f, [a; eta])
            value, g, g_a = _negbin_log_grad(y, eta, a)
            @test value ≈ f([a; eta])
            @test g ≈ ref[2:end]
            @test g_a ≈ ref[1]
        end
        # exp(eta) overflows for a Poisson past 709.
        e = min.(eta, 700.0)
        value, g = _poisson_log_grad(y, e)
        @test value ≈ _poisson_log(y, e)
        @test g ≈ ForwardDiff.gradient(e -> _poisson_log(y, e), e)
        value, g = _bernoulli_logit_grad(min.(y, 1), eta)
        @test value ≈ _bernoulli_logit(min.(y, 1), eta)
        @test g ≈
            ForwardDiff.gradient(e -> _bernoulli_logit(min.(y, 1), e), eta)
    end
    # Invalid points have no gradient.
    @test _negbin_log_grad([1], [0.0], -1.0) == (-Inf, [0.0], 0.0)
    @test _poisson_log_grad([1], [Inf]) == (-Inf, [0.0])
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

@testitem "GLM NegativeBinomial matches its own density" setup = [
    GLMData,
] begin
    using ForwardDiff
    # The density itself is checked against BigFloat in negbin.jl.
    y = [0, 1, 3, 10, 100, 5000]
    eta = [-20.0, 0.0, 1.5, 2.0, 5.0, 9.0]
    glm(eta; kw...) = GLMDistribution(
        NegativeBinomial, zeros(length(eta), 1), [0.0]; offset = eta, kw...
    )
    one_by_one(eta; kw...) = sum(zip(eta, y)) do (e, yi)
        logpdf(reparameterise(NegativeBinomial; mean = exp(e), kw...), yi)
    end
    for a in [0.0; 10.0 .^ (-20:3)]
        by_glm(p) = logpdf(glm(p[2:7]; overdispersion = p[1]), y)
        by_each(p) = one_by_one(p[2:7]; overdispersion = p[1])
        p = [a; eta]
        @test by_glm(p) ≈ by_each(p)
        @test ForwardDiff.gradient(by_glm, p) ≈
            ForwardDiff.gradient(by_each, p)
        k = inv(a)
        @test logpdf(glm(eta; dispersion = k), y) ≈ by_glm(p)
    end
    pois = GLMDistribution(Poisson, zeros(6, 1), [0.0]; offset = eta)
    @test logpdf(glm(eta; overdispersion = 0.0), y) ≈ logpdf(pois, y)

    # exp(800) overflows, and the log-density there is linear in eta.
    big_eta(e) = logpdf(glm([e]; overdispersion = 0.5), [3])
    @test big_eta(800.0) ≈ big_eta(700.0) - 2 * 100
    @test ForwardDiff.derivative(big_eta, 800.0) ≈ -2
    @test logpdf(glm([800.0]; overdispersion = 0.0), [3]) == -Inf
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

@testitem "GLM by overdispersion or dispersion at its limits" begin
    using ReparameterisedDistributions, Distributions
    using ReparameterisedDistributions: GLMDistribution
    glm(beta; kw...) = GLMDistribution(
        NegativeBinomial, [1 0; 0 1], beta; kw...
    )
    y = [1, 2]
    poisson = sum(logpdf.(Poisson.(exp.([1, 2])), y))
    for beta in ([1, 2], [1.0, 2.0])
        @test logpdf(glm(beta; overdispersion = 0), y) ≈ poisson
        @test logpdf(glm(beta; dispersion = Inf), y) ≈ poisson
        @test logpdf(glm(beta; overdispersion = 1), y) ≈
            logpdf(glm(beta; dispersion = 1.0), y)
        for r in (0, -1, -Inf, NaN, 1.0e-320)
            @test_throws DomainError glm(beta; dispersion = r)
            d = glm(beta; dispersion = r, check_args = false)
            @test logpdf(d, y) == -Inf
        end
    end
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

# ForwardDiff breaks a tie by the derivative, so the checks must not compare its
# numbers directly.
@testitem "GLM checks at a boundary ignore the derivative" setup = [
    GLMData,
] begin
    using ForwardDiff
    one_row(D, y, eta, link; kw...) = logpdf(
        GLMDistribution(D, ones(1, 1), [eta]; link, check_args = false, kw...),
        [y]
    )
    for slope in (-1.0, 1.0)
        d(f) = ForwardDiff.derivative(t -> f(slope * t), 0.0)
        # A Poisson mean of 0, a Bernoulli one of 1 and no overdispersion are
        # valid.
        at_zero = one_row(Poisson, 0, ForwardDiff.Dual(0.0, slope), identity)
        @test ForwardDiff.value(at_zero) == 0
        @test d(t -> one_row(Bernoulli, 1, 1 + t, identity)) ≈ slope
        by_a(t) = one_row(
            NegativeBinomial, 3, log(5.0), log; overdispersion = t
        )
        @test d(by_a) ≈ slope * 0.5
        # An sd of 0 is not, and nor is an infinite Poisson mean.
        by_sd(t) = one_row(Normal, 0.3, 0.1, identity; sd = t)
        @test by_sd(ForwardDiff.Dual(0.0, slope)) == -Inf
        @test d(by_sd) == 0
        @test one_row(Poisson, 3, ForwardDiff.Dual(Inf, slope), log) == -Inf
    end
end
