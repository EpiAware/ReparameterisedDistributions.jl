# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# AD-fixture registry implementing the EpiAwarePackageTools `ADRegistry`
# contract: scenarios (each with a ForwardDiff reference), a backend list, and
# broken/skip bookkeeping. The shared harness (driven from `test/ad/setup.jl`)
# consumes these.
#
# Every scenario differentiates with respect to the MOMENTS, which is the point
# of the package: the moments are the estimable parameters, so it is the
# gradient in moment coordinates that inference needs, and the closed-form
# conversion is what has to stay differentiable.
__precompile__(false)
module ADFixtures

    using ComposedDistributions: param_names, reconstruct, sequential, uncertain
    using ConvolvedDistributions: convolved, product
    using ADTypes: AutoForwardDiff, AutoReverseDiff, AutoMooncake,
        AutoMooncakeForward, AutoEnzyme
    using DifferentiationInterface: DifferentiationInterface, Constant
    import DifferentiationInterfaceTest as DIT
    import ForwardDiff, ReverseDiff, Enzyme, Mooncake
    using Distributions: Bernoulli, Beta, BetaBinomial, Exponential, Frechet,
        Gamma, InverseGaussian, LogNormal, NegativeBinomial, Normal, Poisson,
        SkewNormal, Uniform, Weibull, ccdf, cdf, censored, logccdf, logcdf,
        logdiffcdf, loglikelihood, logpdf, mean, params, pdf,
        product_distribution, truncated
    import ReparameterisedDistributions as RD
    using ReparameterisedDistributions: GLMDistribution, reparameterise
    using SpecialFunctions: gamma
    using SparseArrays: sparse

    export scenarios, backends, broken_scenario_names,
        backend_broken_scenarios, backend_skip_scenarios

    # ForwardDiff reference gradient for a scenario function.
    function _reference(f, θ, contexts)
        return DifferentiationInterface.gradient(
            f, AutoForwardDiff(), θ, contexts...
        )
    end

    # Observations travel as a `Constant` context rather than a closure capture,
    # so Enzyme differentiates cleanly.
    const _OBS = [4.2, 7.1, 9.8, 12.4, 6.0]

    # Counts, for the discrete family.
    const _COUNTS = [3, 8, 12, 5, 21]

    # Covariates and observations for the GLM scenarios, with
    # `θ = [beta..., intercept, other parameter]`.
    const _GLM_X = [0.5 -1.0; -0.3 0.4; 1.2 0.1; 0.0 -0.6; -0.8 0.9]
    const _GLM_COUNTS = [3, 1, 6, 2, 0]
    # No count is above 10, the number of them, so a table scores them.
    const _MANY_X = collect(range(-1.0, 1.0; length = 10))
    const _MANY_COUNTS = [3, 1, 6, 2, 0, 4, 1, 0, 9, 2]
    # The means can be 0 with no count, and tiny with one.
    const _SIZES = [0.0, 1.0e-300, 1.0, 0.5, 0.0, 2.0, 1.0e-300, 0.1, 4.0, 1.0]
    const _SIZED_COUNTS = [0, 2, 6, 2, 0, 4, 12, 0, 19, 2]
    # Successes out of 12 trials.
    const _FEW = [1, 3, 5, 8]
    # Counts too large for one.
    const _LARGE_COUNTS = [30, 0, 61, 22, 5, 41, 13, 8, 95, 27]
    # Successes out of trials, one record with none, few enough trials for a
    # table and then too many.
    const _TRIALS = [5, 0, 9, 3, 1, 10, 4, 2, 6, 8]
    const _SUCCESSES = [2, 0, 9, 0, 1, 6, 1, 0, 4, 3]
    const _LARGE_TRIALS = [50, 0, 90, 30, 1, 400, 4, 2, 60, 80]
    const _LARGE_SUCCESSES = [20, 0, 90, 0, 1, 130, 1, 0, 40, 30]
    const _GLM_BINARY = [1, 0, 1, 1, 0]
    const _GLM_REALS = [0.7, -0.4, 1.9, 0.2, -1.1]
    const _GLM_POSITIVE = [1.2, 0.6, 3.4, 0.9, 0.3]

    function _glm(D, X, θ; kw...)
        return GLMDistribution(D, X, θ[1:2]; intercept = θ[3], kw...)
    end

    _glm_poisson(θ, X, y) = logpdf(_glm(Poisson, X, θ), y)
    const _GLM_OFFSET = [0.1, -0.2, 0.0, 0.3, -0.1]
    # Covariates that depend on a parameter: the second column of X is scaled
    # by θ[4], so the gradient must reach X itself.
    function _glm_poisson_active_x(θ, X, y)
        d = GLMDistribution(
            Poisson, X .* [1.0 θ[4]], θ[1:2]; intercept = θ[3]
        )
        return logpdf(d, y)
    end
    function _glm_poisson_offset(θ, X, y, offset)
        return logpdf(_glm(Poisson, X, θ; offset), y)
    end
    function _glm_negbin(θ, X, y)
        return logpdf(_glm(NegativeBinomial, X, θ; dispersion = θ[4]), y)
    end
    # By overdispersion and without an intercept.
    function _glm_negbin_overdispersion(θ, X, y)
        d = GLMDistribution(
            NegativeBinomial, X, θ[1:2]; overdispersion = θ[3],
            check_args = false
        )
        return logpdf(d, y)
    end
    _glm_normal(θ, X, y) = logpdf(_glm(Normal, X, θ; sd = θ[4]), y)
    _glm_bernoulli(θ, X, y) = logpdf(_glm(Bernoulli, X, θ), y)
    # A family with no fused kernel, through its `(mean, shape)` registration.
    function _glm_gamma(θ, X, y)
        return logpdf(_glm(Gamma, X, θ; link = log, shape = θ[4]), y)
    end

    # Proportions, for Beta: its support is (0, 1), so `_OBS` does not fit.
    const _PROPS = [0.12, 0.35, 0.28, 0.41, 0.19]

    # `θ = [mean, sd]` — the coordinates a sampler actually moves in.
    function _meansd_loglik(θ, obs)
        d = reparameterise(
            LogNormal; mean = θ[1], sd = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # The variance-named parameterisation, so the second registered name tuple
    # is covered rather than assumed to behave.
    function _meanvar_loglik(θ, obs)
        d = reparameterise(
            LogNormal; mean = θ[1], var = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # A `cdf` path as well as a density one: a censored or truncated likelihood
    # differentiates through the cdf, and that path can break independently.
    function _meansd_cdf(θ, obs)
        d = reparameterise(
            LogNormal; mean = θ[1], sd = θ[2], check_args = false
        )
        return sum(x -> cdf(d, x), obs)
    end

    function _gamma_tail(θ, obs)
        d = reparameterise(Gamma; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> logccdf(d, x), obs)
    end
    function _gamma_interval(θ, obs)
        d = reparameterise(Gamma; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> logdiffcdf(d, x + 1, x), obs)
    end

    function _gamma_meansd_loglik(θ, obs)
        d = reparameterise(Gamma; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> logpdf(d, x), obs)
    end

    # The observations and the bounds of a truncation.
    _truncation(l, u) = (Constant(_OBS), Constant(l), Constant(u))

    const _BOUNDED = [2.5, 4.0, 7.5, 12.0, 20.0]
    const _BOUNDED_COUNTS = [0, 2, 5, 11, 20]
    # Many observations between two bounds, of which 0 cuts nothing off.
    _truncated_from_0(θ, obs) = loglikelihood(
        truncated(
            reparameterise(
                InverseGaussian; mean = θ[1], sd = θ[2], check_args = false
            ), 0.0, 20.0
        ), obs
    )
    _censored_from_0(θ, obs) = loglikelihood(
        censored(
            reparameterise(
                Weibull; mean = θ[1], sd = θ[2], check_args = false
            ), 0.0, 20.0
        ), obs
    )
    _bounded_counts(θ, obs) = loglikelihood(
        truncated(
            reparameterise(
                NegativeBinomial;
                mean = θ[1], overdispersion = θ[2], check_args = false
            ), 0, 20
        ), obs
    )
    _inside_loglik(θ, obs) = loglikelihood(
        truncated(
            reparameterise(
                Weibull; mean = θ[1], sd = θ[2], check_args = false
            ), 2.0, 30.0
        ), obs
    )

    # Truncated below, above or on both sides.
    function _truncated_loglik(θ, obs, lower, upper)
        d = truncated(
            reparameterise(
                Gamma; mean = θ[1], shape = θ[2], check_args = false
            ), lower, upper
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # Every variance form goes through one method.
    function _gamma_meanvar_loglik(θ, obs)
        d = reparameterise(Gamma; mean = θ[1], var = θ[2], check_args = false)
        return loglikelihood(d, obs)
    end

    # The (mean, shape) pair derives only the scale, so it is a different code
    # path from (mean, sd) and can break on its own.
    function _gamma_meanshape_loglik(θ, obs)
        d = reparameterise(
            Gamma; mean = θ[1], shape = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # The discrete family. Counts are the observations, and the gradient is
    # taken with respect to the mean and the overdispersion — a `1 / a` appears
    # in the conversion, so this is the most fragile of the closed forms under
    # AD.
    function _nbinom_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; mean = θ[1], overdispersion = θ[2],
            check_args = false
        )
        return sum(k -> logpdf(d, k), counts)
    end

    # By the names most families share.
    function _nbinom_meansd_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; mean = θ[1], sd = θ[2], check_args = false
        )
        return sum(k -> logpdf(d, k) + logcdf(d, k), counts)
    end
    function _nbinom_meanvar_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; mean = θ[1], var = θ[2], check_args = false
        )
        return loglikelihood(d, counts)
    end
    function _normal_meansd_loglik(θ, obs)
        d = reparameterise(Normal; mean = θ[1], sd = θ[2], check_args = false)
        return loglikelihood(d, obs) +
            loglikelihood(truncated(d; lower = 0.0), obs)
    end

    # Each count with its own mean and one overdispersion, as a model of a time
    # series has them.
    function _nbinom_own_means(θ, counts)
        return sum(eachindex(counts)) do i
            d = reparameterise(
                NegativeBinomial; mean = θ[i], overdispersion = θ[end],
                check_args = false
            )
            logpdf(d, counts[i])
        end
    end

    # By the log of the mean, as finite differences cannot step from a tiny one.
    function _nbinom_tiny_loglik(θ, counts)
        return _nbinom_meanvar_loglik([exp(θ[1]), θ[2]], counts)
    end
    function _nbinom_tiny_tails(θ, counts)
        d = reparameterise(
            NegativeBinomial; mean = exp(θ[1]), var = θ[2], check_args = false
        )
        return sum(counts) do y
            logccdf(d, y) + ccdf(d, y) + logpdf(truncated(d; lower = 1), y + 1)
        end
    end
    # Each tail, on both sides of the mean, and its log.
    function _nbinom_tails(θ, counts)
        d = reparameterise(
            NegativeBinomial; mean = θ[1], overdispersion = θ[2],
            check_args = false
        )
        return sum(k -> cdf(d, k) + logcdf(d, k) + logccdf(d, k), counts)
    end

    # The reciprocal convention. `θ = [dispersion, mean]`, the canonical
    # (sorted) order the wrapper itself stores, so this exercises the
    # parameterisation the way the closed form actually sees it rather than the
    # call-site order.
    function _nbinom_dispersion_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; dispersion = θ[1], mean = θ[2],
            check_args = false
        )
        return sum(k -> logpdf(d, k), counts)
    end

    # `θ = [rate]` — a single-parameter family, so this also exercises a
    # length-1 registered name tuple under AD.
    function _exponential_rate_loglik(θ, obs)
        d = reparameterise(Exponential; rate = θ[1], check_args = false)
        return sum(x -> logpdf(d, x), obs)
    end

    # The reciprocal of (mean, shape): the rate, not the mean, is
    # native-adjacent here (native scale = 1 / rate), so this is a different
    # code path.
    function _gamma_rateshape_loglik(θ, obs)
        d = reparameterise(
            Gamma; rate = θ[1], shape = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # `θ = [centre, mass_below_centre, scale]`, the canonical (sorted) order.
    # Not a `cdf` scenario: Distributions.jl has no `cdf` for `SkewNormal` at
    # all (Owen's T is not implemented there), so only the density path is
    # exercised.
    function _skewnormal_loglik(θ, obs)
        d = reparameterise(
            SkewNormal; centre = θ[1], mass_below_centre = θ[2],
            scale = θ[3], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # `θ = [mean, sd]`. The conversion divides by `sd^2` twice over (once inside
    # `nu`, once again through `alpha`/`beta`), so this is the fragile case
    # among the new closed forms under AD.
    function _beta_meansd_loglik(θ, props)
        d = reparameterise(Beta; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> logpdf(d, x), props)
    end

    # `θ = [mean, sd]`. Unlike Gamma, the mean is already native here (the
    # conversion only derives the shape), so this exercises a closed form that
    # differentiates through a cube rather than a ratio of squares.
    function _invgauss_meansd_loglik(θ, obs)
        d = reparameterise(
            InverseGaussian; mean = θ[1], sd = θ[2],
            check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # The one family with no exact formula, so its derivative comes from the
    # implicit function theorem (see src/families.jl).
    function _weibull_meansd_loglik(θ, obs)
        d = reparameterise(
            Weibull; mean = θ[1], sd = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    function _weibull_meanshape_loglik(θ, obs)
        d = reparameterise(
            Weibull; mean = θ[1], shape = θ[2], check_args = false
        )
        return sum(x -> logpdf(d, x), obs)
    end

    # A family registered elsewhere, which finds its root with `solve_moment`:
    # the Weibull by its mean and coefficient of variation.
    const _CVMean = Val{(:cv, :mean)}
    RD.valid_moments(::Type{Weibull}, ::_CVMean, vals) = all(>(0), vals)
    function RD.to_native(::Type{Weibull}, names::_CVMean, vals)
        cv, mean = vals
        s = RD.solve_moment(
            Weibull, names, (s, v) -> RD._weibull_residual(s, (one(s), v[1])),
            RD._weibull_deriv, pvals -> (-4.0, 8.0), vals
        )
        shape = exp(s)
        return Weibull(
            shape, mean / gamma(1 + 1 / shape); check_args = false
        )
    end
    function _weibull_cvmean_loglik(θ, obs)
        d = reparameterise(
            Weibull; cv = θ[1], mean = θ[2], check_args = false
        )
        return loglikelihood(d, obs)
    end

    # Converts to the native Weibull once, not once per observation. The Hessian
    # test uses it.
    function _weibull_meansd_loglikelihood(θ, obs)
        d = reparameterise(
            Weibull; mean = θ[1], sd = θ[2], check_args = false
        )
        return loglikelihood(d, obs)
    end

    function _gamma_meansd_cdf(θ, obs)
        d = reparameterise(Gamma; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> cdf(d, x), obs)
    end

    function _beta_meansd_cdf(θ, props)
        d = reparameterise(Beta; mean = θ[1], sd = θ[2], check_args = false)
        return sum(x -> cdf(d, x), props)
    end

    # Censored data record an observation beyond a bound at the bound, so the
    # observations are clamped into the window and the boundary masses are
    # scored too; outside it the log-likelihood would be `-Inf`.
    function _gamma_censored_loglik(θ, obs)
        d = censored(
            reparameterise(Gamma; mean = θ[1], sd = θ[2], check_args = false),
            5.0, 11.0
        )
        return sum(x -> logpdf(d, clamp(x, 5.0, 11.0)), obs)
    end

    # A concentration below a detection limit, as in a PCR series. The sd is a
    # multiple of the mean, so a mean of 0 is a point mass at 0. The last term
    # keeps the right gradient from being zero there.
    function _detection_loglik(θ, limit)
        return _below_limit(Gamma, θ, limit) +
            _below_limit(LogNormal, θ, limit) +
            _below_limit(Weibull, θ, limit) +
            _below_limit(InverseGaussian, θ, limit) + _detection_last(θ)
    end
    function _below_limit(::Type{D}, θ, limit) where {D}
        d = reparameterise(
            D; mean = θ[1], sd = θ[2] * θ[1], check_args = false
        )
        return logcdf(d, limit) + logpdf(censored(d; lower = limit), limit) +
            loglikelihood(censored(d; lower = limit), [limit, limit]) +
            pdf(d, limit) + cdf(d, limit) + ccdf(d, limit) +
            logdiffcdf(d, limit, -limit)
    end
    _detection_last(θ, _...) = _gamma_meansd_loglik([8.0, 8.0 * θ[2]], _OBS)

    # At a negative mean the likelihood is a constant 0, where a backend can
    # give `NaN` instead of a zero gradient. The log-likelihood at the positive
    # mean is added so that the right answer is not zero.
    function _gamma_invalid_lik(θ, obs)
        return exp(_gamma_meansd_loglik(θ, obs)) +
            _gamma_meansd_loglik([-θ[1], θ[2]], obs)
    end
    function _truncated_invalid_lik(θ, obs, lower, upper)
        return exp(_truncated_loglik(θ, obs, lower, upper)) +
            _gamma_meanshape_loglik([-θ[1], θ[2]], obs)
    end

    # Many counts scored in one call, with a mean each. The parameters are an
    # intercept, a slope and the spread.
    _joint(; kw...) = product_distribution(
        reparameterise(NegativeBinomial; kw..., check_args = false)
    )
    function _counts_by_mean(θ, x, y)
        means = exp.(θ[1] .+ θ[2] .* x)
        return logpdf(_joint(; mean = means, overdispersion = θ[3]), y)
    end
    function _counts_by_log_mean(θ, x, y)
        log_mean = θ[1] .+ θ[2] .* x
        return logpdf(_joint(; log_mean, dispersion = θ[3]), y)
    end
    function _counts_means_only(θ, x, y)
        means = exp.(θ[1] .+ θ[2] .* x)
        return logpdf(_joint(; mean = means, overdispersion = 0.5), y)
    end
    function _counts_spread_only(θ, means, y)
        return logpdf(_joint(; mean = means, overdispersion = θ[1]), y)
    end
    # With an overdispersion for each count as well.
    _spreads(θ, x) = θ[3] .* exp.(θ[4] .* x)
    function _each_by_mean(θ, x, y)
        means = exp.(θ[1] .+ θ[2] .* x)
        return logpdf(
            _joint(; mean = means, overdispersion = _spreads(θ, x)), y
        )
    end
    function _each_by_log_mean(θ, x, y)
        log_mean = θ[1] .+ θ[2] .* x
        return logpdf(_joint(; log_mean, dispersion = _spreads(θ, x)), y)
    end
    function _each_means_only(θ, x, spreads, y)
        means = exp.(θ[1] .+ θ[2] .* x)
        return logpdf(_joint(; mean = means, overdispersion = spreads), y)
    end
    function _each_spreads_only(θ, x, means, y)
        spreads = exp.(θ[1] .+ θ[2] .* x)
        return logpdf(_joint(; mean = means, dispersion = spreads), y)
    end
    # Means in proportion to `sizes`, which can be 0 or tiny.
    function _poisson_by_mean(θ, sizes, y)
        means = θ[1] .* sizes .+ θ[2] .* sizes .^ 2
        laws = reparameterise(Poisson; mean = means, check_args = false)
        return logpdf(product_distribution(laws), y)
    end
    function _counts_by_size(θ, sizes, y)
        means = θ[1] .* sizes .+ θ[2] .* sizes .^ 2
        return logpdf(_joint(; mean = means, overdispersion = θ[3]), y)
    end
    function _each_by_size(θ, sizes, y)
        means = θ[1] .* sizes .+ θ[2] .* sizes .^ 2
        spreads = θ[3] .* (1 .+ sizes)
        return logpdf(_joint(; mean = means, overdispersion = spreads), y)
    end
    _poisson_one(θ, y) = logpdf(
        reparameterise(Poisson; mean = θ[1], check_args = false), y
    )
    _poisson_loglik(θ, y) = loglikelihood(
        reparameterise(Poisson; mean = θ[1], check_args = false), y
    )
    function _poisson_counts(θ, x, y)
        laws = reparameterise(
            Poisson; log_mean = θ[1] .+ θ[2] .* x, check_args = false
        )
        return logpdf(product_distribution(laws), y)
    end
    # Successes out of trials, with θ = [correlation, probability].
    _betabinom(θ, trials) = reparameterise(
        BetaBinomial; correlation = θ[1], probability = θ[2], trials,
        check_args = false
    )
    function _betabinom_loglik(θ, y)
        d = _betabinom(θ, 12)
        return sum(k -> logpdf(d, k), y) + loglikelihood(d, y)
    end
    function _betabinom_tails(θ, y)
        d = _betabinom(θ, 12)
        return sum(k -> cdf(d, k) + logcdf(d, k) + logccdf(d, k), y)
    end
    function _betabinom_cut(θ, y)
        d = _betabinom(θ, 12)
        return sum(k -> logpdf(truncated(d; lower = 1), k), y) +
            logdiffcdf(d, 5, 2)
    end
    # Many records, with θ = [intercept, slope, correlation].
    _chances(θ, x) = inv.(1 .+ exp.(-θ[1] .- θ[2] .* x))
    function _records(θ, x, trials, y)
        laws = _betabinom((θ[3], _chances(θ, x)), trials)
        return logpdf(product_distribution(laws), y)
    end
    function _records_chances_only(θ, x, trials, y)
        laws = _betabinom((0.2, _chances(θ, x)), trials)
        return logpdf(product_distribution(laws), y)
    end
    function _records_correlation_only(θ, chances, trials, y)
        laws = _betabinom((θ[1], chances), trials)
        return logpdf(product_distribution(laws), y)
    end
    function _records_one_chance(θ, trials, y)
        return logpdf(product_distribution(_betabinom(θ, trials)), y)
    end
    function _nbinom_logmean_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; log_mean = θ[1], overdispersion = θ[2],
            check_args = false
        )
        return sum(y -> logpdf(d, y), counts)
    end
    function _nbinom_dispersion_logmean_loglik(θ, counts)
        d = reparameterise(
            NegativeBinomial; dispersion = θ[1], log_mean = θ[2],
            check_args = false
        )
        return loglikelihood(d, counts)
    end
    function _poisson_logmean_loglik(θ, counts)
        d = reparameterise(Poisson; log_mean = θ[1], check_args = false)
        return sum(y -> logpdf(d, y), counts)
    end

    # `f` with each parameter in turn at an impossible value, plus `f` at good
    # ones, so that the right gradient is not zero. `θ` is the impossible values
    # and then the good ones. The conversion's derivative can overflow at the
    # impossible ones, where a backend can give `NaN`.
    struct _BesideImpossible{F}
        f::F
    end
    function (beside::_BesideImpossible)(θ, obs)
        n = length(θ) ÷ 2
        total = beside.f(θ[(n + 1):end], obs)
        for i in 1:n
            total += beside.f([θ[j == i ? j : n + j] for j in 1:n], obs)
        end
        return total
    end

    # Every law at good values, and the data it is scored on.
    function _families()
        return (
            ("LogNormal(mean, sd)", _meansd_loglik, [8.0, 2.0], _OBS),
            ("LogNormal(mean, var)", _meanvar_loglik, [8.0, 4.0], _OBS),
            ("Gamma(mean, sd)", _gamma_meansd_loglik, [8.0, 3.0], _OBS),
            ("Gamma(mean, var)", _gamma_meanvar_loglik, [8.0, 9.0], _OBS),
            ("Gamma(mean, shape)", _gamma_meanshape_loglik, [8.0, 3.0], _OBS),
            ("Gamma(rate, shape)", _gamma_rateshape_loglik, [0.5, 3.0], _OBS),
            (
                "NegativeBinomial(mean, overdispersion)", _nbinom_loglik,
                [10.0, 0.1], _COUNTS,
            ),
            (
                "NegativeBinomial(dispersion, mean)",
                _nbinom_dispersion_loglik, [2.0, 10.0], _COUNTS,
            ),
            (
                "NegativeBinomial(mean, sd)", _nbinom_meansd_loglik,
                [8.0, 5.0], _COUNTS,
            ),
            (
                "NegativeBinomial(mean, var)", _nbinom_meanvar_loglik,
                [8.0, 25.0], _COUNTS,
            ),
            (
                "NegativeBinomial(log_mean, overdispersion)",
                _nbinom_logmean_loglik, [2.3, 0.1], _COUNTS,
            ),
            (
                "NegativeBinomial(dispersion, log_mean)",
                _nbinom_dispersion_logmean_loglik, [2.0, 2.3], _COUNTS,
            ),
            (
                "BetaBinomial(correlation, probability, trials)",
                _betabinom_loglik, [0.1, 0.3], _FEW,
            ),
            ("Poisson(log_mean)", _poisson_logmean_loglik, [2.3], _COUNTS),
            ("Exponential(rate)", _exponential_rate_loglik, [0.5], _OBS),
            (
                "SkewNormal(centre, mass_below_centre, scale)",
                _skewnormal_loglik, [8.0, 0.3, 2.0], _OBS,
            ),
            ("Beta(mean, sd)", _beta_meansd_loglik, [0.3, 0.1], _PROPS),
            ("Normal(mean, sd)", _normal_meansd_loglik, [8.0, 3.0], _OBS),
            (
                "InverseGaussian(mean, sd)", _invgauss_meansd_loglik,
                [3.0, 2.0], _OBS,
            ),
            ("Weibull(mean, sd)", _weibull_meansd_loglik, [8.0, 3.0], _OBS),
            (
                "Weibull(mean, shape)", _weibull_meanshape_loglik,
                [8.0, 3.0], _OBS,
            ),
        )
    end
    function _beside_cases()
        impossible = (("infinite", Inf), ("zero", 0.0), ("negative", -1.0))
        return [
            (
                "$name loglik beside $kind values", _BesideImpossible(f),
                [fill(value, length(θ)); θ], (Constant(obs),),
            ) for (name, f, θ, obs) in _families()
                for (kind, value) in impossible
        ]
    end

    # The sum of a law and a uniform window, by its closed form where the values
    # are valid. `D` and `names` are types, so that Enzyme can infer the law.
    struct _Windowed{D, names} end
    function (::_Windowed{D, names})(θ, obs) where {D, names}
        vals = NamedTuple{names}(ntuple(i -> θ[i], Val(length(names))))
        d = convolved(
            reparameterise(D; vals..., check_args = false), Uniform(0.0, 1.0)
        )
        return sum(logpdf(d, obs)) + logcdf(d, obs[1]) + logccdf(d, obs[2])
    end
    # A law scaled by a fitted number, which is the last of `θ`.
    struct _Scaled{D, names, F}
        combine::F
    end
    _Scaled{D, names}(f::F) where {D, names, F} = _Scaled{D, names, F}(f)
    function (scaled::_Scaled{D, names})(θ, obs) where {D, names}
        vals = NamedTuple{names}(ntuple(i -> θ[i], Val(length(names))))
        law = reparameterise(D; vals..., check_args = false)
        d = scaled.combine(θ[end] * law, Uniform(0.5, 1.5))
        return sum(logpdf(d, obs)) + logcdf(d, obs[1]) + logccdf(d, obs[2])
    end
    function _windowed_cases()
        moments = (:mean, :sd)
        kinds = (("sum", convolved), ("product", product))
        scaled = [
            (
                "scaled $(nameof(D))($(join(names, ", "))) in a $kind",
                _Scaled{D, names}(combine), θ, (Constant(_OBS),),
            ) for (D, names, θ) in (
                    (Gamma, moments, [8.0, 3.0, 0.8]),
                    (LogNormal, moments, [8.0, 2.0, 0.8]),
                    (Weibull, (:mean, :shape), [8.0, 3.0, 0.8]),
                ) for (kind, combine) in kinds
        ]
        windowed = [
            (
                "$(nameof(D))($(join(names, ", "))) in a window",
                _Windowed{D, names}(), θ, (Constant(obs),),
            ) for (D, names, θ, obs) in (
                    (LogNormal, moments, [8.0, 2.0], _OBS),
                    (Gamma, moments, [8.0, 3.0], _OBS),
                    (Gamma, (:rate, :shape), [0.5, 3.0], _OBS),
                    (Weibull, moments, [8.0, 3.0], _OBS),
                    (Weibull, (:mean, :shape), [8.0, 3.0], _OBS),
                    (Exponential, (:rate,), [0.5], _OBS),
                    (Normal, moments, [8.0, 3.0], _OBS),
                    (InverseGaussian, moments, [3.0, 2.0], _OBS),
                    (Beta, moments, [0.3, 0.1], _PROPS),
                    (
                        NegativeBinomial, (:mean, :overdispersion), [8.0, 0.5],
                        _OBS,
                    ),
                )
        ]
        return [windowed; scaled]
    end

    # A composed chain, scored at the fitted parameters `θ`.
    _chain_loglik(θ, tree, rows) = logpdf(reconstruct(tree, θ), rows)
    # The chain is a law, a Gamma and the law again. In the first tree one
    # parameter of the law and one of the Gamma are fitted and the second law is
    # fixed, and in the other everything is fitted.
    function _chains(d)
        prior = LogNormal(0.0, 1.0)
        fitted(d, names) = uncertain(
            d; NamedTuple{names}(map(_ -> prior, names))...
        )
        delay, names = Gamma(2.0, 1.0), param_names(d)
        one = sequential(
            :a_b => fitted(d, names[1:1]), :b_c => fitted(delay, (:alpha,)),
            :c_d => d
        )
        all = sequential(
            :a_b => fitted(d, names), :b_c => fitted(delay, (:alpha, :theta)),
            :c_d => fitted(d, names)
        )
        vals = collect(params(d))
        return (
            ("one law", one, [1.02 * vals[1], 2.2]),
            ("every law", all, [1.02 .* vals; 2.2; 1.1; 0.98 .* vals]),
        )
    end
    function _chain_rows(steps)
        return [
            (a = 0.0, b = x, c = x + 2.5, d = x + 2.5 + y)
                for (x, y) in zip(steps, reverse(steps))
        ]
    end

    function _frechet_mean(θ, scale)
        return mean(Frechet(θ[1], scale))
    end

    # The tests run every group. The benchmarks time only the default.
    const CATEGORIES = (:marginal, :impossible, :composed, :convolved)

    @doc raw"""
        scenarios(; with_reference = false, category = :marginal)

    The AD gradient scenarios of one of the `CATEGORIES`.
    Each is a `DIT.Scenario{:gradient, :out}` whose
    `res1` carries a ForwardDiff reference when `with_reference = true`.
    """
    function scenarios(;
            with_reference::Bool = false, category::Symbol = :marginal
        )
        out = DIT.Scenario{:gradient, :out}[]
        reals = (Constant(_OBS),)
        counts = (Constant(_COUNTS),)
        props = (Constant(_PROPS),)

        cases = (
            ("LogNormal(mean, sd) loglik", _meansd_loglik, [8.0, 2.0], reals),
            ("LogNormal(mean, var) loglik", _meanvar_loglik, [8.0, 4.0], reals),
            ("LogNormal(mean, sd) cdf", _meansd_cdf, [8.0, 2.0], reals),
            ("Gamma(mean, sd) loglik", _gamma_meansd_loglik, [8.0, 3.0], reals),
            (
                "Gamma(mean, var) loglik", _gamma_meanvar_loglik, [8.0, 9.0],
                reals,
            ),
            (
                "Gamma(mean, shape) loglik", _gamma_meanshape_loglik,
                [8.0, 3.0], reals,
            ),
            (
                "NegativeBinomial(mean, overdispersion) loglik", _nbinom_loglik,
                [10.0, 0.1], counts,
            ),
            (
                "NegativeBinomial(dispersion, mean) loglik",
                _nbinom_dispersion_loglik, [2.0, 10.0], counts,
            ),
            (
                "NegativeBinomial(mean, sd) loglik", _nbinom_meansd_loglik,
                [8.0, 5.0], counts,
            ),
            (
                "NegativeBinomial(mean, var) loglik", _nbinom_meanvar_loglik,
                [8.0, 25.0], counts,
            ),
            (
                "Normal(mean, sd) loglik", _normal_meansd_loglik, [8.0, 3.0],
                reals,
            ),
            (
                "NegativeBinomial(mean, overdispersion) own means",
                _nbinom_own_means, [collect(1.0:19.0); 0.1],
                (Constant([0:9; 8:2:24]),),
            ),
            # Close to a Poisson, where the native parameters lose the gradient.
            (
                "NegativeBinomial(mean, overdispersion) loglik near Poisson",
                _nbinom_loglik, [10.0, 1.0e-8], counts,
            ),
            (
                "NegativeBinomial(mean, overdispersion) loglik at the Poisson",
                _nbinom_loglik, [10.0, 0.0], counts,
            ),
            (
                "NegativeBinomial(mean, overdispersion) loglik at a zero mean",
                _nbinom_loglik, [0.0, 0.5], (Constant([0, 0]),),
            ),
            (
                "NegativeBinomial(mean, overdispersion) tails", _nbinom_tails,
                [10.0, 0.5], counts,
            ),
            (
                "NegativeBinomial(mean, overdispersion) tails near Poisson",
                _nbinom_tails, [10.0, 1.0e-8], counts,
            ),
            (
                "NegativeBinomial(mean, overdispersion) tails at the Poisson",
                _nbinom_tails, [10.0, 0.0], counts,
            ),
            [
                (
                    "NegativeBinomial(mean, var) $name at a mean of $m", f,
                    [log(m), 1.0], counts,
                )
                    for m in (1.0e-20, 1.0e-90, 1.0e-200) for (name, f) in (
                        ("loglik", _nbinom_tiny_loglik),
                        ("tails", _nbinom_tiny_tails),
                    )
            ]...,
            (
                "NegativeBinomial(dispersion, mean) loglik near Poisson",
                _nbinom_dispersion_loglik, [1.0e8, 10.0], counts,
            ),
            (
                "Exponential(rate) loglik", _exponential_rate_loglik, [0.5],
                reals,
            ),
            (
                "Gamma(rate, shape) loglik", _gamma_rateshape_loglik,
                [0.5, 3.0], reals,
            ),
            (
                "SkewNormal(centre, mass_below_centre, scale) loglik",
                _skewnormal_loglik, [8.0, 0.3, 2.0], reals,
            ),
            ("Beta(mean, sd) loglik", _beta_meansd_loglik, [0.3, 0.1], props),
            (
                "Beta(mean, sd) loglik with a second parameter of 1",
                _beta_meansd_loglik, [0.5, sqrt(1 / 12)], props,
            ),
            (
                "InverseGaussian(mean, sd) loglik", _invgauss_meansd_loglik,
                [3.0, 2.0], reals,
            ),
            (
                "Weibull(mean, sd) loglik", _weibull_meansd_loglik, [8.0, 3.0],
                reals,
            ),
            (
                "Weibull(mean, shape) loglik", _weibull_meanshape_loglik,
                [8.0, 3.0], reals,
            ),
            (
                "Weibull(cv, mean) loglik, by solve_moment",
                _weibull_cvmean_loglik, [0.4, 8.0], reals,
            ),
            # Near the edge of the moments that are supported (see
            # `_weibull_shape_max` in src/families.jl). On the edge itself every
            # backend gives NaN or Inf.
            (
                "Weibull(mean, sd) loglik (near CV window edge)",
                _weibull_meansd_loglik, [74.916, 1.079], reals,
            ),
            (
                "Gamma(mean, sd) likelihood at invalid moments",
                _gamma_invalid_lik, [-8.0, 3.0], reals,
            ),
            ("Gamma(mean, sd) cdf", _gamma_meansd_cdf, [8.0, 3.0], reals),
            ("Beta(mean, sd) cdf", _beta_meansd_cdf, [0.3, 0.1], props),
            # Far in the upper tail, where the cdf rounds to 1.
            (
                "Gamma(mean, sd) logccdf in the far tail", _gamma_tail,
                [8.0, 2.0], (Constant([40.0, 90.0]),),
            ),
            (
                "Gamma(mean, sd) logdiffcdf in the far tail", _gamma_interval,
                [8.0, 2.0], (Constant([40.0, 90.0]),),
            ),
            (
                "a detection limit at a mean of 0", _detection_loglik,
                [0.0, 0.4], (Constant(1.0),),
            ),
            (
                "censored(Gamma(mean, sd)) loglik", _gamma_censored_loglik,
                [8.0, 3.0], reals,
            ),
            (
                "truncated(InverseGaussian(mean, sd)) from 0",
                _truncated_from_0, [4.0, 2.0], (Constant(_BOUNDED),),
            ),
            (
                "censored(Weibull(mean, sd)) from 0", _censored_from_0,
                [8.0, 3.0], (Constant(_BOUNDED),),
            ),
            (
                "truncated(NegativeBinomial(mean, overdispersion)) from 0",
                _bounded_counts, [4.0, 0.5], (Constant(_BOUNDED_COUNTS),),
            ),
            (
                "truncated(Weibull(mean, sd)) both", _inside_loglik,
                [8.0, 3.0], (Constant(_BOUNDED),),
            ),
            (
                "truncated(Gamma(mean, shape)) below", _truncated_loglik,
                [8.0, 3.0], _truncation(2.0, nothing),
            ),
            (
                "truncated(Gamma(mean, shape)) above", _truncated_loglik,
                [8.0, 3.0], _truncation(nothing, 30.0),
            ),
            (
                "truncated(Gamma(mean, shape)) both", _truncated_loglik,
                [8.0, 3.0], _truncation(2.0, 30.0),
            ),
            # The same at a negative mean.
            (
                "truncated(Gamma(mean, shape)) below at invalid moments",
                _truncated_invalid_lik, [-8.0, 3.0], _truncation(2.0, nothing),
            ),
            (
                "truncated(Gamma(mean, shape)) above at invalid moments",
                _truncated_invalid_lik, [-8.0, 3.0], _truncation(nothing, 30.0),
            ),
            (
                "truncated(Gamma(mean, shape)) both at invalid moments",
                _truncated_invalid_lik, [-8.0, 3.0], _truncation(2.0, 30.0),
            ),
            (
                "Distributions.Frechet mean (gamma rule)", _frechet_mean,
                [4.5], (Constant(1.0),),
            ),
            (
                "GLM Poisson log loglik", _glm_poisson, [0.3, -0.2, 0.5],
                (Constant(_GLM_X), Constant(_GLM_COUNTS)),
            ),
            (
                "GLM Poisson log loglik with offset", _glm_poisson_offset,
                [0.3, -0.2, 0.5],
                (
                    Constant(_GLM_X), Constant(_GLM_COUNTS),
                    Constant(_GLM_OFFSET),
                ),
            ),
            (
                "GLM Poisson log loglik with sparse X", _glm_poisson,
                [0.3, -0.2, 0.5],
                (Constant(sparse(_GLM_X)), Constant(_GLM_COUNTS)),
            ),
            (
                "GLM Poisson log loglik with X depending on a parameter",
                _glm_poisson_active_x, [0.3, -0.2, 0.5, 1.5],
                (Constant(_GLM_X), Constant(_GLM_COUNTS)),
            ),
            (
                "GLM NegativeBinomial log loglik", _glm_negbin,
                [0.3, -0.2, 0.5, 3.0],
                (Constant(_GLM_X), Constant(_GLM_COUNTS)),
            ),
            (
                "GLM NegativeBinomial log loglik near Poisson",
                _glm_negbin_overdispersion, [0.3, -0.2, 1.0e-8],
                (Constant(_GLM_X), Constant(_GLM_COUNTS)),
            ),
            (
                "GLM NegativeBinomial log loglik at the Poisson",
                _glm_negbin_overdispersion, [0.3, -0.2, 0.0],
                (Constant(_GLM_X), Constant(_GLM_COUNTS)),
            ),
            (
                "many counts by mean", _counts_by_mean, [1.0, 0.3, 0.4],
                (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "many counts by log mean", _counts_by_log_mean, [1.0, 0.3, 2.5],
                (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "many large counts by mean", _counts_by_mean, [3.0, 0.3, 0.4],
                (Constant(_MANY_X), Constant(_LARGE_COUNTS)),
            ),
            (
                "many large counts by log mean", _counts_by_log_mean,
                [3.0, 0.3, 2.5], (Constant(_MANY_X), Constant(_LARGE_COUNTS)),
            ),
            (
                "many counts in a matrix", _counts_by_mean, [1.0, 0.3, 0.4],
                (
                    Constant(reshape(_MANY_X, 5, 2)),
                    Constant(reshape(_MANY_COUNTS, 5, 2)),
                ),
            ),
            (
                "many counts, only the means fitted", _counts_means_only,
                [1.0, 0.3], (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "many counts, only the spread fitted", _counts_spread_only,
                [0.4], (Constant(exp.(_MANY_X)), Constant(_MANY_COUNTS)),
            ),
            (
                "many counts, whole-number means", _counts_spread_only,
                [0.4], (Constant(_MANY_COUNTS .+ 1), Constant(_MANY_COUNTS)),
            ),
            (
                "a whole-number spread for each count", _each_means_only,
                [1.0, 0.3],
                (
                    Constant(_MANY_X), Constant(repeat([0, 1], 5)),
                    Constant(_MANY_COUNTS),
                ),
            ),
            (
                "a spread for each count by mean", _each_by_mean,
                [1.0, 0.3, 0.4, 0.4],
                (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "a spread for each count by log mean", _each_by_log_mean,
                [1.0, 0.3, 2.5, 0.4],
                (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "a spread for each large count by mean", _each_by_mean,
                [3.0, 0.3, 0.4, 0.4],
                (Constant(_MANY_X), Constant(_LARGE_COUNTS)),
            ),
            (
                "a spread for each large count by log mean", _each_by_log_mean,
                [3.0, 0.3, 2.5, 0.4],
                (Constant(_MANY_X), Constant(_LARGE_COUNTS)),
            ),
            (
                "a spread for each count in a matrix", _each_by_mean,
                [1.0, 0.3, 0.4, 0.4],
                (
                    Constant(reshape(_MANY_X, 5, 2)),
                    Constant(reshape(_MANY_COUNTS, 5, 2)),
                ),
            ),
            (
                "a spread for each count, only the means fitted",
                _each_means_only, [1.0, 0.3],
                (
                    Constant(_MANY_X),
                    Constant([0.0; 1.0e-6; 5.0e-5; fill(0.4, 7)]),
                    Constant(_LARGE_COUNTS),
                ),
            ),
            (
                "a spread for each count, only the spreads fitted",
                _each_spreads_only, [1.0, 0.4],
                (
                    Constant(_MANY_X), Constant(exp.(_MANY_X)),
                    Constant(_MANY_COUNTS),
                ),
            ),
            (
                "BetaBinomial loglik", _betabinom_loglik, [0.1, 0.3],
                (Constant(_FEW),),
            ),
            (
                "BetaBinomial loglik near a Binomial", _betabinom_loglik,
                [1.0e-7, 0.3], (Constant(_FEW),),
            ),
            (
                "BetaBinomial loglik at a Binomial", _betabinom_loglik,
                [0.0, 0.3], (Constant(_FEW),),
            ),
            (
                "BetaBinomial tails", _betabinom_tails, [0.1, 0.3],
                (Constant(_FEW),),
            ),
            (
                "BetaBinomial truncated, and between two counts",
                _betabinom_cut, [0.1, 0.3], (Constant(_FEW),),
            ),
            (
                "many records", _records, [-0.4, 0.7, 0.2],
                (Constant(_MANY_X), Constant(_TRIALS), Constant(_SUCCESSES)),
            ),
            (
                "many records with many trials", _records, [-0.4, 0.7, 0.2],
                (
                    Constant(_MANY_X), Constant(_LARGE_TRIALS),
                    Constant(_LARGE_SUCCESSES),
                ),
            ),
            (
                "many records near a Binomial", _records, [-0.4, 0.7, 5.0e-5],
                (
                    Constant(_MANY_X), Constant(_LARGE_TRIALS),
                    Constant(_LARGE_SUCCESSES),
                ),
            ),
            (
                "many records, only the probabilities fitted",
                _records_chances_only, [-0.4, 0.7],
                (Constant(_MANY_X), Constant(_TRIALS), Constant(_SUCCESSES)),
            ),
            (
                "many records, only the correlation fitted",
                _records_correlation_only, [0.2],
                (
                    Constant(_chances([-0.4, 0.7], _MANY_X)),
                    Constant(_TRIALS), Constant(_SUCCESSES),
                ),
            ),
            (
                "many records with one probability", _records_one_chance,
                [0.2, 0.4], (Constant(_TRIALS), Constant(_SUCCESSES)),
            ),
            (
                "many Poisson counts by mean", _poisson_by_mean, [3.0, 0.4],
                (Constant(_SIZES), Constant(_SIZED_COUNTS)),
            ),
            (
                "many counts at means of 0 and near it", _counts_by_size,
                [3.0, 0.4, 0.3], (Constant(_SIZES), Constant(_SIZED_COUNTS)),
            ),
            (
                "a spread for each count at means of 0 and near it",
                _each_by_size, [3.0, 0.4, 0.3],
                (Constant(_SIZES), Constant(_SIZED_COUNTS)),
            ),
            (
                "Poisson(mean) for one count", _poisson_one, [3.0],
                (Constant(12),),
            ),
            (
                "Poisson(mean) loglik", _poisson_loglik, [3.0],
                (Constant(_MANY_COUNTS),),
            ),
            (
                "many Poisson counts by log mean", _poisson_counts, [1.0, 0.3],
                (Constant(_MANY_X), Constant(_MANY_COUNTS)),
            ),
            (
                "GLM Normal identity loglik", _glm_normal,
                [0.3, -0.2, 0.5, 0.8],
                (Constant(_GLM_X), Constant(_GLM_REALS)),
            ),
            (
                "GLM Bernoulli logit loglik", _glm_bernoulli, [0.3, -0.2, 0.5],
                (Constant(_GLM_X), Constant(_GLM_BINARY)),
            ),
            (
                "GLM Gamma log loglik (generic path)", _glm_gamma,
                [0.3, -0.2, 0.5, 2.0],
                (Constant(_GLM_X), Constant(_GLM_POSITIVE)),
            ),
        )

        real_rows = _chain_rows(_OBS)
        count_rows = _chain_rows(Float64.(_COUNTS))
        prop_rows = _chain_rows(_PROPS)
        laws = (
            (LogNormal, (; mean = 8.0, sd = 2.0), real_rows),
            (LogNormal, (; mean = 8.0, var = 4.0), real_rows),
            (Gamma, (; mean = 8.0, sd = 3.0), real_rows),
            (Gamma, (; mean = 8.0, var = 9.0), real_rows),
            (Gamma, (; mean = 8.0, shape = 3.0), real_rows),
            (Gamma, (; rate = 0.5, shape = 3.0), real_rows),
            (
                NegativeBinomial, (; mean = 8.0, overdispersion = 0.5),
                count_rows,
            ),
            (NegativeBinomial, (; mean = 8.0, dispersion = 2.0), count_rows),
            (NegativeBinomial, (; mean = 8.0, sd = 5.0), count_rows),
            (
                NegativeBinomial, (; log_mean = 2.0, overdispersion = 0.5),
                count_rows,
            ),
            (
                NegativeBinomial, (; dispersion = 2.0, log_mean = 2.0),
                count_rows,
            ),
            (Poisson, (; log_mean = 2.0), count_rows),
            (NegativeBinomial, (; mean = 8.0, var = 25.0), count_rows),
            (Exponential, (; mean = 8.0), real_rows),
            (Exponential, (; rate = 0.5), real_rows),
            (
                SkewNormal,
                (; centre = 8.0, mass_below_centre = 0.3, scale = 2.0),
                real_rows,
            ),
            (Beta, (; mean = 0.3, sd = 0.1), prop_rows),
            (Beta, (; mean = 0.3, var = 0.01), prop_rows),
            (Normal, (; mean = 8.0, sd = 3.0), real_rows),
            (Normal, (; mean = 8.0, var = 9.0), real_rows),
            (InverseGaussian, (; mean = 3.0, sd = 2.0), real_rows),
            (InverseGaussian, (; mean = 3.0, var = 4.0), real_rows),
            (Weibull, (; mean = 8.0, sd = 3.0), real_rows),
            (Weibull, (; mean = 8.0, var = 9.0), real_rows),
            (Weibull, (; mean = 8.0, shape = 3.0), real_rows),
        )
        chains = [
            (
                "composed chain, $which fitted: " *
                    "$(nameof(D))($(join(keys(pars), ", ")))",
                _chain_loglik, θ, (Constant(tree), Constant(rows)),
            ) for (D, pars, rows) in laws
                for (which, tree, θ) in _chains(reparameterise(D; pars...))
        ]

        groups = (;
            marginal = cases, impossible = _beside_cases(), composed = chains,
            convolved = _windowed_cases(),
        )
        for (name, f, θ, contexts) in groups[category]
            push!(
                out,
                DIT.Scenario{:gradient, :out}(
                    f, θ, contexts...; name = name,
                    # Prepare at the real point, not at `zero(x)`: a zero mean
                    # would build a degenerate distribution and trip a domain
                    # error, and a zero overdispersion would divide by zero.
                    prep_args = (; x = θ, contexts = contexts),
                    res1 = with_reference ?
                        _reference(f, θ, contexts) : nothing
                )
            )
        end
        return out
    end

    @doc raw"""
        backends()

    The AD backends to test, as `(; name, backend)` named tuples.
    """
    function backends()
        return [
            (name = "ForwardDiff", backend = AutoForwardDiff()),
            (
                name = "ReverseDiff (tape)",
                backend = AutoReverseDiff(compile = false),
            ),
            (
                name = "ReverseDiff (compiled)",
                backend = AutoReverseDiff(compile = true),
            ),
            (
                name = "Enzyme forward",
                backend = AutoEnzyme(mode = Enzyme.Forward),
            ),
            (
                name = "Enzyme reverse",
                backend = AutoEnzyme(mode = Enzyme.Reverse),
            ),
            (
                name = "Mooncake reverse",
                backend = AutoMooncake(config = nothing),
            ),
            (name = "Mooncake forward", backend = AutoMooncakeForward()),
        ]
    end

    "Scenario names broken on every backend."
    broken_scenario_names() = String[]

    "Per-backend broken scenario names (`Dict{String, Set{String}}`)."
    function backend_broken_scenarios()
        return Dict{String, Set{String}}()
    end

    "Per-backend scenario names too unstable to run at all."
    backend_skip_scenarios() = Dict{String, Set{String}}()

    # The textbook NegativeBinomial log density. Unlike the package, it also has
    # a value just below a mean or an overdispersion of 0, so finite differences
    # can step across.
    function _textbook_negbin(y, m, a)
        zeros = iszero(a) ? -m : -log1p(a * m) / a
        iszero(y) && return zeros
        return zeros + sum(j -> log1p(j * a), 0:(y - 1)) +
            y * (log(m) - log1p(a * m)) - log(factorial(big(y)))
    end
    function _textbook_loglik(θ, counts)
        return Float64(sum(y -> _textbook_negbin(y, θ[1], θ[2]), counts))
    end
    function _textbook_tails(θ, counts)
        return Float64(
            sum(counts) do y
                p = sum(j -> exp(_textbook_negbin(j, θ[1], θ[2])), 0:y)
                p + log(p) + log(1 - p)
            end
        )
    end
    # The BetaBinomial as a product, which has a value just below a correlation
    # of 0 too.
    function _textbook_betabinom(θ, y)
        t = θ[1] / (1 - θ[1])
        rise(k, x) = sum(j -> log((x + j * t) / (j + 1)), 0:(k - 1); init = 0.0)
        return 2 * sum(y) do k
            rise(k, θ[2]) + rise(12 - k, 1 - θ[2]) - rise(12, 1.0)
        end
    end
    function _textbook_glm(θ, X, y)
        means = exp.(X * θ[1:2])
        return Float64(sum(_textbook_negbin.(y, means, θ[3])))
    end

    # The terms of a `_BesideImpossible` score that are finite at `at`. The rest
    # are `-Inf` and have no slope. Some values are good for one parameter, as a
    # mean of 0 is for a Normal.
    function _finite_terms(beside, at, θ, obs)
        n = length(θ) ÷ 2
        terms(v) = [
            [v[(n + 1):end]]
            [[v[j == i ? j : n + j] for j in 1:n] for i in 1:n]
        ]
        kept = [isfinite(beside.f(p, obs)) for p in terms(at)]
        return sum(p -> beside.f(p, obs), terms(θ)[kept])
    end

    # The finite-difference check differences these in place of the scenario,
    # which sits at, next to or past the edge of the valid parameters and is
    # `-Inf` beyond it.
    function reference_function_overrides()
        nb = "NegativeBinomial(mean, overdispersion)"
        glm = "GLM NegativeBinomial log loglik"
        beside = Dict{String, Function}(
            name => (θ, obs) -> _finite_terms(f, at, θ, obs)
                for (name, f, at, _) in _beside_cases()
        )
        return merge!(
            beside, Dict{String, Function}(
                "$nb loglik near Poisson" => _textbook_loglik,
                "$nb loglik at the Poisson" => _textbook_loglik,
                "$nb loglik at a zero mean" => _textbook_loglik,
                "$nb tails near Poisson" => _textbook_tails,
                "$nb tails at the Poisson" => _textbook_tails,
                "BetaBinomial loglik near a Binomial" => _textbook_betabinom,
                "BetaBinomial loglik at a Binomial" => _textbook_betabinom,
                "$glm near Poisson" => _textbook_glm,
                "$glm at the Poisson" => _textbook_glm,
                "a detection limit at a mean of 0" => _detection_last,
            )
        )
    end

    # Where a compiled tape is replayed. The harness's own points for a Beta are
    # mostly outside the moments it can have, or on their edge. A tape recorded
    # beside impossible values is replayed where every value is good.
    function replay_points()
        beside = Dict(
            name => [[a .* θ; b .* θ] for (a, b) in ((1, 1), (0.9, 1.1))]
                for (name, _, both, _) in _beside_cases()
                for θ in (both[(length(both) ÷ 2 + 1):end],)
        )
        return merge!(
            beside, Dict(
                "Beta(mean, sd) cdf" => [
                    [0.1, 0.05], [0.2, 0.3], [0.5, 0.2], [0.7, 0.1],
                    [0.9, 0.25],
                ],
                # On both sides of the point mass.
                "a detection limit at a mean of 0" => [
                    [2.0, 0.4], [0.0, 0.3], [0.7, 0.8],
                ],
            )
        )
    end

end # module ADFixtures
