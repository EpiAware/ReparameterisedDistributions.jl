@testsnippet NegBinExact begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    using SpecialFunctions: loggamma

    # The log-density by mean and overdispersion in arbitrary precision, and its
    # derivatives from a relative step small enough to be exact there.
    function exact(y, m, a)
        iszero(a) && return y * log(m) - m - loggamma(big(y) + 1)
        k = inv(a)
        return loggamma(y + k) - loggamma(big(y) + 1) - loggamma(k) +
            k * log(k) + y * log(m) - (y + k) * log(m + k)
    end
    step = big(10.0)^-80
    function exact_gradient(y, m, a)
        dm = (exact(y, m * (1 + step), a) - exact(y, m * (1 - step), a)) /
            (2 * m * step)
        iszero(a) && return dm, ((y - m)^2 - y) / 2
        da = (exact(y, m, a * (1 + step)) - exact(y, m, a * (1 - step))) /
            (2 * a * step)
        return dm, da
    end
    by_a(m, a) = reparameterise(
        NegativeBinomial; mean = m, overdispersion = a, check_args = false
    )
    by_k(m, k) = reparameterise(
        NegativeBinomial; mean = m, dispersion = k, check_args = false
    )
    counts = (0, 1, 5, 50, 1000, 8000, 1_000_000)
    means = (1.0e-30, 1.0e-6, 0.3, 5.0, 104.0, 8000.0, 1.0e6, 1.0e8)
    overdispersions = [0.0; 10.0 .^ (-22:4); 0.0999; 0.1001]
end

@testitem "NegativeBinomial density and gradient against BigFloat" setup = [
    NegBinExact,
] begin
    setprecision(BigFloat, 1000) do
        for (T, tol, slope_tol) in (
                    (Float64, 1.0e-9, 1.0e-6), (Float32, 1.0e-4, 1.0e-4),
                ),
                y in counts, m in T.(means), a in T.(overdispersions)
            value = exact(y, big(m), big(a))
            dm, da = exact_gradient(y, big(m), big(a))
            # Relative to the answer, or absolute when it is below 1.
            close(x, ref, tol = tol) = abs(x - ref) <= tol * max(1, abs(ref))

            f(p) = logpdf(by_a(p[1], p[2]), y)
            g = ForwardDiff.gradient(f, [m, a])
            @test f([m, a]) isa T
            @test eltype(g) == T
            @test close(f([m, a]), value)
            @test close(g[1], dm, slope_tol)
            @test close(g[2], da, slope_tol)

            # By dispersion k = 1 / a, on the log scale a sampler works on.
            iszero(a) && continue
            K = big(inv(a))
            slope = ForwardDiff.derivative(log(inv(a))) do l
                logpdf(by_k(m, exp(l)), y)
            end
            @test close(logpdf(by_k(m, inv(a)), y), exact(y, big(m), inv(K)))
            T == Float64 && @test abs(slope + da / K) <=
                1.0e-9 * max(1, abs(da / K))
        end
    end
end

@testitem "NegativeBinomial derivatives of the density match ForwardDiff" setup = [
    NegBinExact,
] begin
    using ReparameterisedDistributions: _negbin_loglik, _negbin_loglik_grad
    as = [0.0; 10.0 .^ (-20:4); prevfloat(1.0e-4)]
    for y in counts, m in (0.0, means..., 1.0e16, 1.0e200), a in as
        f(p) = _negbin_loglik(y, p[1], p[2])
        ref = ForwardDiff.gradient(f, [m, a])
        value, by_mean, by_a = _negbin_loglik_grad(y, m, a)
        @test value == f([m, a])
        @test by_mean ≈ ref[1] rtol = 1.0e-6 atol = 1.0e-6
        @test by_a ≈ ref[2] rtol = 1.0e-6 atol = 1.0e-6
    end
    # Several counts at once, on both sides of the switch and with a zero mean.
    several = [0, 3, 12, 0, 480]
    for y in (several, reshape(several[1:4], 2, 2), float.(several), Int[]),
            (m, a) in ((8.0, 0.5), (8.0, 1.0e-6), (8.0, 0.0), (1.0e16, 2.0))
        f(p) = _negbin_loglik(y, p[1], p[2])
        value, by_mean, by_a = _negbin_loglik_grad(y, m, a)
        @test value == f([m, a])
        @test [by_mean, by_a] ≈ ForwardDiff.gradient(f, [m, a]) rtol =
            1.0e-6 atol = 1.0e-6
    end
    @test _negbin_loglik_grad([0, 0], 0.0, 0.5) == (0.0, -2.0, 0.0)
    @test _negbin_loglik_grad(3, -1.0, 0.5) == (-Inf, 0.0, 0.0)
    @test _negbin_loglik_grad(2.5, 1.0, 0.5) == (-Inf, 0.0, 0.0)
    @test _negbin_loglik_grad(3, 2.0f0, 0.5f0) isa NTuple{3, Float32}
end

@testitem "NegativeBinomial does not jump where its formula changes" setup = [
    NegBinExact,
] begin
    # The formula changes at an overdispersion of 1e-4 and at a count of 1e6.
    below = prevfloat(1.0e-4)
    for m in (0.3, 10.0, 500.0, 1.0e6), y in (0, 3, 12, 480, 1_000_000)
        f(p) = logpdf(by_a(p[1], p[2]), y)
        left, right = f([m, below]), f([m, 1.0e-4])
        @test left ≈ right rtol = 1.0e-9 atol = 1.0e-9
        slopes = map(a -> ForwardDiff.gradient(f, [m, a]), (below, 1.0e-4))
        @test slopes[1] ≈ slopes[2] rtol = 1.0e-6 atol = 1.0e-6
    end
    # The formulas agree at the largest count that uses the faster one.
    d = by_a(1.0e6, 0.01)
    ratio(y) = logpdf(d, y + 1) - logpdf(d, y)
    @test ratio(1_000_000) ≈ ratio(999_999) atol = 1.0e-7
end

@testitem "NegativeBinomial takes a count promoted to a dual number" setup = [
    NegBinExact,
] begin
    # As the bound of a truncation is, along with the parameters, on a
    # ReverseDiff tape.
    count = ForwardDiff.Dual(3.0, 0.0)
    dual(x) = ForwardDiff.Dual(x, 1.0)
    for a in (0.0, 1.0e-6, 0.5), f in (logpdf, pdf, cdf, logccdf)
        tracked, plain = by_a(dual(10.0), dual(a)), by_a(10.0, a)
        @test ForwardDiff.value(f(tracked, count)) ≈ f(plain, 3)
        @test ForwardDiff.value(loglikelihood(tracked, [count, count])) ≈
            2 * logpdf(plain, 3)
    end
end

@testitem "NegativeBinomial in Float32 at a large count" setup = [
    NegBinExact,
] begin
    setprecision(BigFloat, 1000) do
        for (m, a) in ((1.0f6, 0.1f0), (1.0f8, 0.0999f0))
            y = 1_000_000
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
            value = Float32(exact(y, big(m), big(a)))
            dm, da = Float32.(exact_gradient(y, big(m), big(a)))
            @test logpdf(by_a(m, a), y) ≈ value rtol = 1.0f-6
            @test g[1] ≈ dm rtol = 1.0f-5 atol = 1.0f-9
            @test g[2] ≈ da rtol = 1.0f-5
            @test loglikelihood(by_a(m, a), [y, y]) ≈ 2 * value rtol = 1.0f-6
        end
    end
end

@testitem "NegativeBinomial at no overdispersion is the Poisson" setup = [
    NegBinExact,
] begin
    for m in (0.3, 5.0, 100.0)
        for d in (by_a(m, 0.0), by_k(m, Inf), by_a(m, 1.0e-320)),
                y in (0, 1, 5, 50)
            @test logpdf(d, y) ≈ logpdf(Poisson(m), y)
            @test pdf(d, y) ≈ pdf(Poisson(m), y)
        end
        for y in (0, 1, 5, 50)
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, 0.0])
            @test g ≈ [y / m - 1, ((y - m)^2 - y) / 2]
        end
    end
    for d in (by_a(5.0, 0.0), by_a(5.0, 1.0e-18), by_k(5.0, Inf))
        @test mean(d) == 5.0
        @test var(d) ≈ 5.0
        draws = rand(d, 20_000)
        @test mean(draws) ≈ 5.0 atol = 0.1
        @test var(draws) ≈ 5.0 atol = 0.3
    end
end

@testitem "NegativeBinomial at a mean of zero" setup = [NegBinExact] begin
    for d in (by_a(0.0, 0.5), by_a(0.0, 0.0), by_k(0.0, 2.0))
        @test logpdf(d, 0) == 0
        @test pdf(d, 0) == 1
        @test logpdf(d, 3) == -Inf
        @test mean(d) == var(d) == 0
        @test rand(d) == 0
    end
    @test cdf(by_a(0.0, 0.5), 0) == 1
    @test ForwardDiff.derivative(m -> logpdf(by_a(m, 0.5), 0), 0.0) == -1
end

@testitem "NegativeBinomial at a very small mean" setup = [NegBinExact] begin
    m = 1.0e-200
    for y in (0, 1, 7), a in (0.0, 1.0e-9, 0.5)
        value = setprecision(BigFloat, 2000) do
            Float64(exact(y, big(m), big(a)))
        end
        g = ForwardDiff.derivative(m -> logpdf(by_a(m, a), y), m)
        @test logpdf(by_a(m, a), y) ≈ value
        @test g ≈ (y - m) / (m * (1 + a * m))
    end
end

@testitem "NegativeBinomial at a very large mean" setup = [NegBinExact] begin
    setprecision(BigFloat, 2000) do
        for m in (1.0e16, 1.0e200, 1.0e300), a in (1.0e-3, 1.0, 1.0e10),
                y in (0, 3, 1000)
            g = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
            dm, da = exact_gradient(y, big(m), big(a))
            @test logpdf(by_a(m, a), y) ≈ Float64(exact(y, big(m), big(a)))
            @test g[1] * m ≈ Float64(dm * m)
            @test g[2] ≈ Float64(da)
        end
    end
end

@testitem "NegativeBinomial agrees with the native law" setup = [
    NegBinExact,
] begin
    using Random
    for d in (by_a(10.0, 0.1), by_a(4.0, 2.5), by_k(10.0, 5.0))
        nd = native(d)
        ys = 0:30
        @test logpdf.(d, ys) ≈ logpdf.(nd, ys)
        @test pdf.(d, ys) ≈ pdf.(nd, ys)
        @test loglikelihood(d, collect(ys)) ≈ sum(logpdf.(nd, ys))
        @test mean(d) ≈ mean(nd)
        @test var(d) ≈ var(nd)
        @test extrema(d) == extrema(nd)
        @test cdf.(d, ys) ≈ cdf.(nd, ys)
        @test logccdf.(d, ys) ≈ logccdf.(nd, ys)
        @test quantile.(d, 0.1:0.1:0.9) == quantile.(nd, 0.1:0.1:0.9)
        @test skewness(d) ≈ skewness(nd)
        @test kurtosis(d) ≈ kurtosis(nd)
        @test rand(Xoshiro(1), d) isa Integer
        @test (@inferred logpdf(d, 3)) isa Float64
        @test (@inferred loglikelihood(d, [3, 4])) isa Float64
        kernel = ReparameterisedDistributions._negbin_logpdf
        for T in (Float32, Float64), y in (0, 3, 40), a in (0.01, 0.5)
            @test (@inferred kernel(y, T(5), T(a), T(0))) isa T
        end
    end
end

@testitem "NegativeBinomial cdf and gradient against BigFloat" setup = [
    NegBinExact,
] begin
    # The smaller tail, summed term by term: P(Y <= y) or P(Y > y).
    function exact_tail(y, m, a, below)
        term = exp(iszero(a) ? -m : -log1p(a * m) / a)
        total = below ? term : zero(term)
        j = 0
        while j < y || (!below && (j == y || term > 1.0e-45 * total))
            term *= m * (1 + j * a) / ((j + 1) * (1 + a * m))
            j += 1
            (below || j > y) && (total += term)
        end
        return total
    end
    # Each function from the smaller tail `s` and whether it is the lower one.
    functions = (
        (cdf, (s, below) -> below ? s : 1 - s),
        (ccdf, (s, below) -> below ? 1 - s : s),
        (logcdf, (s, below) -> below ? log(s) : log1p(-s)),
        (logccdf, (s, below) -> below ? log1p(-s) : log(s)),
    )
    # Both sides of the mean, both far tails, and overdispersions that include
    # 0, both sides of where `native` raises, and whole-number dispersions.
    points = (
        (0.01, 0), (0.01, 4), (1.0, 1), (1.0, 3), (10.0, 7), (10.0, 60),
        (150.0, 60), (1000.0, 0), (1000.0, 1000), (1000.0, 1500),
    )
    as = (
        0.0, 1.0e-20, 1.0e-12, 1.4e-8, 1.5e-8, 1.0e-4, 0.011, 0.1, 0.5, 1.0,
        10.0,
    )
    setprecision(BigFloat, 256) do
        for (T, tol) in ((Float64, 1.0e-10), (Float32, 2.0e-3)),
                (m, y) in points, a in as
            m, a = T(m), T(a)
            below = y < m || y == 0
            M, A = big(m), big(a)
            h = big(10.0)^-30
            # At a = 0 the step in `a` is one-sided.
            low, high = iszero(a) ? (A, h) : (A * (1 - h), A * (1 + h))
            tail = exact_tail(y, M, A, below)
            tails_m = exact_tail.(y, (M * (1 - h), M * (1 + h)), A, below)
            tails_a = exact_tail.(y, M, (low, high), below)
            for (f, from_tail) in functions
                close(x, r) = abs(x - r) <= tol * max(1, abs(r))
                slope(tails, width) =
                    (from_tail(tails[2], below) - from_tail(tails[1], below)) /
                    width
                at(p) = f(by_a(p[1], p[2]), y)
                g = ForwardDiff.gradient(at, [m, a])
                @test at([m, a]) isa T
                @test close(at([m, a]), from_tail(tail, below))
                @test close(g[1], slope(tails_m, 2 * M * h))
                @test close(g[2], slope(tails_a, high - low))
            end
        end
    end
end

@testitem "NegativeBinomial cdf at large means and counts" setup = [
    NegBinExact,
] begin
    ms = (10.0, 104.0, 1.0e4, 1.0e6, 1.0e8, 1.0e12)
    for m in ms, a in (0.0, 1.0e-8, 1.0e-4, 0.01, 0.5, 1.0, 3.0, 1.0e4),
            f in (0.5, 0.97, 1.0, 1.03, 2.0, 20.0)
        d = by_a(m, a)
        y = floor(Int, m * f)
        # The native cdf is accurate to about 1e-9 away from a Poisson.
        if a >= 1.0e-4
            @test cdf(d, y) ≈ cdf(native(d), y) rtol = 1.0e-7
            @test ccdf(d, y) ≈ ccdf(native(d), y) rtol = 1.0e-7
        end
        # The derivative by the mean has a closed form.
        slope = ForwardDiff.derivative(m -> cdf(by_a(m, a), y), m)
        sd = std(d)
        @test slope * sd ≈ -(y + 1) * pdf(d, y + 1) / m * sd atol = 1.0e-9
    end
    # At an overdispersion of 1 this is a geometric distribution, with
    # P(Y > y) = (m / (1 + m))^(y + 1).
    for m in ms, f in (0.5, 1.0, 3.0, 20.0)
        y = floor(Int, m * f)
        d = by_a(m, 1.0)
        log_tail = -(y + 1) * log1p(inv(m))
        @test logccdf(d, y) ≈ log_tail
        @test cdf(d, y) ≈ -expm1(log_tail)
        # The derivative by overdispersion against a difference around 1, where
        # 1 / a stops being a whole number.
        slope = ForwardDiff.derivative(a -> cdf(by_a(m, a), y), 1.0)
        h = 1.0e-4
        diff = (cdf(by_a(m, 1 + h), y) - cdf(by_a(m, 1 - h), y)) / 2h
        @test slope ≈ diff atol = 1.0e-7
    end
    # A fraction that does not settle is an error, not a NaN.
    @test_throws "did not converge" ReparameterisedDistributions.
    _continued_fraction(i -> NaN, i -> NaN, 0)
end

@testitem "NegativeBinomial cdf between counts and at the ends" setup = [
    NegBinExact,
] begin
    for d in (by_a(10.0, 0.1), by_a(10.0, 0.0), by_k(10.0, 1.0e18))
        @test cdf(d, 7.6) == cdf(d, 7)
        @test cdf(d, 7) + ccdf(d, 7) ≈ 1
        @test cdf(d, 7) ≈ sum(pdf.(d, 0:7))
        for (x, p) in ((-1, 0), (-Inf, 0), (Inf, 1))
            @test cdf(d, x) == p
            @test ccdf(d, x) == 1 - p
            @test logcdf(d, x) == log(p)
            @test logccdf(d, x) == log(1 - p)
        end
        @test isnan(cdf(d, NaN))
        @test (@inferred cdf(d, 7)) isa Float64
        @test (@inferred logccdf(d, 7)) isa Float64
    end
    zero_mean = by_a(0.0, 0.5)
    @test cdf(zero_mean, 0) == cdf(zero_mean, 3) == 1
    @test ccdf(zero_mean, 0) == 0
    # A deep lower tail, which is 0 on the native scale.
    @test logcdf(by_a(1000.0, 0.0), 0) == -1000
end

@testitem "NegativeBinomial close to a Poisson" setup = [NegBinExact] begin
    for d in (by_a(10.0, 0.0), by_a(10.0, 1.0e-18), by_k(10.0, 1.0e18))
        poisson = Poisson(10.0)
        for y in (0, 3, 10, 25)
            @test cdf(d, y) ≈ cdf(poisson, y)
            @test ccdf(d, y) ≈ ccdf(poisson, y)
        end
        for q in (0.0, 1.0e-6, 0.1, 0.5, 0.99)
            @test quantile(d, q) == quantile(poisson, q)
        end
        for q in (1.0, 1.5, -0.1, NaN)
            @test_throws DomainError quantile(d, q)
        end
        @test mode(d) == mode(poisson)
        @test skewness(d) ≈ skewness(poisson)
        @test kurtosis(d) ≈ kurtosis(poisson)
        for (l, u) in ((2, nothing), (nothing, 12), (2, 12)), y in (3, 7, 12)
            @test logpdf(truncated(d; lower = l, upper = u), y) ≈
                logpdf(truncated(poisson; lower = l, upper = u), y)
            @test logpdf(censored(d; lower = l, upper = u), y) ≈
                logpdf(censored(poisson; lower = l, upper = u), y)
        end
    end
    # The native parameters cannot hold these, and say so.
    for d in (by_a(10.0, 0.0), by_a(10.0, 1.4e-8), by_k(10.0, 1.0e18))
        @test_throws "too close to a Poisson" native(d)
    end
    @test native(by_a(10.0, 1.5e-8)) isa NegativeBinomial
    @test native(by_a(0.0, 1.0e-12)) isa NegativeBinomial
end

@testitem "NegativeBinomial does not jump where the method changes" setup = [
    NegBinExact,
] begin
    # The density and its gradient on either side of each switch in negbin.jl,
    # and the quantile on either side of where it stops being native.
    slopes(m, a, y) = ForwardDiff.gradient(p -> logpdf(by_a(p...), y), [m, a])
    switches = (
        (10.0, 0.1, 7), (10.0, 0.1, 9), (10.0, 0.1, 11), (10.0, 0.02, 0),
        (10.0, 0.1, 1), (1.0e15, 0.5, 40), (1.0e-300, 0.5, 0),
    )
    for (m, a, y) in switches
        for (dm, da) in ((1.0e-9, 0.0), (0.0, 1.0e-9))
            low = (m * (1 - dm), a * (1 - da))
            high = (m * (1 + dm), a * (1 + da))
            @test logpdf(by_a(low...), y) ≈ logpdf(by_a(high...), y) rtol =
                1.0e-7
            @test slopes(low..., y) ≈ slopes(high..., y) rtol = 1.0e-7
        end
    end
    # The cdf on either side of each change of method, by the count, the mean
    # and the overdispersion.
    for (m, a, y) in (
            (100.0, 0.01, 90), (1000.0, 0.5, 100), (1000.0, 0.5, 101),
            (500.0, 10.0, 150), (1000.0, 0.02, 1000), (1000.0, 0.02, 999),
            # 4 sds above the mean, and a count on either side of 100.
            (10.0, 0.15, 30), (10.0, 1.4625, 60), (80.0, 0.1, 100),
            (80.0, 0.1, 101),
        )
        slope(m, a) = ForwardDiff.gradient(p -> cdf(by_a(p...), y), [m, a])
        for (dm, da) in ((1.0e-9, 0.0), (0.0, 1.0e-9))
            low = (m * (1 - dm), a * (1 - da))
            high = (m * (1 + dm), a * (1 + da))
            @test cdf(by_a(low...), y) ≈ cdf(by_a(high...), y) rtol = 1.0e-6
            @test slope(low...) ≈ slope(high...) rtol = 1.0e-6
        end
        d = by_a(m, a)
        @test cdf(d, y) - cdf(d, y - 1) ≈ pdf(d, y) rtol = 1.0e-9
    end
    for m in (0.3, 10.0, 1.0e6), q in (0.01, 0.5, 0.975)
        @test quantile(by_a(m, 1.49e-8), q) == quantile(by_a(m, 1.5e-8), q)
    end
end

# A model fitted by its variance reaches these means. The overdispersion is
# past what a number can hold, or its square is.
@testitem "NegativeBinomial at a tiny mean beside its variance" setup = [
    NegBinExact,
] begin
    using ForwardDiff: gradient, hessian
    # P(y) and P(Y <= y) from the definition, in high precision.
    function terms(y, m, v)
        r, p = m^2 / (v - m), m / v
        term = total = p^r
        for k in 1:y
            term *= (r + k - 1) / k * (1 - p)
            total += term
        end
        return term, total
    end
    function slopes(f, m, v)
        h = big(1.0e-100)
        return [
            (f(m * (1 + h), v) - f(m * (1 - h), v)) / (2h * m),
            (f(m, v * (1 + h)) - f(m, v * (1 - h))) / (2h * v),
        ]
    end
    by_var(m, v) = reparameterise(NegativeBinomial; mean = m, var = v)
    by_sd(m, sd) = reparameterise(NegativeBinomial; mean = m, sd)
    setprecision(BigFloat, 4000) do
        means = (
            1.0e-3, 1.0e-6, 1.0e-7, 1.0e-8, 1.0e-10, 1.0e-20, 1.0e-70, 1.0e-90,
            1.0e-120, 1.0e-200,
        )
        for m in means, v in (1.0, 25.0), y in (0, 1, 3, 5, 60)
            log_p(m, v) = log(first(terms(y, m, v)))
            log_above(m, v) = log(1 - last(terms(y, m, v)))
            for (f, exact) in ((logpdf, log_p), (logccdf, log_above))
                value, by = exact(big(m), big(v)), slopes(exact, big(m), big(v))
                @test f(by_var(m, v), y) ≈ value rtol = 1.0e-11 atol = 1.0e-300
                g = gradient(t -> f(by_var(t...), y), [m, v])
                @test g ≈ by rtol = 1.0e-10 atol = 1.0e-17
                # The slope by the variance is far below the other.
                @test g[2] ≈ by[2] rtol = 1.0e-9 atol = 1.0e-17
                a = (v - m) / m^2
                # Given directly, so large an overdispersion is not valid.
                want = a < 1.0e150 ? value : -Inf
                @test f(by_a(m, a), y) ≈ want rtol = 1.0e-11 atol = 1.0e-300
                @test f(by_sd(m, sqrt(v)), y) ≈ value rtol = 1.0e-11 atol =
                    1.0e-300
            end
        end
    end

    d = by_var(1.0e-200, 1.0)
    @test mean(d) == 1.0e-200
    @test var(d) == 1
    @test cdf(d, 0) == 1
    @test cdf(d, -1) == 0
    @test logccdf(d, Inf) == -Inf
    @test quantile(d, 0.999) == rand(d) == mode(d) == 0
    @test skewness(d) == kurtosis(d) == Inf
    @test loglikelihood(d, [3, 0]) ≈ logpdf(d, 3)
    @test logpdf(d, 1.5) == loglikelihood(d, [3, -1]) == -Inf
    # Given a count above 0, the law has a limit as the mean falls to 0.
    cut = truncated(d; lower = 1)
    @test logpdf(cut, 3) ≈ log(1 / 3) - log(log(1.0e200)) rtol = 1.0e-12
    # The second derivative by the mean is that of 2 * log(mean).
    H = hessian(t -> logpdf(by_var(t...), 3), [1.0e-100, 1.0])
    @test H[1, 1] ≈ -2.0e200
end

@testitem "NegativeBinomial upper tail far above its mean" setup = [
    NegBinExact,
] begin
    # The sum of P(k) for a slow law, where one tail is the sum of many terms.
    for ratio in (1.5, 1.0e3, 1.0e7), y in (0, 3, 200, 200_000)
        m = 1.0e-160
        d = reparameterise(NegativeBinomial; mean = m, var = ratio * m)
        q = 1 - 1 / ratio
        q^y < 1.0e-250 && continue
        ks = (y + 1):(y + ceil(Int, 40 * ratio))
        length(ks) > 10^7 && continue
        above = sum(k -> exp(k * log1p(-1 / ratio)) / k, ks)
        log_r = log(m) - log(ratio - 1)
        @test logccdf(d, y) ≈ log_r + log(above) rtol = 1.0e-11
    end
end

@testitem "NegativeBinomial with too large an overdispersion" setup = [
    NegBinExact,
] begin
    # The same limit for one law, for many and for a GLM.
    using ReparameterisedDistributions: GLMDistribution
    for (a, valid) in ((1.0e149, true), (1.0e151, false), (1.0e300, false))
        for spread in ((; overdispersion = a), (; dispersion = inv(a)))
            for m in ((; mean = 2.0), (; log_mean = 0.5))
                build(m) = reparameterise(
                    NegativeBinomial; m..., spread..., check_args = false
                )
                @test isfinite(logpdf(build(m), 3)) == valid
                many = product_distribution(build(map(x -> [x, x], m)))
                @test isfinite(logpdf(many, [3, 0])) == valid
            end
            glm = GLMDistribution(
                NegativeBinomial, ones(2, 1), [0.5]; spread...,
                check_args = false
            )
            @test isfinite(logpdf(glm, [3, 0])) == valid
        end
        for f in (logpdf, logccdf)
            g = ForwardDiff.gradient(p -> f(by_a(p...), 3), [2.0, a])
            @test all(isfinite, g)
            @test valid || iszero(g)
        end
    end
    # Past it the law is refused, and unchecked it scores as any that is not
    # valid.
    for a in (1.0e151, 1.0e300), m in ((; mean = 2.0), (; log_mean = 0.5)),
            spread in ((; overdispersion = a), (; dispersion = inv(a)))

        build(; k...) = reparameterise(NegativeBinomial; m..., spread..., k...)
        @test_throws DomainError build()
        d = build(; check_args = false)
        @test logpdf(d, 3) == loglikelihood(d, [3, 0]) == -Inf
        @test logcdf(d, 3) == logccdf(d, 3) == -Inf
        @test cdf(d, 3) == ccdf(d, 3) == 0
        for f in (mean, var, d -> quantile(d, 0.5), rand)
            @test_throws DomainError f(d)
        end
    end
end

@testitem "NegativeBinomial outside its support or parameters" setup = [
    NegBinExact,
] begin
    d = by_a(10.0, 0.1)
    for y in (-1, 2.5)
        @test logpdf(d, y) == -Inf
        @test pdf(d, y) == 0
        @test loglikelihood(d, [3, y]) == -Inf
    end
    # An impossible count has no gradient, rather than a NaN one.
    @test ForwardDiff.gradient(p -> logpdf(by_a(p...), 3), [0.0, 0.5]) == [0, 0]
    # The mode is 0 once the overdispersion is 1 or more.
    @test mode(by_a(10.0, 0.1)) == 9
    @test mode(by_a(10.0, 1.0)) == mode(by_a(10.0, 4.0)) == 0
    for bad in (
            by_a(-1.0, 0.1), by_a(10.0, -0.1), by_a(10.0, Inf),
            by_a(Inf, 0.1), by_k(10.0, 0.0), by_k(10.0, 1.0e-320),
        )
        @test logpdf(bad, 3) == -Inf
        @test pdf(bad, 3) == 0
        @test loglikelihood(bad, [3, 4]) == -Inf
        @test cdf(bad, 3) == ccdf(bad, 3) == 0
        @test logcdf(bad, 3) == logccdf(bad, 3) == -Inf
        for f in (mode, skewness, kurtosis, d -> quantile(d, 0.5))
            @test_throws DomainError f(bad)
        end
        @test_throws DomainError mean(bad)
        @test_throws DomainError var(bad)
        @test_throws DomainError rand(bad)
    end
end

@testitem "NegativeBinomial quantile at a large mean, near a Poisson" setup = [
    NegBinExact,
] begin
    # The search starts from the Poisson's quantile, which is above the answer
    # for some of these and below it for others.
    for a in (0.0, 1.0e-10, 1.0e-9), m in (1.0e3, 1.0e9, 1.0e10),
            q in (1.0e-6, 0.3, 0.5, 0.9, 1 - 1.0e-9, 1 - 1.0e-15)
        d = by_a(m, a)
        k = quantile(d, q)
        @test cdf(d, k) >= q
        @test cdf(d, k - 1) < q
    end
end

# ForwardDiff breaks a tie by the derivative, so at exactly zero the checks must
# not compare its numbers directly.
@testitem "A NegativeBinomial at zero has its gradient for either sign" begin
    using ReparameterisedDistributions, Distributions, ForwardDiff
    for check_args in (true, false), slope in (-1.0, 1.0)
        by_a(t) = reparameterise(
            NegativeBinomial; mean = 8.0, overdispersion = slope * t, check_args
        )
        by_mean(t) = reparameterise(
            NegativeBinomial; mean = slope * t, overdispersion = 0.5, check_args
        )
        # d/da at a = 0 is ((y - mean)^2 - y) / 2.
        @test ForwardDiff.derivative(t -> logpdf(by_a(t), 7), 0.0) ≈ -3 * slope
        @test ForwardDiff.derivative(0.0) do t
            loglikelihood(by_a(t), [7, 9])
        end ≈ -7 * slope
        # At a mean of 0 only a count of 0 is possible.
        @test ForwardDiff.derivative(t -> logpdf(by_mean(t), 0), 0.0) ≈ -slope
        @test logpdf(by_mean(0.0), 0) == 0
        @test logpdf(by_mean(0.0), 1) == -Inf
    end
end
