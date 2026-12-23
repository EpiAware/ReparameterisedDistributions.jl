# Building, scoring and drawing from a discrete and a continuous family. The
# keyword call compiles once per family and set of names, so this uses common
# ones.
@setup_workload begin
    counts = [0, 3, 12]
    times = [1.5, 7.0]
    @compile_workload begin
        for d in (
                reparameterise(
                    NegativeBinomial; mean = 10.0, overdispersion = 0.5
                ),
                reparameterise(
                    NegativeBinomial; mean = 10.0, dispersion = 2.0
                ),
            )
            logpdf(d, 3)
            loglikelihood(d, counts)
            cdf(d, 3)
            cdf(d, 12)
            rand(d)
        end
        for d in (
                reparameterise(Gamma; mean = 8.0, sd = 2.0),
                reparameterise(LogNormal; mean = 8.0, sd = 2.0),
            )
            logpdf(d, 7.0)
            loglikelihood(d, times)
            cdf(d, 7.0)
            rand(d)
        end
    end
end
