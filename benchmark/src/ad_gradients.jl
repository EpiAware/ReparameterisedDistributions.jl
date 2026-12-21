# The gradient of each scenario on each AD backend. Both lists come from the
# `ADFixtures` package at `test/ADFixtures`, which the AD tests also use.

using ADFixtures
using DifferentiationInterface: DifferentiationInterface

SUITE["AD gradients"] = BenchmarkGroup()

# CI runs one group and one backend per job, so only prepare what it asks for.
let
    selected_group = get(ENV, "BENCHMARK_GROUP", "")
    selected_backend = get(ENV, "BENCHMARK_AD_BACKEND", "")

    # The benchmark history also runs this suite on older releases, where the
    # scenarios may not build or a gradient may fail.
    scenarios = try
        selected_group in ("", "AD gradients") ? ADFixtures.scenarios() : []
    catch err
        @warn "Skipping the AD gradients" err
        []
    end
    backends = filter(ADFixtures.backends()) do entry
        selected_backend in ("", entry.name)
    end

    for scenario in scenarios
        SUITE["AD gradients"][scenario.name] = BenchmarkGroup()
        group = SUITE["AD gradients"][scenario.name]
        (; f, x, contexts) = scenario
        for (; name, backend) in backends
            try
                DifferentiationInterface.gradient(f, backend, x, contexts...)
            catch err
                @warn "Skipping $(scenario.name) on $name" err
                continue
            end
            group[name] = @benchmarkable DifferentiationInterface.gradient(
                $f, $backend, $x, $contexts...
            )
        end
    end
end
