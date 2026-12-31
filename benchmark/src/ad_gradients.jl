# The scenarios and backends are those of the AD tests (test/ADFixtures).

using ADFixtures
using DifferentiationInterface: DifferentiationInterface

SUITE["AD gradients"] = BenchmarkGroup()

# CI runs one group and one backend per job, so only prepare what it asks for.
let
    selected_group = get(ENV, "BENCHMARK_GROUP", "")
    selected_backend = get(ENV, "BENCHMARK_AD_BACKEND", "")

    scenarios = selected_group in ("", "AD gradients") ?
        allow_missing(ADFixtures.scenarios, "the AD gradients", []) : []
    backends = filter(ADFixtures.backends()) do entry
        selected_backend in ("", entry.name)
    end

    for scenario in scenarios
        SUITE["AD gradients"][scenario.name] = BenchmarkGroup()
        group = SUITE["AD gradients"][scenario.name]
        (; f, x, contexts) = scenario
        for (; name, backend) in backends
            gradient() = DifferentiationInterface.gradient(
                f, backend, x, contexts...
            )
            allow_missing(gradient, "$(scenario.name) on $name", nothing) ===
                nothing && continue
            group[name] = @benchmarkable DifferentiationInterface.gradient(
                $f, $backend, $x, $contexts...
            )
        end
    end
end
