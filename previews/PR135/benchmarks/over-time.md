# Performance over time

How `ReparameterisedDistributions`'s benchmark suites have moved across recent revisions: an overall summary across the package first, then one section per suite.

## Summary

Each benchmark suite's headline timing across recent revisions.

| Suite        | Median ratio | Trend | Status |
|:------------ |:------------:|:-----:|:------:|
| time_to_load |     1.0      |   →   |   ok   |

_Ratio: latest vs oldest shown revision (1.00 = no change, higher = slower/larger). ⚠ reg = at/above the regression threshold._

![Overall benchmark trend](overall_trend.png)

_Tables below show the most recent 4 revisions, columns labelled by commit date._

## time_to_load

### Time

| Benchmark    |      v0.3.0      |      v0.2.0      |      v0.1.0      | eb8466092a45b7... |
|:------------ |:----------------:|:----------------:|:----------------:|:-----------------:|
| time_to_load | 0.529 ± 0.0049 s | 0.529 ± 0.0048 s | 0.523 ± 0.0049 s | 0.527 ± 0.0081 s  |

### Memory

| Benchmark    |         v0.3.0          |         v0.2.0          |         v0.1.0          |    eb8466092a45b7...    |
|:------------ |:-----------------------:|:-----------------------:|:-----------------------:|:-----------------------:|
| time_to_load | 0.149 k allocs: 11.2 kB | 0.149 k allocs: 11.2 kB | 0.149 k allocs: 11.2 kB | 0.149 k allocs: 11.2 kB |

## Skipped & broken benchmarks

_No known skipped or broken benchmarks._

## Per-benchmark timelines

&lt;details&gt; &lt;summary&gt;Show 1 plot&lt;/summary&gt;

&lt;/details&gt;

## About these benchmarks

`ReparameterisedDistributions` benchmarks its core operations to track performance over time.

Describe here what the suite covers (the operations measured, any analytical vs numerical comparisons), how to run it, and how to interpret the history below.
