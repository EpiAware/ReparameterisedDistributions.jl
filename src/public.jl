# Public API declarations for Julia 1.11+ (public but not exported).

# The wrapper type and its supertype. `reparameterise` is the exported verb that
# builds them; the types themselves are public so a downstream package can
# dispatch on them, per the ecosystem convention that verbs are exported and
# types are public.
public AbstractReparameterisedDistribution, Reparameterised

# `solve_moment` is the driver a family with no exact closed form calls from
# within its own `to_native` method, and `test_reparameterisation` is the
# interface test suite a registration — this package's own or another
# package's — is checked against. Both are called rather than extended, so
# both are public rather than exported, like the two registration hooks.
public solve_moment, test_reparameterisation

# The interval each parameter lies in, which a fitting package reads. A
# registration adds a method when a parameter is not positive.
public parameter_support

# `to_native` and `valid_moments` are the two per-family extension points a
# registration implements (see families.jl for the pattern a new
# registration follows). A registration author extends them by name, so
# `using ReparameterisedDistributions` alone is not enough to reach them —
# they must be named explicitly, either through `import` or a qualified
# method definition (see the developer guide). That makes them public
# rather than exported: unlike `reparameterise`, `rescale` and `native`,
# these are not names an ordinary caller types directly.
public to_native, valid_moments

# The GLM likelihood type, built as `GLMDistribution(family, X, beta; ...)`.
public GLMDistribution
