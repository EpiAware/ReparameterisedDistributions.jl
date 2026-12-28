# Lets a reparameterised law be a leaf of a composed tree under its own
# parameter names, so `uncertain(d; mean = ..., sd = ...)` works.
module ReparameterisedDistributionsComposedDistributionsExt

import ComposedDistributions: from_table, leaf_signature, node_kind,
    param_names, param_supports, rebuild_leaf
using ReparameterisedDistributions: Reparameterised, _reparameterised,
    parameter_support, reparameterise

param_names(::Reparameterised{D, names}) where {D, names} = names
param_supports(d::Reparameterised) = parameter_support(d)

# Not checked, as a sampler can propose impossible values. Some of the values
# may be fitted and others fixed, which are promoted to one type.
function rebuild_leaf(
        ::Reparameterised{D, names}, vals::Tuple
    ) where {D, names}
    return _reparameterised(D, names, promote(map(float, vals)...))
end

# Two laws can share parameters when they have the same family and names.
function leaf_signature(::Reparameterised{D, names}) where {D, names}
    return (D, names)
end

# The table keeps the family with the wrapper, and `compose` builds the law from
# it by name.
node_kind(::Reparameterised{D}) where {D} = Reparameterised{D}
function from_table(
        ::Type{<:Reparameterised{D}}, values::NamedTuple
    ) where {D}
    return reparameterise(D; values...)
end

end
