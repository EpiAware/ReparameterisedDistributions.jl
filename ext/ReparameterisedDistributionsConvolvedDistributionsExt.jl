# Lets a sum, difference, product or ratio of delays use the closed forms of the
# family that a reparameterised law stands for.
module ReparameterisedDistributionsConvolvedDistributionsExt

import ConvolvedDistributions: has_native_law, native_law
using Distributions: NegativeBinomial
using ReparameterisedDistributions: Reparameterised, _valid, native

# A point mass at 0 is not valid here either, as it has no native law.
has_native_law(d::Reparameterised) = _valid(d)
native_law(d::Reparameterised) = native(d)

# Its own density is as fast, and holds next to a Poisson, where `native`
# raises.
has_native_law(::Reparameterised{NegativeBinomial}) = nothing

end
