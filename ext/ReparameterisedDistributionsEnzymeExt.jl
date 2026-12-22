# Enzyme traces into `_solve_moment_equation`'s root-find by dataflow, so
# this rule marks it `inactive` while `solve_moment` (`src/numeric.jl`)
# supplies the real derivative via an implicit-function-theorem
# correction; this rule must stay paired with that correction or the
# gradient goes silently wrong.
#
# A Hessian works with Enzyme forward mode. Reverse mode fails when several
# `logpdf` calls each convert, but works through `loglikelihood`, which converts
# once.
module ReparameterisedDistributionsEnzymeExt

using ReparameterisedDistributions: _solve_moment_equation
using Enzyme: Enzyme
using Enzyme.EnzymeRules: EnzymeRules

EnzymeRules.inactive(::typeof(_solve_moment_equation), args...) = nothing

end
