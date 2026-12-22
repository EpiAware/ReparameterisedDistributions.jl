# Records a function whose branches depend on its parameters as one step on the
# tape (see `_one_step` in src/negbin.jl). ReverseDiff then runs it again, with
# ForwardDiff, each time the tape is replayed.
module ReparameterisedDistributionsReverseDiffExt

using ReparameterisedDistributions: ReparameterisedDistributions
using ReverseDiff: ForwardOptimize, TrackedReal

function ReparameterisedDistributions._one_step(
        f::F, x::TrackedReal
    ) where {F}
    return ForwardOptimize(f)(x)
end
function ReparameterisedDistributions._one_step(
        f::F, x::TrackedReal, y::TrackedReal
    ) where {F}
    return ForwardOptimize(f)(x, y)
end
function ReparameterisedDistributions._one_step(
        f::F, x::TrackedReal, y::Real
    ) where {F}
    return ForwardOptimize(f)(x, y)
end
function ReparameterisedDistributions._one_step(
        f::F, x::Real, y::TrackedReal
    ) where {F}
    return ForwardOptimize(f)(x, y)
end

end
