# Release notes

Every release of this package is published as a GitHub release. The most recent are reproduced below, as they were written there.

## v0.3.0

Released 2026-08-14. [Read it on GitHub](https://github.com/EpiAware/ReparameterisedDistributions.jl/releases/tag/v0.3.0).

[Diff since v0.2.0](https://github.com/EpiAware/ReparameterisedDistributions.jl/compare/v0.2.0...v0.3.0)

This is a breaking release.

##### Breaking changes
- Registering a family now needs two methods instead of one. `to_native` used to guard its own input and return `nothing` for an invalid point. It is now split into `valid_moments(::Type{D}, ::Val{names}, vals)::Bool`, which states whether the given values describe a member of the family, and `to_native(::Type{D}, ::Val{names}, vals)::D`, which assumes that check has already passed and always returns a concrete distribution. Both hooks are `public`, not exported. `using ReparameterisedDistributions` alone does not bring them into scope: a registration must `import ReparameterisedDistributions: to_native, valid_moments`, or define both methods fully qualified (`function ReparameterisedDistributions.to_native(...) end`). `reparameterise`, `rescale` and `native` stay exported, as before.
    **Why:** in v0.2.0, `to_native` returning `Union{Nothing, D}` let a differentiated call site bind a value of that union type. For the two `NegativeBinomial` parameterisations, this produced a silently wrong reverse-mode gradient under Enzyme, with no error or warning. Splitting validity from conversion means `to_native` always returns a concretely-typed distribution, closing that path.
    **If you are on v0.2.0 and registered your own family:** move the guard out of your `to_native` method and into a new `valid_moments` method, then let `to_native` run unconditionally on parameters already known valid. Since both hooks are now `public` rather than exported, also replace a bare `using ReparameterisedDistributions` with an explicit `import ReparameterisedDistributions: to_native, valid_moments` (or qualify your method definitions) — otherwise your methods define new, unrelated functions in your own module rather than extending this package's. If you don't migrate the validity split, the registration fails loudly rather than silently: the fallback `valid_moments` reports every point valid, `to_native` still returns `nothing` for an invalid one, and the density raises a `MethodError` at exactly the point that used to give `-Inf`.
    If you registered a family against v0.2.0, especially a `NegativeBinomial` reparameterisation used with Enzyme reverse-mode AD, you should upgrade and migrate rather than stay on v0.2.0.

##### New features
- A public `test_reparameterisation` helper checks a registered `(family, parameter names)` pair against the full registration contract in one call: that it's registered under the canonical (sorted) name order, that `valid_moments` and `to_native` behave correctly for valid and invalid points, that the built distribution reports the right parameters, variate form and value support, and that `native`/`logpdf`/`pdf` agree with the native distribution and stay type-inferred. It's written for registrations made from other packages as much as for this package's own, so a downstream family can be held to the same contract with the same code.

- A new developer guide, "Adding a reparameterisation", walks through both hooks, the alphabetical name-sorting rule, a worked example, and how to test a new registration with `test_reparameterisation`.

##### Fixes
- `valid_moments` now also rejects moments whose derived native parameters overflow or go non-positive, not only moments that fail on their own sign. Previously, a large enough `sd` (or, for `Gamma(mean, shape)`, a large enough `shape`) could overflow the closed-form conversion to `Inf`, or underflow an intermediate to exactly `0`, giving a degenerate native distribution and a `NaN` density. Affected families: `LogNormal(mean, sd)`, both `Gamma` parameterisations, `NegativeBinomial(mean, overdispersion)`, `Beta(mean, sd)`, and `InverseGaussian(mean, sd)`. Under `check_args = false`, `logpdf` and `pdf` at such a point now give `-Inf`/`0.0`, matching this package's documented contract for an invalid point, rather than `NaN`.

- Weibull's numeric moment solve is now differentiable under all six supported AD backends (ForwardDiff, ReverseDiff, Enzyme forward and reverse, Mooncake forward and reverse). Previously only ForwardDiff and ReverseDiff worked; Enzyme and Mooncake would throw when differentiating a `Weibull(mean, sd)`-style reparameterisation. **Known limitation:** Hessians through the Weibull numeric path are still not supported under Enzyme or Mooncake. Use ForwardDiff (or a `SecondOrder` combination built on ForwardDiff) if you need a Hessian that touches a numeric conversion.

- The priors-on-moments tutorial no longer renders tens of thousands of lines of output in the built docs.

- `show` on a reparameterised distribution now prints an unqualified family name (e.g. `Gamma`, not `Distributions.Gamma`), so the printed form stays pasteable and consistent regardless of which module it's printed from.

##### Internal
- `EpiAwarePackageTools`, the shared development tooling this package builds on, is now a normal registered dependency instead of being pinned to a specific git commit.

- Removed the unused internal `_names` helper; it had no caller and was never `public`.

- The AD gradient suite now covers the `valid_moments == false` boundary: a scenario sitting at an invalid point is checked for a zero gradient across all six backends, so a regression in that branch (the class of bug #91 fixed) would be caught automatically.

**Merged pull requests:**
- fix: stop the priors-on-moments tutorial rendering thousands of lines (#90) (@seabbs-bot)

- fix!: split to_native into valid_moments and a concrete conversion (#86) (#91) (@seabbs-bot)

- docs: developer guide and interface test suite for registrations (#89) (#92) (@seabbs-bot)

- build: pin EpiAwarePackageTools to the registered v0.3 series (#96) (@seabbs-bot)

- fix: differentiate Weibull's numeric moment solve under Enzyme, Mooncake (#100) (@seabbs-bot)

- test: cover modes/cf/rand(rng, d), remove unused _names (#101 part 2) (#103) (@seabbs-bot)

- ci(deps): Bump the github-actions group with 8 updates (#104) (@dependabot[bot])

- fix: reject overflowing native params in valid_moments, cover the AD boundary (#108) (@seabbs-bot)

**Closed issues:**
- Enzyme reverse mode tests are broken (#86)

- Prior on moments prints several thousand things due to sloppy printing (#88)

- Developer docs are needed for how to add your own reparameterise (#89)

- valid_moments does not catch overflow in derived native parameters (#93)

- AD suite has no scenario at the valid_moments boundary (#94)

- Weibull's numeric solve is not differentiable under Enzyme or Mooncake (#95)

- codecov/project: a Julia coverage-attribution artifact from #91, plus 4 pre-existing untested functions (#101)

## v0.2.0

Released 2026-08-06. [Read it on GitHub](https://github.com/EpiAware/ReparameterisedDistributions.jl/releases/tag/v0.2.0).

[Diff since v0.1.0](https://github.com/EpiAware/ReparameterisedDistributions.jl/compare/v0.1.0...v0.2.0)

##### Breaking changes
- **One hook per family** — `_check_moments` is now folded into `to_native`. Families override a single hook instead of two. Update any custom families accordingly. (#84)

- **Exported API rename** — `_to_native` → `to_native`, `_native` → `native`. The underscore prefix is dropped. (#47)

- **Registration surface cut from seven hooks to three** — most families now need only `_to_native`, `_native`, and `_check_validity`. (#82)

- **Infrastructure modernised** onto EpiAwarePackageTools managed kit. (#23)

##### New features
- **`reparameterise()`** — wrap any distribution so its parameters are its moments (#19). The core verb. (#26)

- **Closed-form moment conversions** for several families:
    - `Gamma(mean, sd)`, `Gamma(mean, var)`, `Gamma(mean, shape)` — exact algebra, no solve. (#27)

    - `NegativeBinomial(mean, overdispersion)` — overdispersion as excess variance relative to Poisson. (#27)

    - `Beta(mean, sd)` and `InverseGaussian(mean, sd)`. (#75)

    - `SkewNormal(location, scale, tail_prob)` — parameterised by a tail probability rather than skew. (#62)

    - `Exponential(rate)` and `Gamma(shape, rate)` — rate parameterisations. (#61)

    - `NegativeBinomial(mean, reciprocal_dispersion)` — reciprocal dispersion alternative. (#60)

- **Numeric moment matching** via a solver extension using `Roots.jl`, with `Weibull` as its first user. Compatible with every major AD backend. (#78, #85)

- **Family-agnostic `rescale` verb** — shift a distribution's moments without knowing its parameterisation. (#59)

- **Fully inferred construction** — family names threaded as `Val` so type inference works through construction. (#49)

##### Fixes
- Author credits aligned per community ruling (#48). (#64)

- Replaced broken ConvolvedDistributions link with correct `/dev/` docs URL. (#63)

- Docs deploy URL now uses `https://` so CSS resolves on the deployed site. (#33, #34)

##### Documentation
- Full README and getting-started overview refresh to org standards. (#79)

- Release notes page now points at GitHub Releases. (#76)

- Added a Related packages section to the README. (#50)

- Logo, richer REPL show, and scaffold text improvements. (#46)

##### Infrastructure
- CI dependencies bumped: `actions/checkout` to v7, `actions/github-script` to v9, `julia-actions/setup-julia` to v3, `julia-actions/cache` to v3. (#28, #29, #30, #31)

- Dependabot updates grouped and template sync repaired (#67, #66).

- Julia dependency bumps (`JET`, compat updates). (#70, #74)

- Other GitHub Actions group bumps. (#69, #73)

**Merged pull requests:**
- ci(deps): Bump the github-actions group with 8 updates (#73) (@dependabot[bot])

- chore(deps): Update JET requirement from 0.9, 0.10, 0.11 to 0.9, 0.10, 0.11, 0.12 in the julia group (#74) (@dependabot[bot])

- feat: register Beta and InverseGaussian analytical moment conversions (#39) (#75) (@seabbs-bot)

- docs: point the release-notes page at GitHub Releases (#72) (#76) (@seabbs-bot)

- feat: numeric moment matching via a solver extension, with Weibull as its first user (#41) (#78) (@seabbs-bot)

- docs: bring the README and getting-started overview back to org standards (#79) (@seabbs-bot)

- refactor: cut the registration surface from seven hooks to three (#80) (#82) (@seabbs-bot)

- refactor!: one hook per family — fold the validity guard into to_native (#84) (@seabbs-bot)

**Closed issues:**
- Add support for an increased range of dists with analytical moment conversions (#39)

- Numeric moment matching (#41)

- Release (#65)

- Point the release-notes docs page at GitHub Releases (#72)

- Family registration is documented as a public extension path but half of it is private (_valid_moments, plus five more from #41) (#80)

## v0.1.0

Released 2026-07-31. [Read it on GitHub](https://github.com/EpiAware/ReparameterisedDistributions.jl/releases/tag/v0.1.0).

First release. Adds core functionality as well as package infrastructure.

**Closed issues:**
- Add package infrastructure (#1)

- Update to hosting at EpiAware (#3)

- Update to use EpiAware skeleton (#4)

- Add mean and sd parameterisation for common univariate distributions (#5)

- Gamma: mean and sd (#6)

- Lognormal: mean and sd (#7)

- Negative binomial parameterisations (#8)

- Neg bin: mean and dispersion (#9)

- Neg bin: mean and clustering factor (#10)

- Neg bin: Log input (#11)

- Neg bin: GLM optimised likelihood (#12)

- Poisson (#13)

- Poisson: Log input (#14)

- Poisson: GLM optimised (#15)

- Package rename (#16)

- Explore DistributionFactories to see what the overlap is (#17)

- Modernise onto current EpiAwarePackageTools infra (ad=true) + KIT AD harness (#18)

- Core: AbstractReparameterisedDistribution + reparameterise() constructor (moment-param wrapper) (#19)

- Closed-form mean+sd reparameterisations: LogNormal + Gamma (priority) + NegBinomial mean+overdispersion (#20)

- Port the moment-parameterisation wrapper from CensoredDistributions (CD#725) (#21)

- Triage the legacy #7–#17 per-family backlog against the generic wrapper (#22)

- Manual setup for ReparameterisedDistributions (Codecov, Pages, branch protection, registration) (#24)

- Scaffold text left in docs. (#36)

- Remove refs to other packages/epi people won't know (#37)

- Add a approach to get the original params of the distribution i.e the internal params (#38)

- Review AD support and make sure all working (#40)

- Package logo missing (#42)

- _to_native (#43)

- Custom show method (#44)

- Type stability of reparameterised named tuple (#45)

- Align author credits across Project.toml, CITATION.cff and docs (needs @seabbs ruling) (#48)

- Family-agnostic mean rescaling verb (#52)

- Register the reciprocal dispersion parameterisation for the negative binomial (#53)

- Rate parameterisations for the exponential and gamma families (#54)

- Register a skew-normal parameterisation keyed on a tail probability (#55)

Every release, including any older than those above, is listed on the [releases page](https://github.com/EpiAware/ReparameterisedDistributions.jl/releases).
