abstract type DistributionVariate <: Distributions.VariateForm end 

kfun(base::Distribution, x::AbstractFloat, j::Int) = min(floor(Int, 2^j * cdf(base, x)) + 1, 2^j)
_ns(base::Distribution, J::Int, x::AbstractVector) = map(j -> counts(kfun.(base, x, j), 1:2^j), 1:J)

# Exact grid over the finest splits. Cells have width 1 / scale, a power of two,
# and run from the most negative x to the most positive, with -0.0 in the last
# negative cell and 0.0 in the first nonnegative one. As negation and scaling by a
# power of two are exact, the cell of x is found without rounding and is ordered as
# x is. With at most one split per cell, splits in earlier cells lie below x and
# splits in later cells above it, so only the split in x's own cell is compared.
struct SplitCell
    split::Float64 # the split in this cell, or NaN, which no x reaches
    below::Int     # number of splits in earlier cells
end

struct SplitLookup
    scale::Float64
    negative::Int # number of cells for negative x and -0.0
    cells::Vector{SplitCell}
end

SplitLookup(splits) = nothing

function SplitLookup(splits::Vector{Float64})
    gap = minimum(diff(splits); init = Inf)
    (isfinite(gap) && gap > 0 && isfinite(splits[1]) && isfinite(splits[end])) || return nothing
    scale = exp2(-floor(log2(gap / 2)))
    # The last cell lies beyond every split, so NaN, which sorts last, counts them all.
    negative = floor(Int, max(-splits[1], 0.0) * scale) + 1
    positive = floor(Int, max(splits[end], 0.0) * scale) + 2
    negative + positive <= 2^16 || return nothing
    lookup = SplitLookup(scale, negative, Vector{SplitCell}(undef, negative + positive))
    split_cells = [_cell(lookup, split) for split in splits]
    allunique(split_cells) || return nothing
    for k in eachindex(lookup.cells)
        i = searchsortedfirst(split_cells, k)
        inside = i <= length(splits) && split_cells[i] == k
        lookup.cells[k] = SplitCell(inside ? splits[i] : NaN, i - 1)
    end
    lookup
end

# Index of the cell containing x. NaN and x beyond the splits land in the end cells.
@inline function _cell(lookup::SplitLookup, x::Float64)
    negative = signbit(x) & !isnan(x)
    last_k = ifelse(negative, lookup.negative, length(lookup.cells) - lookup.negative) - 1.0
    v = abs(x) * lookup.scale
    k = unsafe_trunc(Int, ifelse(v < last_k, v, last_k))
    ifelse(negative, lookup.negative - k, lookup.negative + 1 + k)
end

# searchsortedlast(splits, x; lt = <), through the lookup when there is one.
_searchsortedlast(lookup, splits, x) = searchsortedlast(splits, x; lt = <)
_searchsortedlast(lookup::SplitLookup, splits, x::Float64) = _searchsortedlast(lookup, x)

# Same result as searchsortedlast(splits, x), for every x, and so as
# searchsortedlast(splits, x; lt = <) for x other than NaN and signed zeros.
@inline function _searchsortedlast(lookup::SplitLookup, x::Float64)
    c = @inbounds lookup.cells[_cell(lookup, x)]
    c.below + (c.split <= x)
end

Base.@kwdef struct PolyaTreeDistribution{D,F,O,V,L} <: Distribution{DistributionVariate,Continuous}
    J::Int64 = 7
    base::D
    α::Float64 = 10.0
    ρ::F = (j,k) -> j^2
    offsets::O = _ns(base, J, Int[])
    median_centered::Bool = true
    symmetrized::Bool = false
    stored_splits::V =  map(j -> quantile.(Ref(base), (1:(2^j-1)) ./ 2^j), 1:J)
    split_lookup::L = J == 0 ? nothing : SplitLookup(stored_splits[J])
end

function Base.show(io::IO, d::PolyaTreeDistribution)
    print(io, "PolyaTreeDistribution(")
    print(io, "$(d.base), ")
    print(io, "J = $(d.J), ")
    print(io, "α = $(d.α), ")
    print(io, "median_centered = $(d.median_centered), ")
    print(io, "symmetrized = $(d.symmetrized)")
    print(io, ")")
end

Base.@kwdef struct PTFun
    inner_multiplier::Float64
    inner_power::Int64 
    boundary_multiplier::Float64 = inner_multiplier
    boundary_power::Int64 = inner_power
    symmetric::Bool = true
end

# TODO: Check why this is defined at the boundary only. Is it only true for *folded* base measure?
function (f::PTFun)(j,k)
    if f.symmetric
        fjk = k == 2^(j-1) ? (f.boundary_multiplier * j^f.boundary_power) : (f.inner_multiplier * j^f.inner_power)
    else 
        fjk = ((k == 2^(j-1)) || (k == 1) ) ? (f.boundary_multiplier * j^f.boundary_power) : (f.inner_multiplier * j^f.inner_power)
    end
    fjk
end
function _grid_points(polya::PolyaTreeDistribution) 
    quantile.(polya.base, (1:(2^polya.J-1)) ./ 2^polya.J)
end 

function kfun(polya::PolyaTreeDistribution, x::AbstractFloat, j::Int)
    # Quantile splits contain no NaNs. Preserve total ordering for NaNs and signed zeros.
    splits = polya.stored_splits[j]
    if isnan(x) || iszero(x)
        return searchsortedlast(splits, x) + 1
    end
    j == polya.J && return _searchsortedlast(polya.split_lookup, splits, x) + 1
    searchsortedlast(splits, x; lt = <) + 1
end

function _ns(polya::PolyaTreeDistribution, x::AbstractVector) 
    map(j -> counts(kfun.(Ref(polya), x, j), 1:2^j), 1:polya.J)
end

struct PolyaTree{P,T,F,L} <: Distribution{Univariate, Continuous}
    pt::P
    θs::T
    base_logpdf::F
    log_leaf_probs::L
end

function PolyaTree(pt, θs)
    length(θs) == pt.J || throw(ArgumentError("A Polya tree needs one weight layer per level."))
    base_logpdf = pt.symmetrized ?
        _symmetrized_base_logpdf_evaluator(pt.base) : _logpdf_evaluator(pt.base)
    PolyaTree(pt, θs, base_logpdf, _log_leaf_probs(θs))
end

function _prob(pt::PolyaTree, x)
    θs = pt.θs 
    mapreduce( ((j, θ),) -> θ[kfun(pt.pt, x, j)], (a,b) -> a * b, enumerate(θs) )
end

function _log_prob_old(pt::PolyaTree, x)
    θs = pt.θs
    sum(log.(θ[kfun(pt.pt, x, j)]) for (j, θ) in enumerate(θs))
end

function _log_leaf_probs(θs)
    J = length(θs)
    # Weights stay fixed for a realized tree; preserve the leaf-to-root sum order.
    map(1:2^J) do index
        log_prob = 0.0
        for j in J:-1:1
            log_prob += log(θs[j][index])
            index = cld(index, 2)
        end
        log_prob
    end
end

_log_prob(pt::PolyaTree, x) = _log_prob(pt.pt.split_lookup, pt, x)
_log_prob(lookup, pt::PolyaTree, x) = _searched_log_prob(pt, x)

# The lookup orders NaN and signed zeros as kfun does.
_log_prob(lookup::SplitLookup, pt::PolyaTree, x::Float64) =
    @inbounds pt.log_leaf_probs[_searchsortedlast(lookup, x) + 1]

function _searched_log_prob(pt::PolyaTree, x)
    J = length(pt.θs)
    index = J == 0 ? 1 : kfun(pt.pt, x, J)
    pt.log_leaf_probs[index]
end

function Distributions.logpdf(pt::PolyaTree, x::Real)
    symmetrized = pt.pt.symmetrized
    J = pt.pt.J
    x = symmetrized ? abs(x) : x
    log_f = _log_prob(pt, x) + J * log(2)
    log_f + pt.base_logpdf(x)
end

# Prepare a normalized log density for repeated evaluation with fixed parameters.
_logpdf_evaluator(d) = Base.Fix1(logpdf, d)

function _logpdf_evaluator(d::Normal{Float64})
    μ, σ = params(d)
    iszero(σ) && return Base.Fix1(logpdf, d)
    standard = Normal(zero(μ), one(σ))
    logscale = log(σ)
    evaluate(x::Float64) = logpdf(standard, (x - μ) / σ) - logscale
    evaluate(x::Real) = logpdf(d, x)
    evaluate
end

function _logpdf_evaluator(d::TDist{Float64})
    ν = first(params(d))
    isinf(ν) && return Base.Fix1(logpdf, d)
    logconstant = logpdf(d, zero(ν))
    halfνp1 = (ν + 1) / 2
    # StatsFuns supplies the normalizer; only the Student-t kernel depends on x.
    evaluate(x::Float64) = logconstant - halfνp1 * log1p(x^2 / ν)
    evaluate(x::Real) = logpdf(d, x)
    evaluate
end

function _logpdf_evaluator(d::Distributions.LocationScale{<:Any,<:Any,<:Union{Normal,TDist,PolyaTree}})
    μ, σ, base = params(d)
    evaluate = _logpdf_evaluator(base)
    logscale = log(abs(σ))
    x -> evaluate((x - μ) / σ) - logscale
end

function _symmetrized_base_logpdf_evaluator(
    base::Empirikos.Folded{<:Union{Normal,TDist,Distributions.LocationScale{<:Any,<:Any,<:TDist}}},
)
    d = Empirikos.unfold(base)
    iszero(median(d)) || throw(ArgumentError("A symmetrized Polya tree requires a base centered at zero."))
    _logpdf_evaluator(d)
end

_symmetrized_base_logpdf_evaluator(base) =
    throw(ArgumentError("A symmetrized Polya tree requires a folded Normal or Student-t base."))

function Distributions.pdf(pt::PolyaTree, x::Real)
    symmetrized = pt.pt.symmetrized
    J = pt.pt.J
    base = pt.pt.base
    x = symmetrized ? abs(x) : x
    f = 2^J * _prob(pt, x) * Distributions.pdf(base, x)
    symmetrized ? f/2 : f
end



# θ ~ Beta(a, b) and 1 - θ as log numbers, θ = X / (X + Y) with X ~ Gamma(a), Y ~ Gamma(b).
# Computing 1 - θ from a Float64 θ would give an exact zero whenever θ rounds to 1.
function _beta_split(rng, a, b)
    x = exp(ULogarithmic, _log_gamma_draw(rng, a))
    y = exp(ULogarithmic, _log_gamma_draw(rng, b))
    (x / (x + y), y / (x + y))
end

# log of a Gamma(a) draw: Distributions' GammaIPSampler identity G * exp(-E / a), G ~ Gamma(a + 1),
# E ~ Exp(1), kept on the log scale so that it cannot underflow.
_log_gamma_draw(rng, a) = log(rand(rng, Gamma(a + 1))) - randexp(rng) / a

function Base.rand(rng::AbstractRNG, d::PolyaTreeDistribution)
    n = d.offsets
    α = d.α
    ρ = d.ρ
    θs = map(layer -> begin
        j, nj = layer
        m = reshape(nj, 2, 2^(j-1))
        θl = map(i -> _beta_split(rng, (α * ρ(j,i) .+ m[:,i])...), 1:2^(j-1))
        mapreduce(collect, vcat, θl)
        end, enumerate(n))
    if d.median_centered
        θs[1] = ULogarithmic.([0.5; 0.5])
    end
    PolyaTree(d, θs)   
end 

function Base.rand(rng::AbstractRNG, d::MixtureModel{DistributionVariate})
    rand(rng, component(d, rand(rng, d.prior)))
end

function ∫x²dP(d::Normal, a, b)
    μ, σ = params(d)
    if μ != 0 || σ != 1
        throw(ArgumentError("Only implemented for N(0,1) currently"))
    end
    if a >= 0 && isinf(a) 
        throw(ArgumentError("a cannot be +Inf"))
    end
    if b <= 0 && isinf(b) 
        throw(ArgumentError("b cannot be -Inf"))
    end
    # use interval dispatch to clean following code
    if isinf(a) && isinf(b)
        int = var(d)
    elseif isinf(b)
        int = ccdf(d, a) + a*pdf(d, a)
    elseif isinf(a)
        int = cdf(d, b) - b*pdf(d, b)
    else 
        int = cdf(d, b) - cdf(d, a) + (a*pdf(d, a) - b*pdf(d, b))
    end
    int 
end

function ∫x²dP(d::TDist, a, b)
    ν = d.ν
    if ν != 5 && ν != 8
        throw(ArgumentError("Only implemented for TDist(5) and TDist(8) currently"))
    end

    if a >= 0 && isinf(a) 
        throw(ArgumentError("a cannot be +Inf"))
    end
    if b <= 0 && isinf(b) 
        throw(ArgumentError("b cannot be -Inf"))
    end
    
    function primitive(t, ν)
        if ν == 5 
            if isinf(t)
                return t > 0 ? Float64(5/6) : Float64(-5/6)
            else 
                sqrt5 = sqrt(5.0)
                term1 = (5.0 * t * (t^2 - 5)) / ((t^2 + 5)^2)
                term2 = sqrt5 * atan(t / sqrt5)
                result = (sqrt5 * (term1 + term2)) / (3 * π)
                return result
            end 
        elseif ν == 8
            if isinf(t)
                return t > 0 ? Float64(2/3) : Float64(-2/3)
            else 
                return (2 * t^3 * (t^4 + 28 * t^2 + 280)) / (3 * (t^2 + 8)^(7/2))
            end
        else 
            throw(ArgumentError("Only implemented for TDist(5) and TDist(8) currently"))
        end
   
    end

    primitive(b, ν) - primitive(a, ν)
end

function ∫x²dP(d::Empirikos.Folded, a, b)
    if a < 0 || b < 0 || a > b
        throw(ArgumentError("Only implemented for 0≤a<b"))
    end 
    2 * ∫x²dP(Empirikos.unfold(d), a, b)
end

function ∫x²dP(d::Distributions.LocationScale, a, b)
    if d.μ != 0 
        throw(ArgumentError("Only implemented under zero centering currently"))
    end

    σ = d.σ 

    abs2(σ) * ∫x²dP(d.ρ, a/σ, b/σ)
end


function ∫xdP(d::Normal, a, b)
    μ, σ = params(d)
    if μ != 0 || σ != 1
        throw(ArgumentError("Only implemented for N(0,1) currently"))
    end
    if a >= 0 && isinf(a) 
        throw(ArgumentError("a cannot be +Inf"))
    end
    if b <= 0 && isinf(b) 
        throw(ArgumentError("b cannot be -Inf"))
    end
    # use interval dispatch to clean following code
    if isinf(a) && isinf(b)
        int = μ  # Expected value of N(0,1) is 0
    elseif isinf(b)
        int = pdf(d, a)
    elseif isinf(a)
        int = -pdf(d, b)
    else 
        int = pdf(d, a) - pdf(d, b)
    end
    Float64(int) 
end

function ∫xdP(d::TDist, a, b)
    ν = d.ν
    if ν != 5 && ν != 8
        throw(ArgumentError("Only implemented for TDist(5) and TDist(8) currently"))
    end

    if a >= 0 && isinf(a) 
        throw(ArgumentError("a cannot be +Inf"))
    end
    if b <= 0 && isinf(b) 
        throw(ArgumentError("b cannot be -Inf"))
    end
    
    function primitive(t, ν)
        if ν == 5 
            if isinf(t)
                return t > 0 ? Float64(0.0) : Float64(0.0)  # The limit is 0 as t approaches ±∞
            else 
                return -(50 * sqrt(5)) / (3 * π * (t^2 + 5)^2)
            end 
        elseif ν == 8
            if isinf(t)
                return t > 0 ? Float64(0.0) : Float64(0.0)  # The limit is 0 as t approaches ±∞
            else 
                return -640 / (t^2 + 8)^(7/2)
            end
        else 
            throw(ArgumentError("Only implemented for TDist(5) and TDist(8) currently"))
        end
    end

    primitive(b, ν) - primitive(a, ν)
end

function ∫xdP(d::Distributions.LocationScale, a, b)
    if d.μ != 0 
        throw(ArgumentError("Only implemented under zero centering currently"))
    end

    σ = d.σ 

    σ * ∫xdP(d.ρ, a/σ, b/σ)
end


function StatsBase.mean(pt::PolyaTree)
    if !pt.pt.symmetrized
        J = pt.pt.J
        base = pt.pt.base
        qs = quantile.(base, collect((0:(2^J))/ 2^J))
        qs_len = length(qs) - 1
        ps = zeros(Float64, qs_len)
        sq = zeros(Float64, qs_len)
        for i in Base.OneTo(qs_len)
            midpt = (qs[i] + qs[i+1])/2
            ps[i] = _prob(pt, midpt)
            sq[i] = ∫xdP(base, qs[i], qs[i+1])
        end
        ps .*= 2^J
        m = sum(sq, weights(ps))
    else 
        m = zero(Float64)
    end 
    m
end

function StatsBase.var(pt::PolyaTree)
    # Compute second moment
    J = pt.pt.J
    base = pt.pt.base
    qs = quantile.(base, collect((0:(2^J))/ 2^J))
    qs_len = length(qs) - 1
    ps = zeros(Float64, qs_len)
    sq = zeros(Float64, qs_len)
    for i in Base.OneTo(qs_len)
        midpt = (qs[i] + qs[i+1])/2
        ps[i] = _prob(pt, midpt)
        sq[i] = ∫x²dP(base, qs[i], qs[i+1])
    end
    ps .*= 2^J
    sm = sum(sq, weights(ps))

    # Compute first moment
    fm = Empirikos.mean(pt) 

    # Return variance
    sm - abs2(fm)
end

# Posterior Computations


abstract type AbstractIIDSample{V} <: Empirikos.EBayesSample{V} end

struct IIDSample{V} <: AbstractIIDSample{V}
    Z::V
end

iid_samples(samples::IIDSample) = samples.Z # rename to response?
StatsBase.nobs(IIDSample) = length(IIDSample.Z)

Base.@kwdef mutable struct ConfigurationSample{V, S, T} <: AbstractIIDSample{V}
    configuration::V
    S²::S = ScaledChiSquareSample(var(configuration), length(configuration) - 1)
    Z̄::T = zero(Float64)
end


function ConfigurationSample(iid_sample::IIDSample)
    Z̄ = mean(iid_sample.Z)
    configuration = iid_sample.Z .- Z̄
    ConfigurationSample(configuration=configuration)
end

ScaledChiSquareSample(config::ConfigurationSample) = config.S²

StatsBase.nobs(config::ConfigurationSample) = length(config.configuration)

iid_samples(config::ConfigurationSample, z̄) = config.configuration .+ z̄
iid_samples(config::ConfigurationSample) = iid_samples(config, config.Z̄)



function Distributions.logpdf(d::Distribution, iid_sample::AbstractIIDSample)
    sum(Distributions.logpdf.(d, iid_samples(iid_sample)))
end 

function Distributions.logpdf(d::Distribution, iid_sample::ConfigurationSample, z̄)
    sum(Distributions.logpdf.(d, iid_samples(iid_sample, z̄)))
end 

function Distributions.logpdf(
    d::Union{PolyaTree,Distributions.LocationScale{<:Any,<:Any,<:PolyaTree}},
    config::ConfigurationSample,
    z̄ = config.Z̄,
)
    _sum_logpdf(d, config, z̄)
end

function _sum_logpdf(d, config::ConfigurationSample, z̄)
    logdensity = _logpdf_evaluator(d)
    sum(z -> logdensity(z + z̄), config.configuration; init = 0.0)
end

# Location, scale and degrees of freedom of a Student-t tree base with finite ν.
struct StudentTKernel
    μ₀::Float64
    σ₀::Float64
    ν::Float64
end

# The Student-t kernel of a tree's base, or nothing for other bases.
_base_kernel(tree::PolyaTreeDistribution) =
    _base_kernel(tree.symmetrized ? _unfold(tree.base) : tree.base)
_base_kernel(base) = nothing
_base_kernel(base::TDist{Float64}) = _student_t_kernel(0.0, 1.0, dof(base))
_base_kernel(base::Distributions.LocationScale{Float64,<:Any,TDist{Float64}}) =
    _student_t_kernel(base.μ, base.σ, dof(base.ρ))

# ν = Inf is a Normal base, summed term by term.
_student_t_kernel(μ₀, σ₀, ν) = isinf(ν) ? nothing : StudentTKernel(μ₀, σ₀, ν)

_unfold(base::Empirikos.Folded) = Empirikos.unfold(base)
_unfold(base) = base

# A Student-t base density is c - (ν + 1) / 2 * log1p(((x - μ₀) / σ₀)^2 / ν) for
# each observation, where c is its value at μ₀. The log1p terms are summed as one
# log of the product of the (1 + u), and u is computed as (x - μ₀)^2 / (σ₀^2 ν)
# with one multiplication: the same density, rounded differently.
# Other bases, and products that overflow, use the term-by-term sum.
function Distributions.logpdf(
    d::Distributions.LocationScale{<:Any,<:Any,<:PolyaTree},
    config::ConfigurationSample{<:AbstractVector{Float64}},
    z̄::Float64 = config.Z̄,
)
    _configuration_logpdf(_base_kernel(d.ρ.pt), d, config, z̄)
end

_configuration_logpdf(::Nothing, d, config, z̄) = _sum_logpdf(d, config, z̄)

function _configuration_logpdf(kernel::StudentTKernel, d, config, z̄)
    μ, σ, pt = params(d)
    (; μ₀, σ₀, ν) = kernel
    symmetrized = pt.pt.symmetrized
    inv_σ₀²ν = 1 / (σ₀^2 * ν)
    leaf_sum = 0.0
    product = 1.0
    for z in config.configuration
        x = ((z + z̄) - μ) / σ
        x = symmetrized ? abs(x) : x
        leaf_sum += _log_prob(pt, x)
        product *= 1 + (x - μ₀)^2 * inv_σ₀²ν
    end
    isfinite(product) || return _sum_logpdf(d, config, z̄)
    constant = pt.pt.J * log(2) + pt.base_logpdf(μ₀) - log(abs(σ))
    leaf_sum + length(config.configuration) * constant - (ν + 1) / 2 * log(product)
end

# Scratch vectors for _scaled_logpdfs!, reused across calls. log_σ[k] is
# log(abs(σ[k])), recomputed only when σ[k] changes between calls.
struct ScaledLogpdfBuffers
    μ::Vector{Float64}
    σ::Vector{Float64}
    log_σ::Vector{Float64}
    x::Vector{Float64}
    cell::Vector{Int}
    leaf_sum::Vector{Float64}
    product::Vector{Float64}
end

ScaledLogpdfBuffers() = ScaledLogpdfBuffers((Float64[] for _ in 1:4)..., Int[], Float64[], Float64[])

# out[k] = logpdf(sqrt(σ²s[k]) * d, config) for every k.
_scaled_logpdfs!(out, d::Distributions.LocationScale{<:Any,<:Any,<:PolyaTree},
    config::ConfigurationSample{<:AbstractVector{Float64}}, σ²s, buffers) =
    _scaled_logpdfs!(_base_kernel(d.ρ.pt), d.ρ.pt.split_lookup, out, d, config, σ²s, buffers)

_scaled_logpdfs!(kernel, lookup, out, d, config, σ²s, buffers) =
    map!(σ² -> logpdf(sqrt(σ²) * d, config), out, σ²s)

# The arithmetic of _configuration_logpdf with the loops interchanged: for each
# observation, the work across scales vectorizes, while each scale's leaf sum and
# product still accumulate in observation order.
function _scaled_logpdfs!(kernel::StudentTKernel, lookup::SplitLookup, out, d, config, σ²s, buffers)
    (; μ₀, σ₀, ν) = kernel
    pt = d.ρ
    symmetrized = pt.pt.symmetrized
    inv_σ₀²ν = 1 / (σ₀^2 * ν)
    (; μ, σ, log_σ, x, cell, leaf_sum, product) = buffers
    K = length(σ²s)
    previous_K = length(σ)
    foreach(v -> resize!(v, K), (μ, σ, log_σ, x, cell, leaf_sum, product))
    σ[(previous_K + 1):K] .= NaN # new slots match no scale
    for k in 1:K
        s = sqrt(σ²s[k])
        μ[k] = s * d.μ
        σₖ = s * d.σ
        σₖ == σ[k] || (log_σ[k] = log(abs(σₖ)))
        σ[k] = σₖ
        leaf_sum[k], product[k] = 0.0, 1.0
    end
    for z in config.configuration
        y = z + config.Z̄
        @inbounds @simd for k in 1:K
            xk = (y - μ[k]) / σ[k]
            xk = symmetrized ? abs(xk) : xk
            x[k] = xk
            cell[k] = _cell(lookup, xk)
            product[k] *= 1 + (xk - μ₀)^2 * inv_σ₀²ν
        end
        @inbounds for k in 1:K
            c = lookup.cells[cell[k]]
            leaf_sum[k] += pt.log_leaf_probs[c.below + (c.split <= x[k]) + 1]
        end
    end
    base_constant = pt.pt.J * log(2) + pt.base_logpdf(μ₀)
    n = length(config.configuration)
    for k in 1:K
        out[k] = if isfinite(product[k])
            constant = base_constant - log_σ[k]
            leaf_sum[k] + n * constant - (ν + 1) / 2 * log(product[k])
        else
            logpdf(sqrt(σ²s[k]) * d, config)
        end
    end
    out
end



#function Distributions.pdf(d::Distribution, iid_sample::AbstractIIDSample)
#    prod(exp.(ULogarithmic, Distributions.logpdf.(d, iid_samples(iid_sample))))
#end 


function Empirikos.posterior(sample::AbstractIIDSample, model::PolyaTreeDistribution)
    resp = iid_samples(sample)
    offsets = copy.(model.offsets)
    _increment_offsets!(offsets, model, resp, 1.0)
    post_model = @set model.offsets = offsets
    post_model
end

function zero_offsets!(model::PolyaTreeDistribution)
    for offset in model.offsets
        fill!(offset, 0)
    end
    model
end

@inline function _increment_offsets!(offsets, model::PolyaTreeDistribution, x::Real)
    model.J == 0 && return offsets
    index = kfun(model, x, model.J)
    @inbounds for j in model.J:-1:1
        offsets[j][index] += 1
        index = cld(index, 2)
    end
    offsets
end

# σ is a multiplicative scale applied to each response before binning.
function _increment_offsets!(
    offsets,
    model::PolyaTreeDistribution,
    resp::AbstractVector,
    σ::Real,
)
    symmetrized = model.symmetrized
    @inbounds for r in resp
        x = r * σ
        _increment_offsets!(offsets, model, symmetrized ? abs(x) : x)
    end
    offsets
end

# σ is a multiplicative scale applied to each response before binning.
function posterior!(sample::AbstractIIDSample, model::PolyaTreeDistribution, σ::Real = 1.0)
    resp = iid_samples(sample)
    _increment_offsets!(model.offsets, model, resp, σ)
    model
end

function posterior!(samples::AbstractVector{<:AbstractIIDSample}, model::PolyaTreeDistribution, σ=1.0)
    for sample in samples
        posterior!(sample, model, σ)
    end
end

# The offsets of posterior!(samples[i], model, σs[i]) for every i, starting from
# zero. Only the finest bins are counted; each parent is then the sum of its two
# children, which gives the same counts as incrementing every level.
function _posterior_offsets!(model::PolyaTreeDistribution, samples, σs)
    zero_offsets!(model)
    model.J == 0 && return model
    offsets = model.offsets
    for (sample, σ) in zip(samples, σs), r in iid_samples(sample)
        x = r * σ
        offsets[model.J][kfun(model, model.symmetrized ? abs(x) : x, model.J)] += 1
    end
    for j in (model.J - 1):-1:1, k in eachindex(offsets[j])
        offsets[j][k] = offsets[j + 1][2k - 1] + offsets[j + 1][2k]
    end
    model
end

struct VarianceIIDSample{D, V} <: Empirikos.EBayesSample{V}
    iidsample::V
    base::D 
end

function Empirikos.likelihood_distribution(Z::VarianceIIDSample, param)
    sqrt(param) * Z.base
end
function StatsBase.response(Z::VarianceIIDSample)
    Z.iidsample
end
