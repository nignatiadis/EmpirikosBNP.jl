mutable struct NealAlgorithm8Polya{D,T,S,W<:AbstractWrappedEBSample,F,V,K} <:
               AbstractNealAlgorithm
    prior::D
    α_dist::T
    logα::Float64
    components::Vector{W}
    empties::Vector{Int}
    assignments::Vector{Int}
    data::Vector{S}
    m::Int64 # for MH refresh
    param_cache::Vector{F} # Storage for Neal algorithm 8 auxiliary parameters
    vp::V
    scratch::K
    buffers::ScaledLogpdfBuffers # scratch space for the assignment likelihoods
    log_counts::Vector{Float64} # log_counts[n] == log(n), for cluster sizes
end

NealAlgorithm8Polya(prior, α_dist, logα, components, empties, assignments, data, m,
    param_cache, vp, scratch) =
    NealAlgorithm8Polya(prior, α_dist, logα, components, empties, assignments, data, m,
        param_cache, vp, scratch, ScaledLogpdfBuffers(), log.(1:length(data)))

# Avoid scanning accumulated empty slots in the next assignment sweep.
_should_cleanup(::NealAlgorithm8Polya) = true

function NealAlgorithm8Polya(
    config_samples::AbstractVector;
    base_polya,
    neal_cp::NealAlgorithm2,
    m = 10,
    ) 

    σ²_prior = neal_cp.prior
    vp = VariancePolyaSampler(neal_cp.data; base_polya, σ²_prior=σ²_prior)
    
    scratch = deepcopy(config_samples)

    NealAlgorithm8Polya(σ²_prior,
             neal_cp.α_dist,
             neal_cp.logα,
             neal_cp.components,
             neal_cp.empties,
             neal_cp.assignments,
             config_samples,
             m, 
             [1.0 for _ in 1:m], #param_cache
             vp,
             scratch
            )
end




# Give the terminal cells their Normal probabilities on the original partition.
function start_at_normal!(gc::NealAlgorithm8Polya, a)
    pt = gc.vp.base_polya
    bounds = [pt.symmetrized ? 0.0 : -Inf; pt.stored_splits[end]; Inf]
    mass = [exp(ULogarithmic, logdiffcdf(Normal(0, a), r, l))
        for (l, r) in zip(bounds, Iterators.drop(bounds, 1))]
    splits = copy.(gc.vp.realized_pt.ρ.θs)
    for j in pt.J:-1:1
        parent = mass[1:2:end] .+ mass[2:2:end]
        splits[j] .= mass ./ repeat(parent, inner=2)
        mass = parent
    end
    pt.median_centered && fill!(splits[1], 0.5)
    tree = PolyaTree(pt, splits)
    gc.vp.realized_pt = tree / std(tree)
    foreach(x -> x.Z̄ = 0.0, gc.data)
    gc
end

function StatsBase.sample!(gc::NealAlgorithm8Polya, i::Int)
    m = gc.m
    logm = log(m)
    prior = gc.prior
    x = gc.data[i]
    old_comp = sub(gc.components[gc.assignments[i]], x.S²) # edit compared to Neal8
    gc.components[gc.assignments[i]] = old_comp

    # following means that we are in case 2 of Algorithm 8
    if isempty(old_comp)
        gc.param_cache[1] = old_comp.param
        push!(gc.empties, gc.assignments[i])
    else
        gc.param_cache[1] = rand(prior)
    end
    gc.param_cache[2:end] = rand(prior, m - 1)

    #if abs(std(gc.vp.realized_pt) - 1.0) > 1e-6
    #    throw(ArgumentError("Standard deviation of realized_pt must be 1.0, got $(std(gc.vp.realized_pt))"))
    #end

    xlik = VarianceIIDSample(x, gc.vp.realized_pt)

    σ²s = vcat(gc.param_cache, [comp.param for comp in gc.components])
    log_probs = _loglikelihoods!(similar(σ²s), xlik, σ²s, gc.buffers)
    for k in 1:m
        log_probs[k] = log_probs[k] + gc.logα - logm
    end
    for (k, comp) in enumerate(gc.components)
        log_probs[m + k] = isempty(comp) ? -Inf : log_probs[m + k] + gc.log_counts[comp.n]
    end

    sample_k = sample(_weights_from_logprobs(log_probs))

    # create new component
    if sample_k <= m
        new_k = gc.empties[1]
        new_comp = WrappedEBSample(x.S², 1, gc.param_cache[sample_k])
    else
        new_k = sample_k - m
        new_comp = add(gc.components[new_k], x.S²)
    end

    gc.components[new_k] = new_comp
    gc.assignments[i] = new_k


    # clean up empties
    if new_k == gc.empties[1]
        popfirst!(gc.empties)
        if isempty(gc.empties) # add new entry at end
            empty_Ss = empty(gc.components[1])
            push!(gc.components, empty_Ss)
            push!(gc.empties, length(gc.components))
        end
    end

    return gc
end



# out[k] = loglikelihood(Z, σ²s[k]) for each k.
function _loglikelihoods!(out, Z::VarianceIIDSample, σ²s, buffers)
    out .= loglikelihood.(Ref(Z), σ²s)
end

function _loglikelihoods!(
    out,
    Z::VarianceIIDSample{<:Distributions.LocationScale{<:Any,<:Any,<:PolyaTree},
        <:ConfigurationSample{<:AbstractVector{Float64}}},
    σ²s,
    buffers,
)
    _scaled_logpdfs!(out, Z.base, Z.iidsample, σ²s, buffers)
end

function sample_tree_and_scales!(gc::NealAlgorithm8Polya)
    vp = gc.vp
    raw_tree = vp.realized_pt.ρ
    s = std(raw_tree)

    # Build the conjugate tree proposal at the current transformed observations.
    # The matching variance rescaling below preserves these observations.
    σs = (s / sqrt(gc.components[k].param) for k in gc.assignments)
    _posterior_offsets!(vp.base_polya, gc.data, σs)
    proposed_tree = rand(vp.base_polya)
    s′ = std(proposed_tree)
    ratio = (s′ / s)^2

    # The tree prior and likelihood cancel against the proposal ratio.
    # Each occupied variance atom contributes its prior ratio and one
    # Jacobian factor (not one per datum).
    log_acceptance = sum(gc.components) do comp
        isempty(comp) && return 0.0
        log(ratio) + logpdf(gc.prior, ratio * comp.param) - logpdf(gc.prior, comp.param)
    end
    if -Random.randexp() < log_acceptance
        for k in eachindex(gc.components)
            comp = gc.components[k]
            isempty(comp) && continue
            gc.components[k] = @set comp.param = ratio * comp.param
        end
        vp.realized_pt = proposed_tree / s′
        return true
    end
    false
end

function StatsBase.sample!(neal8polya::NealAlgorithm8Polya)
    vp = neal8polya.vp
    sample_tree_and_scales!(neal8polya)


    for i = 1:length(neal8polya.data)
        sample!(neal8polya, i) # update cluster assignment
    end



    # The raw tree is fixed throughout the component updates.
    s = std(vp.realized_pt.ρ)
    tree_mean = imputation_center(vp)
    for (comp_idx, comp) in enumerate(neal8polya.components)
        if isempty(comp)
            continue
        end
        # setup scratch for component

        empty!(neal8polya.scratch)
        for i in Base.OneTo(length(neal8polya.data))
            if neal8polya.assignments[i] == comp_idx
                push!(neal8polya.scratch, neal8polya.data[i])
            end
        end

        # two things to do
        # 1. update the variance for this component
        # 2. update the zbar for each data point

        neal8polya.vp.σ² = comp.param
        variance_mh = vp.variance_mh
        variance_mh = @set variance_mh.default_dist =
            Empirikos.posterior(comp.sample, neal8polya.prior)
        vp.variance_mh = variance_mh
        σ² = sample_variance!(vp, neal8polya.scratch, dof(comp.sample))
        σ = sqrt(σ²)
        comp = @set comp.param = σ²
        neal8polya.components[comp_idx] = comp

        vp.realized_pt = vp.realized_pt * σ  # needed?

        for sample in neal8polya.scratch
            impute_zbar!(vp, sample, σ * tree_mean)
        end

        vp.realized_pt = vp.realized_pt / (abs(vp.realized_pt.σ) * s)
    end
    sample_α!(neal8polya)   # update concentration parameter α 


    if _should_cleanup(neal8polya)
        cleanup_components!(neal8polya)
    end
    return neal8polya
end

mutable struct NealAlgorithm8PolyaSamples{N, A, S, P, Z}
    gc::N
    assignments::A
    components::S
    log_αs::Vector{Float64}
    realized_pts::P
    Zs_mat::Matrix{Z}
end

function StatsBase.fit!(gc::NealAlgorithm8Polya, progress=true;
              samples=1000, burnin=samples÷10, lightweight=false)

    if lightweight
        assignments = nothing
        components = nothing
        realized_pts = nothing
    else 
        assignments = Matrix{Int}(undef, length(gc.data), samples)
        components = Vector{typeof(gc.components)}()
        realized_pts = Vector{typeof(gc.vp.realized_pt)}()
    end 

    log_αs = Vector{Float64}(undef, samples)
    Zs_mat = Matrix{Float64}(undef, length(gc.data), samples) 

    @showprogress (progress ? 1 : Inf) "Gibbs sampling burnin" for _ in 1:burnin
        sample!(gc)
    end

    @showprogress (progress ? 1 : Inf) "Gibbs sampling" for i in 1:samples
        sample!(gc)
        log_αs[i] = gc.logα
        Zs_mat[:,i] .= getproperty.(gc.data, :Z̄)
        if !lightweight
            assignments[:,i] .= gc.assignments
            push!(components, deepcopy(gc.components))
            push!(realized_pts, deepcopy(gc.vp.realized_pt))
        end
    end
    
    NealAlgorithm8PolyaSamples(gc, assignments, components, log_αs, realized_pts, Zs_mat)
end








# P-values for the Polya tree model from the saved draws b = 1, ..., B.

# (1 + #{b : |Z̄ᵢ⁽ᵇ⁾| ≥ |Tᵢ|}) / (1 + B), with Z̄ᵢ⁽ᵇ⁾ the imputed null statistics.
_counting_pvals(Zs, ts) = vec(1 .+ sum(abs.(Zs) .>= abs.(ts); dims = 2)) ./ (size(Zs, 2) + 1)
_counting_pvals(samples::NealAlgorithm8PolyaSamples, mu_hats) = _counting_pvals(samples.Zs_mat, mu_hats)

# Sum over the given draws of each unit's null tail probability given the draw's tree and
# the unit's cluster variance. Divided by the number of draws: the Rao-Blackwellized p-values.
function _rb_pval_sums(samples::NealAlgorithm8PolyaSamples, ts, draws = axes(samples.Zs_mat, 2);
                       configs = samples.gc.data)
    sums = zeros(length(ts))
    for b in draws
        σs = [sqrt(samples.components[b][k].param) for k in @view samples.assignments[:, b]]
        sums .+= _pval_custom.(configs, ts, σs, Ref(samples.realized_pts[b]))
    end
    sums
end

_rb_pvals(samples::NealAlgorithm8PolyaSamples, mu_hats, draws = axes(samples.Zs_mat, 2)) =
    _rb_pval_sums(samples, mu_hats, draws) ./ length(draws)

function _pval_fun(samples::NealAlgorithm8PolyaSamples, mu_hats; method = :monte_carlo)
    method === :monte_carlo && return _counting_pvals(samples, mu_hats)
    method === :integration && return _rb_pvals(samples, mu_hats)
    throw(ArgumentError("method must be :monte_carlo or :integration, got :$method"))
end

# At a proposed null median t the observations are t + (Zᵢⱼ - medianᵢ).
_median_config(x::ConfigurationSample, zbar, med) =
    ConfigurationSample(x.configuration .+ (zbar - med), x.S², med)

function _pval_fun_median(samples::NealAlgorithm8PolyaSamples, mu_hats, median_hats;
                          method = :monte_carlo, draws = axes(samples.Zs_mat, 2))
    if method === :integration
        configs = _median_config.(samples.gc.data, mu_hats, median_hats)
        return _rb_pval_sums(samples, median_hats, draws; configs) ./ length(draws)
    elseif method === :monte_carlo
        return _counting_pvals(view(samples.Zs_mat, :, draws) .- mu_hats .+ median_hats, median_hats)
    end
    throw(ArgumentError("method must be :monte_carlo or :integration, got :$method"))
end

# Two-sided null tail probability of the location given the configuration, when the
# noise distribution is realized_pt * σ.
_pval_custom(config_sample, z, σ, realized_pt; rtol=0.01) =
    _pval_quadgk(config_sample, z, realized_pt * σ; rtol)

function _pval_quadgk(config_sample, z, d; rtol)
    t_density(t) = exp(ULogarithmic, logpdf(d, config_sample, t))
    norm_const = QuadGK.quadgk(t_density, -Inf, Inf; rtol=rtol)[1]
    normalized_density(t) = t_density(t) / norm_const
    p_upper = QuadGK.quadgk(normalized_density, abs(z), Inf; rtol=rtol)[1]
    p_lower = QuadGK.quadgk(normalized_density, -Inf, -abs(z); rtol=rtol)[1]
    min(Float64(p_upper + p_lower), 1.0)
end

_pval_custom(config_sample, z, σ,
    realized_pt::Distributions.LocationScale{<:Any,<:Any,<:PolyaTree}; rtol=0.01) =
    _pval_tree(_base_kernel(realized_pt.ρ.pt), config_sample, z, realized_pt * σ; rtol)

_pval_tree(::Nothing, config_sample, z, d; rtol) = _pval_quadgk(config_sample, z, d; rtol)

# With a Student-t base, the null density of s = t / σ is proportional to the product over j
# of exp(leaf(x_j)) (1 + (x_j - μ₀)^2 / (σ₀^2 ν))^(-(ν + 1) / 2), x_j = (z_j - μ) / σ + s.
# The leaf factor is constant between the points where some x_j crosses a finest split,
# so each such piece gets it once and Gauss-Legendre nodes for the smooth factor.
# The pieces include ±|z| / σ, so each lies inside or outside the tails.
function _pval_tree(kernel::StudentTKernel, config_sample, z, d; rtol)
    μ, σ, tree = params(d)
    (; μ₀, σ₀, ν) = kernel
    pt = tree.pt
    vs = [(u - μ) / σ for u in config_sample.configuration]
    x(v, s) = pt.symmetrized ? abs(v + s) : v + s
    # 2^J times the leaf probability is the density of the tree relative to its base
    leaf(s) = exp(sum(v -> _log_prob(tree, x(v, s)), vs) + length(vs) * pt.J * log(2))
    c = 1 / (σ₀^2 * ν)
    smooth(s) = exp(-(ν + 1) / 2 * log(prod(v -> 1 + (x(v, s) - μ₀)^2 * c, vs)))
    function mass((lo, hi))
        n = max(1, ceil(Int, (hi - lo) / (0.0025 * σ₀)))
        h = (hi - lo) / 2n
        δ = h / sqrt(3)
        h * leaf((lo + hi) / 2) * sum(k -> smooth(lo + (2k - 1) * h - δ) + smooth(lo + (2k - 1) * h + δ), 1:n)
    end
    end_mass(lo, hi) = QuadGK.quadgk(s -> leaf(s) * smooth(s), lo, hi; rtol = 1e-12)[1]
    finest = pt.J == 0 ? Float64[] : pt.stored_splits[pt.J]
    splits = pt.symmetrized ? [-reverse(finest); finest] : finest
    a = abs(z) / σ
    points = sort!([[split - v for v in vs for split in splits]; -a; a])
    pieces = zip(points[1:end-1], points[2:end])
    masses = map(mass, pieces)
    in_tail = [abs(lo + hi) >= 2a for (lo, hi) in pieces]
    tail = end_mass(-Inf, points[1]) + end_mass(points[end], Inf) + sum(masses[in_tail])
    min(tail / (tail + sum(masses[.!in_tail])), 1.0)
end

function _merge_samples(samples::NealAlgorithm8PolyaSamples...)
    if isempty(samples)
        throw(ArgumentError("Cannot merge empty list of samples"))
    end
    
    if length(samples) == 1
        return samples[1]
    end
    
    # Use the first sample's gc (they should all be the same structure)
    merged_gc = samples[1].gc
    
    # Check if any of the samples were created with lightweight=true
    has_lightweight = any(s -> s.assignments === nothing, samples)
    
    if has_lightweight
        # If any sample is lightweight, merge only the common fields
        merged_assignments = nothing
        merged_components = nothing
        merged_realized_pts = nothing
    else
        # Merge assignments matrices (concatenate along sample dimension)
        merged_assignments = hcat((s.assignments for s in samples)...)
        
        # Merge components vectors
        merged_components = vcat((s.components for s in samples)...)
        
        # Merge realized_pts vectors  
        merged_realized_pts = vcat((s.realized_pts for s in samples)...)
    end
    
    # Merge log_αs vectors
    merged_log_αs = vcat((s.log_αs for s in samples)...)
    
    # Merge Zs_mat matrices (concatenate along sample dimension)
    merged_Zs_mat = hcat((s.Zs_mat for s in samples)...)
    
    return NealAlgorithm8PolyaSamples(
        merged_gc,
        merged_assignments,
        merged_components, 
        merged_log_αs,
        merged_realized_pts,
        merged_Zs_mat
    )
end
