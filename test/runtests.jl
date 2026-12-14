using EmpirikosBNP
using Test
using Empirikos
using QuadGK 
using Random
using Distributions
using StatsBase

include("logpdf_evaluator.jl")
include("configuration_logpdf.jl")
include("leaf_probabilities.jl")
include("assignment_weights.jl")
include("neal2_singletons.jl")
include("neal2_cleanup.jl")
include("neal2_prior_cache.jl")
include("polya_cleanup.jl")
include("polya_tree_scale.jl")
include("polya_normalization.jl")
include("polya_split_search.jl")
include("polya_mh_cache.jl")
include("polya_batched_likelihood.jl")
include("polya_tree_offsets.jl")
include("polya_beta_split.jl")
include("polya_pvalue.jl")
include("polya_pvals_from_draws.jl")

Random.seed!(1)


# Symmetrized Normal Base

pt = PolyaTreeDistribution(base=Empirikos.fold(Normal(0.0, 1.0)), 
    J=5, α=10.0, 
    symmetrized=true,
    median_centered=false)

polyatree = rand(pt)

@test Float64(quadgk(x -> pdf(polyatree, x), -Inf, Inf)[1]) ≈ 1.0 atol = 1e-6
@test Float64(quadgk(x -> x*pdf(polyatree, x), -Inf, Inf)[1]) ≈ 0.0 atol = 1e-10
@test Float64(quadgk(x -> x^2*pdf(polyatree, x), -Inf, Inf)[1]) ≈ var(polyatree) atol = 1e-6





# Check a couple things about the computation of the variance.

J = polyatree.pt.J
base = polyatree.pt.base
qs = quantile.(base, collect((0:(2^J))/ 2^J))

@test qs == [0.0; EmpirikosBNP._grid_points(polyatree.pt); Inf]
@test length(polyatree.θs) == J
@test length(qs) == 2^J + 1
function sum_polya_tree(probs)
    # Start with probability 1 at the root
    level_probs = [1.0]
    
    for level in probs
        new_probs = []
        for (i, p) in enumerate(level_probs)
            push!(new_probs, p * level[2i-1])  # left child
            push!(new_probs, p * level[2i])    # right child
        end
        level_probs = new_probs
    end
    
    return sum(level_probs)
end

@test sum_polya_tree(  polyatree.θs ) ≈ 1.0# should be 1.0

norm_tdist = Empirikos.Folded(TDist(8)/std(TDist(8)))
@test EmpirikosBNP.∫x²dP(norm_tdist, 0.2 , 1.0) ≈ quadgk(x -> x^2 * pdf(norm_tdist, x), 0.2, 1.0)[1]



ptt = PolyaTreeDistribution(base=Empirikos.fold(TDist(5)), 
    J=7, α=2.0, 
    symmetrized=true,
    median_centered=false)


polyatreet = rand(ptt)

@test Float64(quadgk(x -> pdf(polyatreet, x), -Inf, Inf)[1]) ≈ 1.0 atol = 1e-6
@test Float64(quadgk(x -> x*pdf(polyatreet, x), -Inf, Inf)[1]) ≈ 0.0 atol = 1e-10
@test Float64(quadgk(x -> x^2*pdf(polyatreet, x), -Inf, Inf)[1]) ≈ var(polyatreet) atol = 1e-6
@test std(polyatreet) == sqrt(var(polyatreet))


ptt_8 = PolyaTreeDistribution(base=Empirikos.fold(TDist(8)), 
    J=7, α=2.0, 
    symmetrized=true,
    median_centered=false)


polyatreet_8 = rand(ptt_8)

@test Float64(quadgk(x -> pdf(polyatreet_8, x), -Inf, Inf)[1]) ≈ 1.0 atol = 1e-4
@test Float64(quadgk(x -> x*pdf(polyatreet_8, x), -Inf, Inf)[1]) ≈ 0.0 atol = 1e-10
@test Float64(quadgk(x -> x^2*pdf(polyatreet_8, x), -Inf, Inf)[1]) ≈ var(polyatreet_8) atol = 1e-5
@test std(polyatreet_8) == sqrt(var(polyatreet_8))


ptt_scale = PolyaTreeDistribution(base=Empirikos.fold(TDist(5) / std(TDist(5))), 
    J=7, α=2.0, 
    symmetrized=true,
    median_centered=false)
polyatreet_scale = rand(ptt_scale)

@test Float64(quadgk(x -> pdf(polyatreet_scale, x), -Inf, Inf)[1]) ≈ 1.0 atol = 1e-6
@test Float64(quadgk(x -> x*pdf(polyatreet_scale, x), -Inf, Inf)[1]) ≈ 0.0 atol = 1e-10
@test Float64(quadgk(x -> x^2*pdf(polyatreet_scale, x), -Inf, Inf)[1]) ≈ var(polyatreet_scale) atol = 1e-6


pt_median = PolyaTreeDistribution(base=TDist(8), 
    J=7, α=2.0, 
    symmetrized=false,
    median_centered=true)

J = pt_median.J
qs = quantile.(pt_median.base, collect((0:(2^J))/ 2^J))
   
polyatreet_median = rand(pt_median)

m = StatsBase.mean(polyatreet_median)
# Check if we got the expectation right.
@test Float64(quadgk(x -> x*pdf(polyatreet_median, x), -Inf, Inf)[1]) ≈ m  atol=1e-5
# Check if median ≈ 0
@test quadgk(x -> pdf(polyatreet_median, x), -Inf, 0.0)[1] ≈ 0.5 atol=1e-5 

sm =  quadgk(x -> abs2(x)*pdf(polyatreet_median, x), -Inf, Inf)[1]
@test StatsBase.var(polyatreet_median) ≈ sm - abs2(m) atol=1e-5



## test for VarianceIIDSample

Random.seed!(1)

zs_rand = rand(Normal(0.0, 1.0), 100)

chisq = ScaledChiSquareSample(mean(abs2, zs_rand), length(zs_rand))

var_list = 0.85:0.01:1.15

logliks_chisq = loglikelihood.(chisq, var_list)

#plot(var_list, logliks_chisq)

var_iid_sample = EmpirikosBNP.VarianceIIDSample(EmpirikosBNP.IIDSample(zs_rand), Normal())
logliks_var_iid_sample = loglikelihood.(var_iid_sample, var_list)

@test argmax(logliks_var_iid_sample) == argmax(logliks_chisq)

diff_1 = logliks_chisq[1] - logliks_var_iid_sample[1]

@test all(logliks_chisq - logliks_var_iid_sample .≈ diff_1)
# More on VarianceIIDSample

single_var = 5.0

@test sum(logpdf.(Normal(0,sqrt(single_var)), zs_rand)) ≈ loglikelihood(var_iid_sample, single_var)

t_samples = EmpirikosBNP.VarianceIIDSample(EmpirikosBNP.IIDSample(zs_rand), TDist(8))
@test sum(logpdf.(TDist(8)*sqrt(single_var), zs_rand)) ≈ loglikelihood(t_samples, single_var)
@test prod(pdf.(TDist(8), zs_rand ./ sqrt(single_var))) / single_var^(length(zs_rand)/2) ≈ exp(loglikelihood(t_samples, single_var))

#kfun(base::Distribution, x::AbstractFloat, j::Int) = min(floor(Int, 2^j * cdf(base, x)) + 1, 2^j)
#_ns(base::Distribution, J::Int, x::AbstractVector) = map(j -> counts(kfun.(base, x, j), 1:2^j), 1:J)


#kfun(polya::PolyaTreeDistribution, x::AbstractFloat, j::Int) = kfun(polya.base, x, j)
#_ns(polya::PolyaTreeDistribution, x::AbstractVector) = _ns(polya.base, polya.J, x)

pt = PolyaTreeDistribution(base=Empirikos.fold(TDist(5)), 
    J=5, α=10.0, 
    symmetrized=true,
    median_centered=false)


@test EmpirikosBNP.kfun(pt.base, 0.0, 1) == 1#1
@test EmpirikosBNP.kfun(pt.base, 0.8, 1) == 2 #2
@test EmpirikosBNP.kfun(pt.base, quantile(pt.base, 0.5), 1) == 2
@test EmpirikosBNP.kfun(pt.base, Inf, 1) == 2


@test EmpirikosBNP.kfun(pt, 0.0, 1) == 1#1
@test EmpirikosBNP.kfun(pt, 0.8, 1) == 2 #2
@test EmpirikosBNP.kfun(pt, quantile(pt.base, 0.5), 1) == 2
@test EmpirikosBNP.kfun(pt, Inf, 1) == 2



@test EmpirikosBNP.kfun(pt.base, quantile(pt.base, 0.5), 2) == 3
@test EmpirikosBNP.kfun(pt.base, quantile(pt.base, 0.25), 2) == 2
@test EmpirikosBNP.kfun(pt.base, quantile(pt.base, 0.24), 2) == 1
@test EmpirikosBNP.kfun(pt.base, quantile(pt.base, 0.75), 2) == 4
@test EmpirikosBNP.kfun(pt.base, Inf, 2) == 4

@test EmpirikosBNP.kfun(pt, quantile(pt.base, 0.5), 2) == 3
@test EmpirikosBNP.kfun(pt, quantile(pt.base, 0.25), 2) == 2
@test EmpirikosBNP.kfun(pt, quantile(pt.base, 0.24), 2) == 1
@test EmpirikosBNP.kfun(pt, quantile(pt.base, 0.75), 2) == 4
@test EmpirikosBNP.kfun(pt, Inf, 2) == 4


function old_log_prob(ptree, x)
    θs = ptree.θs
    log_prob = 0.0
    for (j, θ) in enumerate(θs)
        index = EmpirikosBNP.kfun(ptree.pt, x, j)
        log_prob += log(θ[index])
    end
    log_prob
end

function old_logpdf(ptree, x)
    symmetrized = ptree.pt.symmetrized
    J = ptree.pt.J
    base = ptree.pt.base
    x = symmetrized ? abs(x) : x
    log_f = old_log_prob(ptree, x) + Distributions.logpdf(base, x) + J * log(2)
    symmetrized ? log_f - log(2) : log_f
end

function old_logpdf(d::Distributions.LocationScale, x)
    old_logpdf(d.ρ, (x - d.μ) / d.σ) - log(abs(d.σ))
end

inner_polya_tree(ptree) = ptree
inner_polya_tree(d::Distributions.LocationScale) = inner_polya_tree(d.ρ)

function check_logpdf_matches_old_implementation(ptree)
    tree = inner_polya_tree(ptree)
    split_points = Float64[]
    for splits in tree.pt.stored_splits
        append!(split_points, splits)
    end
    xgrid = vcat(randn(1000), split_points, prevfloat.(split_points), nextfloat.(split_points))
    @test old_logpdf.(Ref(ptree), xgrid) ≈ logpdf.(Ref(ptree), xgrid) rtol=0 atol=1e-12
end

check_logpdf_matches_old_implementation(polyatree)
check_logpdf_matches_old_implementation(polyatreet)
check_logpdf_matches_old_implementation(polyatreet / std(polyatreet))

for base in (
    Empirikos.fold(Normal()),
    Empirikos.fold(TDist(8)),
    Empirikos.fold(Normal() * 2),
    Empirikos.fold(TDist(8) / std(TDist(8))),
)
    @test EmpirikosBNP._symmetrized_base_logpdf_evaluator(base)(0.3) ≈ Distributions.logpdf(base, 0.3) - log(2)
end



Zs = randexp(1000)

ns1 = EmpirikosBNP._ns(pt.base, 5, Zs)
ns2 = EmpirikosBNP._ns(pt, Zs)

@test ns1 == ns2

function old_posterior_offsets(sample, model, σ)
    resp = EmpirikosBNP.iid_samples(sample)
    offset_post = model.symmetrized ?
                  EmpirikosBNP._ns(model, abs.(resp) .* σ) :
                  EmpirikosBNP._ns(model, resp .* σ)
    offsets = copy.(model.offsets)
    offsets .+= offset_post
    offsets
end

posterior_sample = EmpirikosBNP.IIDSample([-1.2, -0.4, 0.0, 0.3, 1.7])
for posterior_model in (
    PolyaTreeDistribution(
        base = Empirikos.fold(Normal()),
        J = 5,
        α = 2.0,
        symmetrized = true,
        median_centered = false,
    ),
    PolyaTreeDistribution(
        base = TDist(8),
        J = 5,
        α = 2.0,
        symmetrized = false,
        median_centered = false,
    ),
)
    for σ in (1.0, 0.7)
        old_offsets = old_posterior_offsets(posterior_sample, posterior_model, σ)
        updated_model = deepcopy(posterior_model)
        EmpirikosBNP.posterior!(posterior_sample, updated_model, σ)
        @test updated_model.offsets == old_offsets
    end

    old_offsets = old_posterior_offsets(posterior_sample, posterior_model, 1.0)
    post_model = Empirikos.posterior(posterior_sample, posterior_model)
    @test post_model.offsets == old_offsets
    @test posterior_model.offsets == zero.(posterior_model.offsets)
end

posterior_model_j0 = PolyaTreeDistribution(
    base = Normal(),
    J = 0,
    α = 2.0,
    symmetrized = false,
    median_centered = false,
)
posterior_model_j0_updated = deepcopy(posterior_model_j0)
EmpirikosBNP.posterior!(posterior_sample, posterior_model_j0_updated)
@test isempty(posterior_model_j0_updated.offsets)


#@btime EmpirikosBNP._ns($(pt.base), $(5), $(Zs))
#@btime EmpirikosBNP._ns($(pt), $(Zs))



# Test p-value computation 

my_config_sample = EmpirikosBNP.ConfigurationSample(EmpirikosBNP.IIDSample([12.0340292912603, 3.990445548408448, -3.6786150785477068, 14.289772526102656, -14.826286689345718, 7.246581950355288, 10.141984086148856, -14.761417934550533, 17.590823315956502, -8.30338731871067, -8.856670510285603, -14.867259186791806]))
my_mu_hat = -5.09987303940544

_p1 = EmpirikosBNP._pval_custom(my_config_sample, my_mu_hat, 1.0, Uniform(-20,20); rtol=0.0001)
_p2 = EmpirikosBNP._pval_custom(my_config_sample, my_mu_hat, std(Uniform(-20,20)), Uniform(-20,20) / std( Uniform(-20,20) ); rtol=0.0001)

@test _p1 ≈ _p2

# We can also compute the p-value directly here by noting that the conditional density of Z_bar given the configuration
# is just uniform on a grid that we can determine (below using brute force)
_grid = -10:0.001:10
_logpdfs = [logpdf(Uniform(-20,20), my_config_sample, u) for u in _grid]

_idx_all = findall(_logpdfs .> -Inf)

l=_grid[minimum(_idx_all)]
u=_grid[maximum(_idx_all)]

@test (my_mu_hat - l) /(u-l) ≈ _p1 atol=1e-4


# Oracle p-value computation: avoid p-values above 1 due to numerical error

my_config_sample = EmpirikosBNP.ConfigurationSample(EmpirikosBNP.IIDSample([0.1972321182792515, -0.3108964672024414, 0.4300037014906913, 0.1825837138583747, -0.49892306642587597]))
my_mu_hat = -1.9295690823362132e-5
@test EmpirikosBNP._pval_custom(my_config_sample, my_mu_hat, 1.0, PGeneralizedGaussian(0, 1, 3); rtol=0.01) <= 1.0
