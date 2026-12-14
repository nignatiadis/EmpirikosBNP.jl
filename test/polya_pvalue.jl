# Tail probability by adaptive quadrature over (-Inf, -|z|], [-|z|, |z|] and [|z|, Inf)
# separately, each cut at the split crossings so that the integrand is smooth on every
# piece: no classification of pieces into tail and center.
function reference_pvalue(config, z, d)
    μ, σ, tree = params(d)
    s = tree.pt.stored_splits[tree.pt.J]
    s = tree.pt.symmetrized ? vcat(-s, s) : s
    cuts = sort!([μ - uj + σ * sk for uj in config.configuration for sk in s])
    log_f(t) = logpdf(d, config, t)
    m = maximum(log_f, cuts)
    function integral(lo, hi)
        points = [lo; filter(c -> lo < c < hi, cuts); hi]
        sum(quadgk(t -> exp(log_f(t) - m), l, h; rtol = 1e-12)[1]
            for (l, h) in zip(points[1:end-1], points[2:end]))
    end
    a = abs(z)
    tail = integral(-Inf, -a) + integral(a, Inf)
    tail / (tail + integral(-a, a))
end

@testset "Exact Polya tree tail probabilities" begin
    rng = MersenneTwister(2026)
    for (base, symmetrized, J) in (
        (Empirikos.fold(TDist(8) / std(TDist(8))), true, 8),
        (Empirikos.fold(TDist(5)), true, 3),
        (TDist(8), false, 5),
        (TDist(5), false, 4),
    )
        tree = rand(rng, PolyaTreeDistribution(; base, symmetrized, J, α = 1.0,
            median_centered = false))
        realized = tree / std(tree)
        for K in (2, 5, 12), σ in (0.4, 2.5)
            config = EmpirikosBNP.ConfigurationSample(EmpirikosBNP.IIDSample(σ .* randn(rng, K)))
            for z in (0.0, 0.1σ, σ, 3σ)
                p = EmpirikosBNP._pval_custom(config, z, σ, realized)
                @test p ≈ reference_pvalue(config, z, realized * σ) rtol = 1e-9
                @test EmpirikosBNP._pval_custom(config, -z, σ, realized) == p
            end
            @test EmpirikosBNP._pval_custom(config, 0.0, σ, realized) ≈ 1
        end
    end
end

@testset "Polya tree tail probabilities with empty leaves" begin
    rng = MersenneTwister(2027)
    prior = PolyaTreeDistribution(; base = Empirikos.fold(TDist(8) / std(TDist(8))),
        symmetrized = true, J = 8, α = 1.0, median_centered = false)
    θs = deepcopy(rand(rng, prior).θs)
    θs[8][1:2] .= (0.0, 1.0)         # an empty leaf next to 0
    θs[7][end-1:end] .= (1.0, 0.0)   # the two outermost leaves are empty
    realized = EmpirikosBNP.PolyaTree(prior, θs)
    @test count(isinf, realized.log_leaf_probs) == 3
    realized = realized / std(realized)
    for K in (2, 5, 12), σ in (0.4, 2.5)
        config = EmpirikosBNP.ConfigurationSample(EmpirikosBNP.IIDSample(σ .* randn(rng, K)))
        for z in (0.0, 0.1σ, σ, 3σ)
            p = EmpirikosBNP._pval_custom(config, z, σ, realized)
            @test p ≈ reference_pvalue(config, z, realized * σ) rtol = 1e-9
        end
    end
end
