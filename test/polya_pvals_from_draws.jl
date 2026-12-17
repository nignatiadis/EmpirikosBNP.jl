@testset "Counting and Rao-Blackwellized p-values from saved draws" begin
    E = EmpirikosBNP
    rng = MersenneTwister(2028)
    data = [E.ConfigurationSample(E.IIDSample(randn(rng, 4) .+ μ)) for μ in (0.0, 0.0, 2.0, -1.0, 0.0, 3.0)]
    prior = Empirikos.InverseScaledChiSquare(1.0, 6.0)
    base_polya = PolyaTreeDistribution(; base = Empirikos.fold(TDist(8) / std(TDist(8))), J = 3,
        α = 1.0, symmetrized = true, median_centered = false)
    neal = E.NealAlgorithm2(ScaledChiSquareSample.(data); prior)
    gc = E.NealAlgorithm8Polya(data; base_polya, neal_cp = neal)
    Random.seed!(2028)
    samples = fit!(gc, false; samples = 30, burnin = 10)
    T = [d.Z̄ for d in data]
    B = size(samples.Zs_mat, 2)

    @test E._pval_fun(samples, T) == E._counting_pvals(samples, T) ==
        vec((1 .+ sum(abs.(samples.Zs_mat) .>= abs.(T), dims = 2)) ./ (B + 1))

    tail(i, b) = E._pval_custom(data[i], T[i],
        sqrt(samples.components[b][samples.assignments[i, b]].param), samples.realized_pts[b])
    draws = 3:7:B
    @test E._rb_pval_sums(samples, T, draws) ≈ [sum(tail(i, b) for b in draws) for i in eachindex(data)]
    @test E._rb_pvals(samples, T) ≈ [sum(tail(i, b) for b in 1:B) / B for i in eachindex(data)]
    @test E._pval_fun(samples, T; method = :integration) == E._rb_pvals(samples, T)
    @test_throws ArgumentError E._pval_fun(samples, T; method = :adaptive)
end

@testset "Tail probabilities for the sample median" begin
    E = EmpirikosBNP
    Z = [[-0.8, -0.5, -0.1, 2.0], [-0.6, 0.1, 0.5, 1.7], [-0.7, -0.1, 0.1, 0.2]]
    m, t = mean.(Z), median.(Z)
    data = E.ConfigurationSample.(E.IIDSample.(Z))
    pt = PolyaTreeDistribution(base = TDist(8)/std(TDist(8)), J = 3,
        symmetrized = false, median_centered = true)
    Random.seed!(42)
    dp = E.NealAlgorithm2(ScaledChiSquareSample.(data))
    gc = E.NealAlgorithm8Polya(data; base_polya = pt, neal_cp = dp)
    E.start_at_normal!(gc, 0.5)
    samples = fit!(gc, false; burnin = 4, samples = 10)
    draws = 2:2:10
    # Independently integrate with the original observations centered at their medians.
    function tail(i, b)
        σ = sqrt(samples.components[b][samples.assignments[i, b]].param)
        config = E.ConfigurationSample(configuration = Z[i] .- t[i])
        reference_pvalue(config, t[i], samples.realized_pts[b] * σ)
    end
    p = E._pval_fun_median(samples, m, t; method = :integration, draws)
    @test p ≈ [mean(tail(i, b) for b in draws) for i in eachindex(t)] rtol = 1e-9
    @test p[3] ≈ 1
    @test E._pval_fun_median(samples, m, t) == E._counting_pvals(samples.Zs_mat .- m .+ t, t)
end
