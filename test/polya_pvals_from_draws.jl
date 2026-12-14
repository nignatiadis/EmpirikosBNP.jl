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
