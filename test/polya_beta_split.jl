# Kolmogorov-Smirnov distance of u from Uniform(0, 1).
ks_uniform(u) = (u = sort(u); n = length(u); maximum(max(i / n - u[i], u[i] - (i - 1) / n) for i in 1:n))

@testset "Polya tree branch splits" begin
    rng = MersenneTwister(2028)
    N = 20_000
    for (a, b) in ((0.1, 0.1), (0.1, 5.0), (1000.1, 0.1), (3.0, 4.0), (0.5, 200.0))
        splits = [EmpirikosBNP._beta_split(rng, a, b) for _ in 1:N]
        @test all(s -> abs(log(s[1] + s[2])) < 1e-14, splits)
        @test all(s -> isfinite(log(s[1])) && isfinite(log(s[2])), splits)
        # cdf(Beta(a, b), θ), from whichever of θ and 1 - θ is below 1/2: a Float64 θ
        # cannot resolve 1 - θ < 1e-16, which Beta(1000.1, 0.1) puts 5% of its mass on.
        u = [s[1] < 0.5 ? cdf(Beta(a, b), Float64(s[1])) : ccdf(Beta(b, a), Float64(s[2]))
            for s in splits]
        @test ks_uniform(u) < 1.95 / sqrt(N)   # KS critical value at level 0.001
    end
    @test minimum(_ -> log(EmpirikosBNP._beta_split(rng, 1000.1, 0.1)[2]), 1:N) > -Inf
    prior = PolyaTreeDistribution(; base = Empirikos.fold(TDist(8) / std(TDist(8))), J = 8,
        α = 1.0, ρ = EmpirikosBNP.PTFun(; inner_multiplier = 20.0, inner_power = 2,
            boundary_multiplier = 0.1, boundary_power = 0, symmetric = true),
        symmetrized = true, median_centered = false)
    @test all(_ -> all(isfinite, rand(rng, prior).log_leaf_probs), 1:500)
end
