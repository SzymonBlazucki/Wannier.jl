@testitem "ManoptLBFGS matches OptimLBFGS and achieves speed parity on Si2_valence" begin
    using Wannier.Datasets
    using Manopt, Manifolds

    model = read_w90(dataset"Si2_valence/Si2_valence")
    prob = Wannier.Problem(model, Wannier.MarzariVanderbilt())

    # Warmup JIT before wall-clock comparison
    solve(prob, OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 3))
    solve(prob, OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 3, precondition = :laplacian))
    solve(prob, ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 3))
    solve(prob, ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 3, precondition = :laplacian))

    res_opt = solve(
        Wannier.Problem(model, Wannier.MarzariVanderbilt()),
        OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 500),
    )
    result = solve(
        Wannier.Problem(model, Wannier.MarzariVanderbilt()),
        ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 500, store_trace = true),
    )
    res_opt_lap = solve(
        Wannier.Problem(model, Wannier.MarzariVanderbilt()),
        OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 500, precondition = :laplacian),
    )
    res_man_lap = solve(
        Wannier.Problem(model, Wannier.MarzariVanderbilt()),
        ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 500, precondition = :laplacian),
    )

    @test isapprox(res_opt.objective_value, result.objective_value; atol = 1.0e-7)
    @test isapprox(res_opt.objective_value, res_man_lap.objective_value; atol = 1.0e-7)
    @test result isa LocalizationResult
    @test result.converged && res_man_lap.converged
    @test result.termination_reason == :gradient_tolerance
    @test res_man_lap.termination_reason == :gradient_tolerance
    @test !isempty(result.trace)
    @test result.objective_calls >= result.iterations
    @test result.gradient_calls >= result.iterations
    # Elimination of 18x P1 regression: ArrayPowerRepresentation + PolarRetraction + ProjectionTransport
    @test result.elapsed_seconds <= 3.0 * max(res_opt.elapsed_seconds, 0.05)
    @test res_man_lap.iterations <= res_opt_lap.iterations
end

@testitem "ManoptLBFGS supports all 5 objectives, preconditioning, seeding, and vanishing-overlap guard" begin
    using LinearAlgebra, Random
    using Wannier.Datasets
    using Manopt, Manifolds

    model = read_w90(dataset"Si2_valence_coarse/Si2")
    targets = evaluate(model, MarzariVanderbilt()).r

    objectives = (
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(),
        ConstrainedCenters(MarzariVanderbilt(), targets, 1.5),
        ConstrainedCenters(Frechet(), targets, 1.5),
        ConstrainedCenters(StengelSpaldin(), targets, 1.5),
    )

    for obj in objectives, prec in (:none, :laplacian)
        res_opt = solve(
            Wannier.Problem(model, obj),
            OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 400, precondition = prec, perturbation = 0.05, seed = 11),
        )
        res_man = solve(
            Wannier.Problem(model, obj),
            ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 400, precondition = prec, perturbation = 0.05, seed = 11),
        )
        @test res_man.converged
        @test res_man.termination_reason === :gradient_tolerance
        @test isapprox(res_man.objective_value, res_opt.objective_value; rtol = 1.0e-6, atol = 1.0e-6)
    end

    # Reproducibility of `perturbation` + `seed`
    r_seed1a = solve(Wannier.Problem(model, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 5, perturbation = 0.05, seed = 42))
    r_seed1b = solve(Wannier.Problem(model, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 5, perturbation = 0.05, seed = 42))
    r_seed2  = solve(Wannier.Problem(model, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 5, perturbation = 0.05, seed = 99))
    @test r_seed1a.solution == r_seed1b.solution
    @test norm(r_seed1a.solution - r_seed2.solution) > 1.0e-3

    # Vanishing-overlap guard on 3D BHZ Z2 topological insulator (log-based MV trips, Chord Frechet/SS stays smooth)
    V3 = Wannier.Vec3
    σ = (ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])
    Γ0 = kron(ComplexF64[1 0; 0 -1], Matrix{ComplexF64}(I, 2, 2))
    Γ = [kron(ComplexF64[0 1; 1 0], s) for s in σ]
    hop = Dict{V3{Int}, Matrix{ComplexF64}}(V3(0, 0, 0) => -2.0 * Γ0)
    for i in 1:3
        e = V3{Int}(ntuple(j -> j == i ? 1 : 0, 3))
        hop[e] = 0.5 * Γ0 + (1.0 / (2im)) * Γ[i]
        hop[-e] = 0.5 * Γ0 - (1.0 / (2im)) * Γ[i]
    end
    ti = Wannier.Model(TightBindingModel(Matrix{Float64}(I, 3, 3), fill(V3(0.0, 0.0, 0.0), 4), hop), [8, 8, 8]; bands = 1:2, projections = 1:2)
    U_pt, _ = parallel_transport(ti; use_U = true, tree = :flux_adapted_3d)
    m_ti = Wannier.Model(ti; gauges = U_pt)
    res_vo = @test_logs (:warn, r"diagonal overlap .* fell to") match_mode = :any solve(
        Wannier.Problem(m_ti, MarzariVanderbilt()),
        ManoptLBFGS(; max_iter = 300, g_tol = 1.0e-6),
    )
    @test res_vo.termination_reason === :vanishing_overlap
    @test !res_vo.converged
    @test res_vo.iterations < 300
    res_ss = solve(Wannier.Problem(m_ti, StengelSpaldin()), ManoptLBFGS(; g_tol = 1.0e-6, max_iter = 300))
    @test res_ss.converged && res_ss.termination_reason === :gradient_tolerance
end

@testitem "ManoptLBFGS errors on unsupported variants and invalid options" begin
    using Wannier.Datasets
    using Manopt, Manifolds

    # Unsupported layout (WLayout) still routes to fallback ErrorException; ULayout on entangled throws ArgumentError
    model = read_w90(dataset"Si2/Si2")
    m_iso = read_w90(dataset"Si2_valence_coarse/Si2")
    @test_throws ErrorException solve(Wannier.Problem(m_iso, Wannier.MarzariVanderbilt(), Wannier.WLayout()), ManoptLBFGS())
    @test_throws ArgumentError solve(Wannier.Problem(model, Wannier.MarzariVanderbilt(), Wannier.ULayout()), ManoptLBFGS())
    @test_throws ArgumentError ManoptLBFGS(; precondition = :invalid)
    @test_throws ArgumentError ManoptLBFGS(; perturbation = -0.1)
    @test_throws ArgumentError ManoptLBFGS(; min_overlap = -1.0e-3)
    @test_throws ArgumentError ManoptLBFGS(; show_every = -1)
end
