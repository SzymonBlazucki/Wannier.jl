@testitem "Static quality: zero ambiguities, zero unbound args, hot-path @inferred/@allocated, and transport/guard checks" begin
    using Test, LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds, Spglib
    using Wannier, WannierIO
    using Wannier.Datasets
    using Wannier: Vec3, Mat3

    # 1. Zero unbound type parameters in Wannier
    @test isempty(Test.detect_unbound_args(Wannier; recursive = true))

    # 2. Zero method ambiguities in Wannier, WannierForwardDiffExt, WannierChainRulesExt
    ext_fd = Base.get_extension(Wannier, :WannierForwardDiffExt)
    ext_cr = Base.get_extension(Wannier, :WannierChainRulesExt)
    ext_man = Base.get_extension(Wannier, :WannierManoptExt)
    own_mods = Set([Wannier, ext_fd, ext_cr, ext_man])
    ambs = Test.detect_ambiguities(Wannier, ForwardDiff, ChainRulesCore; recursive = false)
    own_ambs = filter(ambs) do (m1, m2)
        is_own = (m1.module in own_mods && m2.module in own_mods) ||
            (m1.module === ext_cr || m2.module === ext_cr) ||
            (m1.module === ext_fd || m2.module === ext_fd)
        is_upstream_wf_dot = m1.name === :dot && m2.name === :dot &&
            endswith(String(m1.file), "wavefunction.jl") &&
            endswith(String(m2.file), "wavefunction.jl")
        is_own && !is_upstream_wf_dot
    end
    @test isempty(own_ambs)

    # Runtime verification of orbital_reps(..., Mat3{Dual}) (previously crashed with MethodError ambiguity)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    L0 = Mat3{Float64}(5.43 * I)
    Ld = Mat3{D1}(L0)
    orbs = [WannierIO.HydrogenOrbital(; center = Vec3(0.0, 0.0, 0.0), n = 1, l = 0, m = 1, α = 1.0, zaxis = Vec3(0.0, 0.0, 1.0), xaxis = Vec3(1.0, 0.0, 0.0))]
    id_op = WannierIO.SymOp("E", Mat3{Int}(I), Vec3(0.0, 0.0, 0.0), Mat3{Int}(I), false, Matrix{ComplexF64}(I, 2, 2), 1, 1)
    reps_d = orbital_reps(orbs, [id_op], Ld)
    @test length(reps_d) == 1 && reps_d[1].D ≈ Matrix{ComplexF64}(I, 1, 1)

    # 3. Hot-path @inferred & @allocated regression guards
    m_si = read_w90(dataset"Si2_coarse/Si2")
    ws_si = Wannier.FullMeshWorkspace(m_si)
    GU_si = similar(m_si.gauges)
    obj_inv = InvariantSpread()
    Wannier.fg!(true, GU_si, m_si, obj_inv, m_si.gauges, ws_si)
    val_inf = @inferred Wannier.fg!(true, GU_si, m_si, obj_inv, m_si.gauges, ws_si)
    @test val_inf isa Float64
    @test (@allocated Wannier.fg!(true, GU_si, m_si, obj_inv, m_si.gauges, ws_si)) < 500_000

    X_si = copy(m_si.gauges)
    project_grassmann_horizontal!(X_si, m_si.gauges, m_si.frozen_states, m_si.included_states)
    @test (@allocated project_grassmann_horizontal!(X_si, m_si.gauges, m_si.frozen_states, m_si.included_states)) < 500_000

    m_iso = read_w90(dataset"Si2_valence/Si2_valence")
    p_iso = Problem(m_iso, MarzariVanderbilt())
    @test (@inferred solve(p_iso, ManoptLBFGS(; max_iter = 2, precondition = :laplacian, show_every = 0))) isa LocalizationResult{Array{ComplexF64, 3}, Float64}
    @test (@inferred solve(p_iso, ManoptTrustRegions(; max_iter = 2, precondition = :laplacian, show_every = 0))) isa LocalizationResult{Array{ComplexF64, 3}, Float64}

    p_xy = Problem(m_si, MarzariVanderbilt())
    @test (@inferred solve(p_xy, ManoptLBFGS(; max_iter = 2, precondition = :laplacian, show_every = 0))) isa LocalizationResult{Array{ComplexF64, 3}, Float64}
    @test (@inferred solve(p_xy, ManoptTrustRegions(; max_iter = 2, precondition = :laplacian, show_every = 0))) isa LocalizationResult{Array{ComplexF64, 3}, Float64}

    # 4. Isolated ULayout ProjectionTransport zero vertical drift (< 1e-14)
    ctx_iso, _, _ = ext_man._setup_manopt_ulayout(p_iso, ManoptLBFGS(; show_every = 0))
    M_iso = ctx_iso.M
    rng = Random.Xoshiro(7)
    V_iso = similar(ctx_iso.p); Manifolds.project!(M_iso, V_iso, ctx_iso.p, randn(rng, ComplexF64, size(ctx_iso.p)))
    W_iso = similar(ctx_iso.p); Manifolds.project!(M_iso, W_iso, ctx_iso.p, randn(rng, ComplexF64, size(ctx_iso.p)))
    q_iso = similar(ctx_iso.p); Manifolds.retract!(M_iso, q_iso, ctx_iso.p, 0.1 .* V_iso, Manifolds.PolarRetraction())
    W_tr = similar(ctx_iso.p); Manifolds.vector_transport_to!(M_iso, W_tr, ctx_iso.p, W_iso, q_iso, Manifolds.ProjectionTransport())
    W_body = stack(view(q_iso, :, :, ik)' * view(W_tr, :, :, ik) for ik in axes(q_iso, 3))
    vert_drift = maximum(n -> abs(sum(imag(W_body[n, n, ik]) for ik in axes(W_body, 3))), axes(W_body, 1))
    @test vert_drift < 1.0e-14

    # 5. Nested Dual{Dual} guard on localize, ParallelTransport kwarg check, ZeroTangent interpolate, and readonly HVP fork
    @test_throws ArgumentError localize(m_iso, Wannier.ParallelTransport(); max_iter = 5)
    tb_iso = TightBindingModel(m_iso)
    _, pb_int = ChainRulesCore.rrule(interpolate, tb_iso, BandEnergy(), [Vec3(0.0, 0.0, 0.0)])
    @test pb_int(ZeroTangent())[2] isa AbstractZero
    ws_mv = Wannier._build_hvp_workspace(m_iso, MarzariVanderbilt(), m_iso.gauges)
    Wannier._ensure_mv_basepoint!(ws_mv, m_iso, MarzariVanderbilt(), m_iso.gauges)
    ws_fork = Wannier._fork_hvp_workspace(ws_mv)
    @test_throws ArgumentError Wannier._ensure_mv_basepoint!(ws_fork, m_iso, MarzariVanderbilt(), -m_iso.gauges)

    m_small = read_w90(dataset"Si2_valence_coarse/Si2")
    @test_throws ArgumentError ForwardDiff.hessian(
        v -> begin
            T = eltype(v)
            m_t = Wannier.Model(
                Crystal{T}(Mat3{T}(m_small.crystal.lattice), Vec3{T}.(m_small.crystal.atom_positions), m_small.crystal.atom_numbers, m_small.crystal.atom_labels),
                Wannier.KpointNeighbors{T}(m_small.kneighbors),
                Complex{T}.(m_small.overlaps) .* (one(T) + v[1] * T(0.01)),
                Complex{T}.(m_small.gauges), T.(m_small.eigenvalues), m_small.frozen_states,
            )
            spread(m_t, localize(m_t; show_every = 0, g_tol = 1.0e-10, spread_tol = 0.0)).Ω
        end,
        [0.0],
    )
end
