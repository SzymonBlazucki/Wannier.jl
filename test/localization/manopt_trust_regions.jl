@testitem "Off-stationarity quotient HVP symmetry, Taylor accuracy, and body-frame preconditioner SPD" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, Manopt, Manifolds

    # Exact analytic triclinic 2-band model (M(k+b, -b) = M(k, b)' to machine precision)
    model0 = coupled_model(COUPLED_THETA)
    nb, nw, nk = n_bands(model0), n_wannier(model0), n_kpoints(model0)
    M_man = PowerManifold(Stiefel(nb, nw, ℂ), ArrayPowerRepresentation(), nk)
    rng = Random.Xoshiro(20261118)

    # Smooth non-stationary gauge U1 far from model0.gauges (|grad| ~ O(1))
    U1 = similar(model0.gauges)
    for ik in 1:nk
        U1[:, :, ik] .= Wannier.lowdin_orthonormalize(
            model0.gauges[:, :, ik] .+ 0.25 .* randn(rng, ComplexF64, nb, nw)
        )
    end
    targets = evaluate(model0, MarzariVanderbilt(), U1).r .+ Ref(Wannier.Vec3(0.15, -0.1, 0.2))

    objectives = (
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(),
        ConstrainedCenters(MarzariVanderbilt(), targets, 2.0),
        ConstrainedCenters(Frechet(), targets, 2.0),
        ConstrainedCenters(StengelSpaldin(), targets, 2.0),
    )

    W1 = Wannier.project_horizontal!(randn(rng, ComplexF64, nw, nw, nk))
    W2 = Wannier.project_horizontal!(randn(rng, ComplexF64, nw, nw, nk))
    W1 ./= sqrt(real(dot(W1, W1)))
    W2 ./= sqrt(real(dot(W2, W2)))
    X1, X2 = similar(U1), similar(U1)
    for ik in 1:nk
        mul!(view(X1, :, :, ik), view(U1, :, :, ik), view(W1, :, :, ik))
        mul!(view(X2, :, :, ik), view(U1, :, :, ik), view(W2, :, :, ik))
    end

    t = 1.0e-4
    Up, Um = similar(U1), similar(U1)
    retract!(M_man, Up, U1, t .* X1, PolarRetraction())
    retract!(M_man, Um, U1, (-t) .* X1, PolarRetraction())

    for obj in objectives
        prob = Wannier.Problem(Wannier.Model(model0; gauges = U1), obj)
        fg! = Wannier._optimizer_callback(prob)
        G1 = similar(U1)
        f1 = fg!(true, G1, U1)
        @test norm(G1) > 1.0e-2

        # Build HVP workspace at a *different* gauge (`model0.gauges`) and sync `r_init` to `U1`
        # to verify outer-iteration basepoint refresh across all 5 objectives (including Frechet)
        hvp_ws = Wannier._build_hvp_workspace(model0, obj, model0.gauges)
        D_hvp = eltype(eltype(hvp_ws.r_init))
        for n in eachindex(hvp_ws.r_init)
            rn = prob.workspace.r[n]
            hvp_ws.r_init[n] = Wannier.Vec3{D_hvp}(D_hvp(rn[1]), D_hvp(rn[2]), D_hvp(rn[3]))
        end

        HW1, HW2 = similar(W1), similar(W2)
        Wannier._riemannian_hvp_isolated!(HW1, hvp_ws, obj, U1, W1)
        Wannier._riemannian_hvp_isolated!(HW2, hvp_ws, obj, U1, W2)
        HX1, HX2 = similar(U1), similar(U1)
        for ik in 1:nk
            mul!(view(HX1, :, :, ik), view(U1, :, :, ik), view(HW1, :, :, ik))
            mul!(view(HX2, :, :, ik), view(U1, :, :, ik), view(HW2, :, :, ik))
        end

        # 1. Exact off-stationarity quotient Hessian symmetry < 1e-15
        ip12 = real(dot(X1, HX2))
        ip21 = real(dot(X2, HX1))
        @test abs(ip12 - ip21) / max(1.0, abs(ip12)) < 1.0e-15

        # 2. Output remains strictly horizontal
        HW1_chk = Wannier.project_horizontal!(copy(HW1))
        @test norm(HW1 - HW1_chk) < 1.0e-15

        # 3. Second-order Taylor expansion along PolarRetraction matches <X1, H[X1]>
        fp = fg!(true, nothing, Up)
        fm = fg!(true, nothing, Um)
        fd2 = (fp - 2.0 * f1 + fm) / (t^2)
        an2 = real(dot(X1, HX1))
        @test isapprox(fd2, an2; rtol = 1.0e-5, atol = 1.0e-6)
    end

    # 4. Horizontal-wrapped body-frame LaplacianPreconditioner self-adjointness & SPD on H_U
    P_lap = Wannier.LaplacianPreconditioner(model0, 10.0)
    apply_precond(X) = begin
        Wi = zeros(ComplexF64, nw, nw, nk)
        Wo = zeros(ComplexF64, nw, nw, nk)
        Y = similar(X)
        for ik in 1:nk
            mul!(view(Wi, :, :, ik), view(U1, :, :, ik)', view(X, :, :, ik))
        end
        Wannier.project_horizontal!(Wi)
        ldiv!(Wo, P_lap, Wi)
        Wannier.project_horizontal!(Wo)
        for ik in 1:nk
            mul!(view(Y, :, :, ik), view(U1, :, :, ik), view(Wo, :, :, ik))
        end
        return Y
    end
    PX1, PX2 = apply_precond(X1), apply_precond(X2)
    @test abs(real(dot(X1, PX2)) - real(dot(X2, PX1))) < 1.0e-15
    @test real(dot(X1, PX1)) > 0.0
    @test real(dot(X2, PX2)) > 0.0
end

@testitem "ManoptTrustRegions supports all 5 objectives and quadratic terminal convergence" begin
    using LinearAlgebra
    using Wannier.Datasets
    using ForwardDiff, Manopt, Manifolds

    # 1. Quadratic terminal convergence on Si2_valence (6^3)
    m_si = read_w90(dataset"Si2_valence/Si2_valence")
    for prec in (:none, :laplacian)
        res = solve(
            Wannier.Problem(m_si, MarzariVanderbilt()),
            ManoptTrustRegions(; g_tol = 1.0e-10, max_iter = 50, precondition = prec, store_trace = true),
        )
        @test res.converged
        @test res.termination_reason === :gradient_tolerance
        @test res.gradient_norm <= 1.0e-10
        @test res.iterations <= 5
        @test isapprox(res.objective_value, 7.7167157077; atol = 1.0e-7)
        # Verify asymptotic quadratic convergence ratio log(|g_{k+1}|) / log(|g_k|) ≈ 2.0
        gnorms = [e.gradient_norm for e in res.trace if e.gradient_norm > 0]
        @test length(gnorms) >= 3
        @test log10(gnorms[end]) / log10(gnorms[end - 1]) > 1.8
    end

    # 2. All 5 objectives (:none and :laplacian) on Si2_valence_coarse (2^3)
    m_sc = read_w90(dataset"Si2_valence_coarse/Si2")
    targets = evaluate(m_sc, MarzariVanderbilt()).r
    for obj in (
            MarzariVanderbilt(),
            StengelSpaldin(),
            Frechet(),
            Quartic(),
            ConstrainedCenters(MarzariVanderbilt(), targets, 1.5),
            ConstrainedCenters(Frechet(), targets, 1.5),
            ConstrainedCenters(StengelSpaldin(), targets, 1.5),
        )
        r_none = solve(Wannier.Problem(m_sc, obj), ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 80, precondition = :none, perturbation = 0.05, seed = 7))
        r_lap  = solve(Wannier.Problem(m_sc, obj), ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 80, precondition = :laplacian, perturbation = 0.05, seed = 7))
        @test r_none.converged && r_none.termination_reason === :gradient_tolerance
        @test r_lap.converged && r_lap.termination_reason === :gradient_tolerance
        @test isapprox(r_none.objective_value, r_lap.objective_value; rtol = 1.0e-6, atol = 1.0e-6)
    end
end

@testitem "ManoptTrustRegions deterministic perturbation=0.0 escape from Palais saddles" setup = [ADFixtures] begin
    using LinearAlgebra
    using Wannier.Datasets
    using Wannier.AnalyticModels
    using ForwardDiff, Manopt, Manifolds

    # (i) (σ, π) banana-bond dimer saddle at θ = 0 (exact |grad| = 0 at iter 0)
    m_sp = sigma_pi_model(0.0)
    r_sp_opt = solve(Wannier.Problem(m_sp, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-10, spread_tol = 0.0, perturbation = 0.0))
    r_sp_lbf = solve(Wannier.Problem(m_sp, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-10, perturbation = 0.0))
    r_sp_nos = solve(Wannier.Problem(m_sp, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, perturbation = 0.0, check_saddle = false))
    r_sp_tr  = solve(Wannier.Problem(m_sp, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, perturbation = 0.0, store_trace = true))
    @test isapprox(r_sp_opt.objective_value, r_sp_lbf.objective_value; atol = 1.0e-8)
    @test isapprox(r_sp_nos.objective_value, r_sp_opt.objective_value; atol = 1.0e-8)
    @test r_sp_tr.converged && r_sp_tr.objective_value < r_sp_opt.objective_value - 0.20
    @test gauge_hessian_extremes(Wannier.Model(m_sp; gauges = r_sp_tr.solution), MarzariVanderbilt(), r_sp_tr.solution)[1] > 0.1

    # (ii) 4x4x1 Kane-Mele spin-diagonal Palais saddle (λ_min ≈ -1.57e-3 -> -2.27% lower minimum)
    km_tb = TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.50))
    m_km = Wannier.Model(km_tb, [4, 4, 1]; bands = 1:2, projections = 3:4)
    r_km_opt = solve(Wannier.Problem(m_km, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-10, spread_tol = 0.0, perturbation = 0.0))
    r_km_lbf = solve(Wannier.Problem(m_km, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-10, perturbation = 0.0))
    r_km_tr  = solve(Wannier.Problem(m_km, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, perturbation = 0.0))
    @test gauge_hessian_extremes(Wannier.Model(m_km; gauges = r_km_opt.solution), MarzariVanderbilt(), r_km_opt.solution)[1] < -1.0e-3
    @test isapprox(r_km_lbf.objective_value, r_km_opt.objective_value; atol = 1.0e-7)
    @test r_km_tr.converged && r_km_tr.objective_value < 0.98 * r_km_opt.objective_value
    @test gauge_hessian_extremes(Wannier.Model(m_km; gauges = r_km_tr.solution), MarzariVanderbilt(), r_km_tr.solution)[1] > -1.0e-9

    # (iii) 2^3 atom-centred diamond d-Si sp3 Palais saddle -> covalent bond-centred minimum
    a = 5.43
    lat = Wannier.Mat3((a / 2) .* [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0])
    cryst = Wannier.Crystal(lat, [Wannier.Vec3(0.0, 0.0, 0.0), Wannier.Vec3(0.25, 0.25, 0.25)], ["Si", "Si"])
    Rvecs = [Wannier.Vec3(i, j, k) for i in -1:1 for j in -1:1 for k in -1:1]
    Rdom = Wannier.RSpaceDomain(lat, Rvecs)
    ridx(r) = findfirst(==(Wannier.Vec3(r...)), Rdom.vectors)
    H = zeros(ComplexF64, 8, 8, length(Rdom))
    Es, Ep, Vss, Vsp, Vxx, Vxy = -5.2, 1.2, -2.038, 1.745, 0.685, 1.808
    for o in (0, 4)
        H[o + 1, o + 1, ridx((0, 0, 0))] = Es
        for p in 2:4
            H[o + p, o + p, ridx((0, 0, 0))] = Ep
        end
    end
    for (R, (sx, sy, sz)) in (
            ((0, 0, 0),  ( 1.0,  1.0,  1.0)),
            ((-1, 0, 0), ( 1.0, -1.0, -1.0)),
            ((0, -1, 0), (-1.0,  1.0, -1.0)),
            ((0, 0, -1), (-1.0, -1.0,  1.0)),
        )
        B = ComplexF64[
            Vss       sx*Vsp    sy*Vsp    sz*Vsp
            -sx*Vsp   Vxx       sx*sy*Vxy sx*sz*Vxy
            -sy*Vsp   sy*sx*Vxy Vxx       sy*sz*Vxy
            -sz*Vsp   sz*sx*Vxy sz*sy*Vxy Vxx
        ]
        H[1:4, 5:8, ridx(R)] .+= B
        H[5:8, 1:4, ridx((-).(R))] .+= B'
    end
    centers = vcat(fill(Wannier.Vec3(0.0, 0.0, 0.0), 4), fill(Wannier.Vec3(0.25, 0.25, 0.25), 4))
    tb_si = TightBindingModel(cryst, centers, Rdom, (; hamiltonian = Wannier.WannierOperator(H, Wannier.Scalar(), Rdom; hermitian = true)), nothing)
    m_si2 = Wannier.Model(tb_si, [2, 2, 2]; bands = 1:4, projections = 1:4)
    @test gauge_hessian_extremes(m_si2, MarzariVanderbilt(), m_si2.gauges)[1] < -0.30
    r_si_opt = solve(Wannier.Problem(m_si2, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-10, spread_tol = 0.0, perturbation = 0.0))
    r_si_lbf = solve(Wannier.Problem(m_si2, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-10, perturbation = 0.0))
    r_si_tr  = solve(Wannier.Problem(m_si2, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, perturbation = 0.0))
    @test isapprox(r_si_opt.objective_value, r_si_lbf.objective_value; atol = 1.0e-7)
    @test r_si_tr.converged && r_si_tr.objective_value < r_si_opt.objective_value - 2.5
    sp_si_tr = spread(m_si2, r_si_tr.solution)
    @test maximum(sp_si_tr.ω) - minimum(sp_si_tr.ω) < 1.0e-7
    @test gauge_hessian_extremes(Wannier.Model(m_si2; gauges = r_si_tr.solution), MarzariVanderbilt(), r_si_tr.solution)[1] > 0.25

    # (iv) 4x4x4 QE BN/BN .amn Palais saddle
    m_bn = read_w90(dataset"BN/BN")
    r_bn_opt = solve(Wannier.Problem(m_bn, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-10, spread_tol = 0.0, perturbation = 0.0))
    r_bn_lbf = solve(Wannier.Problem(m_bn, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-10, perturbation = 0.0))
    r_bn_tr  = solve(Wannier.Problem(m_bn, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, perturbation = 0.0))
    @test gauge_hessian_extremes(Wannier.Model(m_bn; gauges = r_bn_opt.solution), MarzariVanderbilt(), r_bn_opt.solution)[1] < -3.0e-3
    @test isapprox(r_bn_lbf.objective_value, r_bn_opt.objective_value; atol = 1.0e-7)
    @test r_bn_tr.converged && r_bn_tr.objective_value < r_bn_opt.objective_value - 0.10
    @test gauge_hessian_extremes(Wannier.Model(m_bn; gauges = r_bn_tr.solution), MarzariVanderbilt(), r_bn_tr.solution)[1] > 5.0e-4
end

@testitem "ManoptTrustRegions 1D Rice-Mele mesh-independence, vanishing-overlap guard, and errors" begin
    using LinearAlgebra
    using Wannier.Datasets
    using ForwardDiff, Manopt, Manifolds

    function build_coupled_rice_mele(Nk::Int)
        lat = Wannier.Mat3([4.0 0.0 0.0; 0.0 10.0 0.0; 0.0 0.0 10.0])
        cryst = Wannier.Crystal(lat, [Wannier.Vec3(0.0, 0.0, 0.0)], ["C"])
        Rvecs = [Wannier.Vec3(-1, 0, 0), Wannier.Vec3(0, 0, 0), Wannier.Vec3(1, 0, 0)]
        Rdom = Wannier.RSpaceDomain(lat, Rvecs)
        ridx(r) = findfirst(==(Wannier.Vec3(r, 0, 0)), Rdom.vectors)
        H = zeros(ComplexF64, 4, 4, 3)
        for (off, Δ, δt) in ((0, 0.6, 0.25), (2, -0.45, -0.20))
            H[off + 1, off + 1, ridx(0)] =  Δ
            H[off + 2, off + 2, ridx(0)] = -Δ
            H[off + 1, off + 2, ridx(0)] = -(1.0 + δt)
            H[off + 2, off + 1, ridx(0)] = -(1.0 + δt)
            H[off + 1, off + 2, ridx(-1)] = -(1.0 - δt)
            H[off + 2, off + 1, ridx(1)]  = -(1.0 - δt)
        end
        H[1, 3, ridx(0)] = 0.25 + 0.1im; H[3, 1, ridx(0)] = 0.25 - 0.1im
        H[2, 4, ridx(0)] = 0.20 - 0.15im; H[4, 2, ridx(0)] = 0.20 + 0.15im
        centers = [Wannier.Vec3(0.0, 0.0, 0.0), Wannier.Vec3(0.5, 0.0, 0.0), Wannier.Vec3(0.0, 0.2, 0.0), Wannier.Vec3(0.5, 0.2, 0.0)]
        tb = TightBindingModel(cryst, centers, Rdom, (; hamiltonian = Wannier.WannierOperator(H, Wannier.Scalar(), Rdom; hermitian = true)), nothing)
        m = Wannier.Model(tb, [Nk, 1, 1]; bands = 1:2, projections = [1, 3])
        U0 = copy(m.gauges)
        for (ik, k) in enumerate(Wannier.kpoints(m))
            kx = 2π * k[1]
            G = ComplexF64[
                im * (0.35 * sin(kx) + 0.15 * cos(2kx))   0.2 * sin(kx) + 0.1im * cos(2kx)
                -0.2 * sin(kx) + 0.1im * cos(2kx)         im * (0.25 * cos(kx) - 0.10 * sin(3kx))
            ]
            U0[:, :, ik] .= U0[:, :, ik] * exp(G)
        end
        return Wannier.Model(m; gauges = U0)
    end

    iters_lap = Int[]
    iters_lbfgs_none = Int[]
    iters_lbfgs_lap = Int[]
    for Nk in (16, 32, 64, 128)
        m_rm = build_coupled_rice_mele(Nk)
        r_ln = solve(Wannier.Problem(m_rm, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 400, precondition = :none))
        r_lp = solve(Wannier.Problem(m_rm, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 400, precondition = :laplacian))
        r_n = solve(Wannier.Problem(m_rm, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, max_iter = 50, precondition = :none))
        r_p = solve(Wannier.Problem(m_rm, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, max_iter = 50, precondition = :laplacian))
        @test r_n.converged && r_p.converged
        @test isapprox(r_n.objective_value, r_p.objective_value; atol = 1.0e-8)
        push!(iters_lbfgs_none, r_ln.iterations)
        push!(iters_lbfgs_lap, r_lp.iterations)
        push!(iters_lap, r_p.iterations)
    end
    # Preconditioned TR outer iterations stay O(1) (6..8) across 8x mesh refinement (64x Hessian κ growth)
    @test maximum(iters_lap) <= 10
    @test last(iters_lap) <= first(iters_lap) + 3
    # Laplacian preconditioning accelerates ManoptLBFGS on fine 1D meshes
    @test last(iters_lbfgs_lap) < last(iters_lbfgs_none)

    # Vanishing-overlap guard on 3D BHZ Z2 model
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
    ti = Wannier.Model(TightBindingModel(Matrix{Float64}(I, 3, 3), fill(V3(0.0, 0.0, 0.0), 4), hop), [6, 6, 6]; bands = 1:2, projections = 1:2)
    U_pt, _ = parallel_transport(ti; use_U = true, tree = :flux_adapted_3d)
    res_vo = @test_logs (:warn, r"diagonal overlap .* fell to") match_mode = :any solve(
        Wannier.Problem(Wannier.Model(ti; gauges = U_pt), MarzariVanderbilt()),
        ManoptTrustRegions(; max_iter = 80, g_tol = 1.0e-6),
    )
    @test res_vo.termination_reason === :vanishing_overlap && !res_vo.converged

    # Error handling on unsupported layouts and invalid keyword arguments
    m_ent = read_w90(dataset"Si2/Si2")
    m_iso = read_w90(dataset"Si2_valence_coarse/Si2")
    @test_throws ErrorException solve(Wannier.Problem(m_iso, MarzariVanderbilt(), Wannier.WLayout()), ManoptTrustRegions())
    @test_throws ArgumentError solve(Wannier.Problem(m_ent, MarzariVanderbilt(), Wannier.ULayout()), ManoptTrustRegions())
    @test_throws ArgumentError ManoptTrustRegions(; precondition = :bad)
    @test_throws ArgumentError ManoptTrustRegions(; sub_max_iter = 0)
    @test_throws ArgumentError ManoptTrustRegions(; saddle_tol = -1.0)
end
