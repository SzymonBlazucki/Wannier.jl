@testitem "Covariant & complement projectors and symmetric_hessian_extremes" setup = [Si2HSE] begin
    using LinearAlgebra, Random
    using ForwardDiff
    using Wannier.AnalyticModels, Wannier.Datasets, WannierIO

    function verify_projector_algebra(sm::SymmetricModel, U_ibz::AbstractArray{ComplexF64, 3}; has_trs::Bool, atol::Float64 = 1.0e-13)
        ctx = Wannier._symmetric_tangent_projectors(sm, U_ibz)
        nb, nw, nk = size(ctx.U)
        @test ctx.dim_sym + ctx.dim_perp == Wannier._horizontal_dimension(ctx.model_adm, ctx.U)
        has_trs && @test isempty(ctx.q_coeffs)

        rng = Random.Xoshiro(1234)
        X1 = randn(rng, ComplexF64, nb, nw, nk)
        X2 = randn(rng, ComplexF64, nb, nw, nk)
        S1 = ctx.proj_sym!(copy(X1))
        S1_2 = ctx.proj_sym!(copy(S1))
        P1 = ctx.proj_perp!(copy(X1))
        P1_2 = ctx.proj_perp!(copy(P1))

        # Idempotence, self-adjointness, and mutual orthogonality
        @test norm(S1_2 - S1) < atol * max(norm(S1), 1.0)
        @test norm(P1_2 - P1) < atol * max(norm(P1), 1.0)
        @test abs(real(dot(X2, S1)) - real(dot(ctx.proj_sym!(copy(X2)), X1))) < atol * norm(X1) * norm(X2)
        @test abs(real(dot(X2, P1)) - real(dot(ctx.proj_perp!(copy(X2)), X1))) < atol * norm(X1) * norm(X2)
        @test abs(real(dot(S1, ctx.proj_perp!(copy(X2))))) < atol * norm(X1) * norm(X2)

        # Zero phase-null contamination across all N_w global phase modes e^(n)_k = i U_k E_nn / sqrt(N_k)
        inv_rt_nk = 1.0 / sqrt(nk)
        for n in 1:nw
            en = zeros(ComplexF64, nb, nw, nk)
            en[:, n, :] .= (im * inv_rt_nk) .* view(ctx.U, :, n, :)
            @test norm(ctx.proj_perp!(copy(en))) < atol
            has_trs && @test norm(ctx.proj_sym!(copy(en))) < atol
            for m in 1:nw
                em = zeros(ComplexF64, nb, nw, nk)
                em[:, m, :] .= (im * inv_rt_nk) .* view(ctx.U, :, m, :)
                @test abs(real(dot(em, S1))) < atol * max(norm(S1), 1.0)
                @test abs(real(dot(em, P1))) < atol * max(norm(P1), 1.0)
            end
        end
        return ctx
    end

    # 1. TRS Palais saddles on Kane-Mele (trivial :B and QSH :A under :p3m1 + TRS)
    for (λ_v, tgt) in ((0.5, :B), (0.1, :A))
        sm_km = SymmetricModel(KaneMele(; sublattice_potential = λ_v), 4; target = tgt, group = :p3m1, time_reversal = true)
        U_km = localize(sm_km; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        verify_projector_algebra(sm_km, U_km; has_trs = true)

        sc_diag = symmetry_cost(sm_km, U_km)
        @test sc_diag.force < 1.0e-12
        @test sc_diag.gain == 0.0

        ext = symmetric_hessian_extremes(sm_km, MarzariVanderbilt(), U_km; iterations = 64, rng = Random.Xoshiro(7), eigenvector = true)
        @test ext.λ_min_sym > 1.0e-2
        @test ext.λ_min_perp < -1.0e-4
        @test isapprox(norm(ext.v_min_sym), 1.0; atol = 1.0e-13)
        @test isapprox(norm(ext.v_min_perp), 1.0; atol = 1.0e-13)

        # Stepping along v_min_perp on unconstrained Wannier.Model(sm_km) strictly lowers Ω below Ω_SAWF
        m_full = Wannier.Model(sm_km)
        U_fbz = reconstruct_gauges(U_km, sm_km.constraint)
        Ω_sawf = spread(m_full, U_fbz).Ω
        xy = Wannier._xy_structure(m_full.frozen_states, n_wannier(m_full), m_full.included_states)
        Ω_step = spread(m_full, Wannier._xy_retract(U_fbz .+ 0.05 .* ext.v_min_perp, m_full.frozen_states, xy)).Ω
        @test Ω_step < Ω_sawf - 1.0e-7
    end

    # 2. Unitary-only groups (time_reversal = false): dim(V_0^G) equals number of WF orbits
    sm_km_notrs = SymmetricModel(KaneMele(; sublattice_potential = 0.5), 4; target = :B, group = :p3m1, time_reversal = false)
    ctx_km_notrs = verify_projector_algebra(sm_km_notrs, Wannier._initial_U_ibz(sm_km_notrs); has_trs = false)
    @test length(ctx_km_notrs.q_coeffs) == 1

    sm_qhz_notrs = SymmetricModel(QiHughesZhang(; mass = -4.0), 4; group = Symbol("Pm-3m"), time_reversal = false)
    ctx_qhz_notrs = verify_projector_algebra(sm_qhz_notrs, Wannier._initial_U_ibz(sm_qhz_notrs); has_trs = false)
    @test length(ctx_qhz_notrs.q_coeffs) == 1

    sm_p1_notrs = SymmetricModel(KaneMele(; sublattice_potential = 0.5), 4; target = :B, group = :p1, time_reversal = false)
    ctx_p1_notrs = verify_projector_algebra(sm_p1_notrs, Wannier._initial_U_ibz(sm_p1_notrs); has_trs = false)
    @test length(ctx_p1_notrs.q_coeffs) == 2

    # 3. Multiplet-cut safety on raw entangled DFT Si2_hse
    sc = Si2HSE.sc_cleaned
    Ei = Si2HSE.eigenvalues_ibz
    mmn_i = read_mmn(dataset"Si2_hse/Si2.immn")
    Ai = read_amn(dataset"Si2_hse/Si2.iamn").A
    win = read_win(dataset"Si2_hse/Si2.win")
    Ef = Wannier.reconstruct_eigenvalues(Ei, sc)
    frozen = first(Wannier.disentanglement_states(Ef; dis_froz_max = get(win, "dis_froz_max", -Inf)))
    m_si = Wannier.Model(
        Crystal(win["unit_cell_cart"], win["atoms_frac"]),
        Si2HSE.kneighbors, Wannier.reconstruct_overlaps(mmn_i.M, sc),
        Wannier.reconstruct_gauges(Wannier.project_covariant(Ai, sc), sc), Ef, frozen,
    )
    sm_si = Wannier.SymmetricModel(m_si, sc)
    @test !all(reduce(hcat, sc.projector.covariant_bands))
    U0_si = Wannier.finalize_result(sm_si, SymmetricXYLayout(), Wannier.initial_variables(sm_si, SymmetricXYLayout()))
    verify_projector_algebra(sm_si, U0_si; has_trs = true, atol = 1.0e-5)
    ext_si = symmetric_hessian_extremes(sm_si, MarzariVanderbilt(), U0_si; iterations = 16)
    @test isfinite(ext_si.λ_min_sym) && isfinite(ext_si.λ_min_perp)
end

@testitem "CovariantStiefelMesh geometry, ManoptLBFGS & ManoptTrustRegions on SymmetricModel" setup = [Si2HSE] begin
    using LinearAlgebra, Random
    using ForwardDiff, Manopt, Manifolds
    using Wannier.AnalyticModels, Wannier.Datasets, WannierIO
    const MB = Manifolds.ManifoldsBase

    ext_mod = Base.get_extension(Wannier, :WannierManoptExt)
    @test !isnothing(ext_mod)

    # Isolated 2-band KaneMele + Entangled 4 -> 2 KaneMele with frozen Γ doublet + Entangled 16 -> 8 Si2_hse
    km0 = KaneMele(; sublattice_potential = 0.5)
    sm_km = SymmetricModel(km0, 4; target = :B, group = :p3m1, time_reversal = true)

    basis_km = Wannier.AnalyticModels.km_basis_symmetry(km0, Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
    tgt_km = Wannier.AnalyticModels.km_target(km0, basis_km, :B)
    sm_ent = SymmetricModel(TightBindingModel(km0), basis_km, [4, 4, 1]; bands = 1:4, tgt_km...)
    sm_ent.frozen_states .= false
    sm_ent.frozen_states[1:2, 1] .= true

    sc_si = Si2HSE.sc_cleaned
    Ei_si = Si2HSE.eigenvalues_ibz
    mmn_si = read_mmn(dataset"Si2_hse/Si2.immn")
    Ai_si = read_amn(dataset"Si2_hse/Si2.iamn").A
    win_si = read_win(dataset"Si2_hse/Si2.win")
    Ef_si = Wannier.reconstruct_eigenvalues(Ei_si, sc_si)
    froz_si = first(Wannier.disentanglement_states(Ef_si; dis_froz_max = get(win_si, "dis_froz_max", -Inf)))
    sm_si = Wannier.SymmetricModel(
        Wannier.Model(
            Crystal(win_si["unit_cell_cart"], win_si["atoms_frac"]),
            Si2HSE.kneighbors, Wannier.reconstruct_overlaps(mmn_si.M, sc_si),
            Wannier.reconstruct_gauges(Wannier.project_covariant(Ai_si, sc_si), sc_si), Ef_si, froz_si,
        ),
        sc_si,
    )

    # 1. Off-stationarity covariant IBZ HVP symmetry + 2nd-order covariant retraction R^(2)
    for sm in (sm_km, sm_ent, sm_si)
        prob = Wannier.Problem(sm, MarzariVanderbilt(), SymmetricXYLayout())
        ctx_m, _ = ext_mod._setup_manopt_symmetric(prob, ManoptTrustRegions(; perturbation = 0.2, seed = 42))
        M_cov, U_off = ctx_m.M, ctx_m.p
        @test size(U_off) == (n_bands(sm), n_wannier(sm), n_kpoints(sm))
        rng = Random.Xoshiro(99)
        V1, V2 = similar(U_off), similar(U_off)
        MB.project!(M_cov, V1, U_off, randn(rng, ComplexF64, size(U_off))); V1 ./= MB.norm(M_cov, U_off, V1)
        MB.project!(M_cov, V2, U_off, randn(rng, ComplexF64, size(U_off))); V2 ./= MB.norm(M_cov, U_off, V2)

        hvp_ws = Wannier._build_hvp_workspace(sm, MarzariVanderbilt(), U_off)
        HV1, HV2 = similar(V1), similar(V2)
        Wannier._riemannian_hvp_ibz!(HV1, hvp_ws, sm, MarzariVanderbilt(), U_off, V1)
        Wannier._riemannian_hvp_ibz!(HV2, hvp_ws, sm, MarzariVanderbilt(), U_off, V2)
        MB.project!(M_cov, HV1, U_off, HV1)
        MB.project!(M_cov, HV2, U_off, HV2)
        hvp_tol = sm === sm_si ? 1.0e-5 : 1.0e-13
        @test abs(MB.inner(M_cov, U_off, V1, HV2) - MB.inner(M_cov, U_off, HV1, V2)) <
            hvp_tol * max(MB.norm(M_cov, U_off, HV1), MB.norm(M_cov, U_off, HV2), 1.0)

        # Feasibility & covariance across step sizes, plus O(h^3) tangential error => O(h) second difference
        q_p, q_m, acc = similar(U_off), similar(U_off), similar(U_off)
        MB.retract_polar_fused!(M_cov, q_p, U_off, V1, 0.5)
        cov_tol = sm === sm_si ? 1.0e-6 : 1.0e-14
        @test norm(q_p - project_covariant(q_p, sm.constraint)) < cov_tol
        @test ext_mod._is_admissible_xy(q_p, M_cov.ibz_mesh.frozen, M_cov.included_ibz)

        if sm !== sm_si
            h = 1.0e-4
            MB.retract_polar_fused!(M_cov, q_p, U_off, V1, h)
            MB.retract_polar_fused!(M_cov, q_m, U_off, V1, -h)
            MB.project!(M_cov, acc, U_off, (q_p .- 2.0 .* U_off .+ q_m) ./ (h^2))
            @test MB.norm(M_cov, U_off, acc) < 1.0e-3
        end
    end

    # 2. All objective families, layouts, evaluations, and preconditioners on Palais-saddle KaneMele
    targets_km = [real_lattice(sm_km) * c for c in sm_km.constraint.wannier_symmetry.centers]
    cases = (
        (MarzariVanderbilt(), SchurLayout(sm_km), IBZEvaluation(), :none),
        (MarzariVanderbilt(), SchurLayout(sm_km), IBZEvaluation(), :laplacian),
        (MarzariVanderbilt(), SymmetricXYLayout(), FBZEvaluation(), :laplacian),
        (StengelSpaldin(), SchurLayout(sm_km), IBZEvaluation(), :laplacian),
        (StengelSpaldin(), SymmetricXYLayout(), FBZEvaluation(), :none),
        (Frechet(), SchurLayout(sm_km), IBZEvaluation(), :laplacian),
        (Frechet(), SymmetricXYLayout(), FBZEvaluation(), :laplacian),
        (Quartic(), SchurLayout(sm_km), IBZEvaluation(), :laplacian),
        (Quartic(), SymmetricXYLayout(), FBZEvaluation(), :none),
        (ConstrainedCenters(MarzariVanderbilt(), targets_km, 2.0), SchurLayout(sm_km), IBZEvaluation(), :laplacian),
        (ConstrainedCenters(MarzariVanderbilt(), targets_km, 2.0), SymmetricXYLayout(), FBZEvaluation(), :laplacian),
    )
    for (obj, lay, ev, prec) in cases
        prob = Wannier.Problem(sm_km, obj, lay; evaluation = ev)
        r_lb = solve(prob, ManoptLBFGS(; g_tol = 1.0e-7, max_iter = 200, precondition = prec, perturbation = 0.15, seed = 11))
        r_tr = solve(prob, ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 60, precondition = prec, check_saddle = true, perturbation = 0.15, seed = 11))
        @test r_lb.converged && r_tr.converged
        @test isapprox(r_lb.objective_value, r_tr.objective_value; atol = 1.0e-6)
        @test norm(r_tr.solution - project_covariant(r_tr.solution, sm_km.constraint)) < 1.0e-14
        @test norm(r_lb.solution - project_covariant(r_lb.solution, sm_km.constraint)) < 1.0e-14
    end

    # 3D ConstrainedCenters(Frechet(), ...) on QiHughesZhang (both dim_sym == 0 on 3^3 and dim_sym > 0 on 4^3)
    for nk_qhz in (3, 4)
        sm_qhz = SymmetricModel(QiHughesZhang(; mass = -4.0), nk_qhz; group = Symbol("Pm-3m"), time_reversal = true)
        targets_qhz = [real_lattice(sm_qhz) * c for c in sm_qhz.constraint.wannier_symmetry.centers]
        cc_fr_qhz = ConstrainedCenters(Frechet(), targets_qhz, 1.5)
        r_qhz_lb = solve(Wannier.Problem(sm_qhz, cc_fr_qhz), ManoptLBFGS(; g_tol = 1.0e-7, max_iter = 200, precondition = :laplacian, perturbation = 0.15, seed = 11))
        r_qhz_tr = solve(Wannier.Problem(sm_qhz, cc_fr_qhz), ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 60, precondition = :laplacian, perturbation = 0.15, seed = 11))
        @test r_qhz_lb.converged && r_qhz_tr.converged
        @test isapprox(r_qhz_lb.objective_value, r_qhz_tr.objective_value; atol = 1.0e-6)
    end

    # Entangled 4 -> 2 SAWF convergence + covariance preservation
    res_ent_lb = solve(Wannier.Problem(sm_ent, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-7, max_iter = 200, precondition = :laplacian, perturbation = 0.2, seed = 5))
    res_ent_tr = solve(Wannier.Problem(sm_ent, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 60, precondition = :laplacian, check_saddle = true, perturbation = 0.2, seed = 5))
    @test res_ent_lb.converged && res_ent_tr.converged
    @test isapprox(res_ent_lb.objective_value, res_ent_tr.objective_value; atol = 1.0e-6)
    @test norm(res_ent_tr.solution - project_covariant(res_ent_tr.solution, sm_ent.constraint)) < 1.0e-14

    # 3. Covariant saddle escape on Frechet() (smooth everywhere across sign flips: U_sad has λ_min_sym < 0)
    U_min_f = solve(Wannier.Problem(sm_km, Frechet()), ManoptTrustRegions(; g_tol = 1.0e-12, max_iter = 60, precondition = :laplacian)).solution
    U_sad = copy(U_min_f)
    U_sad[:, :, end] .*= -1.0
    @test norm(U_sad - project_covariant(U_sad, sm_km.constraint)) < 1.0e-14
    ext_sad = symmetric_hessian_extremes(sm_km, Frechet(), U_sad; iterations = 32)
    @test ext_sad.λ_min_sym < -1.0e-2
    res_esc = solve(
        Wannier.Problem(SymmetricModel(sm_km; gauges = U_sad), Frechet()),
        ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 80, precondition = :laplacian, check_saddle = true),
    )
    @test res_esc.converged
    @test res_esc.objective_value < evaluate(sm_km, Frechet(), U_sad).Ω - 1.0e-2
    @test norm(res_esc.solution - project_covariant(res_esc.solution, sm_km.constraint)) < 1.0e-14
    @test symmetric_hessian_extremes(sm_km, Frechet(), res_esc.solution; iterations = 32).λ_min_sym > 1.0e-2
end

@testitem "Löwdin reference_states θ-invariance and zero-Dual schur_basis invariant" begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier.AnalyticModels

    D1 = ForwardDiff.Dual{Nothing, Float64, 1}

    # Finite perturbation δθ = 0.02 on KaneMele keeps littlegroup_d constant to machine precision
    km0 = KaneMele(; sublattice_potential = 0.5)
    basis_km = Wannier.AnalyticModels.km_basis_symmetry(km0, Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
    tgt_km = Wannier.AnalyticModels.km_target(km0, basis_km, :B)
    kpts_fbz = Wannier.uniform_kpoints([6, 6, 1])
    ref_fbz, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:2, kpts_fbz)
    ibz_km = IrreducibleKpoints([6, 6, 1], Wannier.symmetry_operations(basis_km))
    ref_ibz = ref_fbz[ibz_km.ibz2fbz]

    sm0 = SymmetricModel(TightBindingModel(km0), basis_km, [6, 6, 1]; bands = 1:2, reference_states = ref_ibz, tgt_km...)
    sm_fbz_ref = SymmetricModel(TightBindingModel(km0), basis_km, [6, 6, 1]; bands = 1:2, reference_states = ref_fbz, tgt_km...)
    @test sm0.overlaps ≈ sm_fbz_ref.overlaps

    sm_pert = SymmetricModel(
        TightBindingModel(KaneMele(; sublattice_potential = 0.52)), basis_km, [6, 6, 1];
        bands = 1:2, reference_states = ref_ibz, tgt_km...,
    )
    drift = maximum(
        norm(d1 - d0, Inf)
            for (ds0, ds1) in zip(sm0.constraint.bloch_symmetry.littlegroup_d, sm_pert.constraint.bloch_symmetry.littlegroup_d)
            for (d0, d1) in zip(ds0, ds1)
    )
    @test drift < 1.0e-13

    # Dual TightBindingModel works both with explicit `reference_states` and with automatic primal fallback,
    # while SchurLayout stays strictly Float64 and schur_basis never accepts Duals
    θ_d = D1(0.5, ForwardDiff.Partials((1.0,)))
    ref_4, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:2, Wannier.uniform_kpoints([4, 4, 1]))
    sm_d_exp = SymmetricModel(TightBindingModel(KaneMele(; sublattice_potential = θ_d)), basis_km, [4, 4, 1]; bands = 1:2, reference_states = ref_4, tgt_km...)
    sm_d_auto = SymmetricModel(TightBindingModel(KaneMele(; sublattice_potential = θ_d)), basis_km, [4, 4, 1]; bands = 1:2, tgt_km...)
    @test sm_d_exp isa SymmetricModel{D1}
    @test sm_d_auto isa SymmetricModel{D1}
    @test SchurLayout(sm0).basis isa Wannier.SchurBasis{Float64}
    @test_throws MethodError Wannier.schur_basis(sm_d_exp.constraint, sm_d_exp.frozen_states)
    Ω_exp, Ω_auto = spread(sm_d_exp).Ω, spread(sm_d_auto).Ω
    @test isapprox(ForwardDiff.value(Ω_exp), ForwardDiff.value(Ω_auto); atol = 1.0e-13)
    @test isapprox(ForwardDiff.partials(Ω_exp, 1), ForwardDiff.partials(Ω_auto, 1); atol = 1.0e-13)
end

@testitem "Covariant SAWF implicit differentiation (Dual, frule, rrule) through Palais saddles & entangled crystals" begin
    using LinearAlgebra, Random, Logging
    using ForwardDiff, ChainRulesCore, Manopt, Manifolds
    using Wannier.AnalyticModels

    fd4(f, x, h = 5.0e-4) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)
    const D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    const D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    dual1(x) = D1(x, ForwardDiff.Partials((1.0,)))
    cpart(A, p = 1) = map(z -> Complex(ForwardDiff.partials(real(z), p), ForwardDiff.partials(imag(z), p)), A)
    relerr(a, b) = norm(a - b) / max(norm(b), 1.0e-30)

    # Smooth G-invariant, global-phase-invariant, non-stationary gauge observable
    function gauge_obs(sm::SymmetricModel{T}, U_ibz::AbstractArray{Complex{TU}, 3}) where {T <: Real, TU <: Real}
        TP = promote_type(T, TU)
        sc = sm.constraint
        U_fbz = reconstruct_gauges(U_ibz, sc)
        M_fbz = Wannier.reconstruct_overlaps(sm.overlaps, sc)
        kst = sc.neighbor_stars.kstencil
        kn = KpointNeighbors{T}(kst, [Vec3{T}(k) for k in sc.kpoint_stars.kpoints_fbz])
        acc = zero(TP)
        for ik in axes(U_fbz, 3), ib in eachindex(kst.bweights)
            ikpb = kn.kpb_k[ib, ik]
            Mkb = view(M_fbz, :, :, ib, ik)
            for n in axes(U_fbz, 2)
                t_nn = dot(view(U_fbz, :, n, ik), Mkb * view(U_fbz, :, n, ikpb))
                acc += (kst.bweights[ib]^2) * abs2(t_nn)^2
            end
        end
        return acc / size(U_fbz, 3)
    end

    tr_solve(sm, obj = MarzariVanderbilt(), lay = SchurLayout(sm); g_tol = 1.0e-13) =
        solve(Wannier.Problem(sm, obj, lay), ManoptTrustRegions(; g_tol, max_iter = 80, precondition = :laplacian, check_saddle = false, min_overlap = 0.0)).solution

    # 1. Exact rrule adjoint identities for `reconstruct_gauges` and `Wannier.reconstruct_overlaps`
    km0 = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    basis_km = Wannier.AnalyticModels.km_basis_symmetry(km0, Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
    tgt_km = Wannier.AnalyticModels.km_target(km0, basis_km, :B)
    ref_km, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:2, Wannier.uniform_kpoints([4, 4, 1]))
    sm0_km = SymmetricModel(TightBindingModel(km0), basis_km, [4, 4, 1]; bands = 1:2, reference_states = ref_km, tgt_km...)
    sc_km = sm0_km.constraint

    rng = Random.Xoshiro(2026)
    dU_i = randn(rng, ComplexF64, size(sm0_km.gauges))
    U_f_bar = randn(rng, ComplexF64, n_bands(sm0_km), n_wannier(sm0_km), Wannier.n_kpoints_fbz(sc_km))
    _, pb_rg = ChainRulesCore.rrule(reconstruct_gauges, sm0_km.gauges, sc_km)
    _, U_i_bar, _ = pb_rg(U_f_bar)
    @test isapprox(real(dot(U_f_bar, reconstruct_gauges(dU_i, sc_km))), real(dot(U_i_bar, dU_i)); rtol = 1.0e-13)

    dM_i = randn(rng, ComplexF64, size(sm0_km.overlaps))
    M_f_bar = randn(rng, ComplexF64, n_bands(sm0_km), n_bands(sm0_km), length(sc_km.neighbor_stars.kstencil.bweights), Wannier.n_kpoints_fbz(sc_km))
    _, pb_ro = ChainRulesCore.rrule(Wannier.reconstruct_overlaps, sm0_km.overlaps, sc_km)
    _, M_i_bar, _ = pb_ro(M_f_bar)
    @test isapprox(real(dot(M_f_bar, Wannier.reconstruct_overlaps(dM_i, sc_km))), real(dot(M_i_bar, dM_i)); rtol = 1.0e-13)

    # 2. Unconstrained Model at Palais saddle throws GaugeSensitivityError(:saddle_point), whereas covariant SymmetricModel succeeds!
    build_m_km(λ_v) = Wannier.Model(TightBindingModel(KaneMele(; sublattice_potential = λ_v)), [4, 4, 1]; bands = 1:2, projections = 3:4, reference_states = ref_km)
    build_sm_km(λ_v; so = 0.06) = SymmetricModel(TightBindingModel(KaneMele(; spin_orbit = so, sublattice_potential = λ_v)), basis_km, [4, 4, 1]; bands = 1:2, reference_states = ref_km, tgt_km...)

    err_unc = try
        localize(build_m_km(dual1(0.5)); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        nothing
    catch ex
        ex
    end
    @test err_unc isa GaugeSensitivityError && err_unc.reason === :saddle_point

    tight = (; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, max_iter = 1500)
    ift_kw = (; tight..., ift_rtol = 1.0e-13)
    targets_km = [real_lattice(sm0_km) * c for c in sc_km.wannier_symmetry.centers]
    objs_ift = (
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(; centering = :actual),
        ConstrainedCenters(MarzariVanderbilt(), targets_km, 2.0),
    )
    sm_d = build_sm_km(dual1(0.5))
    dM_ibz = cpart(sm_d.overlaps)
    dsm = ChainRulesCore.Tangent{typeof(sm0_km)}(; overlaps = dM_ibz)
    for obj in objs_ift
        lay = obj isa Quartic ? SymmetricXYLayout() : SchurLayout(sm0_km)
        dU_fd = fd4(λ -> tr_solve(build_sm_km(λ), obj, lay), 0.5)
        for prec in (false, true)
            Ud = localize(sm_d, obj, lay; ift_kw..., ift_precondition = prec)
            dU_ad = cpart(Ud)
            @test relerr(dU_ad, dU_fd) < 1.0e-9

            # frule agreement with ForwardDiff.Dual
            U_f, dU_f = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dsm, ChainRulesCore.NoTangent()), localize, sm0_km, obj; ift_kw..., ift_precondition = prec)
            @test relerr(dU_f, dU_ad) < 1.0e-12

            # rrule exact VJP vs JVP inner-product identity
            U_ibz_bar = randn(Random.Xoshiro(31), ComplexF64, size(U_f))
            _, pb = ChainRulesCore.rrule(localize, sm0_km, obj, lay; ift_kw..., ift_precondition = prec)
            _, sm_bar_th, _, _ = pb(U_ibz_bar)
            sm_bar = ChainRulesCore.unthunk(sm_bar_th)
            @test isapprox(real(dot(U_ibz_bar, dU_f)), real(dot(sm_bar.overlaps, dM_ibz)); rtol = 1.0e-11, atol = 1.0e-13)
        end
    end

    # Multi-partial Dual{2} simultaneous differentiation wrt (sublattice_potential, spin_orbit)
    λ_d2 = D2(0.5, ForwardDiff.Partials((1.0, 0.0)))
    so_d2 = D2(0.06, ForwardDiff.Partials((0.0, 1.0)))
    U_d2 = localize(build_sm_km(λ_d2; so = so_d2); ift_kw..., ift_precondition = true)
    @test relerr(cpart(U_d2, 1), fd4(λ -> tr_solve(build_sm_km(λ; so = 0.06)), 0.5)) < 1.0e-9
    @test relerr(cpart(U_d2, 2), fd4(s -> tr_solve(build_sm_km(0.5; so = s)), 0.06)) < 1.0e-9

    # 3. QSH topological phase (KaneMele λ_v = 0.1, target = :A) + entangled 4 -> 2 with frozen Γ doublet
    tgt_qsh = Wannier.AnalyticModels.km_target(KaneMele(; sublattice_potential = 0.1), basis_km, :A)
    ref_qsh, _ = Wannier._tb_bloch_states(TightBindingModel(KaneMele(; sublattice_potential = 0.1)), 1:2, Wannier.uniform_kpoints([4, 4, 1]))
    build_qsh(λ_v) = SymmetricModel(TightBindingModel(KaneMele(; sublattice_potential = λ_v)), basis_km, [4, 4, 1]; bands = 1:2, reference_states = ref_qsh, tgt_qsh...)
    sm_qsh0 = build_qsh(0.1)
    U_qsh0 = tr_solve(sm_qsh0)
    U_qsh_d = localize(SymmetricModel(build_qsh(dual1(0.1)); gauges = Complex{D1}.(U_qsh0)); ift_kw..., ift_precondition = true)
    @test relerr(cpart(U_qsh_d), fd4(λ -> tr_solve(build_qsh(λ)), 0.1, 1.0e-3)) < 1.0e-9

    # Entangled 4 -> 2 KaneMele SAWF with frozen Γ doublet (iki = 1 frozen, iki > 1 unfrozen)
    ref_ent, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:4, Wannier.uniform_kpoints([4, 4, 1]))
    sm_ent_raw = SymmetricModel(TightBindingModel(km0), basis_km, [4, 4, 1]; bands = 1:4, reference_states = ref_ent, tgt_km...)
    sm_ent_raw.frozen_states .= false
    sm_ent_raw.frozen_states[1:2, 1] .= true
    U_ent_init = Wannier._initial_U_ibz(sm_ent_raw)
    sc_ent = sm_ent_raw.constraint
    kn_ent = Wannier.Model(sm_ent_raw).kneighbors
    E_ent = sm_ent_raw.eigenvalues
    M_ent0 = sm_ent_raw.overlaps
    function build_ent(θ)
        T = typeof(float(θ))
        CT = Complex{T}
        M_θ = similar(M_ent0, CT)
        for iki in axes(M_ent0, 4), ib in axes(M_ent0, 3)
            ikf = sc_ent.kpoint_stars.ibz2fbz[iki]
            iki_pb = sc_ent.kpoint_stars.fbz2ibz[kn_ent.kpb_k[ib, ikf]][1]
            for b2 in axes(M_ent0, 2), b1 in axes(M_ent0, 1)
                Δe = (E_ent[b1, iki] - E_ent[b2, iki_pb]) / 4.0
                M_θ[b1, b2, ib, iki] = CT(M_ent0[b1, b2, ib, iki]) * exp(-θ * Δe^2)
            end
        end
        cT = Crystal{T}(Mat3{T}(sm_ent_raw.crystal.lattice), [Vec3{T}(p) for p in sm_ent_raw.crystal.atom_positions], sm_ent_raw.crystal.atom_numbers, sm_ent_raw.crystal.atom_labels)
        ks0 = sc_ent.neighbor_stars.kstencil
        ksT = Wannier.KSpaceStencil{T}(Mat3{T}(ks0.recip_lattice), ks0.kgrid, [Vec3{T}(b) for b in ks0.bvectors], T.(ks0.bweights))
        scT = T === Float64 ? sc_ent : Wannier._convert_constraint(T, sc_ent, ksT)
        return SymmetricModel(cT, scT, M_θ, CT.(U_ent_init), T.(E_ent), copy(sm_ent_raw.frozen_states), copy(sm_ent_raw.included_states))
    end
    sm_ent0 = build_ent(0.1)
    U_ent0 = tr_solve(sm_ent0)
    sm_ent_d = build_ent(dual1(0.1))
    U_ent_d = localize(SymmetricModel(sm_ent_d; gauges = Complex{D1}.(U_ent0)); ift_kw..., ift_precondition = true)
    @test norm(cpart(U_ent_d)) > 1.0e-2
    dQ_ent_ad = ForwardDiff.partials(gauge_obs(sm_ent_d, U_ent_d), 1)
    dQ_ent_fd = fd4(θ -> (sm_t = build_ent(θ); gauge_obs(sm_t, tr_solve(sm_t))), 0.1, 5.0e-3)
    # Q ≈ 520 vs |dQ| ≈ 0.038 gives a 1-ULP FD4 cancellation floor of ~2e-9
    @test abs(dQ_ent_ad - dQ_ent_fd) / max(abs(dQ_ent_fd), 1.0e-12) < 1.0e-8

    # Reverse-mode rrule on entangled 4 -> 2 SAWF vs FD4 (plus explicit-only dU = 0 sentinel)
    dQ_ent_exp = ForwardDiff.partials(gauge_obs(sm_ent_d, Complex{D1}.(U_ent0)), 1)
    @test abs(dQ_ent_exp - dQ_ent_fd) > 5.0e-4
    U_bar_ent = zeros(ComplexF64, size(U_ent0))
    for idx in eachindex(U_ent0)
        Ur = Complex{D1}.(U_ent0); Ur[idx] = Complex(dual1(real(U_ent0[idx])), D1(imag(U_ent0[idx])))
        Ui = Complex{D1}.(U_ent0); Ui[idx] = Complex(D1(real(U_ent0[idx])), dual1(imag(U_ent0[idx])))
        U_bar_ent[idx] = Complex(ForwardDiff.partials(gauge_obs(sm_ent0, Ur), 1), ForwardDiff.partials(gauge_obs(sm_ent0, Ui), 1))
    end
    _, pb_ent = ChainRulesCore.rrule(localize, SymmetricModel(sm_ent0; gauges = copy(U_ent0)), MarzariVanderbilt(); ift_kw..., ift_precondition = true)
    _, sm_ent_bar_th, _ = pb_ent(U_bar_ent)
    dQ_ent_rr = dQ_ent_exp + real(dot(ChainRulesCore.unthunk(sm_ent_bar_th).overlaps, cpart(sm_ent_d.overlaps)))
    @test abs(dQ_ent_rr - dQ_ent_fd) / max(abs(dQ_ent_fd), 1.0e-12) < 1.0e-8
    @test abs(dQ_ent_rr - dQ_ent_ad) / max(abs(dQ_ent_ad), 1.0e-12) < 1.0e-9

    # 4. `ift_on_failure` (:error, :warn, :nan) on a covariant saddle (`λ_min_sym < 0` on Frechet)
    U_cov_sad = copy(localize(sm0_km, Frechet(); tight...))
    U_cov_sad[:, :, end] .*= -1.0
    sm_sad_d = SymmetricModel(build_sm_km(dual1(0.5)); gauges = Complex{D1}.(U_cov_sad))
    @test_throws GaugeSensitivityError localize(sm_sad_d, Frechet(); max_iter = 0, ift_stationarity_tol = Inf, ift_on_failure = :error, show_every = 0)
    U_nan = Logging.with_logger(Logging.NullLogger()) do
        localize(sm_sad_d, Frechet(); max_iter = 0, ift_stationarity_tol = Inf, ift_on_failure = :nan, show_every = 0)
    end
    @test all(z -> isnan(ForwardDiff.partials(real(z), 1)), U_nan)
end
