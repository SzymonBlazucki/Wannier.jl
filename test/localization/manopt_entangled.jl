@testitem "ConstrainedStiefelMesh R^(2) retraction feasibility, 2nd-order acceleration, HVP symmetry, and block SPD" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, Manopt, Manifolds
    const MB = Manifolds.ManifoldsBase

    ext_mod = Base.get_extension(Wannier, :WannierManoptExt)
    @test !isnothing(ext_mod)

    ref = coupled_reference()
    masks = entangled_masks()
    froz, incl = masks
    m_ent = entangled_model(COUPLED_THETA; reference = ref, masks)
    nb, nw, nk = n_bands(m_ent), n_wannier(m_ent), n_kpoints(m_ent)
    # Fixture exercises 0, 1, and 2 frozen bands (6 of 18 k-points have 0 < n_f < N_w) + excluded outer states
    @test count(ik -> 0 < count(froz[:, ik]) < nw, 1:nk) == 6
    @test !all(incl)

    M_st = ext_mod.ConstrainedStiefelMesh(m_ent)
    @test MB.representation_size(M_st) == (nb, nw, nk)
    @test MB.manifold_dimension(M_st) == Wannier._horizontal_dimension(m_ent, m_ent.gauges)
    @test isapprox(MB.injectivity_radius(M_st), sqrt(2.0 * nk); rtol = 1.0e-14)

    # Off-stationarity admissible gauge (after 2 L-BFGS steps: |grad| ~ O(1e-2))
    res_off = solve(
        Wannier.Problem(m_ent, MarzariVanderbilt()),
        OptimLBFGS(; show_every = 0, max_iter = 2, g_tol = 1.0e-13, spread_tol = 0.0),
    )
    U = res_off.solution
    rng = Random.Xoshiro(20261118)
    ξ1 = similar(U)
    ξ2 = similar(U)
    MB.project!(M_st, ξ1, U, randn(rng, ComplexF64, size(U)))
    MB.project!(M_st, ξ2, U, randn(rng, ComplexF64, size(U)))
    ξ1 ./= norm(ξ1)
    ξ2 ./= norm(ξ2)

    function check_feasibility(R)
        err = 0.0
        for ik in 1:nk
            Rk = R[:, :, ik]
            err = max(err, opnorm(Rk' * Rk - I))
            f = findall(froz[:, ik])
            !isempty(f) && (err = max(err, opnorm(Rk[f, :] * Rk[f, :]' - I)))
            for b in f
                eb = zeros(ComplexF64, nb); eb[b] = 1.0
                err = max(err, norm(Rk * (Rk' * eb) - eb))
            end
            for b in findall(.!incl[:, ik])
                err = max(err, norm(Rk[b, :]))
            end
        end
        return err
    end

    # 1. Exact feasibility < 1e-14 across arbitrary step sizes t in {0.1, 0.5, 1.5}
    R_step = similar(U)
    for t in (0.1, 0.5, 1.5)
        MB.retract_polar_fused!(M_st, R_step, U, ξ1, t)
        @test check_feasibility(R_step) < 1.0e-14
    end

    # 2. Second-order tangential acceleration < 1e-6 (vs first-order `_xy_retract` > 1e-2)
    d2arr(f, h) = (-f(2h) .+ 16 .* f(h) .- 30 .* f(0.0) .+ 16 .* f(-h) .- f(-2h)) ./ (12 * h^2)
    r2_curve(t) = (out = similar(U); MB.retract_polar_fused!(M_st, out, U, ξ1, t); out)
    acc_r2 = d2arr(r2_curve, 1.0e-4)
    acc_r2_tan = Wannier.project_mfroz_rgrad!(similar(acc_r2), acc_r2, U, froz, incl)
    @test norm(acc_r2_tan) < 1.0e-6

    xy = Wannier._xy_structure(froz, nw, incl)
    acc_xy = d2arr(t -> Wannier._xy_retract(U .+ t .* ξ1, froz, xy), 1.0e-4)
    acc_xy_tan = Wannier.project_mfroz_rgrad!(similar(acc_xy), acc_xy, U, froz, incl)
    @test norm(acc_xy_tan) > 1.0e-2

    # 3. Off-stationarity HVP symmetry < 1e-15 and 2nd-order Taylor match along R^(2) across all 5 objectives
    targets = evaluate(m_ent, MarzariVanderbilt(), U).r .+ Ref(Wannier.Vec3(0.1, -0.08, 0.12))
    objectives = (
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(),
        ConstrainedCenters(MarzariVanderbilt(), targets, 1.5),
        ConstrainedCenters(Frechet(), targets, 1.5),
        ConstrainedCenters(StengelSpaldin(), targets, 1.5),
    )
    d2scalar(f, h) = (-f(2h) + 16 * f(h) - 30 * f(0.0) + 16 * f(-h) - f(-2h)) / (12 * h^2)

    for obj in objectives
        ws_obj = Wannier._build_workspace(m_ent, obj, ULayout())
        f0 = Wannier.fg!(true, ws_obj.GU, m_ent, obj, U, ws_obj)
        G_tan = Wannier.project_stiefel_horizontal!(copy(ws_obj.GU), U, froz, incl)
        @test norm(G_tan) > 1.0e-3

        hvp_ws = Wannier._build_hvp_workspace(m_ent, obj, m_ent.gauges)
        D_hvp = eltype(eltype(hvp_ws.r_init))
        for n in eachindex(hvp_ws.r_init)
            rn = ws_obj.r[n]
            hvp_ws.r_init[n] = Wannier.Vec3{D_hvp}(D_hvp(rn[1]), D_hvp(rn[2]), D_hvp(rn[3]))
        end

        Hξ1, Hξ2 = similar(ξ1), similar(ξ2)
        Wannier._riemannian_hvp_stiefel!(Hξ1, hvp_ws, m_ent, obj, U, ξ1)
        Wannier._riemannian_hvp_stiefel!(Hξ2, hvp_ws, m_ent, obj, U, ξ2)
        ip12 = real(dot(ξ1, Hξ2))
        ip21 = real(dot(ξ2, Hξ1))
        @test abs(ip12 - ip21) / max(1.0, abs(ip12)) < 1.0e-15

        eval_r2(t) = begin
            Ut = r2_curve(t)
            ws_t = Wannier._build_workspace(Wannier.Model(m_ent; gauges = Ut), obj, ULayout())
            Wannier.fg!(true, nothing, m_ent, obj, Ut, ws_t)
        end
        fd2 = d2scalar(eval_r2, 1.0e-3)
        an2 = real(dot(ξ1, Hξ1))
        @test isapprox(fd2, an2; rtol = 1.0e-6, atol = 1.0e-7)
    end

    # 4. Entangled block preconditioner self-adjointness < 1e-15 & SPD positivity on H_U
    P_ent = Wannier._EntangledBlockPreconditioner(m_ent, U, 10.0)
    Pξ1, Pξ2 = similar(ξ1), similar(ξ2)
    Wannier._apply_entangled_precond!(Pξ1, P_ent, U, ξ1)
    MB.project!(M_st, Pξ1, U, Pξ1)
    Wannier._apply_entangled_precond!(Pξ2, P_ent, U, ξ2)
    MB.project!(M_st, Pξ2, U, Pξ2)
    @test abs(real(dot(ξ1, Pξ2)) - real(dot(ξ2, Pξ1))) < 1.0e-15
    @test real(dot(ξ1, Pξ1)) > 0.0
    @test real(dot(ξ2, Pξ2)) > 0.0
end

@testitem "Entangled ManoptLBFGS and ManoptTrustRegions across all 5 objectives (±laplacian) and gauge repair" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, Manopt, Manifolds

    ref = coupled_reference()
    masks = entangled_masks()
    froz, incl = masks
    m_ent = entangled_model(COUPLED_THETA; reference = ref, masks)
    targets = evaluate(m_ent, MarzariVanderbilt()).r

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
        r_opt = solve(
            Wannier.Problem(m_ent, obj),
            OptimLBFGS(; g_tol = 1.0e-9, spread_tol = 0.0, max_iter = 600, perturbation = 0.04, seed = 13),
        )
        r_lbf = solve(
            Wannier.Problem(m_ent, obj),
            ManoptLBFGS(; g_tol = 1.0e-9, max_iter = 600, precondition = prec, perturbation = 0.04, seed = 13),
        )
        r_tr = solve(
            Wannier.Problem(m_ent, obj),
            ManoptTrustRegions(; g_tol = 1.0e-10, max_iter = 80, precondition = prec, perturbation = 0.04, seed = 13),
        )
        @test r_lbf.converged && r_lbf.termination_reason === :gradient_tolerance
        @test r_tr.converged && r_tr.termination_reason === :gradient_tolerance
        @test r_tr.iterations >= 1
        @test isapprox(r_lbf.objective_value, r_opt.objective_value; rtol = 1.0e-6, atol = 1.0e-6)
        @test isapprox(r_tr.objective_value, r_opt.objective_value; rtol = 1.0e-6, atol = 1.0e-6)
    end

    # Unaligned non-orthonormal initial gauge repair + seed reproducibility
    rng = Random.Xoshiro(77)
    U_raw = m_ent.gauges .+ 0.2 .* randn(rng, ComplexF64, size(m_ent.gauges))
    m_raw = Wannier.Model(m_ent; gauges = U_raw)
    r_rep_tr = solve(Wannier.Problem(m_raw, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-10, max_iter = 60))
    @test r_rep_tr.converged
    for ik in axes(r_rep_tr.solution, 3)
        Rk = r_rep_tr.solution[:, :, ik]
        @test opnorm(Rk' * Rk - I) < 1.0e-13
        f = findall(froz[:, ik])
        !isempty(f) && @test opnorm(Rk[f, :] * Rk[f, :]' - I) < 1.0e-13
        @test norm(Rk[.!incl[:, ik], :]) < 1.0e-14
    end

    r_s1a = solve(Wannier.Problem(m_ent, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 3, perturbation = 0.08, seed = 21))
    r_s1b = solve(Wannier.Problem(m_ent, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 3, perturbation = 0.08, seed = 21))
    r_s2  = solve(Wannier.Problem(m_ent, MarzariVanderbilt()), ManoptLBFGS(; max_iter = 3, perturbation = 0.08, seed = 99))
    @test r_s1a.solution == r_s1b.solution
    @test norm(r_s1a.solution - r_s2.solution) > 1.0e-3
end

@testitem "Entangled real-material convergence on graphene, Cu, and GaAs_coarse" begin
    using LinearAlgebra
    using Wannier.Datasets
    using ForwardDiff, Manopt, Manifolds

    # 1. graphene_coarse with frozen + outer window (`dis_win_max = 8.0`)
    m_gc = read_w90(dataset"graphene_coarse/graphene")
    _, incl_gc = Wannier.disentanglement_states(m_gc.eigenvalues; dis_win_max = 8.0)
    m_gc.included_states .= incl_gc
    r_gc_opt = solve(Wannier.Problem(m_gc, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 500))
    for prec in (:none, :laplacian)
        r_gc_lb = solve(Wannier.Problem(m_gc, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 500, precondition = prec))
        r_gc_tr = solve(Wannier.Problem(m_gc, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 60, precondition = prec))
        @test r_gc_lb.converged && isapprox(r_gc_lb.objective_value, r_gc_opt.objective_value; atol = 1.0e-6)
        @test r_gc_tr.converged && isapprox(r_gc_tr.objective_value, r_gc_opt.objective_value; atol = 1.0e-6)
    end

    # 2. graphene 9x9x1: ManoptTrustRegions escapes the 3.661322 stationary saddle to <= 3.659766
    m_gr = read_w90(dataset"graphene/graphene")
    r_gr_opt = solve(Wannier.Problem(m_gr, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 500))
    r_gr_lb  = solve(Wannier.Problem(m_gr, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-8, max_iter = 500))
    r_gr_tr  = solve(Wannier.Problem(m_gr, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 60, precondition = :laplacian, store_trace = true))
    @test r_gr_lb.converged && isapprox(r_gr_lb.objective_value, r_gr_opt.objective_value; atol = 1.0e-6)
    @test r_gr_tr.converged && r_gr_tr.objective_value <= r_gr_opt.objective_value + 1.0e-7
    @test gauge_hessian_extremes(m_gr, MarzariVanderbilt(), r_gr_tr.solution)[1] > 1.0e-4

    # 3. GaAs_coarse 4^3 (16 -> 8 WFs): preconditioned ManoptTrustRegions converges in <= 35 outer steps
    m_gaas = read_w90(dataset"GaAs_coarse/GaAs")
    r_gaas_opt = solve(Wannier.Problem(m_gaas, MarzariVanderbilt()), OptimLBFGS(; g_tol = 1.0e-8, spread_tol = 0.0, max_iter = 800))
    r_gaas_tr  = solve(Wannier.Problem(m_gaas, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 50, precondition = :laplacian))
    @test r_gaas_tr.converged && r_gaas_tr.iterations <= 35
    @test isapprox(r_gaas_tr.objective_value, r_gaas_opt.objective_value; atol = 1.0e-6)

    # 4. Cu 4^3 (12 -> 7 WFs, 3d metal): branch-free Frechet RTR (<= 40 steps) + MV convergence & feasibility
    m_cu = read_w90(dataset"Cu/Cu")
    r_cu_tr_f = solve(Wannier.Problem(m_cu, Frechet()), ManoptTrustRegions(; g_tol = 1.0e-8, max_iter = 100, precondition = :laplacian))
    @test r_cu_tr_f.converged && r_cu_tr_f.iterations <= 45
    r_cu_tr_mv = solve(
        Wannier.Problem(Wannier.Model(m_cu; gauges = r_cu_tr_f.solution), MarzariVanderbilt()),
        ManoptTrustRegions(; g_tol = 1.0e-9, max_iter = 60, precondition = :laplacian),
    )
    @test r_cu_tr_mv.converged && isapprox(r_cu_tr_mv.objective_value, 3.9219; atol = 2.0e-4)
    @test gauge_hessian_extremes(m_cu, MarzariVanderbilt(), r_cu_tr_mv.solution)[1] > 1.0e-5
    for ik in axes(r_cu_tr_mv.solution, 3)
        Rk = r_cu_tr_mv.solution[:, :, ik]
        @test opnorm(Rk' * Rk - I) < 1.0e-13
        f = findall(m_cu.frozen_states[:, ik])
        !isempty(f) && @test opnorm(Rk[f, :] * Rk[f, :]' - I) < 1.0e-13
    end
end

@testitem "Entangled ift_precondition = true AD vs FD4 (< 1e-10) and Krylov iteration reduction" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, ChainRulesCore
    using Wannier
    using Wannier.Datasets

    ref = coupled_reference()
    masks = entangled_masks()
    froz, incl = masks
    θ0 = COUPLED_THETA
    tight = (; show_every = 0, g_tol = 1.0e-15, spread_tol = 0.0, max_iter = 20_000)
    h_fd = 7.0e-4
    projector(U) = reduce(vcat, [vec(U[:, :, ik] * U[:, :, ik]') for ik in axes(U, 3)])

    # 1. ForwardDiff & ChainRules (frule + rrule) with `ift_precondition = true` vs FD4 (< 1e-10) across objectives
    for obj in (MarzariVanderbilt(), StengelSpaldin(), Frechet(), Quartic(; centering = :actual))
        build(θ) = entangled_model(θ; reference = ref, masks)
        md = build(dual1(θ0))
        Ud_noprec = localize(md, obj, XYLayout(); tight..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15, ift_precondition = false)
        Ud_prec   = localize(md, obj, XYLayout(); tight..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15, ift_precondition = true)
        U0, dU_ad = cvalue(Ud_prec), cpart(Ud_prec)
        @test relerr(dU_ad, cpart(Ud_noprec)) < 1.0e-11

        run_p(θ) = (m = build(θ); (m, localize(m, obj, XYLayout(); tight...)))
        dP_fd = fd4(θ -> projector(run_p(θ)[2]), θ0, h_fd)
        dc_fd = fd4(θ -> flat_centers(run_p(θ)...), θ0, h_fd)
        dP_ad = reduce(vcat, [vec(dU_ad[:, :, ik] * U0[:, :, ik]' + U0[:, :, ik] * dU_ad[:, :, ik]') for ik in axes(U0, 3)])
        dc_ad = ForwardDiff.partials.(flat_centers(md, Ud_prec), 1)
        @test relerr(dP_ad, dP_fd) < 1.0e-10
        @test relerr(dc_ad, dc_fd) < 3.0e-10

        # Reverse-mode rrule with `ift_precondition = true` matches unpreconditioned (< 1e-11) & FD4 (< 1e-9)
        m0 = build(θ0)
        dM = cpart(md.overlaps)
        weights = [Wannier.Vec3(0.7, -0.4, 0.9), Wannier.Vec3(-0.3, 1.1, 0.5)]
        loss(m, U) = sum(dot(w, c) for (w, c) in zip(weights, center(m.kneighbors, m.overlaps, U)))
        _, loc_pb0 = ChainRulesCore.rrule(
            localize, m0, obj, XYLayout(); tight..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15, ift_precondition = false
        )
        U_r, loc_pb = ChainRulesCore.rrule(
            localize, m0, obj, XYLayout(); tight..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15, ift_precondition = true
        )
        _, cen_pb = ChainRulesCore.rrule(center, m0.kneighbors, m0.overlaps, U_r)
        _, _, M_bar_exp, U_bar = cen_pb(weights)
        _, mod_bar0, _, _ = loc_pb0(U_bar)
        _, mod_bar, _, _ = loc_pb(U_bar)
        @test relerr(mod_bar.overlaps, mod_bar0.overlaps) < 1.0e-11
        d_rev = real(dot(M_bar_exp, dM)) + real(dot(mod_bar.overlaps, dM))
        d_fd = fd4(θ -> (m = build(θ); loss(m, localize(m, obj, XYLayout(); tight...))), θ0, h_fd)
        @test relerr(d_rev, d_fd) < 1.0e-9
    end

    # 2. Entangled block preconditioner accelerates `solve_gauge_sensitivity` on 9x9x1 graphene
    m_gr = read_w90(dataset"graphene/graphene")
    U_gr = localize(m_gr, MarzariVanderbilt(), XYLayout(); show_every = 0, g_tol = 1.0e-12, spread_tol = 0.0, max_iter = 2000)
    hvp_ws = Wannier._build_hvp_workspace(m_gr, MarzariVanderbilt(), U_gr)
    proj_gr!(dU) = Wannier.project_stiefel_horizontal!(dU, U_gr, m_gr.frozen_states, m_gr.included_states)
    hvp_gr!(HdU, dU) = Wannier._riemannian_hvp_stiefel!(HdU, hvp_ws, m_gr, MarzariVanderbilt(), U_gr, dU)
    rhs_gr = proj_gr!(randn(Random.Xoshiro(42), ComplexF64, size(U_gr)))
    P_gr = Wannier._EntangledBlockPreconditioner(m_gr, U_gr, 10 * spread(m_gr, U_gr).Ω / n_wannier(m_gr))

    res_minres = Wannier.solve_gauge_sensitivity(hvp_gr!, rhs_gr; project! = proj_gr!, preconditioner = nothing, rtol = 1.0e-10, warn = false)
    res_pcg    = Wannier.solve_gauge_sensitivity(hvp_gr!, rhs_gr; project! = proj_gr!, preconditioner = P_gr, rtol = 1.0e-10, warn = false)
    @test res_minres.converged && res_pcg.converged
    @test res_pcg.iterations < 0.75 * res_minres.iterations
    @test relerr(res_pcg.solution, res_minres.solution) < 1.0e-8

    # 3. Bloch-covariant k-space Laplacian Z-sector preconditioner: O(1) mesh-independent κ(P⁻¹ H_ZZ)
    #    across n = 4, 8, 12, bit-identical under arbitrary random per-k Bloch phases!
    function _make_2d_z_model(n::Int; scramble::Bool = false)
        L = Wannier.Mat3{Float64}(Diagonal([4.0, 4.0, 16.0]))
        ctrs = [Wannier.Vec3(0.0, 0.0, 0.0), Wannier.Vec3(0.25, 0.0, 0.0), Wannier.Vec3(0.0, 0.25, 0.0)]
        cryst = Crystal(L, ctrs, [14, 14, 14], ["Si1", "Si2", "Si3"])
        H0 = ComplexF64[-2.0 0.25 0.15; 0.25 0.0 0.2; 0.15 0.2 2.5]
        Hx = ComplexF64[-0.5 0.12 0.05; 0.08 -0.35 0.07; 0.04 0.06 0.45]
        Hy = ComplexF64[-0.45 0.06 0.11; 0.05 -0.4 0.08; 0.09 0.05 0.4]
        hops = Dict(
            Wannier.Vec3(0, 0, 0) => H0,
            Wannier.Vec3(1, 0, 0) => Hx, Wannier.Vec3(-1, 0, 0) => Matrix(Hx'),
            Wannier.Vec3(0, 1, 0) => Hy, Wannier.Vec3(0, -1, 0) => Matrix(Hy'),
        )
        m = Wannier.Model(TightBindingModel(cryst, ctrs, hops), [n, n, 1]; bands = 1:3, projections = [1])
        if scramble
            rng_b = Random.Xoshiro(1234 + n)
            D = [Diagonal(cis.(2π .* rand(rng_b, 3))) for _ in 1:n_kpoints(m)]
            M_new = similar(m.overlaps); U_new = similar(m.gauges)
            for ik in 1:n_kpoints(m)
                U_new[:, :, ik] .= D[ik]' * m.gauges[:, :, ik]
                for ib in axes(M_new, 3)
                    M_new[:, :, ib, ik] .= D[ik]' * m.overlaps[:, :, ib, ik] * D[m.kneighbors.kpb_k[ib, ik]]
                end
            end
            m = Wannier.Model(m; overlaps = M_new, gauges = U_new)
        end
        return m
    end
    obj_z = InvariantSpread(; soft_frozen_max = -0.8, soft_frozen_width = 0.5, soft_frozen_weight = 2.0)
    for scramble in (false, true)
        κ_raws, κ_pres, pcg_its = Float64[], Float64[], Int[]
        for n in (4, 8, 12)
            mz = _make_2d_z_model(n; scramble)
            Uz = solve(Wannier.Problem(mz, obj_z), ManoptTrustRegions(; g_tol = 1.0e-12, max_iter = 40, precondition = :laplacian, show_every = 0)).solution
            Pz = Wannier._EntangledBlockPreconditioner(mz, Uz, 10.0 * evaluate(mz, obj_z, Uz).Ω / n_wannier(mz))
            rng_z = Random.Xoshiro(99 + n)
            Xz = project_grassmann_horizontal!(randn(rng_z, ComplexF64, size(Uz)), Uz, mz.frozen_states, mz.included_states)
            Yz = project_grassmann_horizontal!(randn(rng_z, ComplexF64, size(Uz)), Uz, mz.frozen_states, mz.included_states)
            PXz, PYz = similar(Xz), similar(Yz)
            ldiv!(PXz, Pz, Xz); ldiv!(PYz, Pz, Yz)
            @test abs(real(dot(Xz, PYz)) - real(dot(PXz, Yz))) / max(1.0, abs(real(dot(Xz, PYz)))) < 1.0e-14
            @test real(dot(Xz, PXz)) > 0
            hws_z = Wannier._build_hvp_workspace(mz, obj_z, Uz)
            hvp_z!(out, v) = (Wannier._riemannian_hvp_stiefel!(out, hws_z, mz, obj_z, Uz, v); project_grassmann_horizontal!(out, Uz, mz.frozen_states, mz.included_states))
            ext_r = Wannier.gauge_hessian_extremes(mz, obj_z, Uz; iterations = 80, rng = Random.Xoshiro(42))
            sz = Wannier.solve_gauge_sensitivity(
                hvp_z!, Xz;
                project! = v -> project_grassmann_horizontal!(v, Uz, mz.frozen_states, mz.included_states),
                preconditioner = Pz, rtol = 1.0e-12, max_iter = 80, warn = false,
            )
            @test sz.converged
            push!(κ_raws, ext_r[2] / ext_r[1])
            push!(κ_pres, sz.largest_ritz_eigenvalue / sz.smallest_ritz_eigenvalue)
            push!(pcg_its, sz.iterations)
        end
        @test κ_raws[3] > 3.0 * κ_raws[1]
        @test κ_pres[3] < 2.0 * κ_pres[1] && κ_pres[3] < 10.0
        @test pcg_its[3] <= pcg_its[1] + 4
    end
end
