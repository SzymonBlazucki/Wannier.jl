@testitem "Shared-memory Threads and bounded Distributed multi-worker safety" begin
    using Distributed, Serialization, Logging, LinearAlgebra, Random, Wannier
    using ForwardDiff, ChainRulesCore, Manopt, Manifolds, Crystalline, Spglib
    using Wannier.Datasets, Wannier.AnalyticModels

    worker_expr = :(
        module _CP5ParallelSafetyWorker
            using Serialization, Logging, LinearAlgebra, Random
            using ForwardDiff, ChainRulesCore, Manopt, Manifolds, Crystalline, Spglib, Wannier

            function run_task(payload)
                idx, m_gr_base, A_gr_base, sm_km, tb_si = payload
                θ0, rng = 0.025 * idx, Random.Xoshiro(20260500 + idx)

                # 1. Isolated TightBindingModel(:operator) + analytical MV(:frechet) HVP, Frechet & native IBZ SymmetricModel RTR + IFT + strained stencil
                m_tb0 = Wannier.Model(tb_si, [2, 2, 2]; bands = 1:4, projections = 1:4, position = :operator)
                U_tb0 = stack(view(m_tb0.gauges, :, :, ik) * exp(0.08 .* (B = randn(rng, ComplexF64, 4, 4); B - B')) for ik in axes(m_tb0.gauges, 3))
                m_tb = Wannier.Model(m_tb0; gauges = U_tb0)
                ws_mv_tb = Wannier._build_hvp_workspace(m_tb, MarzariVanderbilt(; guiding_centers = :frechet), U_tb0)
                W_tb = Wannier.project_horizontal!(randn(rng, ComplexF64, size(U_tb0)))
                HW_tb = similar(W_tb)
                Wannier._riemannian_hvp_isolated!(HW_tb, ws_mv_tb, m_tb, MarzariVanderbilt(; guiding_centers = :frechet), U_tb0, W_tb)
                tr_alg = ManoptTrustRegions(; g_tol = 1.0e-12, max_iter = 35, sub_max_iter = 16, precondition = :laplacian, check_saddle = true, show_every = 0)
                r_mv, r_fr, r_sm = Logging.with_logger(Logging.NullLogger()) do
                    solve(Problem(m_tb, MarzariVanderbilt(; guiding_centers = :frechet)), tr_alg),
                    solve(Problem(m_tb, Frechet()), tr_alg),
                    solve(Problem(sm_km, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 35, precondition = :laplacian, check_saddle = true, show_every = 0))
                end
                D1_km = ForwardDiff.Dual{Nothing, Float64, 1}
                b_km = Wannier.AnalyticModels.km_basis_symmetry(Wannier.AnalyticModels.KaneMele(; sublattice_potential = 0.5), Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
                tgt_km = Wannier.AnalyticModels.km_target(Wannier.AnalyticModels.KaneMele(; sublattice_potential = 0.5), b_km, :B)
                sm_km_d = SymmetricModel(TightBindingModel(Wannier.AnalyticModels.KaneMele(; sublattice_potential = D1_km(0.5 + 0.02 * idx, ForwardDiff.Partials((1.0,))))), b_km, [4, 4, 1]; bands = 1:2, tgt_km...)
                U_km_d = Logging.with_logger(Logging.NullLogger()) do
                    localize(sm_km_d, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 40, precondition = :laplacian); ift_rtol = 1.0e-12, ift_precondition = true)
                end
                dΩ_km = ForwardDiff.partials(spread(sm_km_d, U_km_d).Ω, 1)
                L_fcc_d = (Wannier.Mat3{D1_km}(I) + D1_km(0.0, ForwardDiff.Partials((1.0,))) .* Wannier.Mat3{D1_km}([0 0 0; 0 0 0; 0 0 1])) * Wannier.Mat3{D1_km}(tb_si.crystal.lattice)
                ks_str = Wannier.kspace_stencil(Wannier.reciprocal_lattice(L_fcc_d), [2, 2, 2], Wannier.uniform_kpoints([2, 2, 2]); shell_continuation = :smooth)
                d_sm = diagnose_obstruction(sm_km)

                # 2. Entangled Grassmann InvariantSpread (soft Fermi) + project_onto_trial + IFT AD
                froz, incl = falses(size(m_gr_base.frozen_states)), copy(m_gr_base.included_states)
                obj_gr = InvariantSpread(; soft_frozen_max = 6.8, soft_frozen_width = 0.25, soft_frozen_weight = 3.0)

                function build_perturbed(θ)
                    T = typeof(float(θ)); CT = Complex{T}
                    M0, E0, kn0 = m_gr_base.overlaps, m_gr_base.eigenvalues, m_gr_base.kneighbors
                    Mθ = [CT(M0[b1, b2, ib, ik]) * exp(-θ * ((E0[b1, ik] - E0[b2, kn0.kpb_k[ib, ik]]) / 15.0)^2)
                        for b1 in axes(M0, 1), b2 in axes(M0, 2), ib in axes(M0, 3), ik in axes(M0, 4)]
                    Eθ = [T(E0[b, ik]) + θ * T(0.2 * sin(0.6 * b + 0.4 * ik)) for b in axes(E0, 1), ik in axes(E0, 2)]
                    Aθ = [CT(A_gr_base[b, j, ik]) * cis(θ * 0.05 * (b - j)) for b in axes(A_gr_base, 1), j in axes(A_gr_base, 2), ik in axes(A_gr_base, 3)]
                    cT = Crystal{T}(Wannier.Mat3{T}(m_gr_base.crystal.lattice), [Wannier.Vec3{T}(p) for p in m_gr_base.crystal.atom_positions], m_gr_base.crystal.atom_numbers, m_gr_base.crystal.atom_labels)
                    return Wannier.Model(cT, Wannier.KpointNeighbors{T}(kn0), Mθ, CT.(m_gr_base.gauges), Eθ, froz, incl), Aθ
                end

                m0, A0 = build_perturbed(θ0)
                U_star = Logging.with_logger(Logging.NullLogger()) do
                    solve(Problem(m0, obj_gr), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, sub_max_iter = 24, precondition = :laplacian, check_saddle = true, show_every = 0)).solution
                end
                U_can = project_onto_trial(U_star, A0)
                tb_can = TightBindingModel(m0, U_can; Rspace_scheme = WignerSeitz())
                d_gr = diagnose_obstruction(m0, U_star; projections = A0)
                rhs = project_grassmann_horizontal!(randn(Random.Xoshiro(900 + idx), ComplexF64, size(U_star)), U_star, froz, incl)
                sens = solve_gauge_sensitivity((HW, Z) -> Wannier._riemannian_hvp_stiefel!(HW, m0, obj_gr, U_star, Z), rhs;
                    project! = X -> project_grassmann_horizontal!(X, U_star, froz, incl), rtol = 1.0e-12, atol = 1.0e-14, warn = false)

                D1 = ForwardDiff.Dual{Nothing, Float64, 1}
                md, Ad = build_perturbed(D1(θ0, ForwardDiff.Partials((1.0,))))
                ift_kw = (; g_tol = 1.0e-13, max_iter = 500, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12, ift_atol = 1.0e-14, ift_precondition = true)
                Ud = Logging.with_logger(Logging.NullLogger()) do
                    localize(Wannier.Model(md; gauges = Complex{D1}.(U_star)), obj_gr; ift_kw...)
                end
                dUcan_fwd = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), project_onto_trial(Ud, Ad))
                dUcan_exp = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), project_onto_trial(Complex{D1}.(U_star), Ad))

                Ubar = randn(Random.Xoshiro(1900 + idx), ComplexF64, size(U_can))
                _, pb_p = ChainRulesCore.rrule(project_onto_trial, U_star, A0)
                _, U_bar_th, A_bar_th = pb_p(Ubar)
                _, pb_l = Logging.with_logger(Logging.NullLogger()) do
                    ChainRulesCore.rrule(localize, Wannier.Model(m0; gauges = copy(U_star)), obj_gr; ift_kw...)
                end
                _, m_bar_th, _ = pb_l(ChainRulesCore.unthunk(U_bar_th))
                m_bar = ChainRulesCore.unthunk(m_bar_th)
                dM = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), md.overlaps)
                dE = map(z -> ForwardDiff.partials(z, 1), md.eigenvalues)
                dA = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), Ad)
                ip_rev = real(dot(m_bar.overlaps, dM)) + (m_bar.eigenvalues isa ChainRulesCore.AbstractZero ? 0.0 : real(dot(m_bar.eigenvalues, dE))) + real(dot(ChainRulesCore.unthunk(A_bar_th), dA))

                # 3. CP7 coarse_bundle_tensors (primal + Daleckii-Krein Dual)
                cb_si = coarse_bundle_tensors(tb_si; kgrid = (4, 4, 4), frozen_max = 4.0 + 0.05 * idx)
                δ_cb = D1(0.0, ForwardDiff.Partials((1.0,)))
                Hc_d = Complex{D1}.(tb_si.operators.hamiltonian.coefficients) .* (one(D1) + 0.1 * δ_cb)
                Pc_d = Complex{D1}.(tb_si.operators.berry_connection.coefficients) .* (one(D1) - 0.07 * δ_cb)
                tb_si_d = TightBindingModel(
                    tb_si.crystal, tb_si.centers, tb_si.Rspace,
                    (;
                        hamiltonian = Wannier.WannierOperator(Hc_d, tb_si.operators.hamiltonian.law, tb_si.Rspace; hermitian = true),
                        position = Wannier.WannierOperator(Pc_d, Wannier.PolarVector(Wannier.Even()), tb_si.Rspace; hermitian = true),
                    ),
                    nothing,
                )
                cb_si_d = coarse_bundle_tensors(tb_si_d; kgrid = (3, 3, 3), frozen_max = 4.0 + 0.05 * idx + 0.2 * δ_cb)
                dHt_cb = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), cb_si_d.H_tilde)
                dMt_cb = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), cb_si_d.M_tilde)

                return (worker_nt = Threads.nthreads(), om_mv = Float64(r_mv.objective_value), om_fr = Float64(r_fr.objective_value),
                    om_sm = Float64(r_sm.objective_value), hw_nrm = norm(HW_tb), dΩ_km = dΩ_km, dw_nrm = norm(ForwardDiff.partials.(ks_str.bweights, 1)),
                    d_sm = d_sm, d_gr = d_gr, sens = sens, tb_can = tb_can,
                    U_can = U_can, dUcan_fwd = dUcan_fwd, dUcan_exp = dUcan_exp, ip_fwd = real(dot(Ubar, dUcan_fwd)), ip_rev = ip_rev,
                    cb_Ht = cb_si.H_tilde, cb_Mt = cb_si.M_tilde, dHt_cb = dHt_cb, dMt_cb = dMt_cb)
            end

            function run_threaded(payloads)
                out = Vector{Any}(undef, length(payloads))
                Threads.@threads :static for i in eachindex(payloads)
                    out[i] = run_task(payloads[i])
                end
                return out
            end

            function run_shared_pb_threaded(tb_si)
                m_iso_pb = Wannier.Model(tb_si, [2, 2, 2]; bands = 1:4, projections = 1:4, position = :operator)
                U_iso_pb, pb_shared_iso = ChainRulesCore.rrule(localize, m_iso_pb, MarzariVanderbilt(; guiding_centers = :frechet); g_tol = 1.0e-12, spread_tol = 0.0, show_every = 0)
                Ubars_iso = [randn(Random.Xoshiro(700 + k), ComplexF64, size(U_iso_pb)) for k in 1:8]
                mbars_ser = [ChainRulesCore.unthunk(pb_shared_iso(ub)[2]).overlaps for ub in Ubars_iso]
                mbars_thr = Vector{typeof(mbars_ser[1])}(undef, 8)
                Threads.@threads :static for k in 1:8
                    mbars_thr[k] = ChainRulesCore.unthunk(pb_shared_iso(Ubars_iso[k])[2]).overlaps
                end
                return Threads.nthreads(), maximum(k -> norm(mbars_thr[k] - mbars_ser[k]) / max(1.0, norm(mbars_ser[k])), 1:8)
            end
        end
    )
    local_mod = Core.eval(@__MODULE__, worker_expr)

    tb_si = read_w90_tb(dataset"Si2_valence/outputs/WS/Si2_valence")
    m_gr, A_gr = read_w90(dataset"Si2_coarse/Si2"), read_amn(dataset"Si2_coarse/Si2.amn").A
    sm_km = SymmetricModel(KaneMele(; sublattice_potential = 0.5), 4; target = :B, group = :p3m1, time_reversal = true)
    payloads = [(idx, m_gr, A_gr, sm_km, tb_si) for idx in 1:4]

    io = IOBuffer()
    cb_ser0 = coarse_bundle_tensors(tb_si; kgrid = (2, 2, 2), frozen_max = 4.0)
    Serialization.serialize(io, (payloads[1], MarzariVanderbilt(; guiding_centers = :frechet), Frechet(), InvariantSpread(; soft_frozen_max = 0.0), ManoptTrustRegions(; check_saddle = true), cb_ser0))
    seekstart(io); rt = Serialization.deserialize(io)
    @test rt[1][2].overlaps == m_gr.overlaps && rt[2].guiding_centers === :frechet && rt[5].check_saddle && rt[6].H_tilde == cb_ser0.H_tilde

    res_ser = [Base.invokelatest(local_mod.run_task, p) for p in payloads]

    @test Distributed.nprocs() == 1
    pids = addprocs(2; exeflags = ["--startup-file=no", "--threads=2", "--heap-size-hint=3G", "--project=$(Base.active_project())"],
        env = ["WANNIER_DATASETS_DIR" => get(ENV, "WANNIER_DATASETS_DIR", ""), "OPENBLAS_NUM_THREADS" => "1", "JULIA_NUM_THREADS" => "2"])
    res_dist, res_thr, thr_nt, pb_err = try
        Distributed.remotecall_eval(Main, pids, worker_expr)
        rd = asyncmap(enumerate(payloads)) do (k, p)
            pid = pids[mod1(k, length(pids))]
            Distributed.remotecall_fetch(Core.eval, pid, Main, Expr(:call, :(Main._CP5ParallelSafetyWorker.run_task), QuoteNode(p)))
        end
        if Threads.nthreads() >= 2
            rt_loc = Base.invokelatest(local_mod.run_threaded, payloads)
            nt_pb, err_pb = Base.invokelatest(local_mod.run_shared_pb_threaded, tb_si)
            rd, rt_loc, nt_pb, err_pb
        else
            # Default `-t 1` invocation: execute multi-threaded `@threads` checks on a `--threads=2` worker!
            rt_rem = Distributed.remotecall_fetch(Core.eval, pids[1], Main, Expr(:call, :(Main._CP5ParallelSafetyWorker.run_threaded), QuoteNode(payloads)))
            nt_pb, err_pb = Distributed.remotecall_fetch(Core.eval, pids[1], Main, Expr(:call, :(Main._CP5ParallelSafetyWorker.run_shared_pb_threaded), QuoteNode(tb_si)))
            rd, rt_rem, nt_pb, err_pb
        end
    finally
        rmprocs(pids; waitfor = 10.0)
    end
    @test Distributed.nprocs() == 1
    @test thr_nt >= 2
    @test pb_err < 1.0e-13

    for i in eachindex(payloads)
        s, t, d = res_ser[i], res_thr[i], res_dist[i]
        @test d.worker_nt == 2
        @test t.worker_nt >= 2
        @test s.d_sm.status == :trivial && !isnothing(s.d_gr.min_projection_sval) && s.d_gr.min_projection_sval > 0.15
        @test abs(s.ip_fwd - s.ip_rev) / max(1.0, abs(s.ip_fwd)) < 1.0e-11
        @test norm(s.dUcan_fwd - s.dUcan_exp) > 1.0e-3
        for peer in (t, d)
            @test peer.d_sm.status == s.d_sm.status && peer.d_gr.status == s.d_gr.status
            @test max(abs(s.om_mv - peer.om_mv), abs(s.om_fr - peer.om_fr), abs(s.om_sm - peer.om_sm)) < 1.0e-13
            @test max(abs(s.hw_nrm - peer.hw_nrm), abs(s.dΩ_km - peer.dΩ_km), abs(s.dw_nrm - peer.dw_nrm)) < 1.0e-13
            @test abs(something(s.d_gr.min_projection_sval, 0.0) - something(peer.d_gr.min_projection_sval, 0.0)) < 1.0e-14
            @test max(norm(s.sens.solution - peer.sens.solution), norm(s.U_can - peer.U_can), norm(s.dUcan_fwd - peer.dUcan_fwd)) < 1.0e-12
            @test norm(s.tb_can.operators.hamiltonian.coefficients - peer.tb_can.operators.hamiltonian.coefficients) < 1.0e-13
            @test abs(s.ip_rev - peer.ip_rev) < 1.0e-12
            @test max(norm(s.cb_Ht - peer.cb_Ht), norm(s.cb_Mt - peer.cb_Mt)) < 1.0e-14
            @test max(norm(s.dHt_cb - peer.dHt_cb), norm(s.dMt_cb - peer.dMt_cb)) < 1.0e-13
        end
    end
end
