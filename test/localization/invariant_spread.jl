@testitem "Higham polar Sylvester lowdin_orthonormalize_jvp/vjp conditioning and reciprocity" begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Wannier
    using Wannier.Datasets

    rng = Random.Xoshiro(202605)
    for (nb, nw) in ((4, 4), (7, 4)), k in 1:6
        s0 = 10.0 .^ range(0, -k, length = nw)
        U0b = Matrix(qr(Complex{BigFloat}.(randn(rng, ComplexF64, nb, nb))).Q)[:, 1:nw]
        V0b = Matrix(qr(Complex{BigFloat}.(randn(rng, ComplexF64, nw, nw))).Q)
        sb = BigFloat.(s0)
        Ab = U0b * Diagonal(sb) * V0b'
        A = ComplexF64.(Ab)
        dA = randn(rng, ComplexF64, nb, nw)
        Ubar = randn(rng, ComplexF64, nb, nw)
        dAb = Complex{BigFloat}.(dA)
        Mb = U0b' * dAb * V0b
        dUb = U0b * ((Mb - Mb') ./ (sb .+ sb')) * V0b' +
            (dAb - U0b * (U0b' * dAb)) * (V0b * Diagonal(inv.(sb)) * V0b')

        U, dU = lowdin_orthonormalize_jvp(A, dA)
        U2, Abar = lowdin_orthonormalize_vjp(A, Ubar)
        @test U ≈ U2 atol = 1.0e-14
        @test opnorm(U' * U - I) < 1.0e-14
        @test norm(dU - ComplexF64.(dUb)) / norm(dUb) < 1.0e-10
        @test opnorm(U' * dU + dU' * U) / max(1.0, norm(dU)) < 1.0e-14
        @test isapprox(real(dot(Ubar, dU)), real(dot(Abar, dA)); rtol = 1.0e-12, atol = 1.0e-9)
    end

    # Square symmetric perturbation along SVD basis gives zero polar tangent without Q_inv blowup
    F_sq = svd(randn(rng, ComplexF64, 4, 4))
    A_sq = F_sq.U * Diagonal([1.0, 1.0e-2, 1.0e-4, 1.0e-6]) * F_sq.Vt
    F_a = svd(A_sq)
    H_sym = let B = randn(rng, ComplexF64, 4, 4); B + B' end
    _, dU_sym = lowdin_orthonormalize_jvp(A_sq, F_a.U * H_sym * F_a.Vt)
    @test norm(dU_sym) < 1.0e-9

    # Midpoint Wilson-link reciprocity in `_tb_shift_matrix` (`position = :operator`)
    tb_si = read_w90_tb(dataset"Si2_valence/outputs/WS/Si2_valence")
    m_op = Wannier.Model(tb_si, [4, 4, 4]; bands = 1:4, projections = 1:4, position = :operator)
    kn = m_op.kneighbors
    bvecs = Wannier.bvectors(kn; fractional = true)
    max_rec_err = maximum(
        opnorm(m_op.overlaps[:, :, ib, ik] - m_op.overlaps[:, :, Wannier.index_bvector(kn, -bvecs[ib]), kn.kpb_k[ib, ik]]')
            for ik in 1:n_kpoints(m_op), ib in eachindex(bvecs)
    )
    @test max_rec_err < 1.0e-14

    tb_pos = TightBindingModel(
        tb_si.crystal, tb_si.centers, tb_si.Rspace,
        (; hamiltonian = tb_si.operators.hamiltonian, position = tb_si.operators.berry_connection), tb_si.symmetry,
    )
    m_op2 = Wannier.Model(tb_pos, [3, 3, 3]; bands = 1:4, projections = 1:4, position = :operator)
    bvecs2 = Wannier.bvectors(m_op2.kneighbors; fractional = true)
    @test maximum(
        opnorm(m_op2.overlaps[:, :, ib, ik] - m_op2.overlaps[:, :, Wannier.index_bvector(m_op2.kneighbors, -bvecs2[ib]), m_op2.kneighbors.kpb_k[ib, ik]]')
            for ik in 1:n_kpoints(m_op2), ib in eachindex(bvecs2)
    ) < 1.0e-14
end

@testitem "MarzariVanderbilt(:frechet) guiding centers and diagnose_obstruction(:incomplete_projections)" begin
    using LinearAlgebra, ForwardDiff, ChainRulesCore, Manopt, Manifolds, Wannier
    using Wannier.Datasets, Wannier.AnalyticModels

    @test guiding_centers(MarzariVanderbilt(; guiding_centers = :frechet)) === :frechet
    @test_throws ArgumentError MarzariVanderbilt(; guiding_centers = :bad_symbol)

    # Boundary-atom anatase TiO2 (O at z = 7.623 Å > half lattice vector)
    m_tio2 = read_w90(dataset"TiO2/TiO2")
    r_f = evaluate(m_tio2, Frechet(), m_tio2.gauges).r
    prob_f = Problem(m_tio2, MarzariVanderbilt(; guiding_centers = :frechet))
    prob_r = Problem(m_tio2, MarzariVanderbilt(; guiding_centers = r_f))
    @test prob_f.workspace.guiding_centers ≈ r_f
    x0 = initial_variables(prob_f)
    @test objective_and_gradient!(nothing, prob_f, x0) ≈ objective_and_gradient!(nothing, prob_r, x0)
    @test evaluate(m_tio2, MarzariVanderbilt(; guiding_centers = :frechet)).Ω ≈ spread(m_tio2; guiding_centers = r_f).Ω

    # SymmetricModel + AD compatibility for MarzariVanderbilt(; guiding_centers = :frechet)
    sm = SymmetricModel(KaneMele(; sublattice_potential = 0.5), 4; target = :B, group = :p3m1, time_reversal = true)
    r_sm = evaluate(sm, Frechet()).r
    @test evaluate(sm, MarzariVanderbilt(; guiding_centers = :frechet)).Ω ≈ spread(sm; guiding_centers = r_sm).Ω
    p_sm = Problem(sm, MarzariVanderbilt(; guiding_centers = :frechet))
    @test objective_and_gradient!(nothing, p_sm, initial_variables(p_sm)) ≈ spread(sm; guiding_centers = r_sm).Ω atol = 1.0e-5

    m_km = Wannier.Model(sm)
    res_tr = solve(Problem(m_km, MarzariVanderbilt(; guiding_centers = :frechet)), ManoptTrustRegions(; g_tol = 1.0e-11))
    @test res_tr.converged

    # Projector completeness gate in `diagnose_obstruction`
    m_cu = read_w90(dataset"Cu/Cu")
    A_cu = read_amn(dataset"Cu/Cu.amn").A
    U_cu = localize(m_cu, InvariantSpread(); max_iter = 200, g_tol = 1.0e-10, show_every = 0)
    d_cu = diagnose_obstruction(m_cu, U_cu; projections = A_cu)
    @test d_cu.status == :incomplete_projections
    @test !d_cu.symmetry_protected
    @test d_cu.min_projection_sval !== nothing && d_cu.min_projection_sval < 0.05
    @test occursin("σ_min(U†A)", sprint(show, MIME"text/plain"(), d_cu))

    m_si = read_w90(dataset"Si2_valence_coarse/Si2")
    A_si = read_amn(dataset"Si2_valence_coarse/Si2.amn").A
    d_si = diagnose_obstruction(m_si; projections = A_si)
    @test d_si.status == :trivial
    @test d_si.min_projection_sval !== nothing && d_si.min_projection_sval > 0.5
end

@testitem "Grassmann InvariantSpread geometry, solvers, project_onto_trial, and IFT frule/rrule" begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds, Wannier

    # Construct a clean 3-band -> 2-Wannier entangled 1D/2D tight-binding model with frozen + soft windows
    function make_entangled_tb(θ::T; nk1::Int = 5, nk2::Int = 4, hard_frozen::Bool = true) where {T <: Real}
        V3 = Wannier.Vec3
        L = Wannier.Mat3{T}([T(1.0 + 0.08 * θ) T(0.03 * θ) zero(T); zero(T) T(1.1 - 0.04 * θ) zero(T); zero(T) zero(T) T(5.0)])
        centers = [V3(zero(T), zero(T), zero(T)), V3(T(0.25), zero(T), zero(T)), V3(T(0.5), T(0.25), zero(T))]
        hop = Dict{V3{Int}, Matrix{Complex{T}}}(
            V3(0, 0, 0) => Complex{T}[T(-2.2 + 0.3 * θ) T(0.35) T(0.2); T(0.35) T(-0.4 - 0.25 * θ) T(0.45); T(0.2) T(0.45) T(2.4 + 0.2 * θ)],
            V3(1, 0, 0) => Complex{T}[T(-0.6) T(0.28 + 0.1 * θ) Complex{T}(zero(T), T(0.15)); T(-0.22) T(0.45) T(0.3); Complex{T}(zero(T), T(-0.15)) T(-0.2) T(-0.5)],
            V3(0, 1, 0) => Complex{T}[T(-0.4) Complex{T}(zero(T), T(0.18)) T(0.22); Complex{T}(zero(T), T(-0.18)) T(0.35) T(0.25 - 0.08 * θ); T(0.22) T(0.15) T(-0.45)],
        )
        hop[V3(-1, 0, 0)] = hop[V3(1, 0, 0)]'
        hop[V3(0, -1, 0)] = hop[V3(0, 1, 0)]'
        cryst = Crystal(L, centers, [1, 1, 1], ["H1", "H2", "H3"])
        Rvecs = sort!(collect(keys(hop)); by = Tuple)
        Rdom = Wannier.RSpaceDomain(L, Rvecs)
        coeffs = zeros(Complex{T}, 3, 3, length(Rvecs))
        for (i, R) in enumerate(Rvecs); coeffs[:, :, i] .= hop[R]; end
        ham = Wannier.WannierOperator(coeffs, Wannier.Scalar(time_reversal = Wannier.Even()), Rdom; hermitian = true)
        tb = TightBindingModel(cryst, centers, Rdom, (; hamiltonian = ham), nothing)
        kpts = Wannier.uniform_kpoints([nk1, nk2, 1])
        ks = Wannier.kspace_stencil(
            reciprocal_lattice(L), [nk1, nk2, 1],
            [V3{Float64}(Wannier._primal_real.(k)) for k in kpts];
            shell_continuation = :smooth,
        )
        kn = Wannier.KpointNeighbors{T}(ks, [V3{T}(k) for k in kpts])
        C, E = Wannier._tb_bloch_states(tb, 1:3, kpts)
        bvecs = Wannier.bvectors(kn; fractional = true)
        M = zeros(Complex{T}, 3, 3, length(bvecs), length(kpts))
        for (ik, k) in enumerate(kpts), (ib, b) in enumerate(bvecs)
            M[:, :, ib, ik] .= C[ik]' * Wannier._tb_shift_matrix(tb, :centers, k, b) * C[kn.kpb_k[ib, ik]]
        end
        trial = Complex{T}[1 0; 0.2 1; 0.3 -0.2]
        A = stack(C[ik]' * trial for ik in eachindex(kpts))
        froz = falses(3, length(kpts))
        if hard_frozen
            for ik in (1, 2, 6, 7); froz[1, ik] = true; end
        end
        return Wannier.Model(cryst, kn, M, lowdin_orthonormalize(A), E, froz), A, C
    end

    m0, A0, _ = make_entangled_tb(0.1)
    nb, nw, nk = size(m0.gauges)
    rng = Random.Xoshiro(99)

    # 1. Exact Grassmann horizontal space, polar retraction frozen preservation, and U(nw) invariance
    U_adm = Wannier._xy_retract(m0.gauges, m0.frozen_states, Wannier._xy_structure(m0.frozen_states, nw, m0.included_states))
    Z = project_grassmann_horizontal!(randn(rng, ComplexF64, size(U_adm)), U_adm, m0.frozen_states, m0.included_states)
    Z2 = project_grassmann_horizontal!(copy(Z), U_adm, m0.frozen_states, m0.included_states)
    @test Z ≈ Z2 atol = 1.0e-14
    for ik in 1:nk
        Uk, Zk = U_adm[:, :, ik], Z[:, :, ik]
        @test opnorm(Uk' * Zk) < 1.0e-14
        f = findall(m0.frozen_states[:, ik])
        if !isempty(f)
            @test norm(Zk[f, :]) < 1.0e-15
            @test norm(Zk * Uk[f, :]') < 1.0e-14
        end
        Ut = lowdin_orthonormalize(Uk + 0.8 * Zk)
        @test opnorm(Ut' * Ut - I) < 1.0e-14
        !isempty(f) && @test norm(Ut[f, :] - Uk[f, :]) < 1.0e-14
    end
    expected_dim = sum(2 * (count(m0.included_states[:, ik]) - nw) * (nw - count(m0.frozen_states[:, ik])) for ik in 1:nk)
    @test Wannier._horizontal_dimension(m0, U_adm, InvariantSpread()) == expected_dim

    # 2. Value == spread.ΩI, U(nw) right-invariance, and FD4 Euclidean gradient check
    @test evaluate(m0, InvariantSpread(), U_adm).ΩI ≈ spread(m0, U_adm).ΩI atol = 1.0e-14
    U_rot = stack(U_adm[:, :, ik] * lowdin_orthonormalize(randn(rng, ComplexF64, nw, nw)) for ik in 1:nk)
    for obj in (InvariantSpread(), InvariantSpread(; soft_frozen_max = 0.0, soft_frozen_width = 0.3, soft_frozen_weight = 2.5))
        @test evaluate(m0, obj, U_adm).Ω ≈ evaluate(m0, obj, U_rot).Ω atol = 1.0e-14
        ws = Wannier.FullMeshWorkspace(m0)
        GU = similar(U_adm)
        Wannier.fg!(true, GU, m0, obj, U_adm, ws)
        dU = randn(rng, ComplexF64, size(U_adm))
        fd4_val = let h = 1.0e-4, ϕ(t) = Wannier.fg!(true, nothing, m0, obj, U_adm .+ t .* dU, ws)
            (-ϕ(2h) + 8ϕ(h) - 8ϕ(-h) + ϕ(-2h)) / (12h)
        end
        @test isapprox(real(dot(GU, dU)), fd4_val; rtol = 1.0e-11, atol = 1.0e-12)

        # Off-stationarity Grassmann HVP symmetry
        H1, H2 = similar(U_adm), similar(U_adm)
        Z_a = project_grassmann_horizontal!(randn(rng, ComplexF64, size(U_adm)), U_adm, m0.frozen_states, m0.included_states)
        Z_b = project_grassmann_horizontal!(randn(rng, ComplexF64, size(U_adm)), U_adm, m0.frozen_states, m0.included_states)
        Wannier._riemannian_hvp_stiefel!(H1, m0, obj, U_adm, Z_a)
        Wannier._riemannian_hvp_stiefel!(H2, m0, obj, U_adm, Z_b)
        @test abs(real(dot(Z_a, H2)) - real(dot(Z_b, H1))) < 1.0e-13
    end

    # 3. OptimLBFGS, ManoptLBFGS, ManoptTrustRegions agreement + M2 multi-start canonical collapse
    obj_soft = InvariantSpread(; soft_frozen_max = -0.1, soft_frozen_width = 0.3, soft_frozen_weight = 1.8)
    r_opt = solve(Problem(m0, obj_soft), OptimLBFGS(; g_tol = 1.0e-12, spread_tol = 0.0))
    r_mlbfgs = solve(Problem(m0, obj_soft), ManoptLBFGS(; g_tol = 1.0e-10, memory_size = 8, precondition = :laplacian))
    r_mtr = solve(Problem(m0, obj_soft), ManoptTrustRegions(; g_tol = 1.0e-12, precondition = :laplacian))
    @test r_opt.converged && r_mlbfgs.converged && r_mtr.converged
    @test isapprox(r_opt.objective_value, r_mtr.objective_value; atol = 1.0e-12)
    @test isapprox(r_mlbfgs.objective_value, r_mtr.objective_value; atol = 1.0e-12)
    ext = gauge_hessian_extremes(m0, obj_soft, r_mtr.solution; iterations = 80)
    @test ext[1] > 1.0e-4

    U_can_ref = project_onto_trial(r_mtr.solution, A0)
    @test project_onto_trial(U_rot, A0) ≈ project_onto_trial(U_adm, A0) atol = 1.0e-14
    for seed in 1:5
        r_s = solve(Problem(m0, obj_soft), ManoptTrustRegions(; g_tol = 1.0e-12, perturbation = 0.8, seed))
        @test r_s.converged
        @test maximum(abs, project_onto_trial(r_s.solution, A0) - U_can_ref) < 1.0e-11
    end

    # ChainRules frule & rrule for `project_onto_trial`
    dU_t, dA_t, C_bar = randn(rng, ComplexF64, size(U_adm)), randn(rng, ComplexF64, size(A0)), randn(rng, ComplexF64, size(A0))
    C_val, dC_val = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dU_t, dA_t), project_onto_trial, U_adm, A0)
    C_val2, pb_pot = ChainRulesCore.rrule(project_onto_trial, U_adm, A0)
    _, U_bar_pot, A_bar_pot = pb_pot(C_bar)
    @test C_val ≈ C_val2 atol = 1.0e-14
    h_fd = 1.0e-4
    ϕ_pot(t) = project_onto_trial(U_adm .+ t .* dU_t, A0 .+ t .* dA_t)
    dC_fd = (-ϕ_pot(2h_fd) .+ 8 .* ϕ_pot(h_fd) .- 8 .* ϕ_pot(-h_fd) .+ ϕ_pot(-2h_fd)) ./ (12h_fd)
    @test maximum(abs, dC_val - dC_fd) < 1.0e-11
    @test isapprox(real(dot(C_bar, dC_val)), real(dot(U_bar_pot, dU_t)) + real(dot(A_bar_pot, dA_t)); atol = 1.0e-12)

    # 4. End-to-end Grassmann IFT AD (`ForwardDiff`, `frule`, `rrule`) on BOTH hard-frozen and soft-Fermi windows
    #    including differentiation through `model.eigenvalues`, strained stencil, `P = U U'`, and `project_onto_trial`!
    O_obs = [let B = randn(rng, ComplexF64, nb, nb); 0.5 * (B + B') end for _ in 1:nk]
    W_obs = randn(rng, ComplexF64, nb, nw, nk)

    obj_soft_cross = InvariantSpread(; soft_frozen_max = -1.8, soft_frozen_width = 0.25, soft_frozen_weight = 2.0)
    for obj_ad in (InvariantSpread(), obj_soft_cross), precond in (false, true)
        use_hard = (obj_ad === InvariantSpread())
        loss_proj(θ) = begin
            m, A, C = make_entangled_tb(θ; hard_frozen = use_hard)
            U = θ isa ForwardDiff.Dual ?
                localize(m, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_precondition = precond) :
                localize(m, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
            U_can = project_onto_trial(U, A)
            s = zero(θ)
            for ik in 1:nk
                Ψ = C[ik] * U[:, :, ik]
                Ψ_can = C[ik] * U_can[:, :, ik]
                s += real(tr(O_obs[ik] * (Ψ * Ψ'))) + sum(real(conj(W_obs[b, n, ik]) * Ψ_can[b, n]) for b in 1:nb, n in 1:nw)
            end
            return s
        end

        θ0 = 0.1
        g_ad = ForwardDiff.derivative(loss_proj, θ0)
        h = 1.0e-4
        g_fd4 = (-loss_proj(θ0 + 2h) + 8 * loss_proj(θ0 + h) - 8 * loss_proj(θ0 - h) + loss_proj(θ0 - 2h)) / (12h)
        @test isapprox(g_ad, g_fd4; rtol = 1.0e-10, atol = 1.0e-10)

        if !precond
            m_f0, _, _ = make_entangled_tb(θ0; hard_frozen = use_hard)
            U_f0 = localize(m_f0, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
            loss_frozen_U(θ) = begin
                _, A, C = make_entangled_tb(θ; hard_frozen = use_hard)
                U_fixed = Complex{typeof(θ)}.(U_f0)
                U_can = project_onto_trial(U_fixed, A)
                s = zero(θ)
                for ik in 1:nk
                    Ψ = C[ik] * U_fixed[:, :, ik]
                    Ψ_can = C[ik] * U_can[:, :, ik]
                    s += real(tr(O_obs[ik] * (Ψ * Ψ'))) + sum(real(conj(W_obs[b, n, ik]) * Ψ_can[b, n]) for b in 1:nb, n in 1:nw)
                end
                return s
            end
            g_frozen = ForwardDiff.derivative(loss_frozen_U, θ0)
            @test abs(g_frozen - g_fd4) > 1.0e-2
        end

        # Direct `ChainRulesCore.frule` & `rrule` consistency wrt (overlaps, eigenvalues, stencil)
        m_base, _, _ = make_entangled_tb(θ0; hard_frozen = use_hard)
        dM = randn(rng, ComplexF64, size(m_base.overlaps))
        dE = randn(rng, Float64, size(m_base.eigenvalues))
        ks_b = m_base.kneighbors.kstencil
        dks = ChainRulesCore.Tangent{typeof(ks_b)}(; recip_lattice = ChainRulesCore.NoTangent(), kgrid = ChainRulesCore.NoTangent(), bvectors = [Wannier.Vec3(0.01, -0.02, 0.0) for _ in ks_b.bvectors], bweights = fill(0.03, length(ks_b.bweights)))
        dkn = ChainRulesCore.Tangent{typeof(m_base.kneighbors)}(; kstencil = dks, kpoints = ChainRulesCore.NoTangent(), kpb_k = ChainRulesCore.NoTangent(), kpb_G = ChainRulesCore.NoTangent())
        dm = ChainRulesCore.Tangent{typeof(m_base)}(; crystal = ChainRulesCore.NoTangent(), kneighbors = dkn, overlaps = dM, gauges = ChainRulesCore.ZeroTangent(), eigenvalues = dE, frozen_states = ChainRulesCore.NoTangent(), included_states = ChainRulesCore.NoTangent())

        Ur = localize(m_base, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        U_bar_in = randn(rng, ComplexF64, size(Ur))
        # Align Uf and Ur on the same subspace representative so <U_bar, dU> compares identical gauge points
        m_ustar = Wannier.Model(m_base; gauges = Ur)
        Uf2, dUf2 = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dm, ChainRulesCore.NoTangent()), localize, m_ustar, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_precondition = precond)
        Ur2, pb_loc2 = ChainRulesCore.rrule(localize, m_ustar, obj_ad; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_precondition = precond)
        @test Uf2 ≈ Ur2 atol = 1.0e-13
        _, m_bar, _ = pb_loc2(U_bar_in)
        lhs = real(dot(U_bar_in, dUf2))
        rhs = real(dot(m_bar.overlaps, dM)) +
            (m_bar.eigenvalues isa ChainRulesCore.AbstractZero ? 0.0 : real(dot(m_bar.eigenvalues, dE))) +
            sum(real(dot(m_bar.kneighbors.kstencil.bvectors[i], dks.bvectors[i])) + m_bar.kneighbors.kstencil.bweights[i] * dks.bweights[i] for i in eachindex(ks_b.bweights))
        @test isapprox(lhs, rhs; rtol = 1.0e-10, atol = 1.0e-10)

        # Pure eigenvalue-perturbation FD4 check on soft Fermi window
        if obj_ad === obj_soft_cross && !precond
            f_eig(t) = begin
                m_t = Wannier.Model(m_ustar.crystal, m_ustar.kneighbors, m_ustar.overlaps, m_ustar.gauges, m_ustar.eigenvalues .+ t .* dE, m_ustar.frozen_states, m_ustar.included_states)
                Ut = solve(Problem(m_t, obj_ad), ManoptTrustRegions(; g_tol = 1.0e-15)).solution
                sum(real(tr(O_obs[ik] * (Ut[:, :, ik] * Ut[:, :, ik]'))) for ik in 1:nk)
            end
            U_bar_P = stack(2.0 .* (O_obs[ik] * Ur2[:, :, ik]) for ik in 1:nk)
            _, mb_P, _ = pb_loc2(U_bar_P)
            he = 5.0e-4
            df_eig_fd = (-f_eig(2he) + 8 * f_eig(he) - 8 * f_eig(-he) + f_eig(-2he)) / (12he)
            @test isapprox(real(dot(mb_P.eigenvalues, dE)), df_eig_fd; rtol = 1.0e-10, atol = 1.0e-10)
        end
    end
end

@testitem "Grassmann InvariantSpread on SymmetricModel (IBZ == FBZ, RTR, ForwardDiff & rrule)" begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds, Wannier
    using Wannier.AnalyticModels

    km0 = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    b_km = Wannier.AnalyticModels.km_basis_symmetry(km0, Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
    tgt_km = Wannier.AnalyticModels.km_target(km0, b_km, :B)
    kpts = Wannier.uniform_kpoints([4, 4, 1])
    ref_ent, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:4, kpts)
    sm_base = SymmetricModel(TightBindingModel(km0), b_km, [4, 4, 1]; bands = 1:4, reference_states = ref_ent, tgt_km...)
    sm_base.frozen_states .= false
    sm_base.frozen_states[1:2, 1] .= true

    sc = sm_base.constraint
    kn_fbz = Wannier.Model(sm_base).kneighbors
    E0 = copy(sm_base.eigenvalues)
    M0 = copy(sm_base.overlaps)
    U_init0 = Wannier._initial_U_ibz(sm_base)

    function build_sym_gr(θ; hard_frozen::Bool = true)
        T = typeof(float(θ))
        CT = Complex{T}
        M_θ = similar(M0, CT)
        for iki in axes(M0, 4), ib in axes(M0, 3)
            ikf = sc.kpoint_stars.ibz2fbz[iki]
            iki_pb = sc.kpoint_stars.fbz2ibz[kn_fbz.kpb_k[ib, ikf]][1]
            for b2 in axes(M0, 2), b1 in axes(M0, 1)
                Δe = (E0[b1, iki] - E0[b2, iki_pb]) / 3.5
                M_θ[b1, b2, ib, iki] = CT(M0[b1, b2, ib, iki]) * exp(-θ * Δe^2)
            end
        end
        # Symmetry-respecting multiplet-uniform eigenvalue shift
        E_θ = T.(E0) .+ T(0.15) * θ
        cT = Crystal{T}(
            Wannier.Mat3{T}(sm_base.crystal.lattice),
            [Wannier.Vec3{T}(p) for p in sm_base.crystal.atom_positions],
            sm_base.crystal.atom_numbers,
            sm_base.crystal.atom_labels,
        )
        ks0 = sc.neighbor_stars.kstencil
        ksT = Wannier.KSpaceStencil{T}(Wannier.Mat3{T}(ks0.recip_lattice), ks0.kgrid, [Wannier.Vec3{T}(b) for b in ks0.bvectors], T.(ks0.bweights))
        scT = T === Float64 ? sc : Wannier._convert_constraint(T, sc, ksT)
        froz = hard_frozen ? copy(sm_base.frozen_states) : falses(size(sm_base.frozen_states))
        return SymmetricModel(cT, scT, M_θ, CT.(U_init0), E_θ, froz, copy(sm_base.included_states))
    end

    rng = Random.Xoshiro(202608)
    for (hard_froz, obj) in (
        (true, InvariantSpread()),
        (false, InvariantSpread(; soft_frozen_max = 0.2, soft_frozen_width = 0.35, soft_frozen_weight = 1.8)),
    )
        sm0 = build_sym_gr(0.12; hard_frozen = hard_froz)
        m_fbz0 = Wannier.Model(sm0)
        @test isapprox(evaluate(sm0, obj).Ω, evaluate(m_fbz0, obj).Ω; rtol = 1.0e-10, atol = 1.0e-12)

        p_ibz = Problem(sm0, obj, SchurLayout(sm0); evaluation = IBZEvaluation())
        p_fbz = Problem(sm0, obj, SchurLayout(sm0); evaluation = FBZEvaluation())
        x0 = initial_variables(p_ibz) .+ 0.1 .* randn(rng, length(initial_variables(p_ibz)))
        g_ibz, g_fbz = similar(x0), similar(x0)
        f_ibz = objective_and_gradient!(g_ibz, p_ibz, x0)
        f_fbz = objective_and_gradient!(g_fbz, p_fbz, x0)
        @test isapprox(f_ibz, f_fbz; rtol = 1.0e-10, atol = 1.0e-12)
        @test norm(g_ibz - g_fbz) < 1.0e-12 * max(1.0, norm(g_fbz))

        r_opt = solve(p_ibz, OptimLBFGS(; g_tol = 1.0e-12, spread_tol = 0.0, max_iter = 500))
        r_lb = solve(p_ibz, ManoptLBFGS(; g_tol = 1.0e-10, max_iter = 300, precondition = :laplacian, perturbation = 0.15, seed = 7))
        r_tr = solve(p_ibz, ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 80, precondition = :laplacian, perturbation = 0.15, seed = 7))
        @test r_opt.converged && r_lb.converged && r_tr.converged
        @test isapprox(r_opt.objective_value, r_tr.objective_value; atol = 1.0e-11)
        @test isapprox(r_lb.objective_value, r_tr.objective_value; atol = 1.0e-10)

        ext = symmetric_hessian_extremes(sm0, obj, r_tr.solution; iterations = 48)
        @test ext.λ_min_sym > 1.0e-4

        U_can_ref = project_onto_trial(sm0, r_tr.solution, U_init0)
        @test norm(U_can_ref - project_covariant(U_can_ref, sc)) < 1.0e-14
        r_tr2 = solve(p_ibz, ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 80, precondition = :laplacian, perturbation = 0.35, seed = 19))
        @test r_tr2.converged
        @test maximum(abs, project_onto_trial(sm0, r_tr2.solution, U_init0) - U_can_ref) < 1.0e-10

        # End-to-end ForwardDiff & rrule on gauge-invariant subspace projector observable
        O_herm = [let B = randn(rng, ComplexF64, 4, 4); 0.5 .* (B .+ B') end for _ in 1:n_kpoints(m_fbz0)]
        subspace_obs(sm_t, U_ibz_t) = begin
            U_f = reconstruct_gauges(U_ibz_t, sm_t.constraint)
            sum(real(tr(O_herm[ik] * (view(U_f, :, :, ik) * view(U_f, :, :, ik)'))) for ik in axes(U_f, 3))
        end

        loss_sm(θ) = begin
            sm_t = build_sym_gr(θ; hard_frozen = hard_froz)
            obj_t = hard_froz ? InvariantSpread() : InvariantSpread(; soft_frozen_max = 0.2 + 0.1 * θ, soft_frozen_width = 0.35, soft_frozen_weight = 1.8 + 0.2 * θ)
            U_t = localize(sm_t, obj_t, ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 80, precondition = :laplacian); ift_rtol = 1.0e-12, ift_precondition = true)
            subspace_obs(sm_t, U_t)
        end
        θ0 = 0.12
        d_ad = ForwardDiff.derivative(loss_sm, θ0)
        h = 5.0e-4
        d_fd4 = (-loss_sm(θ0 + 2h) + 8 * loss_sm(θ0 + h) - 8 * loss_sm(θ0 - h) + loss_sm(θ0 - 2h)) / (12h)
        @test abs(d_ad) > 1.0e-3
        @test isapprox(d_ad, d_fd4; rtol = 1.0e-9, atol = 1.0e-10)

        # Reverse-mode rrule vs JVP inner product
        sm_ustar = SymmetricModel(sm0; gauges = copy(r_tr.solution))
        D1 = ForwardDiff.Dual{Nothing, Float64, 1}
        sm_d = build_sym_gr(D1(θ0, ForwardDiff.Partials((1.0,))); hard_frozen = hard_froz)
        dM_i = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), sm_d.overlaps)
        dE_i = map(z -> ForwardDiff.partials(z, 1), sm_d.eigenvalues)
        dsm = ChainRulesCore.Tangent{typeof(sm_ustar)}(; overlaps = dM_i, eigenvalues = dE_i)
        Uf, dUf = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dsm, ChainRulesCore.NoTangent()), localize, sm_ustar, obj; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12)
        Ur, pb_sm = ChainRulesCore.rrule(localize, sm_ustar, obj; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12)
        @test Uf ≈ Ur atol = 1.0e-12
        # Gauge-invariant projector cotangent U_ibz_bar
        _, pb_rg = ChainRulesCore.rrule(reconstruct_gauges, Ur, sm_ustar.constraint)
        U_f_star = reconstruct_gauges(Ur, sm_ustar.constraint)
        U_f_bar = stack(2.0 .* (O_herm[ik] * view(U_f_star, :, :, ik)) for ik in axes(U_f_star, 3))
        _, U_ibz_bar, _ = pb_rg(U_f_bar)
        _, sm_bar_th, _ = pb_sm(U_ibz_bar)
        sm_bar = ChainRulesCore.unthunk(sm_bar_th)
        ip_jvp = real(dot(U_ibz_bar, dUf))
        ip_vjp = real(dot(sm_bar.overlaps, dM_i)) +
            (sm_bar.eigenvalues isa ChainRulesCore.AbstractZero ? 0.0 : real(dot(sm_bar.eigenvalues, dE_i)))
        @test isapprox(ip_jvp, ip_vjp; rtol = 1.0e-10, atol = 1.0e-11)
    end
end

@testitem "Float32 type preservation across InvariantSpread, Manopt, diagnose_obstruction, and coarse_bundle_tensors" begin
    using LinearAlgebra, Manopt, Manifolds, Wannier
    using Wannier.Datasets
    using Wannier: Vec3, Mat3, Crystal

    m64 = read_w90(dataset"Si2_coarse/Si2")
    m32 = Wannier.Model(
        Crystal{Float32}(Mat3{Float32}(m64.crystal.lattice), Vec3{Float32}.(m64.crystal.atom_positions), m64.crystal.atom_numbers, m64.crystal.atom_labels),
        Wannier.KpointNeighbors{Float32}(m64.kneighbors),
        ComplexF32.(m64.overlaps), ComplexF32.(m64.gauges), Float32.(m64.eigenvalues),
        m64.frozen_states, m64.included_states,
    )
    ev32 = evaluate(m32, InvariantSpread())
    @test ev32 isa InvariantSpreadValue{Float32}
    @test isapprox(Float64(ev32.Ω), evaluate(m64, InvariantSpread()).Ω; rtol = 1.0e-5)

    res_l32 = solve(Problem(m32, InvariantSpread()), ManoptLBFGS(; max_iter = 3, precondition = :laplacian, show_every = 0))
    @test eltype(res_l32.solution) === ComplexF32
    d32 = diagnose_obstruction(m32)
    @test d32 isa ObstructionDiagnosis{Float32}

    tb64 = read_w90_tb(dataset"Si2_valence/outputs/WS/Si2_valence")
    L32 = Mat3{Float32}(tb64.crystal.lattice)
    dom32 = Wannier.RSpaceDomain(L32, tb64.Rspace.vectors)
    tb32 = TightBindingModel(
        Crystal{Float32}(L32, Vec3{Float32}.(tb64.crystal.atom_positions), tb64.crystal.atom_numbers, tb64.crystal.atom_labels),
        Vec3{Float32}.(tb64.centers), dom32,
        (; hamiltonian = Wannier.WannierOperator(ComplexF32.(tb64.operators.hamiltonian.coefficients), tb64.operators.hamiltonian.law, dom32; hermitian = true)),
        nothing,
    )
    cb32 = coarse_bundle_tensors(tb32; kgrid = (2, 2, 2), warn_missing_position = false)
    @test cb32 isa CoarseBundle{Float32}
    @test eltype(cb32.H_tilde) === ComplexF32
end
