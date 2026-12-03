# 12-scenario silent-failure regression matrix (`SF-1` through `SF-12`) covering
# structured Dual linear algebra, second-order-lifted horizontal valleys, Palais
# saddles, non-invariant reverse-mode losses, rotated-frame `hamiltonian_bloch`
# and `HamiltonianPosition`, multi-partial strained stencils, folded-centre
# reverse-mode strain cotangents, tiny-dimension Hessian extremes, preconditioned
# null-space reporting, energy-unit degeneracy scaling, stationarity/off-stationary
# HVP symmetry, and unlocalized projected-frame / commutator / entangled CC checks.

@testitem "SF-1..SF-4: structured Dual det/inv, O(θ²) valleys, Palais saddles, and adjoint null-space guard" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, ChainRulesCore
    using Wannier
    using Wannier: Vec3, Mat3, Model, GaugeSensitivityError, uniform_kpoints
    using Wannier.AnalyticModels

    # --- SF-1 (N1b / B3): structured Dual `_imaglog_det` & triangular/hexagonal strain ---
    fd2(f, x, h = 1.0e-6) = (f(x + h) - f(x - h)) / (2h)

    # Upper-triangular primal with perturbation in the zero subdiagonal entry
    f_tri(ε) = begin
        D = typeof(ε)
        A = Complex{D}[
            Complex(D(cos(0.3)), D(sin(0.3)))  Complex(D(0.4), D(-0.1));
            Complex(ε, 0.5 * ε)                Complex(D(cos(-0.2)), D(sin(-0.2)))
        ]
        Wannier._imaglog_det(A)
    end
    @test isapprox(ForwardDiff.derivative(f_tri, 0.0), fd2(f_tri, 0.0); rtol = 1.0e-10)

    # Band-swapped anti-diagonal primal (zero diagonal pivots)
    f_swap(ε) = begin
        D = typeof(ε)
        A = Complex{D}[
            Complex(ε, 0.0)                    Complex(D(cos(0.4)), D(sin(0.4)));
            Complex(D(cos(-0.1)), D(sin(-0.1))) Complex(0.3 * ε, -0.2 * ε)
        ]
        Wannier._imaglog_det(A)
    end
    @test isapprox(ForwardDiff.derivative(f_swap, 0.0), fd2(f_swap, 0.0); rtol = 1.0e-10)

    # Hexagonal lattice `[a -a/2 0; 0 a√3/2 0; 0 0 c]` traceless xy shear volume derivative == 0
    a_hex, c_hex = 3.2, 5.1
    L_hex = Mat3{Float64}([a_hex -a_hex / 2 0.0; 0.0 a_hex * sqrt(3) / 2 0.0; 0.0 0.0 c_hex])
    S_xy = Mat3{Float64}([0.0 0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0])
    dvol_hex = ForwardDiff.derivative(0.0) do η
        T = typeof(η)
        abs(det((Mat3{T}(I) + η .* Mat3{T}(S_xy)) * Mat3{T}(L_hex)))
    end
    @test abs(dvol_hex) < 1.0e-14

    # --- SF-2 (N3a): O(θ²)-lifted continuous horizontal valley (3×3×1 Kane–Mele) ---
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    km_tb = TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5))
    m_km3 = Model(km_tb, [3, 3, 1]; bands = 1:2, projections = 3:4)

    # Generic Hermitian-paired spin-mixing overlap perturbation lifting the valley at O(h²)
    rng = Random.Xoshiro(102)
    nb, _, nbv, nk = size(m_km3.overlaps)
    dM_gen = zeros(ComplexF64, size(m_km3.overlaps))
    S_k = [let A = randn(rng, ComplexF64, nb, nb); 0.5 * (A - A'); end for _ in 1:nk]
    for ik in 1:nk, ib in 1:nbv
        ikpb = m_km3.kneighbors.kpb_k[ib, ik]
        M0 = m_km3.overlaps[:, :, ib, ik]
        dM_gen[:, :, ib, ik] .= -S_k[ik] * M0 + M0 * S_k[ikpb]
    end
    M_dual = map(
        (z, dz) -> Complex(D1(real(z), ForwardDiff.Partials((real(dz),))), D1(imag(z), ForwardDiff.Partials((imag(dz),)))),
        m_km3.overlaps, dM_gen,
    )
    m_km3_dual = Model(
        Wannier.Crystal{D1}(Mat3{D1}(m_km3.crystal.lattice), [Vec3{D1}(p) for p in m_km3.crystal.atom_positions], m_km3.crystal.atom_numbers, m_km3.crystal.atom_labels),
        Wannier.KpointNeighbors{D1}(m_km3.kneighbors),
        M_dual,
        Array{Complex{D1}, 3}(m_km3.gauges),
        Matrix{D1}(m_km3.eigenvalues),
        m_km3.frozen_states,
        m_km3.included_states,
    )

    err_fwd = try
        localize(m_km3_dual, MarzariVanderbilt(); tight...)
        nothing
    catch e
        e
    end
    @test err_fwd isa GaugeSensitivityError
    @test err_fwd.reason === :degenerate_minimum

    err_rev = try
        ChainRulesCore.rrule(localize, m_km3, MarzariVanderbilt(), ULayout(); tight...)
        nothing
    catch e
        e
    end
    @test err_rev isa GaugeSensitivityError
    @test err_rev.reason === :degenerate_minimum

    U_nan = @test_logs (:warn, r"degenerate_minimum") localize(
        m_km3_dual, MarzariVanderbilt(); tight..., ift_on_failure = :nan
    )
    @test all(isnan, real.(cpart(U_nan)))

    # --- SF-3 (N3b): Palais saddles (4×4×1 strong & 6×6×1 soft -2.2e-5) + eigenvector escape ---
    for kgrid_sad in ([4, 4, 1], [6, 6, 1])
        kpts_s = uniform_kpoints(kgrid_sad)
        C0_s, _ = Wannier._tb_bloch_states(km_tb, 1:2, kpts_s)
        build_sad(λ_v) = Model(
            TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = λ_v)),
            kgrid_sad; bands = 1:2, projections = 3:4, reference_states = C0_s,
        )
        m_sad_d = build_sad(dual1(0.5))
        err_s = try
            localize(m_sad_d, MarzariVanderbilt(); tight...)
            nothing
        catch e
            e
        end
        @test err_s isa GaugeSensitivityError
        @test err_s.reason === :saddle_point

        @test_logs (:warn, r"saddle_point") localize(
            m_sad_d, MarzariVanderbilt(); tight..., ift_on_failure = :warn
        )

        if kgrid_sad == [4, 4, 1]
            U_opt_out = localize(m_sad_d, MarzariVanderbilt(); tight..., ift_check_minimum = false)
            dU_fd = fd4(λ -> localize(build_sad(λ), MarzariVanderbilt(); tight...), 0.5)
            @test isapprox(cpart(U_opt_out), dU_fd; rtol = 1.0e-10)

            m_sad0 = build_sad(0.5)
            U_sad0 = localize(m_sad0, MarzariVanderbilt(); tight...)
            mode = gauge_hessian_extremes(m_sad0, MarzariVanderbilt(), U_sad0; iterations = 64, eigenvector = true)
            @test mode.λ_min < -1.0e-3
            @test size(mode.v_min) == size(U_sad0)
            @test mode.residual < 1.0e-6
            U_step = similar(U_sad0)
            for ik in axes(U_sad0, 3)
                U_step[:, :, ik] = lowdin_orthonormalize(U_sad0[:, :, ik] .+ 0.25 .* mode.v_min[:, :, ik])
            end
            @test spread(m_sad0, U_step).Ω < spread(m_sad0, U_sad0).Ω - 1.0e-5
            U_escaped = localize(Model(m_sad0; gauges = U_step), MarzariVanderbilt(); tight...)
            @test spread(m_sad0, U_escaped).Ω < spread(m_sad0, U_sad0).Ω - 1.0e-3
            @test gauge_hessian_extremes(m_sad0, MarzariVanderbilt(), U_escaped)[1] >= -1.0e-12
        end
    end

    # --- SF-4 (g): Non-invariant downstream loss in `rrule(localize)` & entangled `ift_precondition` ---
    U_km3, pb_km3 = ChainRulesCore.rrule(
        localize, m_km3, MarzariVanderbilt(), ULayout(); tight..., ift_check_minimum = false
    )
    U_bar_bad = randn(rng, ComplexF64, size(U_km3))
    err_adj = try
        pb_km3(U_bar_bad)
        nothing
    catch e
        e
    end
    @test err_adj isa GaugeSensitivityError
    @test err_adj.reason === :rhs_not_in_range

    # Global-U(2)-invariant two-point overlap cotangent `∇_U ∑ Re tr(A_{kk'}† U_k U_{k'}†)` is consistent and passes
    nk_km3 = size(U_km3, 3)
    A_inv = randn(rng, ComplexF64, 2, 2, nk_km3, nk_km3)
    U_bar_inv = zero(U_km3)
    for ik in 1:nk_km3, ikp in 1:nk_km3
        Ak = A_inv[:, :, ik, ikp]
        U_bar_inv[:, :, ik] .+= Ak * U_km3[:, :, ikp]
        U_bar_inv[:, :, ikp] .+= Ak' * U_km3[:, :, ik]
    end
    _, mod_bar_ok, _, _ = pb_km3(U_bar_inv)
    @test all(isfinite, mod_bar_ok.overlaps)

    # Entangled `ift_precondition = true` matches unpreconditioned in both `rrule` and `frule` (including ZeroTangent fast path)
    m_ent = entangled_model(COUPLED_THETA)
    U_ent_r0, pb_ent_r0 = ChainRulesCore.rrule(
        localize, m_ent, MarzariVanderbilt(), XYLayout(); tight..., ift_precondition = false
    )
    U_ent_rp, pb_ent_rp = ChainRulesCore.rrule(
        localize, m_ent, MarzariVanderbilt(), XYLayout(); tight..., ift_precondition = true
    )
    U_bar_ent = randn(rng, ComplexF64, size(U_ent_r0))
    @test isapprox(pb_ent_rp(U_bar_ent)[2].overlaps, pb_ent_r0(U_bar_ent)[2].overlaps; rtol = 1.0e-9)
    U_ent_zf, dU_ent_zf = ChainRulesCore.frule(
        (NoTangent(), ZeroTangent(), NoTangent(), NoTangent()),
        localize, m_ent, MarzariVanderbilt(), XYLayout(); tight..., ift_precondition = true
    )
    @test isapprox(U_ent_zf, U_ent_rp; rtol = 1.0e-12) && iszero(dU_ent_zf)
end

@testitem "SF-5..SF-8: rotated-frame hamiltonian_bloch rrule, HamiltonianPosition, stencil chunks, and folded-centre VJP" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, ChainRulesCore
    using Wannier
    using Wannier: Vec3, Mat3, Model

    ref = coupled_reference()
    ref12 = [C[:, 1:2] for C in ref]
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0, max_iter = 10_000)
    θ0 = COUPLED_THETA
    kgrid = COUPLED_KGRID

    # --- SF-5 (N2c): Reverse-mode pullback through `subspace_hamiltonian` -> 3-arg `TightBindingModel` ---
    q = [Vec3(0.13, 0.27, 0.41), Vec3(-0.21, 0.17, -0.33)]
    w_loss = [0.7 -0.4; -1.1 0.9]
    Hsub(θ) = subspace_hamiltonian(coupled_tb(θ), kgrid; bands = 1:2, reference_states = ref12)
    pipe_n2c(θ) = begin
        m = coupled_model(θ; reference = ref)
        U = localize(m; tight...)
        tb = TightBindingModel(m, U, Hsub(θ))
        sum(w_loss .* interpolate(tb, BandEnergy(), q).band_energy)
    end

    d_fd = fd4(pipe_n2c, θ0)
    d_fwd = ForwardDiff.partials(pipe_n2c(dual1(θ0)), 1)
    @test isapprox(d_fwd, d_fd; rtol = 1.0e-10)

    # Legacy 2-arg keyword `rrule` with `hamiltonian_bloch !== nothing` must refuse loudly
    m0 = coupled_model(θ0; reference = ref)
    U0, loc_pb = ChainRulesCore.rrule(localize, m0, MarzariVanderbilt(), ULayout(); tight...)
    H0, hsub_pb = ChainRulesCore.rrule(subspace_hamiltonian, coupled_tb(θ0), kgrid; bands = 1:2, reference_states = ref12)
    @test_throws ArgumentError ChainRulesCore.rrule(TightBindingModel, m0, U0; hamiltonian_bloch = H0)

    # 3-arg positional `rrule` + `subspace_hamiltonian` pullback recovers 100% of dL/dθ
    tb0, tb_pb = ChainRulesCore.rrule(TightBindingModel, m0, U0, H0)
    _, interp_pb = ChainRulesCore.rrule(interpolate, tb0, (BandEnergy(),), q)
    _, tb_bar, _, _ = interp_pb((; band_energy = w_loss))
    _, mod_bar_tb, gauge_bar, hb_bar = tb_pb(tb_bar)
    _, mod_bar_loc, _, _ = loc_pb(gauge_bar)
    _, tb_in_bar, _ = hsub_pb(hb_bar)

    dM_dθ = cpart(coupled_model(dual1(θ0); reference = ref).overlaps)
    dHR_dθ = cpart(coupled_tb(dual1(θ0)).operators.hamiltonian.coefficients)
    d_rev = real(dot(mod_bar_loc.overlaps, dM_dθ)) +
        (mod_bar_tb.overlaps isa ChainRulesCore.AbstractZero ? 0.0 : real(dot(mod_bar_tb.overlaps, dM_dθ))) +
        real(dot(tb_in_bar.operators.hamiltonian.coefficients, dHR_dθ))
    @test isapprox(d_rev, d_fd; rtol = 1.0e-10)

    # --- SF-6 (N2a): `HamiltonianPosition` in a rotated Bloch frame ---
    md = coupled_model(dual1(θ0); reference = ref)
    Ud = localize(md; tight...)
    # Omitting `hamiltonian_bloch` when eigenvalues have poisoned NaN partials must throw ArgumentError
    @test_throws ArgumentError TightBindingModel(md, Ud; operators = (; hamiltonian_position = HamiltonianPosition()))

    # Supplying `hamiltonian_bloch` fixes both the rotated-frame primal (θ1 = θ0 + 0.2) and Dual derivative
    θ1 = θ0 + 0.2
    tb1 = coupled_tb(θ1)
    m1_rot = coupled_model(θ1; reference = ref)
    U1_rot = localize(m1_rot; tight...)
    H1_rot = Hsub(θ1)
    tb_hp_rot = TightBindingModel(m1_rot, U1_rot; hamiltonian_bloch = H1_rot, operators = (; hamiltonian_position = HamiltonianPosition()))

    kpts = Wannier.uniform_kpoints(kgrid)
    C_eig, _ = Wannier._tb_bloch_states(tb1, 1:2, kpts)
    C_ref, _ = Wannier._tb_bloch_states(tb1, 1:2, kpts; reference_states = ref12)
    m1_eig = Wannier.Model(tb1, kgrid; bands = 1:2, projections = [1, 2])
    U1_eig = similar(U1_rot)
    for ik in eachindex(kpts)
        U1_eig[:, :, ik] = (C_eig[ik]' * C_ref[ik]) * U1_rot[:, :, ik]
    end
    tb_hp_eig = TightBindingModel(m1_eig, U1_eig; operators = (; hamiltonian_position = HamiltonianPosition()))
    @test isapprox(
        tb_hp_rot.operators.hamiltonian_position.coefficients,
        tb_hp_eig.operators.hamiltonian_position.coefficients;
        rtol = 1.0e-12,
    )

    # Dual derivative of diagonal (phase-invariant) R-space elements vs fd4 + ComplexF64 overlaps promotion
    hp_diag(θ) = begin
        m = coupled_model(θ; reference = ref)
        U = localize(m; tight...)
        c = TightBindingModel(m, U; hamiltonian_bloch = Hsub(θ), operators = (; hamiltonian_position = HamiltonianPosition())).operators.hamiltonian_position.coefficients
        cat((c[n, n, :, :] for n in 1:2)...; dims = 3)
    end
    d_hp_ad = cpart(hp_diag(dual1(θ0)))
    d_hp_fd = fd4(hp_diag, θ0)
    @test all(z -> isfinite(real(z)) && isfinite(imag(z)), d_hp_ad)
    @test isapprox(d_hp_ad, d_hp_fd; rtol = 1.0e-9)

    # ComplexF64 overlaps + Dual H_sub promotion check
    Hkb_prom = Wannier._hamiltonian_times_position_kspace(
        m0.overlaps, m0.kneighbors.kpb_k, m0.kneighbors.kpb_G, Hsub(dual1(θ0))
    )
    @test all(z -> isfinite(ForwardDiff.partials(real(z), 1)), Hkb_prom)

    # --- SF-7 (N5b): Multi-column `ForwardDiff.jacobian` on anisotropic `4×4×2` fcc & bcc stencils ---
    L_fcc = 0.5 .* [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0] .* 5.4
    L_bcc = 0.5 .* [-1.0 1.0 1.0; 1.0 -1.0 1.0; 1.0 1.0 -1.0] .* 4.0
    S_xy = [0.0 0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0]
    S_zz = [0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 1.0]
    S_yz = [0.0 0.0 0.0; 0.0 0.0 0.5; 0.0 0.5 0.0]
    S_bad = [1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
    mesh_coords_ks(ks) = [
        round.(Int, ks.kgrid .* (inv(Mat3(ForwardDiff.value.(ks.recip_lattice))) * Vec3(ForwardDiff.value.(b))))
            for b in ks.bvectors
    ]
    for (L_lat, kg_lat, S_a, S_b, check_fd, check_bad) in (
            (L_fcc, [4, 4, 2], S_xy, S_zz, false, true),
            (L_fcc, [4, 4, 4], S_xy, S_yz, false, true),
            (COUPLED_LATTICE, [3, 3, 2], S_xy, S_yz, true, false),
        )
        kpts_lat = Wannier.uniform_kpoints(kg_lat)
        build_ks(p) = begin
            T = eltype(p)
            L = (Mat3{T}(I) + p[1] .* Mat3{T}(S_a) + p[2] .* Mat3{T}(S_b)) * Mat3{T}(L_lat)
            Wannier.kspace_stencil(
                Wannier.reciprocal_lattice(L), kg_lat, kpts_lat, Wannier.FirstOrderKSpaceStencil()
            )
        end
        w_vec(p) = build_ks(p).bweights
        dw_col1_n1 = ForwardDiff.derivative(ε -> w_vec([ε, 0.0]), 0.0)
        dw_col2_n1 = ForwardDiff.derivative(ε -> w_vec([0.0, ε]), 0.0)
        J_n2 = ForwardDiff.jacobian(w_vec, [0.0, 0.0])
        @test isapprox(J_n2[:, 1], dw_col1_n1; atol = 1.0e-13, rtol = 1.0e-12)
        @test isapprox(J_n2[:, 2], dw_col2_n1; atol = 1.0e-13, rtol = 1.0e-12)

        if check_fd
            ks0 = build_ks([0.0, 0.0])
            ksp = build_ks([1.0e-4, 0.0])
            ksm = build_ks([-1.0e-4, 0.0])
            c0, cp, cm = mesh_coords_ks(ks0), mesh_coords_ks(ksp), mesh_coords_ks(ksm)
            dw_fd = [
                (ksp.bweights[findfirst(==(c), cp)] - ksm.bweights[findfirst(==(c), cm)]) / 2.0e-4
                    for c in c0
            ]
            @test isapprox(dw_col1_n1, dw_fd; rtol = 1.0e-8)
        end

        if check_bad
            # Inconsistent strain in slot 1 MUST still throw under `:none`, while `:smooth` augments cleanly
            @test_throws ArgumentError ForwardDiff.jacobian([0.0, 0.0]) do p
                T = eltype(p)
                L = (Mat3{T}(I) + p[1] .* Mat3{T}(S_bad) + p[2] .* Mat3{T}(S_a)) * Mat3{T}(L_lat)
                Wannier.kspace_stencil(
                    Wannier.reciprocal_lattice(L), kg_lat, kpts_lat, Wannier.FirstOrderKSpaceStencil();
                    shell_continuation = :none,
                ).bweights
            end
            J_sm = ForwardDiff.jacobian([0.0, 0.0]) do p
                T = eltype(p)
                L = (Mat3{T}(I) + p[1] .* Mat3{T}(S_bad) + p[2] .* Mat3{T}(S_a)) * Mat3{T}(L_lat)
                ks = Wannier.kspace_stencil(
                    Wannier.reciprocal_lattice(L), kg_lat, kpts_lat, Wannier.FirstOrderKSpaceStencil();
                    shell_continuation = :smooth,
                )
                vec(sum(w * b * b' for (b, w) in zip(ks.bvectors, ks.bweights)))
            end
            @test norm(J_sm) < 1.0e-10
        end
    end

    # --- SF-8 (N6f): Reverse-mode strain cotangent with supercell-folded centre ---
    L2 = COUPLED_LATTICE * [1 1 0; 0 1 0; 0 0 1]
    Sstrain = [0.02 0.01 -0.005; 0.01 -0.015 0.02; -0.005 0.02 0.01]
    off = Vec3(0.05, -0.03, 0.02)
    τ2 = L2 * [0.37 + 1.0, 0.21 + 1.0, 0.13]
    targets_fold = [Vec3(0.05, -0.03, 0.02), Vec3(τ2...) + off]
    obj_fold = ConstrainedCenters(StengelSpaldin(), targets_fold, 0.5)
    strained_fold(ε) = coupled_model(θ0; reference = ref, lattice = deformed_lattice(ε, Sstrain; lattice = L2), shift = (1.0, 1.0, 0.0))

    NK = prod(kgrid)
    Aproj = randn(Random.Xoshiro(20261117), ComplexF64, 2, 2, NK, NK)
    L_proj(U) = sum(real(dot(Aproj[:, :, k, kp], U[:, :, k] * U[:, :, kp]')) for k in 1:NK, kp in 1:NK)
    grad_L_proj(U) = begin
        G = zero(U)
        for k in 1:NK, kp in 1:NK
            A = Aproj[:, :, k, kp]
            G[:, :, k] .+= A * U[:, :, kp]
            G[:, :, kp] .+= A' * U[:, :, k]
        end
        G
    end

    m_f0 = strained_fold(0.0)
    U_f0, pb_fold = ChainRulesCore.rrule(localize, m_f0, obj_fold, ULayout(); tight...)
    ks_bar = pb_fold(grad_L_proj(U_f0))[2].kneighbors.kstencil
    @test !(ks_bar.recip_lattice isa ChainRulesCore.AbstractZero)
    @test norm(ks_bar.recip_lattice) > 1.0e-4

    m_fd1 = strained_fold(dual1(0.0))
    st_d = m_fd1.kneighbors.kstencil
    db = [ForwardDiff.partials.(b, 1) for b in st_d.bvectors]
    dw = ForwardDiff.partials.(st_d.bweights, 1)
    drecip = ForwardDiff.partials.(st_d.recip_lattice, 1)
    dL_rev = sum(dot(g, d) for (g, d) in zip(ks_bar.bvectors, db)) +
        dot(ks_bar.bweights, dw) + sum(ks_bar.recip_lattice .* drecip)
    dL_fwd = ForwardDiff.partials(L_proj(localize(m_fd1, obj_fold, ULayout(); tight...)), 1)
    dL_fd = fd4(ε -> L_proj(localize(strained_fold(ε), obj_fold, ULayout(); tight...)), 0.0, 2.0e-3)
    @test isapprox(dL_rev, dL_fwd; rtol = 1.0e-10)
    @test isapprox(dL_rev, dL_fd; rtol = 1.0e-8)
end

@testitem "SF-9..SF-12: tiny Hessian extremes, PCG nullspace, deg_tol scaling, HVP symmetry, and projected/CC checks" setup = [ADFixtures] begin
    using LinearAlgebra, Random
    using ForwardDiff, ChainRulesCore
    using Wannier
    using Wannier: Vec3, Mat3, Model, GaugeSensitivityError
    using Wannier.AnalyticModels

    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    ref = coupled_reference()
    ref12 = [C[:, 1:2] for C in ref]
    θ0 = COUPLED_THETA

    # --- SF-9 (N6b / N6c): `gauge_hessian_extremes` at d=0 and d=2 < iterations, plus PCG null-space ---
    tb_sc = coupled_tb(θ0; lattice = 3.2 * Matrix(1.0I, 3, 3))
    m_d0 = Model(tb_sc, [1, 1, 1]; bands = 1:1, projections = [1])
    ext0 = gauge_hessian_extremes(m_d0, MarzariVanderbilt(), m_d0.gauges)
    @test all(isnan, ext0)
    ext0_v = gauge_hessian_extremes(m_d0, MarzariVanderbilt(), m_d0.gauges; eigenvector = true)
    @test isnan(ext0_v.λ_min) && size(ext0_v.v_min) == size(m_d0.gauges)

    m_d2 = Model(tb_sc, [1, 1, 1]; bands = 1:2, projections = [1, 2])
    lmin2, lmax2 = gauge_hessian_extremes(m_d2, MarzariVanderbilt(), m_d2.gauges; iterations = 80)
    @test isapprox(lmin2, 2.786075; atol = 2.0e-3)
    @test isapprox(lmax2, 2.787308; atol = 2.0e-3)

    # N6c: PCG with pure and mixed null-space RHS raises `:rhs_not_in_range` and truncated PCG omits false hint
    km_tb = TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5))
    m_km3 = Model(km_tb, [3, 3, 1]; bands = 1:2, projections = 3:4)
    U_km3 = localize(m_km3, MarzariVanderbilt(); tight...)
    P_km = Wannier.LaplacianPreconditioner(m_km3, 10 * spread(m_km3, U_km3).Ω / 2)
    ws_km = Wannier._build_hvp_workspace(m_km3, MarzariVanderbilt(), U_km3)
    hvp_km!(o, x) = Wannier._riemannian_hvp_isolated!(o, ws_km, MarzariVanderbilt(), U_km3, x)
    b_ker = zeros(ComplexF64, size(U_km3))
    for ik in axes(U_km3, 3)
        b_ker[:, :, ik] = [0.0 0.5 + 0.3im; -0.5 + 0.3im 0.0]
    end
    Wannier.project_horizontal!(b_ker)
    rng = Random.Xoshiro(909)
    b_ran = similar(b_ker)
    hvp_km!(b_ran, Wannier.project_horizontal!(randn(rng, ComplexF64, size(U_km3))))
    Wannier.project_horizontal!(b_ran)
    res_pcg_mix = Wannier.solve_gauge_sensitivity(hvp_km!, b_ran .+ b_ker; preconditioner = P_km, warn = false)
    @test res_pcg_mix.converged
    @test isapprox(res_pcg_mix.inconsistency, norm(b_ker) / norm(b_ran .+ b_ker); rtol = 1.0e-5)
    err_pcg = try
        Wannier._check_sensitivity_solve(res_pcg_mix, :error; consistency_rtol = 1.0e-6, preconditioned = true, isolated = true)
        nothing
    catch e
        e
    end
    @test err_pcg isa GaugeSensitivityError && err_pcg.reason === :rhs_not_in_range

    res_pcg_trunc = Wannier.solve_gauge_sensitivity(hvp_km!, b_ran; preconditioner = P_km, max_iter = 1, rtol = 1.0e-15, warn = false)
    err_trunc = try
        Wannier._check_sensitivity_solve(res_pcg_trunc, :error; preconditioned = true, isolated = true)
        nothing
    catch e
        e
    end
    @test err_trunc isa GaugeSensitivityError && !occursin("ift_precondition = true", err_trunc.message)

    # --- SF-10 (L4): Scale-invariant `deg_tol` across s ∈ {1e-3, 1.0, 1e3} & s=1e-3 conical guard ---
    for δ_rel in (1.0e-12, 1.0e-8)
        vals_by_s = map((1.0e-3, 1.0, 1.0e3)) do s
            H_d = Hermitian(Complex{D1}[
                Complex(D1(s * 1.0, ForwardDiff.Partials((0.0,))), D1(0.0))          Complex(D1(0.0, ForwardDiff.Partials((s * 1.0,))), D1(0.0));
                Complex(D1(0.0, ForwardDiff.Partials((s * 1.0,))), D1(0.0))          Complex(D1(s * (1.0 + δ_rel), ForwardDiff.Partials((0.0,))), D1(0.0))
            ])
            F = Wannier._hermitian_eigen(H_d)
            ForwardDiff.partials.(F.values, 1) ./ s
        end
        @test isapprox(vals_by_s[1], vals_by_s[2]; atol = 1.0e-12)
        @test isapprox(vals_by_s[3], vals_by_s[2]; atol = 1.0e-12)
    end

    # Small-scale s = 1e-3 non-commuting 2D conical intersection MUST still throw ArgumentError
    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    s_small = 1.0e-3
    H_cone_small = Hermitian(Complex{D2}[
        Complex(D2(s_small, ForwardDiff.Partials((s_small, 0.0))), D2(0.0))   Complex(D2(0.0, ForwardDiff.Partials((0.0, s_small))), D2(0.0));
        Complex(D2(0.0, ForwardDiff.Partials((0.0, s_small))), D2(0.0))       Complex(D2(s_small, ForwardDiff.Partials((-s_small, 0.0))), D2(0.0))
    ])
    @test_throws ArgumentError Wannier._hermitian_eigen(H_cone_small)

    # --- SF-11 (N6a & g2): Loose `g_tol` refusal + off-stationary two-sided HVP symmetry ---
    err_loose = try
        localize(coupled_model(dual1(θ0); reference = ref); g_tol = 1.0e-2, max_iter = 1, show_every = 0)
        nothing
    catch e
        e
    end
    @test err_loose isa GaugeSensitivityError && err_loose.reason === :primal_not_stationary
    @test occursin("ift_stationarity_tol", err_loose.message)

    # Off-stationary isolated & entangled HVP symmetry `<X, H[Y]> == <Y, H[X]>` on unprojected random inputs
    m_iso0 = coupled_model(θ0; reference = ref)
    U_off_iso = similar(m_iso0.gauges)
    for ik in axes(U_off_iso, 3)
        U_off_iso[:, :, ik] = lowdin_orthonormalize(randn(rng, ComplexF64, 2, 2))
    end
    ws_off_iso = Wannier._build_hvp_workspace(m_iso0, MarzariVanderbilt(), U_off_iso)
    X_iso, Y_iso = randn(rng, ComplexF64, size(U_off_iso)), randn(rng, ComplexF64, size(U_off_iso))
    HX_iso, HY_iso = similar(X_iso), similar(Y_iso)
    Wannier._riemannian_hvp_isolated!(HX_iso, ws_off_iso, MarzariVanderbilt(), U_off_iso, X_iso)
    Wannier._riemannian_hvp_isolated!(HY_iso, ws_off_iso, MarzariVanderbilt(), U_off_iso, Y_iso)
    @test isapprox(real(dot(X_iso, HY_iso)), real(dot(Y_iso, HX_iso)); atol = 1.0e-14, rtol = 1.0e-13)

    m_ent0 = entangled_model(θ0)
    U_off_ent = localize(
        m_ent0, MarzariVanderbilt(), XYLayout();
        max_iter = 2, g_tol = 1.0e-15, spread_tol = 0.0, show_every = 0,
    )
    ws_off_ent = Wannier._build_hvp_workspace(m_ent0, MarzariVanderbilt(), U_off_ent)
    X_ent, Y_ent = randn(rng, ComplexF64, size(U_off_ent)), randn(rng, ComplexF64, size(U_off_ent))
    HX_ent, HY_ent = similar(X_ent), similar(Y_ent)
    Wannier._riemannian_hvp_stiefel!(HX_ent, ws_off_ent, m_ent0, MarzariVanderbilt(), U_off_ent, X_ent)
    Wannier._riemannian_hvp_stiefel!(HY_ent, ws_off_ent, m_ent0, MarzariVanderbilt(), U_off_ent, Y_ent)
    @test isapprox(real(dot(X_ent, HY_ent)), real(dot(Y_ent, HX_ent)); atol = 1.0e-14, rtol = 1.0e-13)

    # --- SF-12: Unlocalized projected-frame TB, commutator identity, entangled CC & solve_zero sentinel ---
    Hsub_c(θ) = subspace_hamiltonian(coupled_tb(θ), COUPLED_KGRID; bands = 1:2, reference_states = ref12)
    proj_tb_H(θ) = begin
        m = coupled_model(θ; reference = ref)
        TightBindingModel(m, m.gauges, Hsub_c(θ)).operators.hamiltonian.coefficients
    end
    @test isapprox(cpart(proj_tb_H(dual1(θ0))), fd4(proj_tb_H, θ0); rtol = 1.0e-10)

    # Exact Wannier-gauge commutator split `dH_W(k) = U*† dH_sub(k) U* + [H_W(k), W*]`
    md_c = coupled_model(dual1(θ0); reference = ref)
    Ud_c = localize(md_c; tight...)
    U0_c, dU_c = cvalue(Ud_c), cpart(Ud_c)
    Hd_c = Hsub_c(dual1(θ0)).values
    H0_c, dH_c = cvalue(Hd_c), cpart(Hd_c)
    for ik in axes(U0_c, 3)
        Uk, dUk = U0_c[:, :, ik], dU_c[:, :, ik]
        Hk, dHk = H0_c[:, :, ik], dH_c[:, :, ik]
        Wk = Uk' * dUk
        HW_k = Uk' * Hk * Uk
        dHW_direct = cpart(Ud_c[:, :, ik]' * Hd_c[:, :, ik] * Ud_c[:, :, ik])
        dHW_split = Uk' * dHk * Uk + (HW_k * Wk - Wk * HW_k)
        @test norm(dHW_direct - dHW_split) < 1.0e-14
    end

    # Entangled XYLayout `ConstrainedCenters` AD vs fd4 + frozen-gauge (`solve_zero`) sentinel
    targets_ent = [Vec3(0.05, -0.03, 0.02), Vec3(1.2, 0.5, 0.4)]
    for base_obj in (MarzariVanderbilt(), StengelSpaldin())
        obj_cc = ConstrainedCenters(base_obj, targets_ent, 0.5)
        ent_centers(θ) = begin
            m = entangled_model(θ)
            U = localize(m, obj_cc, XYLayout(); tight...)
            reduce(vcat, center(m.kneighbors, m.overlaps, U))
        end
        dc_ad = rpart(ent_centers(dual1(θ0)))
        dc_fd = fd4(ent_centers, θ0)
        @test isapprox(dc_ad, dc_fd; rtol = 1.0e-9)

        # `solve_zero` sentinel: frozen-gauge derivative must be wrong by > 50%
        U_ent_star = localize(m_ent0, obj_cc, XYLayout(); tight...)
        m_ent_d = entangled_model(dual1(θ0))
        dc_frozen = rpart(reduce(vcat, center(m_ent_d.kneighbors, m_ent_d.overlaps, U_ent_star)))
        @test norm(dc_frozen - dc_fd) / norm(dc_fd) > 0.5
    end
end
