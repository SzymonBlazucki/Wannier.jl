@testitem "Isolated IFT, elementwise BerryCurvature, Kramers QHZ, and all 5 objectives" begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier
    import Wannier: Model, uniform_kpoints, Vec3
    using Wannier.AnalyticModels

    fd4(f, x, h = 1.5e-3) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)
    extract_d1(A) = map(z -> Complex(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), A)
    extract_r1(A) = map(x -> ForwardDiff.partials(x, 1), A)
    opt_kw = (; show_every = 0, g_tol = 1.0e-14, spread_tol = 0.0)

    # --- 1. Kane–Mele isolated manifold: dU*, BandEnergy, BandVelocity, elementwise BerryCurvature ---
    kgrid_km = [4, 4, 1]
    km0 = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    tb0 = TightBindingModel(km0)
    kpts_km = uniform_kpoints(kgrid_km)
    C0_km, _ = Wannier._tb_bloch_states(tb0, 1:2, kpts_km)

    build_km(λ_v) = begin
        km = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = λ_v)
        Model(TightBindingModel(km), kgrid_km; bands = 1:2, projections = 3:4, reference_states = C0_km)
    end

    λ0 = 0.5
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    model_dual = build_km(D1(λ0, ForwardDiff.Partials((1.0,))))
    # Spin-diagonal Kane–Mele stationary point is a Palais saddle under spin-mixing modes;
    # `dλ_v` preserves S_z, so opt out of the minimum check to differentiate the symmetric branch.
    U_dual = localize(model_dual, MarzariVanderbilt(); opt_kw..., ift_check_minimum = false)
    dU_ad = extract_d1(U_dual)
    dU_fd = fd4(λ -> localize(build_km(λ), MarzariVanderbilt(); opt_kw...), λ0)
    @test isapprox(dU_ad, dU_fd; rtol = 1.0e-10)

    qpts_km = [Vec3(0.15, 0.27, 0.0), Vec3(-0.15, -0.27, 0.0), Vec3(0.31, -0.19, 0.0)]
    obs_km = (BandEnergy(), BandVelocity(), BerryCurvature())
    tb_dual = TightBindingModel(model_dual, U_dual; operators = (; berry_connection = BerryConnection()))
    interp_dual = interpolate(tb_dual, obs_km, qpts_km)

    eval_km_interp(λ) = begin
        m = build_km(λ)
        U = localize(m, MarzariVanderbilt(); opt_kw...)
        tb = TightBindingModel(m, U; operators = (; berry_connection = BerryConnection()))
        interpolate(tb, obs_km, qpts_km)
    end
    dE_fd = fd4(λ -> eval_km_interp(λ).band_energy, λ0)
    dV_fd = fd4(λ -> eval_km_interp(λ).band_velocity, λ0)
    dOmega_fd = fd4(λ -> eval_km_interp(λ).berry_curvature, λ0)

    @test isapprox(extract_r1(interp_dual.band_energy), dE_fd; rtol = 1.0e-10)
    @test isapprox(extract_r1(interp_dual.band_velocity), dV_fd; rtol = 1.0e-10)
    # Elementwise band-resolved Berry curvature check (individual bands have O(1) nonzero Ω_xy!)
    dOmega_ad = extract_r1(interp_dual.berry_curvature)
    @test maximum(abs, dOmega_ad) > 1.0e-2
    @test isapprox(dOmega_ad, dOmega_fd; rtol = 1.0e-10)
    # Time-reversal oddness on P-broken Kane–Mele: ∑_n Ω_n(q) + ∑_n Ω_n(-q) = 0
    @test maximum(abs, sum(dOmega_ad[:, :, :, 1]; dims = 3) .+ sum(dOmega_ad[:, :, :, 2]; dims = 3)) < 1.0e-12

    # --- 2. All 5 Objective Families on Kane–Mele + 3D Degenerate Occupied BerryCurvature ---
    targets_km = [Vec3(0.05, -0.03, 0.0), Vec3(-0.02, 0.04, 0.0)]
    objectives_to_test = [
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(; centering = :actual),
        ConstrainedCenters(MarzariVanderbilt(), targets_km, 0.5),
        ConstrainedCenters(StengelSpaldin(), targets_km, 0.5),
        ConstrainedCenters(Frechet(), targets_km, 0.5),
    ]

    to_horiz_W(U_ref, dU) = begin
        W = similar(dU)
        for ik in axes(U_ref, 3)
            W[:, :, ik] = U_ref[:, :, ik]' * dU[:, :, ik]
        end
        Wannier.project_horizontal!(W)
    end

    for obj in objectives_to_test
        U_d = localize(
            build_km(D1(λ0, ForwardDiff.Partials((1.0,)))), obj;
            opt_kw..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15, ift_check_minimum = false,
        )
        U_0 = map(z -> Complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), U_d)
        dU_obj_ad = extract_d1(U_d)
        @test norm(dU_obj_ad) > 1.0e-3
        dU_obj_fd = fd4(λ -> localize(build_km(λ), obj; opt_kw...), λ0, 2.5e-3)
        @test isapprox(to_horiz_W(U_0, dU_obj_ad), to_horiz_W(U_0, dU_obj_fd); rtol = 1.0e-10)
    end

    # Break PT cancellation while keeping exact 2-fold occupied band degeneracy in 3D:
    # Two identical copies of 3D QWZ (I_2 ⊗ H_QWZ(k; m)) have E_1(k) ≡ E_2(k) everywhere
    # AND O(1) nonzero occupied BerryCurvature (LVTS12 and WYSV06)!
    kgrid_qhz = [3, 3, 3]
    kpts_qhz = uniform_kpoints(kgrid_qhz)
    m0 = -4.0
    function build_spin_deg_qwz_tb(m_val)
        T = typeof(float(m_val))
        CT = Complex{T}
        lat = Wannier.Mat3{T}(1, 0, 0, 0, 1, 0, 0, 0, 1)
        cryst = Wannier.Crystal{T}(lat, [Vec3{T}(0, 0, 0)], [1], ["H"])
        Rvecs = [
            Vec3(0, 0, 0),
            Vec3(1, 0, 0), Vec3(-1, 0, 0),
            Vec3(0, 1, 0), Vec3(0, -1, 0),
            Vec3(0, 0, 1), Vec3(0, 0, -1),
        ]
        Rdom = Wannier.RSpaceDomain(lat, Rvecs)
        r_idx(rx, ry, rz) = findfirst(==(Vec3(rx, ry, rz)), Rdom.vectors)
        H_R = zeros(CT, 4, 4, length(Rdom))
        σx = CT[0 1; 1 0]
        σy = CT[0 -im; im 0]
        σz = CT[1 0; 0 -1]
        H_R[:, :, r_idx(0, 0, 0)] .= kron(Matrix{CT}(I, 2, 2), m_val .* σz)
        H_R[:, :, r_idx(1, 0, 0)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz .- (0.5im) .* σx)
        H_R[:, :, r_idx(-1, 0, 0)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz .+ (0.5im) .* σx)
        H_R[:, :, r_idx(0, 1, 0)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz .- (0.5im) .* σy)
        H_R[:, :, r_idx(0, -1, 0)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz .+ (0.5im) .* σy)
        H_R[:, :, r_idx(0, 0, 1)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz)
        H_R[:, :, r_idx(0, 0, -1)] .= kron(Matrix{CT}(I, 2, 2), 0.5 .* σz)
        centers = [
            Vec3{T}(0, 0, 0),
            Vec3{T}(0, 0, 0),
            Vec3{T}(3 // 10, 2 // 10, 1 // 10),
            Vec3{T}(3 // 10, 2 // 10, 1 // 10),
        ]
        ops = (; hamiltonian = Wannier.WannierOperator(H_R, Wannier.Scalar(), Rdom; hermitian = true))
        return TightBindingModel(cryst, centers, Rdom, ops, nothing)
    end

    tb_qwz0 = build_spin_deg_qwz_tb(m0)
    C0_qwz, _ = Wannier._tb_bloch_states(tb_qwz0, 1:2, kpts_qhz)
    build_qwz_mod(m_val) = Model(
        build_spin_deg_qwz_tb(m_val), kgrid_qhz;
        bands = 1:2, projections = [1, 3], reference_states = C0_qwz,
    )

    qpts_qhz = [Vec3(0.13, 0.29, 0.41), Vec3(-0.21, 0.17, -0.33)]
    obs_qhz = (
        BerryCurvature(0.0; formulation = LVTS12()),
        BerryCurvature(0.0; formulation = WYSV06()),
    )
    m_qwz_dual = build_qwz_mod(D1(m0, ForwardDiff.Partials((1.0,))))
    # `I_2 ⊗ H_QWZ` has an exact SU(2) spin-rotation valley (`λ_min = 0`) preserved by `dm`
    U_qwz_dual = localize(
        m_qwz_dual, MarzariVanderbilt();
        g_tol = 1.0e-14, spread_tol = 0.0, ift_check_minimum = false,
    )
    tb_qwz_dual = TightBindingModel(m_qwz_dual, U_qwz_dual; operators = (; berry_connection = BerryConnection()))
    bc_lvts_dual = interpolate(tb_qwz_dual, obs_qhz[1], qpts_qhz).berry_curvature
    bc_wysv_dual = interpolate(tb_qwz_dual, obs_qhz[2], qpts_qhz).berry_curvature
    @test all(x -> isfinite(ForwardDiff.value(x)) && isfinite(ForwardDiff.partials(x, 1)), bc_lvts_dual)
    @test all(x -> isfinite(ForwardDiff.value(x)) && isfinite(ForwardDiff.partials(x, 1)), bc_wysv_dual)
    dOmega_lvts_ad = extract_r1(bc_lvts_dual)
    dOmega_wysv_ad = extract_r1(bc_wysv_dual)
    @test maximum(abs, dOmega_lvts_ad) > 1.0e-3

    eval_qwz_bc(m) = begin
        mod_m = build_qwz_mod(m)
        U_m = localize(mod_m, MarzariVanderbilt(); opt_kw...)
        tb_m = TightBindingModel(mod_m, U_m; operators = (; berry_connection = BerryConnection()))
        (
            lvts = interpolate(tb_m, obs_qhz[1], qpts_qhz).berry_curvature,
            wysv = interpolate(tb_m, obs_qhz[2], qpts_qhz).berry_curvature,
        )
    end
    @test isapprox(dOmega_lvts_ad, fd4(m -> eval_qwz_bc(m).lvts, m0); rtol = 1.0e-10)
    @test isapprox(dOmega_wysv_ad, fd4(m -> eval_qwz_bc(m).wysv, m0); rtol = 1.0e-10)
end

@testitem "Entangled & frozen-window HVP symmetry, IFT, N=3 Jacobian, allocations, and saddle guard" begin
    using LinearAlgebra
    using Random
    using ForwardDiff
    using Wannier
    using Wannier.Datasets
    using Wannier.AnalyticModels
    import Wannier: Model, Vec3, Mat3, Crystal, KSpaceStencil, KpointNeighbors,
        project_horizontal!, project_stiefel_horizontal!, solve_gauge_sensitivity,
        _build_hvp_workspace, _riemannian_hvp_isolated!, _riemannian_hvp_stiefel!

    fd4(f, x, h = 1.5e-3) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)
    opt_kw = (; show_every = 0, g_tol = 1.0e-14, spread_tol = 0.0)

    # --- 1. Entangled + frozen inner/outer window on graphene_coarse ---
    si_model = read_w90(dataset"graphene_coarse/graphene")
    _, incl_win = Wannier.disentanglement_states(si_model.eigenvalues; dis_win_max = 8.0)
    si_model.included_states .= incl_win
    @test !Wannier.isisolated(si_model)
    @test any(si_model.frozen_states)
    @test !all(si_model.included_states)

    U_si = localize(si_model; opt_kw...)
    rng = MersenneTwister(2026)

    # Verify frozen-window tangent projector kills excluded rows and preserves U_froz * U_froz' = I
    ξ1 = project_stiefel_horizontal!(
        randn(rng, ComplexF64, size(U_si)), U_si, si_model.frozen_states, si_model.included_states
    )
    ξ2 = project_stiefel_horizontal!(
        randn(rng, ComplexF64, size(U_si)), U_si, si_model.frozen_states, si_model.included_states
    )
    for ik in axes(U_si, 3)
        Uk = U_si[:, :, ik]
        ξk = ξ1[:, :, ik]
        @test norm(Uk' * ξk + ξk' * Uk) < 1.0e-13
        @test all(iszero, ξk[.!si_model.included_states[:, ik], :])
        f = si_model.frozen_states[:, ik]
        if any(f)
            dP_froz = ξk[f, :] * Uk[f, :]' + Uk[f, :] * ξk[f, :]'
            @test norm(dP_froz) < 1.0e-13
        end
    end

    # Verify exact Riemannian Hessian self-adjointness on M_froz (requires Weingarten curvature!)
    hvp_ws_si = _build_hvp_workspace(si_model, MarzariVanderbilt(), U_si)
    Hξ1 = similar(ξ1)
    Hξ2 = similar(ξ2)
    _riemannian_hvp_stiefel!(Hξ1, hvp_ws_si, si_model, MarzariVanderbilt(), U_si, ξ1)
    _riemannian_hvp_stiefel!(Hξ2, hvp_ws_si, si_model, MarzariVanderbilt(), U_si, ξ2)
    @test isapprox(real(dot(ξ1, Hξ2)), real(dot(Hξ1, ξ2)); rtol = 1.0e-13)

    # Perturb overlaps and in-plane lattice strain simultaneously while preserving outer/frozen masks
    nb_si, nw_si, nk_si = size(U_si)
    S_gens = [
        begin
            A = randn(rng, ComplexF64, nb_si, nb_si)
            0.5 * (A - A')
        end for _ in 1:nk_si
    ]
    strain_dir = Mat3(
        0.02, 0.005, 0.0,
        0.005, -0.015, 0.0,
        0.0, 0.0, 0.0,
    )
    cayley_u(S_sub, ε_val) = (I + (ε_val / 2) .* S_sub) / (I - (ε_val / 2) .* S_sub)
    function build_strained_si(ε)
        T = typeof(ε)
        cryst = Crystal{T}(
            Mat3{T}(si_model.crystal.lattice),
            [Vec3{T}(p) for p in si_model.crystal.atom_positions],
            si_model.crystal.atom_numbers,
            si_model.crystal.atom_labels,
        )
        kn = KpointNeighbors{T}(si_model.kneighbors)
        M_pert = Array{Complex{T}, 4}(undef, size(si_model.overlaps))
        for ik in 1:nk_si
            f = si_model.frozen_states[:, ik]
            incl = si_model.included_states[:, ik]
            act = incl .& .!f
            excl = .!incl
            Bk_blk = zeros(Complex{T}, nb_si, nb_si)
            any(f) && (Bk_blk[f, f] .= cayley_u(S_gens[ik][f, f], ε))
            any(act) && (Bk_blk[act, act] .= cayley_u(S_gens[ik][act, act], ε))
            for j in findall(excl)
                Bk_blk[j, j] = one(Complex{T})
            end
            for ib in axes(si_model.overlaps, 3)
                ikpb = si_model.kneighbors.kpb_k[ib, ik]
                f2 = si_model.frozen_states[:, ikpb]
                incl2 = si_model.included_states[:, ikpb]
                act2 = incl2 .& .!f2
                excl2 = .!incl2
                Bk2 = zeros(Complex{T}, nb_si, nb_si)
                any(f2) && (Bk2[f2, f2] .= cayley_u(S_gens[ikpb][f2, f2], ε))
                any(act2) && (Bk2[act2, act2] .= cayley_u(S_gens[ikpb][act2, act2], ε))
                for j in findall(excl2)
                    Bk2[j, j] = one(Complex{T})
                end
                M_pert[:, :, ib, ik] .= Bk_blk' * si_model.overlaps[:, :, ib, ik] * Bk2
            end
        end
        U_init = Array{Complex{T}, 3}(U_si)
        for ik in 1:nk_si
            f = si_model.frozen_states[:, ik]
            incl = si_model.included_states[:, ik]
            act = incl .& .!f
            excl = .!incl
            Bk_blk = zeros(Complex{T}, nb_si, nb_si)
            any(f) && (Bk_blk[f, f] .= cayley_u(S_gens[ik][f, f], ε))
            any(act) && (Bk_blk[act, act] .= cayley_u(S_gens[ik][act, act], ε))
            for j in findall(excl)
                Bk_blk[j, j] = one(Complex{T})
            end
            U_init[:, :, ik] .= Bk_blk' * U_si[:, :, ik]
        end
        return Model(cryst, kn, M_pert, U_init, Matrix{T}(si_model.eigenvalues), si_model.frozen_states, si_model.included_states)
    end

    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    U_si_dual = localize(
        build_strained_si(D1(0.0, ForwardDiff.Partials((1.0,))));
        opt_kw..., ift_rtol = 1.0e-13, ift_atol = 1.0e-15,
    )
    dU_si_ad = map(z -> Complex(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), U_si_dual)
    dU_si_fd = fd4(ε -> localize(build_strained_si(ε); opt_kw...), 0.0)
    project_stiefel_horizontal!(dU_si_fd, U_si, si_model.frozen_states, si_model.included_states)
    @test isapprox(dU_si_ad, dU_si_fd; rtol = 1.0e-10)

    # --- 2. Multi-directional N = 3 ForwardDiff.jacobian (including shear strain sub-shell splitting) ---
    kgrid_km = [4, 4, 1]
    km_base = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    kpts_km = Wannier.uniform_kpoints(kgrid_km)
    C0_km, _ = Wannier._tb_bloch_states(TightBindingModel(km_base), 1:2, kpts_km)
    q_probe = [Vec3(0.17, -0.23, 0.0)]
    function km_obs_vec(p)
        T_p = eltype(p)
        km = KaneMele(; hopping = p[1], spin_orbit = 0.06, sublattice_potential = p[2])
        tb0_p = TightBindingModel(km)
        lat_p = Mat3{T_p}(tb0_p.crystal.lattice) * (Mat3{T_p}(I) + p[3] * Mat3{T_p}(strain_dir))
        cryst_p = Crystal{T_p}(
            lat_p, [Vec3{T_p}(x) for x in tb0_p.crystal.atom_positions],
            tb0_p.crystal.atom_numbers, tb0_p.crystal.atom_labels,
        )
        tb_p = TightBindingModel(cryst_p, tb0_p.centers, Wannier.RSpaceDomain(lat_p, tb0_p.Rspace.vectors), tb0_p.operators, nothing)
        m = Model(tb_p, kgrid_km; bands = 1:2, projections = 3:4, reference_states = C0_km)
        U = T_p <: ForwardDiff.Dual ? localize(m; opt_kw..., ift_check_minimum = false) : localize(m; opt_kw...)
        sp = spread(m.kneighbors, m.overlaps, U)
        eb = interpolate(TightBindingModel(m, U), BandEnergy(), q_probe).band_energy
        return vcat(sp.ω, vec(eb))
    end
    p0 = [1.0, 0.5, 0.0]
    J_ad = ForwardDiff.jacobian(km_obs_vec, p0)
    @test norm(J_ad) > 0.1
    J_fd = hcat([
        fd4(δ -> km_obs_vec(p0 .+ δ .* [j == c ? 1.0 : 0.0 for j in 1:3]), 0.0)
            for c in 1:3
    ]...)
    @test isapprox(J_ad, J_fd; rtol = 1.0e-10)

    # Non-commuting N = 2 partials at an exact 2-fold degeneracy must throw ArgumentError cleanly
    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    H_conical = Hermitian(
        Complex{D2}[
            Complex(D2(1.0, ForwardDiff.Partials((1.0, 0.0))), D2(0.0, ForwardDiff.Partials((0.0, 0.0))))  Complex(D2(0.0, ForwardDiff.Partials((0.0, 1.0))), D2(0.0, ForwardDiff.Partials((0.0, 0.0))));
            Complex(D2(0.0, ForwardDiff.Partials((0.0, 1.0))), D2(0.0, ForwardDiff.Partials((0.0, 0.0))))  Complex(D2(1.0, ForwardDiff.Partials((-1.0, 0.0))), D2(0.0, ForwardDiff.Partials((0.0, 0.0))))
        ]
    )
    @test_throws ArgumentError Wannier._hermitian_eigen(H_conical)

    # --- 3. Preallocated HVP workspace allocation bound & negative-curvature saddle warning ---
    m_km0 = Model(TightBindingModel(km_base), kgrid_km; bands = 1:2, projections = 3:4, reference_states = C0_km)
    U_km0 = localize(m_km0; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    hvp_ws_km = _build_hvp_workspace(m_km0, MarzariVanderbilt(), U_km0)
    W_in = project_horizontal!(randn(rng, ComplexF64, size(U_km0)))
    HW_out = similar(W_in)
    _riemannian_hvp_isolated!(HW_out, hvp_ws_km, MarzariVanderbilt(), U_km0, W_in)
    alloc_bytes = @allocated _riemannian_hvp_isolated!(HW_out, hvp_ws_km, MarzariVanderbilt(), U_km0, W_in)
    # Must be tiny scratch only (far smaller than reallocating a Model + FullMeshWorkspace > 50 KiB)
    @test alloc_bytes < 8_192

    # Negative-curvature operator triggers warning and sets converged = false
    neg_hvp!(out, x) = (out .= -2.0 .* x)
    res_sad = @test_logs (:warn, r"negative horizontal Hessian curvature") solve_gauge_sensitivity(
        neg_hvp!, W_in; project! = project_horizontal!
    )
    @test !res_sad.converged
    @test res_sad.smallest_ritz_eigenvalue < 0
end

@testitem "Γ-only (nk == 1) MV gradient, HVP symmetry, ForwardDiff/ChainRules AD, and Dual promote_type" begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore
    using Wannier
    using Wannier: Vec3, Mat3, Crystal

    fd4(f, x, h = 5.0e-4) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)

    function gamma_model(θ; nb::Int = 2, nw::Int = 2)
        T = typeof(float(θ)); CT = Complex{T}
        L = Mat3{T}(6.0 * I)
        cryst = Crystal{T}(L, [Vec3{T}(0.0, 0.0, 0.0)], [14], ["Si"])
        kpts = Wannier.uniform_kpoints([1, 1, 1])
        ks = Wannier.kspace_stencil(Wannier.reciprocal_lattice(L), [1, 1, 1], kpts)
        kn = KpointNeighbors{T}(ks, kpts)
        nbv = length(ks.bvectors)
        M = zeros(CT, nb, nb, nbv, 1)
        for ib in 1:nbv
            # Hermitian-non-real + asymmetric overlaps on Γ-only half-space stencil
            A = zeros(CT, nb, nb)
            for j in 1:nb, i in 1:nb
                A[i, j] = i == j ? Complex{T}(T(0.15 * i * ib) + T(0.12) * θ, zero(T)) :
                    Complex{T}(T(0.08 * (i + j) + 0.05 * ib) + T(0.07 * (i - j)) * θ, T(0.04 * (i - j) * ib))
            end
            H = 0.5 .* (A .+ A')
            K = (-im * T(0.2)) .* H
            M[:, :, ib, 1] .= (Matrix{CT}(I, nb, nb) .- K) \ (Matrix{CT}(I, nb, nb) .+ K)
        end
        U0 = Matrix{CT}(I, nb, nw)
        U = reshape(U0, nb, nw, 1)
        E = reshape(collect(T.(1:nb)), nb, 1)
        return Wannier.Model(cryst, kn, M, U, E, falses(nb, 1))
    end

    # 5. _omega_grad! vs FD4 (real & complex U) on nk == 1
    m_g = gamma_model(0.0; nb = 2, nw = 2)
    rng = Random.Xoshiro(2026)
    for is_cplx in (false, true)
        A = is_cplx ? randn(rng, ComplexF64, 2, 2) : ComplexF64.(randn(rng, 2, 2))
        U = reshape(lowdin_orthonormalize(A), 2, 2, 1)
        ws = Wannier.FullMeshWorkspace(m_g)
        G = similar(U)
        Wannier.fg!(true, G, m_g, MarzariVanderbilt(), U, ws)
        W = Wannier.project_horizontal!(randn(rng, ComplexF64, 2, 2, 1))
        dU = reshape(U[:, :, 1] * W[:, :, 1], 2, 2, 1)
        dir_an = real(dot(G, dU))
        dir_fd = fd4(0.0, 1.0e-4) do t
            Ut = reshape(U[:, :, 1] * exp(t .* W[:, :, 1]), 2, 2, 1)
            spread(m_g, Ut).Ω
        end
        @test isapprox(dir_an, dir_fd; rtol = 1.0e-9, atol = 1.0e-10)
    end

    # 6. _riemannian_hvp_isolated! symmetry & FD4 match on nk == 1
    U_star = localize(m_g; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    hvp_ws = Wannier._build_hvp_workspace(m_g, MarzariVanderbilt(), U_star)
    W1 = Wannier.project_horizontal!(randn(rng, ComplexF64, 2, 2, 1))
    W2 = Wannier.project_horizontal!(randn(rng, ComplexF64, 2, 2, 1))
    HW1, HW2 = similar(W1), similar(W2)
    Wannier._riemannian_hvp_isolated!(HW1, hvp_ws, MarzariVanderbilt(), U_star, W1)
    Wannier._riemannian_hvp_isolated!(HW2, hvp_ws, MarzariVanderbilt(), U_star, W2)
    @test abs(real(dot(W1, HW2)) - real(dot(W2, HW1))) < 1.0e-13
    d2_fd = (
        spread(m_g, reshape(U_star[:, :, 1] * exp(1.0e-4 .* W1[:, :, 1]), 2, 2, 1)).Ω -
        2 * spread(m_g, U_star).Ω +
        spread(m_g, reshape(U_star[:, :, 1] * exp(-1.0e-4 .* W1[:, :, 1]), 2, 2, 1)).Ω
    ) / 1.0e-8
    @test isapprox(real(dot(W1, HW1)), d2_fd; rtol = 1.0e-5, atol = 1.0e-6)

    # 7. ForwardDiff & ChainRules localize on nk == 1 (isolated + entangled)
    for (nb, nw) in ((2, 2), (3, 2))
        m0 = gamma_model(0.0; nb, nw)
        U0 = localize(m0; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
        opt = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0, ift_rtol = 1.0e-12)
        dΩ_fd = fd4(0.0, 5.0e-4) do θ
            mθ = Wannier.Model(gamma_model(θ; nb, nw); gauges = copy(U0))
            spread(mθ, localize(mθ; opt...)).Ω
        end
        dΩ_ad = ForwardDiff.derivative(0.0) do θ
            mθ = Wannier.Model(gamma_model(θ; nb, nw); gauges = Complex{typeof(θ)}.(U0))
            spread(mθ, localize(mθ; opt...)).Ω
        end
        @test isapprox(dΩ_ad, dΩ_fd; rtol = 1.0e-8, atol = 1.0e-9)

        # ChainRules adjoint identity on nk == 1
        D1 = ForwardDiff.Dual{Nothing, Float64, 1}
        m_d = Wannier.Model(gamma_model(D1(0.0, ForwardDiff.Partials((1.0,))); nb, nw); gauges = Complex{D1}.(U0))
        U_d = localize(m_d; opt...)
        dU = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), U_d)
        dM = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), m_d.overlaps)
        Ubar = randn(rng, ComplexF64, size(U0))
        _, pb = ChainRulesCore.rrule(localize, Wannier.Model(m0; gauges = copy(U0)), MarzariVanderbilt(); opt...)
        _, m_bar, _ = pb(Ubar)
        @test isapprox(real(dot(Ubar, dU)), real(dot(m_bar.overlaps, dM)); rtol = 1.0e-9, atol = 1.0e-10)
    end

    # 24. Model(..., eigenvalues = Dual) and BerryCurvature with Dual berry_connection only
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    d0 = D1(0.0, ForwardDiff.Partials((1.0,)))
    m_e_d = Wannier.Model(m_g; eigenvalues = m_g.eigenvalues .+ d0)
    @test m_e_d isa Wannier.Model{D1}
    @test all(e -> ForwardDiff.partials(e, 1) == 1.0, m_e_d.eigenvalues)

    L = Mat3{Float64}(4.0 * I)
    dom = Wannier.RSpaceDomain(L, [Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(-1, 0, 0)])
    H_R = zeros(ComplexF64, 2, 2, 3)
    H_R[:, :, 1] .= [-1.0 0.2; 0.2 1.0]
    H_R[:, :, 2] .= [-0.3 0.1im; -0.1im 0.3]
    H_R[:, :, 3] .= H_R[:, :, 2]'
    A_R = zeros(Complex{D1}, 2, 2, 3, 3)
    A_R[1, 2, 1, 1] = Complex(d0, zero(D1)); A_R[2, 1, 1, 1] = Complex(d0, zero(D1))
    A_R[1, 2, 2, 1] = Complex(zero(D1), D1(0.2, ForwardDiff.Partials((0.5,))))
    A_R[2, 1, 2, 1] = Complex(zero(D1), D1(-0.2, ForwardDiff.Partials((-0.5,))))
    tb_bc = TightBindingModel(
        Crystal(L, [Vec3(0.0, 0.0, 0.0)], [14], ["Si"]),
        [Vec3(0.0, 0.0, 0.0), Vec3(0.2, 0.1, 0.0)],
        dom,
        (;
            hamiltonian = Wannier.WannierOperator(H_R, Wannier.Scalar(Wannier.Even()), dom; hermitian = true),
            berry_connection = Wannier.WannierOperator(A_R, Wannier.PolarVector(Wannier.Even()), dom; hermitian = true),
        ),
        nothing,
    )
    bc_res = interpolate(tb_bc, BerryCurvature(0.0), [Vec3(0.1, 0.2, 0.3)]).berry_curvature
    @test eltype(bc_res) === D1
    @test any(x -> !iszero(ForwardDiff.partials(x, 1)), bc_res)
end
