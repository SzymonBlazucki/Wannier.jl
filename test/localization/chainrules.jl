@testitem "ChainRulesCore frule and rrule across all objectives, entangled manifolds, TightBindingModel, and interpolate" begin
    using LinearAlgebra
    using Random
    using ChainRulesCore
    using ForwardDiff
    using Wannier
    using Wannier.Datasets
    using Wannier.AnalyticModels
    import Wannier: Model, uniform_kpoints, ULayout, XYLayout, Vec3, Mat3

    rng = MersenneTwister(123)
    extract_d1(A) = map(z -> Complex(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), A)

    # --- 1. frule and rrule of center (Cartesian and fractional, including kneighbors) ---
    qhz0 = QiHughesZhang(; mass = -4.0)
    kgrid = [3, 3, 3]
    kpts = uniform_kpoints(kgrid)
    C0_qhz, _ = Wannier._tb_bloch_states(TightBindingModel(qhz0), 1:2, kpts)
    m0 = Model(TightBindingModel(qhz0), kgrid; bands = 1:2, projections = 1:2, reference_states = C0_qhz)
    U0 = localize(m0; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)

    dM_rand = 0.01 .* randn(rng, ComplexF64, size(m0.overlaps))
    W_rand = project_horizontal!(randn(rng, ComplexF64, size(U0)))
    dU_rand = similar(U0)
    for ik in axes(U0, 3)
        dU_rand[:, :, ik] = U0[:, :, ik] * W_rand[:, :, ik]
    end
    dbvecs = [Vec3(randn(rng, 3)...) for _ in eachindex(m0.kneighbors.kstencil.bvectors)]
    dwb = randn(rng, length(m0.kneighbors.kstencil.bweights))
    drecip = Mat3(randn(rng, 9)...)
    dks = Tangent{typeof(m0.kneighbors.kstencil)}(;
        recip_lattice = drecip, kgrid = NoTangent(), bvectors = dbvecs, bweights = dwb
    )
    dkn = Tangent{typeof(m0.kneighbors)}(;
        kstencil = dks, kpoints = NoTangent(), kpb_k = NoTangent(), kpb_G = NoTangent()
    )

    for frac in (false, true)
        _, dr_f = ChainRulesCore.frule((NoTangent(), dkn, dM_rand, dU_rand), center, m0.kneighbors, m0.overlaps, U0; fractional = frac)
        _, pb_c = ChainRulesCore.rrule(center, m0.kneighbors, m0.overlaps, U0; fractional = frac)
        r_bar = [Vec3(randn(rng, 3)...) for _ in 1:2]
        _, kn_bar, M_bar_c, U_bar_c = pb_c(r_bar)

        jvp_c = sum(dot(r_bar[n], dr_f[n]) for n in 1:2)
        ks_bar_bk = ChainRulesCore.backing(ChainRulesCore.backing(kn_bar).kstencil)
        vjp_c = real(dot(M_bar_c, dM_rand)) +
            real(dot(U_bar_c, dU_rand)) +
            sum(dot(ks_bar_bk.bvectors[ib], dbvecs[ib]) for ib in eachindex(dbvecs)) +
            dot(ks_bar_bk.bweights, dwb) +
            (frac ? dot(ks_bar_bk.recip_lattice, drecip) : 0.0)
        @test isapprox(jvp_c, vjp_c; rtol = 1.0e-13)
    end

    # --- 2. frule and rrule of localize across ALL 5 objectives + kneighbors strain cotangents ---
    kgrid_km = [3, 3, 1]
    km0 = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    C0_km, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:2, uniform_kpoints(kgrid_km))
    strain_dir = Mat3(0.02, -0.004, 0.0, -0.004, -0.01, 0.0, 0.0, 0.0, 0.0)
    function build_km_pert(θ)
        T = typeof(θ)
        km = KaneMele(; hopping = 1.0 + 0.1 * θ, spin_orbit = 0.06, sublattice_potential = 0.5 + θ)
        tb = TightBindingModel(km)
        # Apply in-plane shear/axial strain so both overlaps M(θ) and stencil (b, wb)(θ) vary!
        lat = Mat3{T}(tb.crystal.lattice) * (Mat3{T}(I) + θ * Mat3{T}(strain_dir))
        cryst = Wannier.Crystal{T}(
            lat, [Vec3{T}(p) for p in tb.crystal.atom_positions], tb.crystal.atom_numbers, tb.crystal.atom_labels
        )
        tb_s = TightBindingModel(cryst, tb.centers, Wannier.RSpaceDomain(lat, tb.Rspace.vectors), tb.operators, nothing)
        return Model(tb_s, kgrid_km; bands = 1:2, projections = 3:4, reference_states = C0_km)
    end

    m_base_km = build_km_pert(0.0)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    m_dual = build_km_pert(D1(0.0, ForwardDiff.Partials((1.0,))))
    dM_qhz = extract_d1(m_dual.overlaps)
    db_qhz = [Vec3(ntuple(α -> ForwardDiff.partials(b[α], 1), 3)) for b in m_dual.kneighbors.kstencil.bvectors]
    dwb_qhz = [ForwardDiff.partials(w, 1) for w in m_dual.kneighbors.kstencil.bweights]

    targets_km = [Vec3(0.05, -0.03, 0.0), Vec3(-0.02, 0.04, 0.0)]
    objectives_all = [
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(; centering = :actual),
        Quartic(; centering = :raw),
        ConstrainedCenters(MarzariVanderbilt(), targets_km, 0.5),
        ConstrainedCenters(StengelSpaldin(), targets_km, 0.5),
        ConstrainedCenters(Frechet(), targets_km, 0.5),
    ]

    U_bar_iso = randn(rng, ComplexF64, size(m_base_km.gauges))
    dks_qhz = Tangent{typeof(m_base_km.kneighbors.kstencil)}(;
        recip_lattice = NoTangent(), kgrid = NoTangent(), bvectors = db_qhz, bweights = dwb_qhz
    )
    dkn_qhz = Tangent{typeof(m_base_km.kneighbors)}(;
        kstencil = dks_qhz, kpoints = NoTangent(), kpb_k = NoTangent(), kpb_G = NoTangent()
    )
    dm_qhz = Tangent{typeof(m_base_km)}(;
        crystal = NoTangent(), kneighbors = dkn_qhz, overlaps = dM_qhz,
        gauges = ZeroTangent(), eigenvalues = ZeroTangent(),
        frozen_states = NoTangent(), included_states = NoTangent(),
    )

    # 3×3×1 Kane–Mele (and `Quartic(:raw)`) has a continuous horizontal null space; here we
    # test the linear-algebraic adjoint identity `<Ū, dU> == <θ̄, dθ>` of the pseudoinverse
    # solve itself against a generic random cotangent `U_bar_iso`, so opt out of the minimum
    # and adjoint consistency guards (which are tested in `failure_modes.jl` / `silent_failures.jl`).
    for obj in objectives_all
        U_f, dU_f = ChainRulesCore.frule(
            (NoTangent(), dm_qhz, NoTangent(), NoTangent()), localize, m_base_km, obj, ULayout();
            ift_check_minimum = false,
        )
        U_r, pb = ChainRulesCore.rrule(
            localize, m_base_km, obj, ULayout();
            ift_check_minimum = false, ift_consistency_rtol = Inf,
        )
        @test isapprox(U_f, U_r; rtol = 1.0e-12)
        _, mod_bar, _, _ = pb(U_bar_iso)
        bk_mod = ChainRulesCore.backing(mod_bar)
        bk_ks = ChainRulesCore.backing(ChainRulesCore.backing(bk_mod.kneighbors).kstencil)

        jvp_dot = real(dot(U_bar_iso, dU_f))
        vjp_dot = real(dot(bk_mod.overlaps, dM_qhz)) +
            sum(dot(bk_ks.bvectors[ib], db_qhz[ib]) for ib in eachindex(db_qhz)) +
            dot(bk_ks.bweights, dwb_qhz)
        @test isapprox(vjp_dot, jvp_dot; rtol = 1.0e-10)
    end

    # --- 3. Entangled + frozen-window rrule(localize, ...) on graphene_coarse ---
    si_model = read_w90(dataset"graphene_coarse/graphene")
    _, incl_win = Wannier.disentanglement_states(si_model.eigenvalues; dis_win_max = 8.0)
    si_model.included_states .= incl_win
    nb_si, nw_si, nk_si = size(si_model.gauges)
    # Perturb overlaps keeping frozen & outer-window subspaces consistent
    S_gens = [
        begin
            A = randn(rng, ComplexF64, nb_si, nb_si)
            0.5 * (A - A')
        end for _ in 1:nk_si
    ]
    dM_si = zeros(ComplexF64, size(si_model.overlaps))
    for ik in 1:nk_si
        f1 = si_model.frozen_states[:, ik]
        act1 = si_model.included_states[:, ik] .& .!f1
        S1 = zeros(ComplexF64, nb_si, nb_si)
        any(f1) && (S1[f1, f1] .= S_gens[ik][f1, f1])
        any(act1) && (S1[act1, act1] .= S_gens[ik][act1, act1])
        for ib in axes(si_model.overlaps, 3)
            ikpb = si_model.kneighbors.kpb_k[ib, ik]
            f2 = si_model.frozen_states[:, ikpb]
            act2 = si_model.included_states[:, ikpb] .& .!f2
            S2 = zeros(ComplexF64, nb_si, nb_si)
            any(f2) && (S2[f2, f2] .= S_gens[ikpb][f2, f2])
            any(act2) && (S2[act2, act2] .= S_gens[ikpb][act2, act2])
            M0_kb = si_model.overlaps[:, :, ib, ik]
            dM_si[:, :, ib, ik] .= -S1 * M0_kb + M0_kb * S2
        end
    end
    dm_si = Tangent{typeof(si_model)}(;
        crystal = NoTangent(), kneighbors = NoTangent(), overlaps = dM_si,
        gauges = ZeroTangent(), eigenvalues = ZeroTangent(),
        frozen_states = NoTangent(), included_states = NoTangent(),
    )
    U_bar_si = randn(rng, ComplexF64, size(si_model.gauges))
    for obj_si in (MarzariVanderbilt(), StengelSpaldin(), Frechet())
        _, dU_si_f = ChainRulesCore.frule(
            (NoTangent(), dm_si, NoTangent(), NoTangent()), localize, si_model, obj_si, XYLayout()
        )
        _, pb_si = ChainRulesCore.rrule(localize, si_model, obj_si, XYLayout())
        _, mod_bar_si, _, _ = pb_si(U_bar_si)
        @test isapprox(
            real(dot(mod_bar_si.overlaps, dM_si)),
            real(dot(U_bar_si, dU_si_f));
            rtol = 1.0e-10,
        )
    end

    # --- 4. rrule of TightBindingModel & interpolate (BandEnergy and BandVelocity) ---
    U_km0 = localize(m_base_km; show_every = 0, g_tol = 1.0e-14, spread_tol = 0.0)
    for scheme in (Wannier.MinimumDistance(), Wannier.WignerSeitz())
        # Non-degenerate bands (Kane–Mele) with general random band cotangents
        tb_km, pb_tb = ChainRulesCore.rrule(TightBindingModel, m_base_km, U_km0; Rspace_scheme = scheme)
        qpts = [Vec3(0.17, -0.23, 0.0), Vec3(-0.41, 0.11, 0.0)]
        res_interp, pb_interp = ChainRulesCore.rrule(
            interpolate, tb_km, (BandEnergy(), BandVelocity()), qpts
        )

        E_bar = randn(rng, size(res_interp.band_energy))
        v_bar = randn(rng, size(res_interp.band_velocity))
        _, tb_bar, _, _ = pb_interp((; band_energy = E_bar, band_velocity = v_bar))
        _, m_bar_tb, U_bar_tb = pb_tb(tb_bar)

        deig = randn(rng, size(m_base_km.eigenvalues))
        W_pert = project_horizontal!(randn(rng, ComplexF64, size(U_km0)))
        dU_pert = similar(U_km0)
        for ik in axes(U_km0, 3)
            dU_pert[:, :, ik] = U_km0[:, :, ik] * W_pert[:, :, ik]
        end

        eig_d1 = [D1(m_base_km.eigenvalues[i, j], ForwardDiff.Partials((deig[i, j],))) for i in axes(m_base_km.eigenvalues, 1), j in axes(m_base_km.eigenvalues, 2)]
        U_d1 = [
            Complex(
                D1(real(U_km0[i]), ForwardDiff.Partials((real(dU_pert[i]),))),
                D1(imag(U_km0[i]), ForwardDiff.Partials((imag(dU_pert[i]),))),
            ) for i in eachindex(U_km0)
        ]
        U_d1 = reshape(U_d1, size(U_km0))
        m_d1 = Model(
            Wannier.Crystal{D1}(Mat3{D1}(m_base_km.crystal.lattice), [Vec3{D1}(p) for p in m_base_km.crystal.atom_positions], m_base_km.crystal.atom_numbers, m_base_km.crystal.atom_labels),
            Wannier.KpointNeighbors{D1}(m_base_km.kneighbors),
            Array{Complex{D1}, 4}(m_base_km.overlaps),
            U_d1,
            eig_d1,
            m_base_km.frozen_states,
            m_base_km.included_states,
        )
        tb_d1 = TightBindingModel(m_d1, U_d1; Rspace_scheme = scheme)
        interp_d1 = interpolate(tb_d1, (BandEnergy(), BandVelocity()), qpts)
        dE_d1 = map(x -> ForwardDiff.partials(x, 1), interp_d1.band_energy)
        dv_d1 = map(x -> ForwardDiff.partials(x, 1), interp_d1.band_velocity)

        jvp_tb = dot(E_bar, dE_d1) + dot(v_bar, dv_d1)
        vjp_tb = dot(m_bar_tb.eigenvalues, deig) + real(dot(U_bar_tb, dU_pert))
        @test isapprox(jvp_tb, vjp_tb; rtol = 1.0e-12)

        # Kramers-degenerate 3D Qi–Hughes–Zhang with subspace-symmetric cotangent (trace invariant at degeneracy)
        tb_qhz, pb_tb_qhz = ChainRulesCore.rrule(TightBindingModel, m0, U0; Rspace_scheme = scheme)
        qpts3 = [Vec3(0.17, -0.23, 0.31), Vec3(-0.41, 0.11, 0.29)]
        res_qhz, pb_interp_qhz = ChainRulesCore.rrule(
            interpolate, tb_qhz, (BandEnergy(), BandVelocity()), qpts3
        )
        e_w = randn(rng, 1, size(res_qhz.band_energy, 2))
        E_bar_sym = repeat(e_w, 2, 1)
        v_w = randn(rng, 3, 1, size(res_qhz.band_velocity, 3))
        v_bar_sym = repeat(v_w, 1, 2, 1)
        _, tb_bar_qhz, _, _ = pb_interp_qhz((; band_energy = E_bar_sym, band_velocity = v_bar_sym))
        _, m_bar_qhz, U_bar_qhz = pb_tb_qhz(tb_bar_qhz)

        deig3 = randn(rng, size(m0.eigenvalues))
        W_pert3 = project_horizontal!(randn(rng, ComplexF64, size(U0)))
        dU_pert3 = similar(U0)
        for ik in axes(U0, 3)
            dU_pert3[:, :, ik] = U0[:, :, ik] * W_pert3[:, :, ik]
        end
        eig3_d1 = [D1(m0.eigenvalues[i, j], ForwardDiff.Partials((deig3[i, j],))) for i in axes(m0.eigenvalues, 1), j in axes(m0.eigenvalues, 2)]
        U3_d1 = reshape([Complex(D1(real(U0[i]), ForwardDiff.Partials((real(dU_pert3[i]),))), D1(imag(U0[i]), ForwardDiff.Partials((imag(dU_pert3[i]),)))) for i in eachindex(U0)], size(U0))
        m3_d1 = Model(
            Wannier.Crystal{D1}(Mat3{D1}(m0.crystal.lattice), [Vec3{D1}(p) for p in m0.crystal.atom_positions], m0.crystal.atom_numbers, m0.crystal.atom_labels),
            Wannier.KpointNeighbors{D1}(m0.kneighbors),
            Array{Complex{D1}, 4}(m0.overlaps),
            U3_d1,
            eig3_d1,
            m0.frozen_states,
            m0.included_states,
        )
        tb3_d1 = TightBindingModel(m3_d1, U3_d1; Rspace_scheme = scheme)
        interp3_d1 = interpolate(tb3_d1, (BandEnergy(), BandVelocity()), qpts3)
        jvp_qhz = dot(E_bar_sym, map(x -> ForwardDiff.partials(x, 1), interp3_d1.band_energy)) +
            dot(v_bar_sym, map(x -> ForwardDiff.partials(x, 1), interp3_d1.band_velocity))
        vjp_qhz = dot(m_bar_qhz.eigenvalues, deig3) + real(dot(U_bar_qhz, dU_pert3))
        @test isapprox(jvp_qhz, vjp_qhz; rtol = 1.0e-12)
    end
end
