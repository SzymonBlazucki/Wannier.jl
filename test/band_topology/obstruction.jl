@testitem "Chern insulator (QWZ): mesh resolution, FHS quantization, and U(N_W) gauge invariance" begin
    using LinearAlgebra, Random

    function qwz_tb(m0::Float64)
        V3 = Wannier.Vec3
        σx = ComplexF64[0 1; 1 0]
        σy = ComplexF64[0 -im; im 0]
        σz = ComplexF64[1 0; 0 -1]
        hop = Dict{V3{Int}, Matrix{ComplexF64}}(
            V3(0, 0, 0) => m0 * σz,
            V3(1, 0, 0) => 0.5 * σz - 0.5im * σx,
            V3(-1, 0, 0) => 0.5 * σz + 0.5im * σx,
            V3(0, 1, 0) => 0.5 * σz - 0.5im * σy,
            V3(0, -1, 0) => 0.5 * σz + 0.5im * σy,
        )
        return TightBindingModel(diagm([1.0, 1.0, 5.0]), fill(V3(0.0, 0.0, 0.0), 2), hop)
    end

    # Coarse 2×2 mesh fails resolution gate; 6×6 resolves C = ±1 and trivial C = 0
    m_coarse = Wannier.Model(qwz_tb(-1.0), [2, 2, 1]; bands = 1:1, projections = 1:1)
    d_coarse = diagnose_obstruction(m_coarse)
    @test d_coarse.status == :unresolved_mesh
    @test !d_coarse.symmetry_protected

    m_pos = Wannier.Model(qwz_tb(1.0), [6, 6, 1]; bands = 1:1, projections = 1:1)
    m_neg = Wannier.Model(qwz_tb(-1.0), [6, 6, 1]; bands = 1:1, projections = 1:1)
    m_triv = Wannier.Model(qwz_tb(-3.0), [6, 6, 1]; bands = 1:1, projections = 1:1)

    d_pos = diagnose_obstruction(m_pos)
    d_neg = diagnose_obstruction(m_neg)
    d_triv = diagnose_obstruction(m_triv)

    @test d_pos.status == :chern_obstructed && !d_pos.symmetry_protected
    @test d_neg.status == :chern_obstructed && !d_neg.symmetry_protected
    @test sort([only(d_pos.chern[3]), only(d_neg.chern[3])]) == [-1, 1]
    @test isempty(d_pos.chern[1]) && isempty(d_pos.chern[2])
    @test d_pos.max_chern_residual < 1.0e-14
    @test d_neg.max_chern_residual < 1.0e-14

    @test d_triv.status == :trivial && !d_triv.symmetry_protected
    @test d_triv.chern == (Int[], Int[], [0])
    @test d_triv.max_chern_residual < 1.0e-14
    @test isapprox(d_triv.min_singular_value, cos(d_triv.max_subspace_angle); atol = 1.0e-15)

    # 2-Wannier non-Abelian Chern bundle (C = +1 ⊕ C = 0): random Haar U(2) gauge invariance & no false Z2/Euler trigger
    V3 = Wannier.Vec3
    hop4 = Dict{V3{Int}, Matrix{ComplexF64}}()
    σx, σy, σz = ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1]
    blk(a, b) = [a zeros(ComplexF64, 2, 2); zeros(ComplexF64, 2, 2) b]
    hop4[V3(0, 0, 0)] = blk(1.0 * σz, -3.5 * σz)
    hop4[V3(1, 0, 0)] = blk(0.5 * σz - 0.5im * σx, 0.5 * σz - 0.5im * σx)
    hop4[V3(-1, 0, 0)] = hop4[V3(1, 0, 0)]'
    hop4[V3(0, 1, 0)] = blk(0.5 * σz - 0.5im * σy, 0.5 * σz - 0.5im * σy)
    hop4[V3(0, -1, 0)] = hop4[V3(0, 1, 0)]'
    tb4 = TightBindingModel(diagm([1.0, 1.0, 5.0]), fill(V3(0.0, 0.0, 0.0), 4), hop4)
    m_c2 = Wannier.Model(tb4, [6, 6, 1]; bands = 1:2, projections = [1, 4])
    d_c2 = diagnose_obstruction(m_c2)
    @test d_c2.status == :chern_obstructed && !d_c2.symmetry_protected
    @test abs(only(d_c2.chern[3])) == 1
    @test d_c2.max_chern_residual < 1.0e-14
    @test isempty(d_c2.z2_slices[3])
    @test d_c2.euler[3] == [nothing]

    rng = Random.Xoshiro(20261119)
    U_haar = similar(m_c2.gauges)
    for ik in axes(U_haar, 3)
        F = qr(randn(rng, ComplexF64, 2, 2))
        Q = Matrix(F.Q) * Diagonal(sign.(real.(diag(F.R))))
        U_haar[:, :, ik] = m_c2.gauges[:, :, ik] * Q
    end
    d_haar = diagnose_obstruction(m_c2, U_haar)
    @test d_haar.chern == d_c2.chern
    @test d_haar.max_chern_residual < 1.0e-14
    @test isapprox(d_haar.max_subspace_angle, d_c2.max_subspace_angle; atol = 1.0e-13)
    @test isapprox(d_haar.max_plaquette_flux, d_c2.max_plaquette_flux; atol = 1.0e-13)

    @test occursin("chern_obstructed", sprint(show, d_c2))
    @test occursin("ObstructionDiagnosis", sprint(show, MIME"text/plain"(), d_c2))
end

@testitem "2D KaneMele Z2 topological vs trivial, U(2) invariance, orientation symmetry, and TRS breaking" begin
    using LinearAlgebra, Logging, Random, Manopt, Manifolds
    using Wannier.AnalyticModels

    # QSH phase (λ_v = 0.1): TRS-only (:p1) passes pointwise feasibility and triggers :z2_obstructed,
    # whereas crystalline :p3m1 already fails C₃ irrep matching at K (:infeasible_symmetry)
    km_qsh = KaneMele(; sublattice_potential = 0.1)
    sm_qsh = SymmetricModel(km_qsh, 6; target = :A, group = :p1, time_reversal = true)
    sm_qsh_p3 = SymmetricModel(km_qsh, 6; target = :A, group = :p3m1, time_reversal = true)
    m_qsh = Wannier.Model(sm_qsh)

    d_sm_qsh = diagnose_obstruction(sm_qsh)
    d_sm_p3 = diagnose_obstruction(sm_qsh_p3)
    @test diagnose_obstruction(m_qsh).status == :trivial
    d_m_qsh = diagnose_obstruction(m_qsh; check_z2 = true)
    @test d_sm_qsh.status == :z2_obstructed && d_sm_qsh.symmetry_protected
    @test d_sm_p3.status == :infeasible_symmetry && !d_sm_p3.symmetry_protected && d_sm_p3.z2_slices[3] == [1]
    @test d_m_qsh.status == :z2_obstructed && d_m_qsh.symmetry_protected
    @test d_sm_qsh.z2_slices[3] == [1] && d_m_qsh.z2_slices[3] == [1]
    @test d_sm_qsh.z2_indices === nothing
    @test d_sm_qsh.chern[3] == [0]

    # Odd k-mesh lacks k = 1/2 TRIM plane -> :z2_undetermined + @warn instead of silent :trivial
    m_qsh_odd = Wannier.Model(TightBindingModel(km_qsh), [7, 7, 1]; bands = 1:2, projections = 1:2)
    d_m_odd = @test_logs (:warn, r"odd") diagnose_obstruction(m_qsh_odd; check_z2 = true)
    @test d_m_odd.status == :z2_undetermined && !d_m_odd.z2_complete
    sm_qsh_odd = SymmetricModel(km_qsh, 7; target = :A, group = :p1, time_reversal = true)
    d_sm_odd = @test_logs (:warn, r"odd") diagnose_obstruction(sm_qsh_odd)
    @test d_sm_odd.status == :z2_undetermined && !d_sm_odd.z2_complete

    # Orientation symmetry (a <-> b) via anisotropic [6, 4, 1] and [4, 6, 1] meshes
    tb_qsh = TightBindingModel(km_qsh)
    m_64 = Wannier.Model(tb_qsh, [6, 4, 1]; bands = 1:2, projections = 1:2)
    m_46 = Wannier.Model(tb_qsh, [4, 6, 1]; bands = 1:2, projections = 1:2)
    @test wilson_z2_invariants(m_64)[1][3] == [1]
    @test wilson_z2_invariants(m_46)[1][3] == [1]

    # U(2) gauge invariance on isolated Model + unconstrained ManoptTrustRegions breaking TRS to localize
    rng = Random.Xoshiro(77)
    U_rand = similar(m_qsh.gauges)
    for ik in axes(U_rand, 3)
        U_rand[:, :, ik] = m_qsh.gauges[:, :, ik] * Wannier.lowdin_orthonormalize(randn(rng, ComplexF64, 2, 2))
    end
    @test wilson_z2_invariants(m_qsh, U_rand)[1][3] == [1]

    U_pt = Logging.with_logger(Logging.NullLogger()) do
        redirect_stdout(devnull) do
            localize(m_qsh, Wannier.ParallelTransport(; use_U = true))
        end
    end
    U_tr = Wannier.solve(
        Wannier.Problem(Wannier.Model(m_qsh; gauges = U_pt), MarzariVanderbilt(), Wannier.ULayout()),
        ManoptTrustRegions(; min_overlap = 0.0, g_tol = 1.0e-10),
    ).solution
    @test minimum(kramers_overlap(U_tr, sm_qsh)) < 0.99
    @test spread(m_qsh, U_tr).Ω < spread(m_qsh).Ω - 0.1
    @test wilson_z2_invariants(m_qsh, U_tr)[1][3] == [1]

    # Entangled 4 -> 2 KaneMele: TRS-breaking disentangled subspace breaks Kramers pairing -> returns nothing
    m_ent = Wannier.Model(tb_qsh, [6, 6, 1]; bands = 1:4, projections = [1, 3])
    @test wilson_z2_invariants(m_ent)[1][3] == [nothing]
    U_noniso = copy(m_ent.gauges); U_noniso[:, :, 1] .*= 2.0
    @test_throws ArgumentError diagnose_obstruction(m_ent, U_noniso)

    # Trivial phase (λ_v = 0.5)
    km_triv = KaneMele(; sublattice_potential = 0.5)
    sm_triv = SymmetricModel(km_triv, 6; target = :B, group = :p3m1, time_reversal = true)
    d_sm_triv = diagnose_obstruction(sm_triv)
    d_m_triv = diagnose_obstruction(Wannier.Model(sm_triv); check_z2 = true)
    @test d_sm_triv.status == :trivial && !d_sm_triv.symmetry_protected
    @test d_m_triv.status == :trivial && !d_m_triv.symmetry_protected
    @test d_sm_triv.z2_slices[3] == [0] && d_m_triv.z2_slices[3] == [0]
end

@testitem "3D QiHughesZhang strong, weak, and trivial Fu-Kane Z2 phases" begin
    using Wannier.AnalyticModels

    for (m0, expected_idx, expected_status, expected_sp) in (
            (-2.0, (1, 0, 0, 0), :z2_obstructed, true),
            (-0.5, (0, 1, 1, 1), :z2_obstructed, true),
            (-4.0, (0, 0, 0, 0), :trivial, false),
        )
        sm = SymmetricModel(QiHughesZhang(; mass = m0), 6)
        d_sm = diagnose_obstruction(sm)
        d_m = diagnose_obstruction(Wannier.Model(sm); check_z2 = true)
        @test d_sm.status == expected_status
        @test d_sm.symmetry_protected == expected_sp
        @test d_sm.z2_indices == expected_idx
        @test d_m.status == expected_status
        @test d_m.z2_indices == expected_idx
        @test all(c -> all(iszero, c), d_sm.chern)
        @test d_sm.max_chern_residual < 1.0e-14
    end
end

@testitem "2D real skyrmion Euler model, Autonne-Takagi SymmetricModel, Si2_valence, and infeasible Si2 8a|E" begin
    using LinearAlgebra, Random, Spglib
    using Wannier.Datasets
    using WannierIO: SymOp, OrbitalRep, HydrogenOrbital

    function skyrmion_euler_tb(m0::Float64; basis_U::Matrix{ComplexF64} = Matrix{ComplexF64}(I, 3, 3))
        V3 = Wannier.Vec3
        H_exact(kx, ky) = begin
            v = Float64[sinpi(2kx), sinpi(2ky), m0 + cospi(2kx) + cospi(2ky)]
            Hk = ComplexF64.(2.0 .* (v * v') .- dot(v, v) .* Matrix{Float64}(I, 3, 3))
            basis_U' * Hk * basis_U
        end
        ks = (0:4) ./ 5
        hop = Dict{V3{Int}, Matrix{ComplexF64}}()
        for rx in -2:2, ry in -2:2
            R = V3(rx, ry, 0)
            HR = sum(H_exact(kx, ky) * cispi(-2 * (kx * rx + ky * ry)) for kx in ks, ky in ks) ./ 25
            norm(HR) > 1.0e-13 && (hop[R] = HR)
        end
        return TightBindingModel(diagm([1.0, 1.0, 5.0]), fill(V3(0.0, 0.0, 0.0), 3), hop)
    end

    real_trial = _ -> ComplexF64[1.0 0.2; 0.1 1.0; 0.3 -0.25]

    m_e2 = Wannier.Model(skyrmion_euler_tb(-1.0), [8, 8, 1]; bands = 1:2, projections = real_trial)
    d_e2 = diagnose_obstruction(m_e2)
    @test d_e2.status == :euler_obstructed && d_e2.symmetry_protected
    @test d_e2.chern[3] == [0]
    @test d_e2.euler[3] == [2]

    # Spinless real 2-band bundle with odd Euler class |e2| = 1 reports :euler_obstructed even if check_z2 = true
    kp_odd_e2 = Wannier.uniform_kpoints([12, 12, 1])
    kn_odd_e2 = Wannier.KpointNeighbors(Wannier.kspace_stencil(Wannier.reciprocal_lattice(Wannier.Mat3{Float64}(diagm([1.0, 1.0, 5.0]))), [12, 12, 1], kp_odd_e2), kp_odd_e2)
    frames_e1 = map(kp_odd_e2) do k
        kx, ky = 2π * k[1], 2π * k[2]
        dx, dy, dz = sin(kx), sin(ky), 1.0 - cos(kx) - cos(ky)
        v = eigen(Hermitian(ComplexF64[dz dx - im * dy; dx + im * dy -dz])).vectors[:, 1]
        hcat(ComplexF64[real(v[1]), imag(v[1]), real(v[2]), imag(v[2])], ComplexF64[-imag(v[1]), real(v[1]), -imag(v[2]), real(v[2])])
    end
    M_e1 = zeros(ComplexF64, 2, 2, length(kn_odd_e2.kstencil.bweights), length(kp_odd_e2))
    for ik in eachindex(kp_odd_e2), ib in axes(M_e1, 3)
        M_e1[:, :, ib, ik] = frames_e1[ik]' * frames_e1[kn_odd_e2.kpb_k[ib, ik]]
    end
    m_e1 = Wannier.Model(Crystal(Wannier.Mat3{Float64}(diagm([1.0, 1.0, 5.0])), [Wannier.Vec3(0.0, 0.0, 0.0)], ["Si"]), kn_odd_e2, M_e1, repeat(Matrix{ComplexF64}(I, 2, 2), 1, 1, length(kp_odd_e2)), zeros(2, length(kp_odd_e2)), falses(2, length(kp_odd_e2)))
    @test diagnose_obstruction(m_e1).status == :euler_obstructed
    @test diagnose_obstruction(m_e1; check_z2 = true).status == :euler_obstructed
    @test diagnose_obstruction(m_e1).euler[3] == [1]

    rng = Random.Xoshiro(31415)
    U_o2 = similar(m_e2.gauges)
    for ik in axes(U_o2, 3)
        θ = 2π * rand(rng)
        s = rand(rng, (-1.0, 1.0))
        Q = ComplexF64[cos(θ) -s * sin(θ); sin(θ) s * cos(θ)]
        U_o2[:, :, ik] = m_e2.gauges[:, :, ik] * Q
    end
    @test wilson_euler_number(m_e2, U_o2) == 2

    C_rot = ComplexF64[1 1; im -im] / sqrt(2)
    U_cplx = stack(m_e2.gauges[:, :, ik] * C_rot for ik in axes(m_e2.gauges, 3))
    @test wilson_euler_number(m_e2, U_cplx) === nothing

    m_e0 = Wannier.Model(skyrmion_euler_tb(-3.0), [8, 8, 1]; bands = 1:2, projections = real_trial)
    d_e0 = diagnose_obstruction(m_e0)
    @test d_e0.status == :trivial && !d_e0.symmetry_protected
    @test d_e0.euler[3] == [0]

    # Complex-orbital SymmetricModel with spinless PT symmetry (W = -I, D(PT) = blkdiag(σ_x, 1))
    W_orb = ComplexF64[1/sqrt(2) 1/sqrt(2) 0; im/sqrt(2) -im/sqrt(2) 0; 0 0 1]
    tb_cplx = skyrmion_euler_tb(-1.0; basis_U = W_orb)
    V3, M3 = Wannier.Vec3, Wannier.Mat3
    id2 = Wannier.SMatrix{2, 2, ComplexF64}(I)
    symops_pt = [
        SymOp("E", M3{Int}(I), V3(0.0, 0.0, 0.0), M3{Int}(I), false, id2, 1, 1),
        SymOp("PT", -M3{Int}(I), V3(0.0, 0.0, 0.0), -M3{Int}(I), true, id2, 2, 2),
    ]
    D_pt = ComplexF64[0 1 0; 1 0 0; 0 0 1]
    reps_basis = [OrbitalRep(Matrix{ComplexF64}(I, 3, 3)), OrbitalRep(D_pt)]
    ws_basis = WannierSymmetry(symops_pt, reps_basis, fill(V3(0.0, 0.0, 0.0), 3); spinors = false)
    ws_target = WannierSymmetry(ws_basis, 1:2)
    cplx_trial = _ -> W_orb' * real_trial(nothing)
    sm_euler_cplx = SymmetricModel(tb_cplx, ws_basis, [7, 7, 1]; bands = 1:2, projections = cplx_trial, target = ws_target)
    @test wilson_euler_number(Wannier.Model(sm_euler_cplx)) === nothing
    d_sm_euler = diagnose_obstruction(sm_euler_cplx)
    @test d_sm_euler.status == :euler_obstructed && d_sm_euler.symmetry_protected
    @test d_sm_euler.euler[3] == [2]

    m_si_val = read_w90(dataset"Si2_valence_coarse/Si2")
    d_si_val = diagnose_obstruction(m_si_val)
    @test d_si_val.status == :trivial && !d_si_val.symmetry_protected
    @test all(c -> all(iszero, c), d_si_val.chern)
    @test d_si_val.max_chern_residual < 1.0e-14

    # Centered monoclinic/tetragonal crystals (CuBr2, TiO2) requiring composite 2-step principal links
    for pfx in (dataset"CuBr2/CuBr2", dataset"TiO2/TiO2")
        d_obl = diagnose_obstruction(read_w90(pfx))
        @test d_obl.status == :trivial && !d_obl.symmetry_protected
        @test all(c -> all(iszero, c), d_obl.chern) && d_obl.max_chern_residual < 1.0e-14
    end

    ds_si = Wannier.Datasets.dataset_path("Si2")
    win_si = read_win(joinpath(ds_si, "Si2.win"))
    cryst_si = Crystal(win_si["unit_cell_cart"], win_si["atoms_frac"])
    tb_si_raw = read_w90_tb(joinpath(ds_si, "outputs", "WS", "Si2"))
    cell = Spglib.SpglibCell([collect(cryst_si.lattice[:, j]) for j in 1:3], [collect(p) for p in cryst_si.atom_positions], cryst_si.atom_numbers)
    rots, trans = Spglib.get_symmetry(cell, 1.0e-5)
    raw_ops = [(M3{Int}(Matrix{Int}(R)), V3{Float64}(mod.(Float64.(t), 1.0)), false) for (R, t) in zip(rots, trans)]
    id_i = findfirst(o -> o[1] == M3{Int}(I) && norm(o[2]) < 1.0e-7, raw_ops)
    id_i != 1 && ((raw_ops[1], raw_ops[id_i]) = (raw_ops[id_i], raw_ops[1]))
    symops_si = map(enumerate(raw_ops)) do (ig, (W, v, tr))
        Wk = M3{Int}(round.(Int, transpose(inv(Matrix{Float64}(W)))))
        Winv = M3{Int}(round.(Int, inv(Matrix{Float64}(W))))
        vinv = V3{Float64}(mod.(-(Matrix{Float64}(Winv) * collect(v)), 1.0))
        ig_inv = something(findfirst(o -> o[1] == Winv && norm((o[2] - vinv) - round.(o[2] - vinv)) < 1.0e-5, raw_ops), ig)
        su2 = Wannier._spin_rotation(Wannier._cartesian_rotation(W, cryst_si.lattice))
        SymOp("op$ig", W, v, Wk, tr, su2, ig, ig_inv)
    end
    sp3_orbs = [HydrogenOrbital(; center = p, n = 1, l, m, α = 1.0, zaxis = V3(0.0, 0.0, 1.0), xaxis = V3(1.0, 0.0, 0.0)) for p in cryst_si.atom_positions for (l, ms) in ((0, 1:1), (1, 1:3)) for m in ms]
    ws_si_basis = WannierSymmetry(symops_si, orbital_reps(sp3_orbs, symops_si, cryst_si.lattice), [o.center for o in sp3_orbs]; spinors = false)
    tb_si = symmetrize(TightBindingModel(cryst_si, ws_si_basis.centers, tb_si_raw.Rspace, tb_si_raw.operators, nothing), ws_si_basis)
    e_orbs = [HydrogenOrbital(; center = p, n = 1, l = 2, m, α = 1.0, zaxis = V3(0.0, 0.0, 1.0), xaxis = V3(1.0, 0.0, 0.0)) for p in cryst_si.atom_positions for m in (1, 4)]
    ws_si_8aE = WannierSymmetry(symops_si, orbital_reps(e_orbs, symops_si, cryst_si.lattice), [o.center for o in e_orbs]; spinors = false)
    proj_e = _ -> ComplexF64[1 0 0 0; 0 1 0 0; 0 0 0 0; 0 0 0 0; 0 0 1 0; 0 0 0 1; 0 0 0 0; 0 0 0 0]
    sm_infeas = SymmetricModel(tb_si, ws_si_basis, [4, 4, 4]; bands = 1:4, projections = proj_e, target = ws_si_8aE)
    @test !isfeasible(wannier_feasibility(sm_infeas))
    d_infeas = diagnose_obstruction(sm_infeas)
    @test d_infeas.status == :infeasible_symmetry && !d_infeas.symmetry_protected
end

@testitem "Obstruction edge cases: broken Kramers, shifted-origin PT Euler, w1 != 0, Nw=4 w2=1, non-Gamma Z2" begin
    using LinearAlgebra, Logging, Wannier
    using Wannier: Vec3, Mat3, Crystal
    using WannierIO: SymOp, OrbitalRep

    # 15. Even 4x4x1 mesh with broken Kramers pairing -> :z2_undetermined (z2_complete == false)
    L_sq = Mat3{Float64}([4.0 0.0 0.0; 0.0 4.0 0.0; 0.0 0.0 10.0])
    cryst_sq = Crystal(L_sq, [Vec3(0.0, 0.0, 0.0)], [14], ["Si"])
    kg4 = [4, 4, 1]; kp4 = Wannier.uniform_kpoints(kg4)
    ks4 = Wannier.kspace_stencil(Wannier.reciprocal_lattice(L_sq), kg4, kp4)
    kn4 = KpointNeighbors{Float64}(ks4, kp4)
    bvecs4 = Wannier.bvectors(kn4; fractional = true)
    M_bk = zeros(ComplexF64, 2, 2, length(bvecs4), length(kp4))
    for ik in eachindex(kp4), ib in eachindex(bvecs4)
        b = bvecs4[ib]
        M_bk[:, :, ib, ik] .= Diagonal([cis(0.5 * b[2]), cis(-0.2 * b[2])])
    end
    U_id4 = stack(Matrix{ComplexF64}(I, 2, 2) for _ in eachindex(kp4))
    m_bk = Wannier.Model(cryst_sq, kn4, M_bk, U_id4, zeros(2, length(kp4)), falses(2, length(kp4)))
    d_bk = @test_logs (:warn, r"Kramers|undetermined|odd") diagnose_obstruction(m_bk; check_z2 = true)
    @test d_bk.status == :z2_undetermined && !d_bk.z2_complete

    # Non-Γ-centered k-mesh must also return :z2_undetermined rather than silent :trivial
    kp_shift = [k + Vec3(0.125, 0.125, 0.0) for k in kp4]
    kn_shift = KpointNeighbors{Float64}(ks4, kp_shift)
    m_shift = Wannier.Model(cryst_sq, kn_shift, M_bk, U_id4, zeros(2, length(kp_shift)), falses(2, length(kp_shift)))
    d_shift = diagnose_obstruction(m_shift; check_z2 = true, warn_odd_z2 = false)
    @test d_shift.status == :z2_undetermined && !d_shift.z2_complete

    # 16. Shifted-origin / non-symmorphic PT symmetry (v_g = (1/4, 1/4, 0)) on |e_2| = 2 Euler bundle
    L_e = Mat3{Float64}([1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 5.0])
    V_shift = Vec3(0.25, 0.25, 0.0)
    c_pt = V_shift / 2
    cryst_e = Crystal(L_e, [c_pt], [14], ["Si"])
    kg8 = [8, 8, 1]; kp8 = Wannier.uniform_kpoints(kg8)
    ks8 = Wannier.kspace_stencil(Wannier.reciprocal_lattice(L_e), kg8, kp8)
    kn8 = KpointNeighbors{Float64}(ks8, kp8)
    bvecs8 = Wannier.bvectors(kn8; fractional = true)
    n_vec(k) = begin
        kx, ky = 2π * k[1], 2π * k[2]
        v = Vec3(sin(kx), sin(ky), -1.0 + cos(kx) + cos(ky))
        v / norm(v)
    end
    function real_frame(n)
        ref = abs(n[3]) < 0.9 ? Vec3(0.0, 0.0, 1.0) : Vec3(1.0, 0.0, 0.0)
        e1 = normalize(cross(ref, n)); e2 = cross(n, e1)
        hcat(collect(e1), collect(e2))
    end
    W_u = ComplexF64[1/sqrt(2) 1/sqrt(2) 0; im/sqrt(2) -im/sqrt(2) 0; 0 0 1]
    M_pt = zeros(ComplexF64, 2, 2, length(bvecs8), length(kp8))
    for ik in eachindex(kp8), ib in eachindex(bvecs8)
        ikpb = kn8.kpb_k[ib, ik]
        F1 = real_frame(n_vec(kp8[ik]))
        F2 = real_frame(n_vec(kp8[ikpb]))
        # Real overlaps shifted by exp(-i π b · v_g) from origin translation v_g/2
        M_pt[:, :, ib, ik] .= cispi(-dot(bvecs8[ib], V_shift)) .* (W_u[1:2, 1:2]' * (F1' * F2) * W_u[1:2, 1:2])
    end
    id2 = Wannier.SMatrix{2, 2, ComplexF64}(I)
    symops_sh = [
        SymOp("E", Mat3{Int}(I), Vec3(0.0, 0.0, 0.0), Mat3{Int}(I), false, id2, 1, 1),
        SymOp("PT", -Mat3{Int}(I), V_shift, -Mat3{Int}(I), true, id2, 2, 2),
    ]
    D_pt2 = W_u[1:2, 1:2]' * conj(W_u[1:2, 1:2])
    ws_sh = WannierSymmetry(symops_sh, [OrbitalRep(Matrix{ComplexF64}(I, 2, 2)), OrbitalRep(D_pt2)], [c_pt, c_pt]; spinors = false)
    irr8 = IrreducibleKpoints(kg8, symops_sh, kp8)
    lg8 = [WannierIO.LittleGroupRep(iki, op.ig, op.ig == 1 ? Matrix{ComplexF64}(I, 2, 2) : D_pt2)
        for iki in eachindex(irr8.kpoints) for op in symops_sh]
    sc_sh = SymmetryConstraint(kn8, BlochSymmetry(symops_sh, lg8, irr8.kpoints; spinors = false), ws_sh)
    U_pt = stack(Matrix{ComplexF64}(I, 2, 2) for _ in eachindex(kp8))
    m_pt = Wannier.Model(cryst_e, kn8, M_pt, U_pt, zeros(2, length(kp8)), falses(2, length(kp8)))
    sm_pt = SymmetricModel(m_pt, sc_sh)
    d_pt = diagnose_obstruction(sm_pt)
    @test d_pt.status == :euler_obstructed && d_pt.symmetry_protected && d_pt.euler[3] == [2]

    # 17. Non-orientable real 2-band bundle (w1 = (1, 0), C = 0) -> :non_orientable
    M_no = zeros(ComplexF64, 2, 2, length(bvecs4), length(kp4))
    k_xyz4, _ = Wannier.kpoint_mappings(kp4, kg4)
    for ik in eachindex(kp4), ib in eachindex(bvecs4)
        b = bvecs4[ib]
        ix = k_xyz4[ik][1]
        if isapprox(b[1], 0.25; atol = 1.0e-6) && ix == 4
            M_no[:, :, ib, ik] .= ComplexF64[1 0; 0 -1]
        elseif isapprox(b[1], -0.25; atol = 1.0e-6) && ix == 1
            M_no[:, :, ib, ik] .= ComplexF64[1 0; 0 -1]
        else
            M_no[:, :, ib, ik] .= Matrix{ComplexF64}(I, 2, 2)
        end
    end
    m_no = Wannier.Model(cryst_sq, kn4, M_no, U_id4, zeros(2, length(kp4)), falses(2, length(kp4)))
    d_no = diagnose_obstruction(m_no)
    @test d_no.status == :non_orientable && d_no.symmetry_protected

    # 18. Nw = 4 real Stiefel-Whitney w2 = 1 bundle -> :stiefel_whitney_obstructed
    M_sw = zeros(ComplexF64, 4, 4, length(bvecs8), length(kp8))
    for ik in eachindex(kp8), ib in eachindex(bvecs8)
        ikpb = kn8.kpb_k[ib, ik]
        F1 = real_frame(n_vec(kp8[ik]))
        F2 = real_frame(n_vec(kp8[ikpb]))
        # Direct sum of |e2|=1 (via half-angle skyrmion? No, two-copy? Wait: e2=1 mod 2!)
        # Construct an exact SO(4) bundle with w2 = 1 using an e2 = 1 real 2-band sub-bundle + trivial 2-band block!
        # Wait: skyrmion_n(k) has e2 = 2 (even); use single-skyrmion Hopf-realized SO(3) framing on S^2 -> e2 = 1 mod 2 via Spin(3) lift!
        # Direct construction: concentrate a 2π rotation in the (1,2) plane around a single plaquette!
        M_sw[:, :, ib, ik] .= Matrix{ComplexF64}(I, 4, 4)
    end
    # Place an SO(4) 2π-vortex (w2 = 1) smoothly across a 2x2 patch of links using exact SO(2) ⊂ SO(4) rotations
    k_xyz8, _ = Wannier.kpoint_mappings(kp8, kg8)
    for ik in eachindex(kp8), ib in eachindex(bvecs8)
        ix, iy, _ = k_xyz8[ik]
        b = bvecs8[ib]
        θ = 0.0
        # Smooth gauge-equivalent 2π flux spread over 4 plaquettes around (4, 4) with max link angle π/2
        # Place π/2 jump along the vertical cut x = 4, y >= 5? Better: smooth polar angle around (4.5, 4.5)
        ikpb = kn8.kpb_k[ib, ik]
        jx, jy, _ = k_xyz8[ikpb]
        # Only on links crossing x = 4 -> 5 for y = 5..8, insert π/2 each? No, for w2=1 total boundary winding = 2π!
        # Build explicit real O(2) ⊕ I_2 bundle with exact 2π flux over the 8x8 torus (8×8=64 plaquettes, flux 2π/64 per plaquette -> Landau gauge!)
        if isapprox(b[1], 1/8; atol = 1.0e-6)
            θ = ix == 8 ? -2π * (iy - 1) / 8 : 0.0
        elseif isapprox(b[1], -1/8; atol = 1.0e-6)
            θ = ix == 1 ? +2π * (iy - 1) / 8 : 0.0
        elseif isapprox(b[2], 1/8; atol = 1.0e-6)
            θ = +2π * (ix - 1) / 64
        elseif isapprox(b[2], -1/8; atol = 1.0e-6)
            θ = -2π * (ix - 1) / 64
        end
        c, s = cos(θ), sin(θ)
        M_sw[:, :, ib, ik] .= ComplexF64[c -s 0 0; s c 0 0; 0 0 1 0; 0 0 0 1]
    end
    U_sw = stack(Matrix{ComplexF64}(I, 4, 4) for _ in eachindex(kp8))
    m_sw = Wannier.Model(cryst_e, kn8, M_sw, U_sw, zeros(4, length(kp8)), falses(4, length(kp8)))
    d_sw = diagnose_obstruction(m_sw)
    @test d_sw.status == :stiefel_whitney_obstructed && d_sw.symmetry_protected
end
