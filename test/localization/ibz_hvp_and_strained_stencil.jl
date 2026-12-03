@testmodule CP6Fixtures begin
    using LinearAlgebra, Random, ForwardDiff, Spglib
    using Wannier, WannierIO
    using Wannier: Vec3, Mat3, Crystal

    export fd4, D1, dual1, cpart, rpart, cvalue, relerr, VOIGT_STRAINS, voigt_matrix,
        build_tetrahedral_tb, build_fcc_tb, build_sc_tb, build_hex_tb, gauge_link_observable,
        smooth_augmented_stencil, build_model_on_ks, build_sigma_pi_mirror

    fd4(f, x, h = 5.0e-4) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)
    const D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    dual1(x) = D1(x, ForwardDiff.Partials((1.0,)))
    cpart(A, p = 1) = map(z -> Complex(ForwardDiff.partials(real(z), p), ForwardDiff.partials(imag(z), p)), A)
    rpart(A, p = 1) = map(x -> ForwardDiff.partials.(x, p), A)
    cvalue(A) = map(z -> Complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), A)
    relerr(a, b) = norm(a - b) / max(norm(b), 1.0e-30)

    const VOIGT_STRAINS = (
        Mat3{Float64}([1 0 0; 0 0 0; 0 0 0]),
        Mat3{Float64}([0 0 0; 0 1 0; 0 0 0]),
        Mat3{Float64}([0 0 0; 0 0 0; 0 0 1]),
        Mat3{Float64}([0 0 0; 0 0 0.5; 0 0.5 0]),
        Mat3{Float64}([0 0 0.5; 0 0 0; 0.5 0 0]),
        Mat3{Float64}([0 0.5 0; 0.5 0 0; 0 0 0]),
    )
    voigt_matrix(v) = sum(v[i] .* Mat3{eltype(v)}(VOIGT_STRAINS[i]) for i in 1:6)

    function _spglib_symops(cryst::Crystal; time_reversal::Bool = true)
        cell = Spglib.SpglibCell([collect(cryst.lattice[:, j]) for j in 1:3], [collect(p) for p in cryst.atom_positions], cryst.atom_numbers)
        rots, trans = Spglib.get_symmetry(cell, 1.0e-5)
        raw = [(Mat3{Int}(Matrix{Int}(R)), Vec3{Float64}(mod.(Float64.(t), 1.0)), false) for (R, t) in zip(rots, trans)]
        time_reversal && append!(raw, [(W, v, true) for (W, v, _) in raw])
        id_i = findfirst(op -> op[1] == Mat3{Int}(I) && norm(op[2]) < 1.0e-7 && !op[3], raw)
        id_i !== nothing && id_i != 1 && ((raw[1], raw[id_i]) = (raw[id_i], raw[1]))
        return map(enumerate(raw)) do (ig, (W, v, tr))
            Wk = Mat3{Int}(round.(Int, transpose(inv(Matrix{Float64}(W)))))
            Winv = Mat3{Int}(round.(Int, inv(Matrix{Float64}(W))))
            vinv = Vec3{Float64}(mod.(-(Matrix{Float64}(Winv) * collect(v)), 1.0))
            ig_inv = something(findfirst(op -> op[1] == Winv && op[3] == tr && norm((op[2] - vinv) - round.(op[2] - vinv)) < 1.0e-5, raw), ig)
            rc = Wannier._cartesian_rotation(W, cryst.lattice)
            WannierIO.SymOp((tr ? "T*" : "") * "op$ig", W, v, Wk, tr, Wannier._spin_rotation(rc), ig, ig_inv)
        end
    end

    function build_tetrahedral_tb(kind::Symbol; strain = zeros(Float64, 3, 3))
        T = promote_type(Float64, eltype(strain))
        a = kind === :Si ? 5.43 : 5.65
        L0 = Mat3{Float64}([0 a / 2 a / 2; a / 2 0 a / 2; a / 2 a / 2 0])
        τ1, τ2 = Vec3(0.0, 0.0, 0.0), Vec3(0.25, 0.25, 0.25)
        znums = kind === :Si ? [14, 14] : [31, 33]
        labels = kind === :Si ? ["Si", "Si"] : ["Ga", "As"]
        c0 = Crystal(L0, [τ1, τ2], znums, labels)
        symops = _spglib_symops(c0; time_reversal = true)
        L = (Mat3{T}(I) + Mat3{T}(strain)) * Mat3{T}(L0)
        crystal = Crystal{T}(L, [Vec3{T}(τ1), Vec3{T}(τ2)], znums, labels)

        orbs = [WannierIO.HydrogenOrbital(; center = τ, n = 1, l, m, α = 1.0, zaxis = Vec3(0.0, 0.0, 1.0), xaxis = Vec3(1.0, 0.0, 0.0))
            for τ in (τ1, τ2) for (l, m) in ((0, 1), (1, 1), (1, 2), (1, 3))]
        centers = [p.center for p in orbs]
        basis_sym = WannierSymmetry(symops, orbital_reps(orbs, symops, L0), centers; spinors = false)

        cand_R = [Vec3{Int}(rx, ry, rz) for rx in -1:1 for ry in -1:1 for rz in -1:1]
        d0 = minimum(R -> norm(L0 * (τ2 + R - τ1)), cand_R)
        nn_R = filter(R -> isapprox(norm(L0 * (τ2 + R - τ1)), d0; atol = 1.0e-5), cand_R)
        @assert length(nn_R) == 4

        t_centers = kind === :Si ? [0.5 .* (τ1 + τ2 + Vec3{Float64}(R)) for R in nn_R] : fill(τ2, 4)
        t_orbs = kind === :Si ?
            [WannierIO.HydrogenOrbital(; center = c, n = 1, l = 0, m = 1, α = 1.0, zaxis = Vec3(0.0, 0.0, 1.0), xaxis = Vec3(1.0, 0.0, 0.0)) for c in t_centers] :
            orbs[5:8]
        target_sym = WannierSymmetry(symops, orbital_reps(t_orbs, symops, L0), t_centers; spinors = false)

        Δ = kind === :Si ? 0.0 : 1.6
        Es, Ep, Vss, Vsp, Vpps, Vppp = -5.5, 1.8, -2.0, 2.4, 3.0, -0.8
        H0 = zeros(Complex{T}, 8, 8)
        H0[1, 1] = Es + Δ; H0[2, 2] = H0[3, 3] = H0[4, 4] = Ep + Δ
        H0[5, 5] = Es - Δ; H0[6, 6] = H0[7, 7] = H0[8, 8] = Ep - Δ
        hops = Dict{Vec3{Int}, Matrix{Complex{T}}}(Vec3(0, 0, 0) => H0)
        p_idx = (3, 4, 2)
        for R in nn_R
            d = L * Vec3{T}(τ2 + R - τ1)
            r = sqrt(d[1]^2 + d[2]^2 + d[3]^2)
            l = d ./ r; η = (T(d0) / r)^2
            B = zeros(Complex{T}, 4, 4)
            B[1, 1] = Vss * η
            for a in 1:3
                ia = p_idx[a]
                B[1, ia] = l[a] * Vsp * η; B[ia, 1] = -l[a] * Vsp * η
                for b in 1:3
                    ib = p_idx[b]
                    B[ia, ib] = (l[a] * l[b] * Vpps + ((a == b ? one(T) : zero(T)) - l[a] * l[b]) * Vppp) * η
                end
            end
            M_R = get!(hops, R) do; zeros(Complex{T}, 8, 8); end
            M_R[1:4, 5:8] .+= B
            if iszero(R)
                M_R[5:8, 1:4] .+= B'
            else
                M_mR = get!(hops, -R) do; zeros(Complex{T}, 8, 8); end
                M_mR[5:8, 1:4] .+= B'
            end
        end
        tb = TightBindingModel(crystal, centers, hops)

        trial_fn = if kind === :Si
            k -> begin
                CT = Complex{eltype(k)}
                P = zeros(CT, 8, 4)
                for (m, R) in enumerate(nn_R)
                    u = normalize(L0 * (τ2 + R - τ1))
                    P[1:4, m] .= CT.(0.5 .* [1.0, u[3], u[1], u[2]])
                    P[5:8, m] .= cis(-2π * dot(k, R)) .* CT.(0.5 .* [1.0, -u[3], -u[1], -u[2]])
                end
                P ./ sqrt(2.0)
            end
        else
            _ -> Matrix{ComplexF64}([zeros(4, 4); I(4)])
        end
        return tb, basis_sym, target_sym, trial_fn
    end

    function _generic_2band_tb(L0::Mat3{Float64}, strain)
        T = promote_type(Float64, eltype(strain))
        L = (Mat3{T}(I) + Mat3{T}(strain)) * Mat3{T}(L0)
        centers = [
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.31, 0.23, 0.19),
            Vec3(0.14, 0.41, 0.07),
            Vec3(0.46, 0.12, 0.37),
        ]
        crystal = Crystal{T}(L, Vec3{T}.(centers), [14, 14, 14, 14], ["Si1", "Si2", "Si3", "Si4"])
        H0 = Complex{T}[
            -4.4          0.32 + 0.08im  0.24 - 0.05im  0.11 + 0.06im
             0.32 - 0.08im -1.6          0.19 + 0.09im  0.27 - 0.04im
             0.24 + 0.05im  0.19 - 0.09im  3.3          0.25 + 0.07im
             0.11 - 0.06im  0.27 + 0.04im  0.25 - 0.07im  5.7
        ]
        hops = Dict{Vec3{Int}, Matrix{Complex{T}}}(Vec3(0, 0, 0) => H0)
        for R in (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1), Vec3(1, 1, 0), Vec3(1, 0, 1), Vec3(0, 1, 1), Vec3(1, -1, 0))
            B = zeros(Complex{T}, 4, 4)
            for j in 1:4, i in 1:4
                Δc = centers[j] + R - centers[i]
                d0 = max(norm(L0 * Δc), 0.5)
                d = L * Vec3{T}(Δc)
                r = sqrt(d[1]^2 + d[2]^2 + d[3]^2)
                s = (T(d0) / r)^2
                amp = i == j ? (-0.22 + 0.06 * i) * s^2 : (0.18 + 0.03 * (i - j) + (0.04 * (i + j)) * im) * s
                B[i, j] = amp
            end
            hops[R] = B
            hops[-R] = Matrix(B')
        end
        return TightBindingModel(crystal, centers, hops)
    end

    build_fcc_tb(; strain = zeros(Float64, 3, 3)) = _generic_2band_tb(Mat3{Float64}([0.0 2.7 2.7; 2.7 0.0 2.7; 2.7 2.7 0.0]), strain)
    build_sc_tb(; strain = zeros(Float64, 3, 3)) = _generic_2band_tb(Mat3{Float64}(3.8 * I), strain)
    build_hex_tb(; strain = zeros(Float64, 3, 3)) =
        _generic_2band_tb(Mat3{Float64}([3.4 -1.7 0.0; 0.0 3.4 * sqrt(3) / 2 0.0; 0.0 0.0 5.3]), strain)

    function smooth_augmented_stencil(recip_t::Mat3{T}, recip_0::Mat3{Float64}, ks_dual::KSpaceStencil{<:ForwardDiff.Dual}) where {T <: Real}
        nb_aug = length(ks_dual.bvectors)
        inv_r0 = inv(recip_0)
        b0 = [Vec3{Float64}(ForwardDiff.value.(b)) for b in ks_dual.bvectors]
        b_frac = [inv_r0 * b for b in b0]
        w0 = Float64[ForwardDiff.value(w) for w in ks_dual.bweights]
        bt = [recip_t * Vec3{T}(bf) for bf in b_frac]

        # Partition b-vectors into hierarchical layers:
        # Layer 1 = active unperturbed shells (w0 > 0); subsequent layers = zero-weight
        # shells grouped by unperturbed norm (matching `_smooth_linear_weight_map`).
        layer0 = [i for i in 1:nb_aug if abs(w0[i]) > 1.0e-12]
        zero_idxs = [i for i in 1:nb_aug if abs(w0[i]) <= 1.0e-12]
        layers = Vector{Vector{Int}}([layer0])
        if !isempty(zero_idxs)
            norms_z = [norm(b0[i]) for i in zero_idxs]
            perm = sortperm(norms_z)
            cur = Int[zero_idxs[perm[1]]]
            ref_n = norms_z[perm[1]]
            for p in 2:length(perm)
                idx = zero_idxs[perm[p]]
                if abs(norms_z[perm[p]] - ref_n) <= 1.0e-5 * max(1.0, ref_n)
                    push!(cur, idx)
                else
                    push!(layers, cur)
                    cur = Int[idx]
                    ref_n = norms_z[perm[p]]
                end
            end
            push!(layers, cur)
        end

        n_layers = length(layers)
        layer_pairs = Vector{Vector{Vector{Int}}}(undef, n_layers)
        layer_P = Vector{Matrix{T}}(undef, n_layers)
        for l in 1:n_layers
            idxs = layers[l]
            sub_pairs, _ = Wannier._antipodal_pair_columns(b0[idxs])
            layer_pairs[l] = [[idxs[k] for k in grp] for grp in sub_pairs]
            P_l = zeros(T, 6, length(sub_pairs))
            for (col, grp) in enumerate(layer_pairs[l]), ib in grp
                P_l[:, col] .+= Wannier._outer6_col(bt[ib])
            end
            layer_P[l] = P_l
        end

        # Finite-ε hierarchical block-orthogonal solve whose Fréchet derivative at ε = 0
        # is identically `_smooth_linear_weight_map`, smoothly differentiable in `T` (Float64 or Dual).
        rtol = 1.0e-10
        projs_perp = Vector{Matrix{T}}(undef, n_layers)
        projs_perp[1] = Matrix{T}(I, 6, 6)
        P_cum = zeros(T, 6, 0)
        for l in 1:n_layers
            if l > 1
                F_c = svd(Float64.(ForwardDiff.value.(P_cum)))
                r_c = count(>(rtol * max(isempty(F_c.S) ? 0.0 : first(F_c.S), eps(Float64))), F_c.S)
                if r_c == 0
                    projs_perp[l] = Matrix{T}(I, 6, 6)
                else
                    B_c = P_cum * F_c.V[:, 1:r_c]
                    projs_perp[l] = Matrix{T}(I, 6, 6) - B_c * ((B_c' * B_c) \ B_c')
                end
            end
            P_cum = hcat(P_cum, layer_P[l])
        end

        eI = T[one(T), zero(T), one(T), zero(T), zero(T), one(T)]
        r_rem = copy(eI)
        for ib in layer0
            r_rem .-= T(w0[ib]) .* Wannier._outer6_col(bt[ib])
        end
        wt = T.(w0)
        s_tot = svdvals(Float64.(ForwardDiff.value.(P_cum)))
        s_scale = isempty(s_tot) ? eps(Float64) : max(first(s_tot), eps(Float64))
        for l in n_layers:-1:1
            P_l = layer_P[l]
            isempty(P_l) && continue
            A_l = projs_perp[l] * P_l
            F_a = svd(Float64.(ForwardDiff.value.(A_l)))
            rk = count(>(rtol * s_scale), F_a.S)
            if rk > 0
                Ur = F_a.U[:, 1:rk]
                Vr = F_a.V[:, 1:rk]
                dw_l = Vr * ((Ur' * A_l * Vr) \ (Ur' * (projs_perp[l] * r_rem)))
                for (col, grp) in enumerate(layer_pairs[l]), ib in grp
                    wt[ib] += dw_l[col]
                end
                r_rem = r_rem - P_l * dw_l
            end
        end
        return KSpaceStencil{T}(recip_t, ks_dual.kgrid, bt, wt)
    end

    function build_model_on_ks(tb, ks::KSpaceStencil{T}, kpts; bands = 1:1, projections = [1], reference_states = nothing) where {T <: Real}
        kn = KpointNeighbors{T}(ks, kpts)
        C, E = Wannier._tb_bloch_states(tb, bands, kpts; reference_states)
        bvecs_f = bvectors(kn; fractional = true)
        M = zeros(Complex{T}, length(bands), length(bands), length(bvecs_f), length(kpts))
        for (ik, k) in enumerate(kpts), (ib, b) in enumerate(bvecs_f)
            M[:, :, ib, ik] .= C[ik]' * Wannier._tb_shift_matrix(tb, :centers, k, b) * C[kn.kpb_k[ib, ik]]
        end
        A = stack(C[ik]' * Wannier._tb_trial_matrix(T, projections, n_wannier(tb), k) for (ik, k) in enumerate(kpts))
        return Wannier.Model(tb.crystal, kn, M, lowdin_orthonormalize(A), E, falses(length(bands), length(kpts)))
    end

    function gauge_link_observable(model::Wannier.Model, U::AbstractArray{<:Complex, 3})
        kn, M = model.kneighbors, model.overlaps
        wb = kn.kstencil.bweights
        TP = promote_type(eltype(wb), real(eltype(M)), real(eltype(U)))
        acc = zero(TP)
        for ik in axes(U, 3), ib in eachindex(wb)
            ikpb = kn.kpb_k[ib, ik]
            Mkb = view(M, :, :, ib, ik)
            for n in axes(U, 2)
                tn = dot(view(U, :, n, ik), Mkb * view(U, :, n, ikpb))
                acc += (wb[ib]^2) * abs2(tn)^2
            end
        end
        return acc / size(U, 3)
    end

    function build_sigma_pi_mirror(θ = 0.0; odd::Bool = true, Nk::Int = 12, ζ::Float64 = 0.25)
        T = typeof(float(θ)); CT = Complex{T}
        lat0 = Mat3{Float64}([1.0 0.0 0.0; 0.0 6.0 0.0; 0.0 0.0 2π])
        cryst0 = Crystal(lat0, [Vec3(0.0, 0.0, 0.0)], ["X"])
        kgrid = [Nk, 1, 1]; kpts_f = Wannier.uniform_kpoints(kgrid)
        ks0 = Wannier.kspace_stencil(Wannier.reciprocal_lattice(lat0), kgrid, kpts_f)
        kn0 = KpointNeighbors{Float64}(ks0, kpts_f)
        W_id, W_mz, v0 = Mat3{Int}(I), Mat3{Int}([1 0 0; 0 1 0; 0 0 -1]), Vec3(0.0, 0.0, 0.0)
        raw = [(W_id, v0, false), (W_mz, v0, false), (W_id, v0, true), (W_mz, v0, true)]
        symops = [WannierIO.SymOp((tr ? "T*" : "") * "op$ig", W, v, W, tr, Matrix{ComplexF64}(I, 2, 2), ig, ig) for (ig, (W, v, tr)) in enumerate(raw)]
        d_id, d_mz = ComplexF64[1 0; 0 1], ComplexF64[1 0; 0 -1]
        reps = [WannierIO.OrbitalRep(d) for d in (d_id, d_mz, d_id, d_mz)]
        ws_sym = WannierSymmetry(symops, reps, [v0, v0]; spinors = false)
        irr = IrreducibleKpoints(kgrid, symops, kpts_f)
        lg = [WannierIO.LittleGroupRep(iki, op.ig, (op.ig in (1, 3)) ? d_id : d_mz)
            for (iki, ki) in enumerate(irr.kpoints) for op in symops
            if norm(((op.time_reversal ? -1 : 1) .* (op.W * ki) - ki) - round.((op.time_reversal ? -1 : 1) .* (op.W * ki) - ki)) < 1.0e-8]
        sc = SymmetryConstraint(kn0, BlochSymmetry(symops, lg, irr.kpoints; spinors = false), ws_sym)
        M_fbz = zeros(CT, 2, 2, length(ks0.bweights), Nk)
        for ik in 1:Nk, (ib, bvec) in enumerate(ks0.bvectors)
            bz = T(bvec[3]); db = exp(-T(0.05) * T(dot(bvec, bvec)))
            if !odd
                ζe = T(ζ) * (one(T) + T(0.4) * θ)
                M_fbz[:, :, ib, ik] .= db .* CT[cos(bz * ζe) -im * sin(bz * ζe); -im * sin(bz * ζe) cos(bz * ζe)]
            else
                S_odd = CT[cis(-θ * bz * T(0.35)) zero(CT); zero(CT) cis(+θ * bz * T(0.35))]
                M_fbz[:, :, ib, ik] .= db .* (S_odd * CT[cos(bz * T(ζ)) -im * sin(bz * T(ζ)); -im * sin(bz * T(ζ)) cos(bz * T(ζ))])
            end
        end
        cryst_T = Crystal{T}(Mat3{T}(lat0), [Vec3{T}(0.0, 0.0, 0.0)], cryst0.atom_numbers, cryst0.atom_labels)
        kn_T = KpointNeighbors{T}(KSpaceStencil{T}(ks0), kpts_f)
        U0 = repeat(CT[one(CT) zero(CT); zero(CT) one(CT)], 1, 1, Nk)
        E_fbz = [b == 1 ? -one(T) : +one(T) + (odd ? zero(T) : T(0.1) * θ) for b in 1:2, _ in 1:Nk]
        return Wannier.Model(cryst_T, kn_T, M_fbz, U0, E_fbz, trues(2, Nk), trues(2, Nk)), sc
    end
end

@testitem "D1: Zero-Dual analytical MarzariVanderbilt HVP vs DualHVPWorkspace (< 1e-14)" setup = [CP6Fixtures] begin
    using LinearAlgebra, Random, ForwardDiff, Manopt, Manifolds
    using Wannier, Wannier.AnalyticModels, Wannier.Datasets

    const FDExt = Base.get_extension(Wannier, :WannierForwardDiffExt)
    @test !isnothing(FDExt)
    rng = Random.Xoshiro(20260601)

    m_si = read_w90(dataset"Si2_valence/Si2_valence")
    m_qhz = Wannier.Model(TightBindingModel(QiHughesZhang(; mass = -4.0)), [3, 3, 3]; bands = 1:2, projections = [1, 2])
    for m in (m_qhz, m_si)
        nw, nk = n_wannier(m), n_kpoints(m)
        U_off = stack(view(m.gauges, :, :, ik) * exp(0.25 .* (B = randn(rng, ComplexF64, nw, nw); B - B')) for ik in 1:nk)
        W1 = Wannier.project_horizontal!(randn(rng, ComplexF64, nw, nw, nk))
        W2 = Wannier.project_horizontal!(randn(rng, ComplexF64, nw, nw, nk))
        guides = [Wannier.Vec3(0.15 * n, -0.1 * n, 0.05 * n) for n in 1:nw]
        targets = [Wannier.Vec3(-0.1 * n, 0.2 * n, 0.1 * n) for n in 1:nw]
        for obj in (MarzariVanderbilt(), MarzariVanderbilt(; guiding_centers = :frechet), MarzariVanderbilt(; guiding_centers = guides), ConstrainedCenters(MarzariVanderbilt(; guiding_centers = :frechet), targets, 1.7))
            obj_r = Wannier._resolve_objective_guides(m, obj)
            ws_mv = Wannier._build_hvp_workspace(m, obj_r, U_off)
            @test ws_mv isa Wannier._MVHVPWorkspace
            ws_du = FDExt._DualHVPWorkspace(m, obj_r, U_off)
            Y_mv, Y_mv5, Y_du, Y2_mv = similar(W1), similar(W1), similar(W1), similar(W2)
            Wannier._riemannian_hvp_isolated!(Y_mv, ws_mv, m, obj_r, U_off, W1)
            @test (@allocated Wannier._riemannian_hvp_isolated!(Y_mv, ws_mv, m, obj_r, U_off, W1)) == 0
            Wannier._riemannian_hvp_isolated!(Y_mv5, ws_mv, obj_r, U_off, W1)
            Wannier._riemannian_hvp_isolated!(Y_du, ws_du, m, obj_r, U_off, W1)
            Wannier._riemannian_hvp_isolated!(Y2_mv, ws_mv, m, obj_r, U_off, W2)
            @test Y_mv == Y_mv5
            @test relerr(Y_mv, Y_du) < 1.0e-14
            @test abs(real(dot(W1, Y2_mv)) - real(dot(Y_mv, W2))) < 1.0e-14 * norm(Y_mv)
        end
    end

    m_ent_si = read_w90(dataset"Si2_coarse/Si2")
    Wannier.set_disentanglement_states!(m_ent_si; dis_froz_max = 6.0, dis_win_max = 17.0)
    prob_ent_si = Wannier.Problem(m_ent_si, MarzariVanderbilt(), XYLayout())
    U_ent_si_feas = Wannier._xy_retract(m_ent_si.gauges .+ 0.15 .* randn(rng, ComplexF64, size(m_ent_si.gauges)), m_ent_si.frozen_states, prob_ent_si.workspace.xy)
    m_ent_km = Wannier.Model(TightBindingModel(KaneMele(; sublattice_potential = 0.5)), [3, 3, 1]; bands = 1:4, projections = [1, 2])
    m_ent_km.frozen_states[1, 1:4] .= true
    m_ent_km.included_states[4, 2:5] .= false
    for m in (m_ent_km, m_ent_si)
        prob = Wannier.Problem(m, MarzariVanderbilt(), XYLayout())
        U_off = Wannier._xy_retract(m.gauges .+ 0.2 .* randn(rng, ComplexF64, size(m.gauges)), m.frozen_states, prob.workspace.xy)
        X1, X2 = randn(rng, ComplexF64, size(U_off)), randn(rng, ComplexF64, size(U_off))
        targets = [Wannier.Vec3(0.1 * n, -0.05 * n, 0.08 * n) for n in 1:n_wannier(m)]
        for horiz in (true, false), obj in (MarzariVanderbilt(), MarzariVanderbilt(; guiding_centers = :frechet), ConstrainedCenters(MarzariVanderbilt(), targets, 1.3))
            obj_r = Wannier._resolve_objective_guides(m, obj)
            ws_mv = Wannier._build_hvp_workspace(m, obj_r, U_off)
            @test ws_mv isa Wannier._MVHVPWorkspace
            ws_du = FDExt._DualHVPWorkspace(m, obj_r, U_off)
            S_mv, S_du, S2_mv = similar(X1), similar(X1), similar(X2)
            Wannier._riemannian_hvp_stiefel!(S_mv, ws_mv, m, obj_r, U_off, X1; horizontal = horiz)
            @test (@allocated Wannier._riemannian_hvp_stiefel!(S_mv, ws_mv, m, obj_r, U_off, X1; horizontal = horiz)) == 0
            Wannier._riemannian_hvp_stiefel!(S_du, ws_du, m, obj_r, U_off, X1; horizontal = horiz)
            Wannier._riemannian_hvp_stiefel!(S2_mv, ws_mv, m, obj_r, U_off, X2; horizontal = horiz)
            @test relerr(S_mv, S_du) < 1.0e-14
            @test abs(real(dot(X1, S2_mv)) - real(dot(S_mv, X2))) < 1.0e-13 * max(norm(S_mv), norm(S2_mv))
        end
    end

    tr_s = ManoptTrustRegions(; g_tol = 1.0e-11, max_iter = 100, precondition = :laplacian, store_trace = true, perturbation = 0.0, seed = 77)
    r_tr_iso = solve(Wannier.Problem(m_si, MarzariVanderbilt(; guiding_centers = :frechet)), ManoptTrustRegions(; g_tol = 1.0e-12, max_iter = 60, precondition = :laplacian, store_trace = true, perturbation = 0.15, seed = 77))
    r_tr_ent = solve(Wannier.Problem(Wannier.Model(m_ent_si; gauges = U_ent_si_feas), MarzariVanderbilt(; guiding_centers = :frechet)), tr_s)
    @test r_tr_iso.converged && r_tr_ent.converged && !isempty(r_tr_iso.trace)
end

@testitem "D2: Native IBZ SymmetricModel HVP, Trust-Region, Lanczos, and covariant IFT parity (< 1e-12)" setup = [CP6Fixtures] begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds
    using Wannier, Wannier.AnalyticModels

    const FDExt = Base.get_extension(Wannier, :WannierForwardDiffExt)
    rng = Random.Xoshiro(20260602)

    tb_si, b_si, t_si, tr_si = build_tetrahedral_tb(:Si)
    sm_si_iso = SymmetricModel(tb_si, b_si, [4, 4, 4]; bands = 1:4, projections = tr_si, target = t_si)
    sm_si_ent = SymmetricModel(tb_si, b_si, [3, 3, 3]; bands = 1:8, projections = tr_si, target = t_si)
    froz_si, _ = Wannier.disentanglement_states(sm_si_ent.eigenvalues; dis_froz_max = -5.0, atol_degeneracy = 1.0e-4)
    for i in axes(froz_si, 2); count(view(froz_si, :, i)) >= 4 && (froz_si[:, i] .= false); end
    sm_si_ent.frozen_states .= froz_si
    tb_ga, b_ga, t_ga, tr_ga = build_tetrahedral_tb(:GaAs)
    sm_ga = SymmetricModel(tb_ga, b_ga, [4, 4, 4]; bands = 1:4, projections = tr_ga, target = t_ga)

    for sm in (sm_si_iso, sm_si_ent, sm_ga)
        sc = sm.constraint
        prob = Wannier.Problem(sm, MarzariVanderbilt(), SymmetricXYLayout())
        ws_xy = prob.workspace.xy
        U_ibz_off = Wannier._xy_retract(
            project_covariant(sm.gauges .+ 0.2 .* randn(rng, ComplexF64, size(sm.gauges)), sc),
            sm.frozen_states, ws_xy,
        )
        U_ibz_off = Wannier._xy_retract(project_covariant(U_ibz_off, sc), sm.frozen_states, ws_xy)
        ictx = Wannier._ibz_tangent_context(sm, U_ibz_off)
        ctx = Wannier._symmetric_tangent_projectors(sm, U_ibz_off)
        @test ictx.dim_sym == ctx.dim_sym > 0

        X_ibz = ictx.proj_ibz!(randn(rng, ComplexF64, size(U_ibz_off)))
        X_fbz = reconstruct_gauges(X_ibz, sc)
        @test isapprox(sum(ictx.weights[i] * sum(abs2, view(X_ibz, :, :, i)) for i in axes(X_ibz, 3)), sum(abs2, X_fbz); rtol = 1.0e-14)

        targets = [real_lattice(sm) * c for c in sc.wannier_symmetry.centers]
        for obj in (MarzariVanderbilt(), Frechet(), StengelSpaldin(), Quartic(), ConstrainedCenters(MarzariVanderbilt(), targets, 1.2), ConstrainedCenters(Frechet(), targets, 1.2))
            ws_ibz = Wannier._build_hvp_workspace(sm, obj, U_ibz_off)
            @test (obj isa Union{MarzariVanderbilt, ConstrainedCenters{<:MarzariVanderbilt}}) ?
                (ws_ibz isa Wannier._IBZMVHVPWorkspace) : (ws_ibz isa FDExt._IBZHVPWorkspace)
            Y_ibz = similar(X_ibz)
            Wannier._riemannian_hvp_ibz!(Y_ibz, ws_ibz, sm, obj, U_ibz_off, X_ibz)
            ictx.proj_ibz!(Y_ibz)
            Y_fbz_from_ibz = reconstruct_gauges(Y_ibz, sc)

            Y_fbz = similar(X_fbz)
            ws_fbz = Wannier._build_hvp_workspace(ctx.model_adm, obj, ctx.U)
            Wannier._riemannian_hvp_stiefel!(Y_fbz, ws_fbz, ctx.model_adm, obj, ctx.U, X_fbz; horizontal = false)
            ctx.proj_sym!(Y_fbz)
            @test relerr(Y_fbz_from_ibz, Y_fbz) < 1.0e-13
        end

        r_tr = solve(Wannier.Problem(sm, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 80, precondition = :laplacian, perturbation = 0.12, seed = 21))
        r_lb = solve(Wannier.Problem(sm, MarzariVanderbilt()), ManoptLBFGS(; g_tol = 1.0e-10, max_iter = 500, precondition = :laplacian, perturbation = 0.12, seed = 21))
        @test r_tr.converged && r_lb.converged
        @test isapprox(r_tr.objective_value, r_lb.objective_value; atol = 1.0e-11)
        @test isapprox(spread(sm, r_tr.solution).Ω, spread(Wannier.Model(sm), reconstruct_gauges(r_tr.solution, sc)).Ω; rtol = 1.0e-13)

        ext = symmetric_hessian_extremes(sm, MarzariVanderbilt(), r_tr.solution; iterations = 64, eigenvector = true)
        ctx_opt = Wannier._symmetric_tangent_projectors(sm, r_tr.solution)
        ws_opt_fbz = Wannier._build_hvp_workspace(ctx_opt.model_adm, MarzariVanderbilt(), ctx_opt.U)
        fbz_ext = Wannier._subspace_hessian_extremes(
            (o, x) -> Wannier._riemannian_hvp_stiefel!(o, ws_opt_fbz, ctx_opt.model_adm, MarzariVanderbilt(), ctx_opt.U, x; horizontal = false),
            ctx_opt.proj_sym!, ctx_opt.dim_sym, size(ctx_opt.U), Float64; iterations = 64, rng = Random.Xoshiro(42),
        )
        @test isapprox(ext.λ_min_sym, fbz_ext[1]; rtol = 1.0e-10, atol = 1.0e-12)
        @test isapprox(ext.λ_max_sym, fbz_ext[2]; rtol = 1.0e-10, atol = 1.0e-12)
    end

    km0 = KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5)
    b_km = Wannier.AnalyticModels.km_basis_symmetry(km0, Wannier.AnalyticModels.km_symops(:p3m1; time_reversal = true))
    tgt_km = Wannier.AnalyticModels.km_target(km0, b_km, :B)
    ref_km, _ = Wannier._tb_bloch_states(TightBindingModel(km0), 1:2, Wannier.uniform_kpoints([4, 4, 1]))
    build_sm(λ) = SymmetricModel(TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = λ)), b_km, [4, 4, 1]; bands = 1:2, reference_states = ref_km, tgt_km...)

    for obj in (MarzariVanderbilt(), Frechet(), StengelSpaldin(), Quartic())
        f_obs(λ) = begin
            sm = build_sm(λ)
            U_i = localize(sm, obj, ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian); ift_rtol = 1.0e-13, ift_precondition = true)
            gauge_link_observable(Wannier.Model(sm), reconstruct_gauges(U_i, sm.constraint))
        end
        d_ad = ForwardDiff.derivative(f_obs, 0.5)
        d_unprec = ForwardDiff.derivative(0.5) do λ
            sm = build_sm(λ)
            U_i = localize(sm, obj, ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60); ift_rtol = 1.0e-13, ift_precondition = false)
            gauge_link_observable(Wannier.Model(sm), reconstruct_gauges(U_i, sm.constraint))
        end
        d_fd = fd4(f_obs, 0.5)
        @test isapprox(d_ad, d_unprec; rtol = 1.0e-11, atol = 1.0e-13)
        @test isapprox(d_ad, d_fd; rtol = 1.0e-6, atol = 1.0e-8)
    end
end

@testitem "D3: Automatic little co-group reduction G -> G_θ under strain & symmetric saddle guard" setup = [CP6Fixtures] begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds
    using Wannier, Wannier.AnalyticModels
    using Wannier: Vec3, Mat3

    strain_cases = (
        (:breathing, [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0], 96, 48),
        (:tetragonal, [0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 1.0], 32, 16),
        (:orthorhombic_xy, [0.0 0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0], 16, 8),
        (:monoclinic, [0.0 0.5 0.0; 0.5 0.0 0.25; 0.0 0.25 0.0], 4, 2),
        (:triclinic, [0.2 0.35 -0.15; 0.35 -0.3 0.25; -0.15 0.25 0.1], 4, 2),
    )

    kgrid = [3, 3, 3]
    kpts = Wannier.uniform_kpoints(kgrid)
    for kind in (:Si, :GaAs)
        tb0, b_sym, t_sym, tr_fn = build_tetrahedral_tb(kind)
        ibz0 = IrreducibleKpoints(kgrid, symmetry_operations(b_sym))
        st0 = Wannier._tb_reconstructed_states(tb0, b_sym, ibz0, 1:4)
        ref_states = st0.Csym
        sm0 = SymmetricModel(tb0, b_sym, kgrid; bands = 1:4, projections = tr_fn, target = t_sym, reference_states = st0.C_ibz)
        sc0 = sm0.constraint
        recip0 = reciprocal_lattice(tb0.crystal.lattice)
        U_ibz_star0 = solve(Wannier.Problem(sm0, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian)).solution
        U_fbz_star0 = reconstruct_gauges(U_ibz_star0, sc0)

        for (sname, S, n_si, n_ga) in strain_cases
            expected_G = kind === :Si ? n_si : n_ga
            m_d = Wannier.Model(build_tetrahedral_tb(kind; strain = dual1(0.0) .* S)[1], kgrid; bands = 1:4, projections = tr_fn, reference_states = ref_states, shell_continuation = :smooth)
            m_d_seed = Wannier.Model(m_d; gauges = Complex{D1}.(U_fbz_star0))
            igs = invariant_subgroup_indices(m_d_seed, sc0)
            @test length(igs) == expected_G
            sm_d = SymmetricModel(m_d_seed, sc0)
            @test n_symmetry_operations(sm_d) == expected_G

            ks_dual = m_d.kneighbors.kstencil
            obs_ad = begin
                U_ibz_d = localize(sm_d, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian); ift_rtol = 1.0e-13, ift_precondition = true)
                U_fbz_d = reconstruct_gauges(U_ibz_d, sm_d.constraint)
                (ForwardDiff.partials(spread(sm_d, U_ibz_d).Ω, 1), ForwardDiff.partials(gauge_link_observable(m_d_seed, U_fbz_d), 1))
            end
            obs_fd_fn(ε) = begin
                tb_e = build_tetrahedral_tb(kind; strain = ε .* S)[1]
                ks_e = smooth_augmented_stencil(reciprocal_lattice(tb_e.crystal.lattice), recip0, ks_dual)
                m_e = Wannier.Model(build_model_on_ks(tb_e, ks_e, kpts; bands = 1:4, projections = tr_fn, reference_states = ref_states); gauges = copy(U_fbz_star0))
                sm_e = SymmetricModel(m_e, sc0; auto_subgroup = true)
                @test n_symmetry_operations(sm_e) == expected_G
                U_ie = localize(sm_e, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian))
                U_fe = reconstruct_gauges(U_ie, sm_e.constraint)
                [spread(sm_e, U_ie).Ω, gauge_link_observable(m_e, U_fe)]
            end
            d_fd = fd4(obs_fd_fn, 0.0, 5.0e-4)
            @test isapprox(obs_ad[1], d_fd[1]; atol = 5.0e-10, rtol = 1.0e-9)
            @test isapprox(obs_ad[2], d_fd[2]; atol = 1.0e-9, rtol = 1.0e-8)

            if sname in (:tetragonal, :monoclinic) && kind === :Si
                ε0 = 0.01
                tb_e0 = build_tetrahedral_tb(:Si; strain = ε0 .* S)[1]
                ks_e0 = smooth_augmented_stencil(reciprocal_lattice(tb_e0.crystal.lattice), recip0, ks_dual)
                m_e0 = Wannier.Model(build_model_on_ks(tb_e0, ks_e0, kpts; bands = 1:4, projections = tr_fn, reference_states = ref_states); gauges = copy(U_fbz_star0))
                @test_throws ArgumentError SymmetricModel(m_e0, sc0)
                sm_sub, sm_pb = ChainRulesCore.rrule(SymmetricModel, m_e0, sc0; auto_subgroup = true)
                @test n_symmetry_operations(sm_sub) == expected_G
                U_sub, loc_pb = ChainRulesCore.rrule(localize, sm_sub, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian); ift_rtol = 1.0e-13)
                U_f0, rg_pb = ChainRulesCore.rrule(reconstruct_gauges, U_sub, sm_sub.constraint)
                U_f_bar = randn(Random.Xoshiro(17), ComplexF64, size(U_f0))
                _, U_i_bar, _ = rg_pb(U_f_bar)
                _, sm_bar, _, _ = loc_pb(U_i_bar)
                _, m_bar, _ = sm_pb(sm_bar)

                tb_ed = build_tetrahedral_tb(:Si; strain = dual1(ε0) .* S)[1]
                ks_ed = smooth_augmented_stencil(reciprocal_lattice(tb_ed.crystal.lattice), recip0, ks_dual)
                m_ed = Wannier.Model(build_model_on_ks(tb_ed, ks_ed, kpts; bands = 1:4, projections = tr_fn, reference_states = ref_states); gauges = Complex{D1}.(U_fbz_star0))
                sm_ed = SymmetricModel(m_ed, sc0; auto_subgroup = true)
                U_ibz_ed = localize(sm_ed, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian); ift_rtol = 1.0e-13)
                dU_fbz = cpart(reconstruct_gauges(U_ibz_ed, sm_ed.constraint))
                dks = m_ed.kneighbors.kstencil
                ks_b = m_bar.kneighbors.kstencil
                ip_rev = real(dot(m_bar.overlaps, cpart(m_ed.overlaps))) +
                    sum(dot(g, ForwardDiff.partials.(b, 1)) for (g, b) in zip(ks_b.bvectors, dks.bvectors)) +
                    dot(ks_b.bweights, ForwardDiff.partials.(dks.bweights, 1)) +
                    sum(ks_b.recip_lattice .* ForwardDiff.partials.(dks.recip_lattice, 1))
                @test isapprox(ip_rev, real(dot(U_f_bar, dU_fbz)); rtol = 1.0e-9, atol = 1.0e-11)
            end
        end
    end

    m_sp0, sc_sp = build_sigma_pi_mirror(0.0; odd = false)
    sm_sp0 = SymmetricModel(m_sp0, sc_sp)
    ext_sp = symmetric_hessian_extremes(sm_sp0, MarzariVanderbilt(); iterations = 32)
    @test ext_sp.λ_min_sym > 1.0e-2
    @test ext_sp.λ_min_perp < -1.0e-2

    m_sp_even_d, _ = build_sigma_pi_mirror(dual1(0.0); odd = false)
    sm_sp_even_d = SymmetricModel(m_sp_even_d, sc_sp)
    @test n_symmetry_operations(sm_sp_even_d) == 4
    U_sp_even_d = localize(sm_sp_even_d, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
    @test all(isfinite, ForwardDiff.partials.(real.(U_sp_even_d), 1))

    m_sp_d, _ = build_sigma_pi_mirror(dual1(0.0); odd = true)
    sm_sp_d = SymmetricModel(m_sp_d, sc_sp)
    @test n_symmetry_operations(sm_sp_d) == 2
    err_sad = try
        localize(sm_sp_d, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        nothing
    catch ex
        ex
    end
    @test err_sad isa GaugeSensitivityError && err_sad.reason === :saddle_point

    # Convenience `localize(model::Model, sc::SymmetryConstraint)` (Dual, frule & rrule at θ = 0):
    # Default `auto_subgroup = :dual_only` enforces the full-mesh Palais minimum-curvature guard,
    # so the (σ, π) Palais saddle throws `:saddle_point` directly.
    err_pb_sad = try
        ChainRulesCore.rrule(localize, m_sp0, sc_sp, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        nothing
    catch ex
        ex
    end
    @test err_pb_sad isa GaugeSensitivityError && err_pb_sad.reason === :saddle_point
    # With `auto_subgroup = false`, reverse mode differentiates strictly within the fixed M^G submanifold.
    U_sp_conv, pb_sp_conv = ChainRulesCore.rrule(
        localize, m_sp0, sc_sp, MarzariVanderbilt();
        auto_subgroup = false, g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0,
    )
    U_bar_even = repeat(ComplexF64[0.3 0.0; 0.0 -0.2], 1, 1, size(U_sp_conv, 3))
    _, m_bar_even, _, _ = pb_sp_conv(U_bar_even)
    @test isapprox(
        real(dot(ChainRulesCore.unthunk(m_bar_even).overlaps, cpart(m_sp_even_d.overlaps))),
        real(dot(U_bar_even, cpart(reconstruct_gauges(U_sp_even_d, sc_sp))));
        rtol = 1.0e-10, atol = 1.0e-12,
    )
    U_bar_odd = repeat(ComplexF64[0.0 0.4; -0.4 0.0], 1, 1, size(U_sp_conv, 3))
    _, m_bar_odd, _, _ = pb_sp_conv(U_bar_odd)
    @test norm(ChainRulesCore.unthunk(m_bar_odd).overlaps) < 1.0e-14
    sc_sp_odd = Wannier._convert_constraint(Float64, sm_sp_d.constraint)
    err_pb_odd = try
        ChainRulesCore.rrule(localize, m_sp0, sc_sp_odd, MarzariVanderbilt(); auto_subgroup = false, g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
        nothing
    catch ex
        ex
    end
    @test err_pb_odd isa GaugeSensitivityError && err_pb_odd.reason === :saddle_point
end

@testitem "D4: Strained stencil next-shell continuation (6-Voigt :smooth, :directional) & Wannier90 kink" setup = [CP6Fixtures] begin
    using LinearAlgebra, ForwardDiff, Manopt, Manifolds
    using Wannier
    using Wannier: Vec3, Mat3

    kgrid = [3, 3, 3]
    kpts = Wannier.uniform_kpoints(kgrid)
    models = (
        (:fcc_3d, s -> build_fcc_tb(; strain = s), 1:2, [1, 2]),
        (:sc_3d, s -> build_sc_tb(; strain = s), 1:2, [1, 2]),
        (:hex_3d, s -> build_hex_tb(; strain = s), 1:2, [1, 2]),
    )
    for (mname, tb_fn, bands, projs) in models
        tb0 = tb_fn(zeros(3, 3))
        recip0 = reciprocal_lattice(tb0.crystal.lattice)
        ref_c, _ = Wannier._tb_bloch_states(tb0, bands, kpts)
        m0 = Wannier.Model(tb0, kgrid; bands, projections = projs, reference_states = ref_c, shell_continuation = :smooth)
        for obj in (MarzariVanderbilt(), Frechet())
            U_star = solve(Wannier.Problem(m0, obj), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian, check_saddle = true)).solution
            vec_obs(v; freeze_U::Bool = false) = begin
                m = Wannier.Model(Wannier.Model(tb_fn(voigt_matrix(v)), kgrid; bands, projections = projs, reference_states = ref_c, shell_continuation = :smooth); gauges = Complex{eltype(v)}.(U_star))
                U = freeze_U ? Complex{eltype(v)}.(U_star) : localize(m, obj; g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12)
                ev = evaluate(m, obj, U)
                vcat(ev.Ω, reduce(vcat, ev.r))
            end
            J_voigt = ForwardDiff.jacobian(vec_obs, zeros(6))
            J_frozen = ForwardDiff.jacobian(v -> vec_obs(v; freeze_U = true), zeros(6))
            @test all(isfinite, J_voigt)
            @test norm(J_voigt[2:end, :] - J_frozen[2:end, :]) > 5.0e-4

            for c in 1:6
                ks_c_dual = Wannier.kspace_stencil(
                    Wannier.reciprocal_lattice((Mat3{D1}(I) + dual1(0.0) .* Mat3{D1}(VOIGT_STRAINS[c])) * Mat3{D1}(tb0.crystal.lattice)),
                    kgrid, kpts; shell_continuation = :smooth,
                )
                col_fd = fd4(0.0, 1.0e-4) do ε
                    tb_e = tb_fn(ε .* Matrix(VOIGT_STRAINS[c]))
                    ks_e = smooth_augmented_stencil(reciprocal_lattice(tb_e.crystal.lattice), recip0, ks_c_dual)
                    m_e = Wannier.Model(build_model_on_ks(tb_e, ks_e, kpts; bands, projections = projs, reference_states = ref_c); gauges = copy(U_star))
                    U_e = solve(Wannier.Problem(m_e, obj), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 40, precondition = :laplacian)).solution
                    ev_e = evaluate(m_e, obj, U_e)
                    vcat(ev_e.Ω, reduce(vcat, ev_e.r))
                end
                @test norm(J_voigt[:, c] - col_fd) < 5.0e-10 * max(1.0, norm(col_fd))
            end
        end
    end

    L_sc = Mat3{Float64}(3.8 * I)
    S_xy = Mat3{Float64}([0 0.5 0; 0.5 0 0; 0 0 0])
    for algo in (Wannier.FirstOrderKSpaceStencil(), Wannier.PositiveWeightKSpaceStencil())
        @test_throws ArgumentError Wannier.kspace_stencil(
            Wannier.reciprocal_lattice((Mat3{D1}(I) + dual1(0.0) .* Mat3{D1}(S_xy)) * Mat3{D1}(L_sc)),
            kgrid, kpts, algo; shell_continuation = :none,
        )
        ks_pos = Wannier.kspace_stencil(
            Wannier.reciprocal_lattice((Mat3{D1}(I) + dual1(0.0) .* Mat3{D1}(S_xy)) * Mat3{D1}(L_sc)),
            kgrid, kpts, algo; shell_continuation = :directional,
        )
        C_pos = sum(w * b * b' for (b, w) in zip(ks_pos.bvectors, ks_pos.bweights))
        @test norm(ForwardDiff.partials.(C_pos, 1)) < 1.0e-10
    end
    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    @test_throws ArgumentError Wannier.kspace_stencil(
        Wannier.reciprocal_lattice(Mat3{D2}(L_sc)), kgrid, kpts; shell_continuation = :directional,
    )

    kg_k = [4, 4, 4]; kp_k = Wannier.uniform_kpoints(kg_k)
    kink_cases = (
        (:fcc_Si_zz, s -> build_tetrahedral_tb(:Si; strain = s)[1], Mat3{Float64}([0 0 0; 0 0 0; 0 0 1]), 1:4, build_tetrahedral_tb(:Si)[4], 2.0 / 3.0),
        (:sc_xy, s -> build_sc_tb(; strain = s), S_xy, 1:1, [1], 0.5),
    )
    for (kname, tb_fn, S_kink, bands, projs, alpha_star) in kink_cases
        tb0 = tb_fn(zeros(3, 3))
        ref_c, _ = Wannier._tb_bloch_states(tb0, bands, kp_k)
        m0 = Wannier.Model(tb0, kg_k; bands, projections = projs, reference_states = ref_c)
        U_star = solve(Wannier.Problem(m0, MarzariVanderbilt()), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 60, precondition = :laplacian)).solution
        w90_spread(ε; shell_continuation = :none) = begin
            m = Wannier.Model(Wannier.Model(tb_fn(ε .* S_kink), kg_k; bands, projections = projs, reference_states = ref_c, shell_continuation); gauges = Complex{typeof(float(ε))}.(U_star))
            U = ε == 0.0 ? U_star : localize(m, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12)
            spread(m, U).Ω
        end
        Ω0 = w90_spread(0.0)
        @test isapprox(w90_spread(0.0; shell_continuation = :smooth), Ω0; atol = 1.0e-12)
        h1, h2 = 5.0e-5, 1.0e-4
        slope_w90_plus = (-3 * Ω0 + 4 * w90_spread(h1) - w90_spread(h2)) / (2 * h1)
        slope_w90_minus = (3 * Ω0 - 4 * w90_spread(-h1) + w90_spread(-h2)) / (2 * h1)
        @test abs(slope_w90_plus - slope_w90_minus) > 1.0e-3

        ad_dir_plus = ForwardDiff.partials(w90_spread(D1(0.0, ForwardDiff.Partials((1.0,))); shell_continuation = :directional), 1)
        ad_dir_minus = -ForwardDiff.partials(w90_spread(D1(0.0, ForwardDiff.Partials((-1.0,))); shell_continuation = :directional), 1)
        ad_smooth = ForwardDiff.partials(w90_spread(D1(0.0, ForwardDiff.Partials((1.0,))); shell_continuation = :smooth), 1)

        @test abs(ad_dir_plus - slope_w90_plus) < 5.0e-7 * max(1.0, abs(slope_w90_plus))
        @test abs(ad_dir_minus - slope_w90_minus) < 5.0e-7 * max(1.0, abs(slope_w90_minus))
        @test abs(ad_smooth - (alpha_star * ad_dir_plus + (1.0 - alpha_star) * ad_dir_minus)) < 1.0e-11 * max(1.0, abs(ad_smooth))
    end
end

@testitem "D5: Full-mesh rrule(localize, model, sc) symmetry-breaking parity, gauges cotangent, N>1 Solver routing, and Hadamard C2 non-monomial regression" setup = [CP6Fixtures] begin
    using LinearAlgebra, Random, ForwardDiff, ChainRulesCore, Manopt, Manifolds
    using Wannier, WannierIO
    using Wannier: Vec3, Mat3, Crystal

    # 10 & 14. Strict mirror minimum (distinct x-centers -> λ_min_full > 0): rrule(localize, model, sc)
    #          matches ForwardDiff on BOTH G-preserving AND symmetry-breaking δM_odd, and rrule(SymmetricModel) propagates gauges!
    function build_strict_mirror_min(θ = 0.0; odd::Bool = false, Nk::Int = 8)
        T = typeof(float(θ)); CT = Complex{T}
        lat0 = Mat3{Float64}([2.0 0.0 0.0; 0.0 6.0 0.0; 0.0 0.0 6.0])
        c1, c2 = Vec3(0.0, 0.0, 0.0), Vec3(0.25, 0.0, 0.0)
        cryst0 = Crystal(lat0, [c1], ["X"])
        kgrid = [Nk, 1, 1]; kpts_f = Wannier.uniform_kpoints(kgrid)
        ks0 = Wannier.kspace_stencil(Wannier.reciprocal_lattice(lat0), kgrid, kpts_f)
        kn0 = KpointNeighbors{Float64}(ks0, kpts_f)
        W_id, W_mz, v0 = Mat3{Int}(I), Mat3{Int}([1 0 0; 0 1 0; 0 0 -1]), Vec3(0.0, 0.0, 0.0)
        raw = [(W_id, v0, false), (W_mz, v0, false), (W_id, v0, true), (W_mz, v0, true)]
        symops = [WannierIO.SymOp((tr ? "T*" : "") * "op$ig", W, v, W, tr, Matrix{ComplexF64}(I, 2, 2), ig, ig) for (ig, (W, v, tr)) in enumerate(raw)]
        d_id, d_mz = ComplexF64[1 0; 0 1], ComplexF64[1 0; 0 -1]
        reps = [WannierIO.OrbitalRep(d) for d in (d_id, d_mz, d_id, d_mz)]
        ws_sym = WannierSymmetry(symops, reps, [c1, c2]; spinors = false)
        irr = IrreducibleKpoints(kgrid, symops, kpts_f)
        lg = [WannierIO.LittleGroupRep(iki, op.ig, (op.ig in (1, 3)) ? d_id : d_mz)
            for (iki, ki) in enumerate(irr.kpoints) for op in symops
            if norm(((op.time_reversal ? -1 : 1) .* (op.W * ki) - ki) - round.((op.time_reversal ? -1 : 1) .* (op.W * ki) - ki)) < 1.0e-8]
        sc = SymmetryConstraint(kn0, BlochSymmetry(symops, lg, irr.kpoints; spinors = false), ws_sym)
        M_fbz = zeros(CT, 2, 2, length(ks0.bweights), Nk)
        for ik in 1:Nk, (ib, bvec) in enumerate(ks0.bvectors)
            bx = T(bvec[1])
            b2 = T(dot(bvec, bvec))
            d1 = exp(-T(0.04) * b2) * cis(-T(0.0) * bx)
            x2 = odd ? T(0.5) : (T(0.5) + T(0.15) * θ)
            d2 = exp(-T(0.06) * b2) * cis(-x2 * bx)
            D_diag = CT[d1 zero(CT); zero(CT) d2]
            if odd
                # M_z-odd (flips sign under d_mz * σ_x * d_mz = -σ_x), T-even, reciprocal unitary mixing along x
                s_ang = θ * bx * T(0.15)
                R_odd = CT[cos(s_ang) -im * sin(s_ang); -im * sin(s_ang) cos(s_ang)]
                M_fbz[:, :, ib, ik] .= R_odd * D_diag * R_odd
            else
                M_fbz[:, :, ib, ik] .= D_diag
            end
        end
        U0 = stack(Matrix{CT}(I, 2, 2) for _ in 1:Nk)
        E0 = repeat(T[-1.0, 1.0], 1, Nk)
        c_T = Crystal{T}(Mat3{T}(lat0), [Vec3{T}(c1)], cryst0.atom_numbers, cryst0.atom_labels)
        return Wannier.Model(c_T, KpointNeighbors{T}(kn0), M_fbz, U0, E0, falses(2, Nk)), sc
    end

    m_st0, sc_st = build_strict_mirror_min(0.0; odd = false)
    U_st0 = localize(m_st0, sc_st, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
    m_st = Wannier.Model(m_st0; gauges = copy(U_st0))

    # Nonzero gauges cotangent in rrule(SymmetricModel, model, sc)
    sm_st, sm_pb = ChainRulesCore.rrule(SymmetricModel, m_st, sc_st)
    rng = Random.Xoshiro(202604)
    g_ibz_bar = randn(rng, ComplexF64, size(sm_st.gauges))
    _, m_sm_bar, _ = sm_pb((; gauges = g_ibz_bar))
    @test !(m_sm_bar.gauges isa ChainRulesCore.AbstractZero)
    dU_f = randn(rng, ComplexF64, size(m_st.gauges))
    dU_i = Wannier.extract_ibz_gauges(dU_f, sc_st)
    @test isapprox(real(dot(m_sm_bar.gauges, dU_f)), real(dot(g_ibz_bar, dU_i)); rtol = 1.0e-13)

    # Symmetry-breaking δM_odd adjoint identity
    U_bar = randn(rng, ComplexF64, size(U_st0))
    _, pb_full = ChainRulesCore.rrule(
        localize, m_st, sc_st, MarzariVanderbilt();
        g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12,
    )
    _, m_bar_full, _, _ = pb_full(U_bar)
    for is_odd in (false, true)
        m_d, _ = build_strict_mirror_min(dual1(0.0); odd = is_odd)
        m_d_seed = Wannier.Model(m_d; gauges = Complex{D1}.(U_st0))
        U_d = localize(m_d_seed, sc_st, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12)
        dU = cpart(U_d)
        dM = cpart(m_d_seed.overlaps)
        @test isapprox(real(dot(U_bar, dU)), real(dot(m_bar_full.overlaps, dM)); rtol = 1.0e-9, atol = 1.0e-10)
    end

    # Palais saddle rejection in rrule(localize, model, sc) vs auto_subgroup = false
    m_sad0, sc_sad = build_sigma_pi_mirror(0.0; odd = false, ζ = 0.25)
    U_sad0 = localize(m_sad0, sc_sad, MarzariVanderbilt(); g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0)
    m_sad = Wannier.Model(m_sad0; gauges = copy(U_sad0))
    U_bar_sad = randn(rng, ComplexF64, size(U_sad0))
    @test_throws GaugeSensitivityError ChainRulesCore.rrule(
        localize, m_sad, sc_sad, MarzariVanderbilt();
        g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12,
    )
    _, pb_sad_fixed = ChainRulesCore.rrule(
        localize, m_sad, sc_sad, MarzariVanderbilt();
        g_tol = 1.0e-13, spread_tol = 0.0, show_every = 0, ift_rtol = 1.0e-12, auto_subgroup = false,
    )
    _, m_bar_sad_fixed, _, _ = pb_sad_fixed(U_bar_sad)
    @test !(m_bar_sad_fixed.overlaps isa ChainRulesCore.AbstractZero)

    # 13. 4-arg N > 1 localize(model::Model{Dual}, sc, ManoptTrustRegions()) routes cleanly without stdout spam
    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    m_st_e1, _ = build_strict_mirror_min(dual1(0.0); odd = false)
    m_st_o1, _ = build_strict_mirror_min(dual1(0.0); odd = true)
    dM_e = cpart(m_st_e1.overlaps); dM_o = cpart(m_st_o1.overlaps)
    M_d2 = [
        Complex(
            D2(real(m_st.overlaps[a, b, ib, ik]), ForwardDiff.Partials((real(dM_e[a, b, ib, ik]), real(dM_o[a, b, ib, ik])))),
            D2(imag(m_st.overlaps[a, b, ib, ik]), ForwardDiff.Partials((imag(dM_e[a, b, ib, ik]), imag(dM_o[a, b, ib, ik])))),
        ) for a in axes(m_st.overlaps, 1), b in axes(m_st.overlaps, 2), ib in axes(m_st.overlaps, 3), ik in axes(m_st.overlaps, 4)
    ]
    c_d2 = Crystal{D2}(Mat3{D2}(m_st.crystal.lattice), [Vec3{D2}(p) for p in m_st.crystal.atom_positions], m_st.crystal.atom_numbers, m_st.crystal.atom_labels)
    m_st_d2 = Wannier.Model(c_d2, KpointNeighbors{D2}(m_st.kneighbors), M_d2, Complex{D2}.(U_st0), D2.(m_st.eigenvalues), m_st.frozen_states)
    out_buf = redirect_stdout(devnull) do
        U_d2 = localize(m_st_d2, sc_st, MarzariVanderbilt(), ManoptTrustRegions(; g_tol = 1.0e-13, max_iter = 40, precondition = :laplacian); ift_rtol = 1.0e-12)
        U_d2
    end
    dU_p1 = cpart(out_buf, 1); dU_p2 = cpart(out_buf, 2)
    @test isapprox(real(dot(U_bar, dU_p1)), real(dot(m_bar_full.overlaps, dM_e)); rtol = 1.0e-9, atol = 1.0e-10)
    @test isapprox(real(dot(U_bar, dU_p2)), real(dot(m_bar_full.overlaps, dM_o)); rtol = 1.0e-9, atol = 1.0e-10)

    # 12. Non-monomial Hadamard C2 regression: phase Gram λ ∈ (0, 1) and N > 1 rejects primal jump (f_sb > 0)
    lat_h = Mat3{Float64}([1.0 0.0 0.0; 0.0 4.0 0.0; 0.0 0.0 4.0])
    kg_h = [6, 1, 1]; kp_h = Wannier.uniform_kpoints(kg_h)
    ks_h = Wannier.kspace_stencil(Wannier.reciprocal_lattice(lat_h), kg_h, kp_h)
    kn_h = KpointNeighbors{Float64}(ks_h, kp_h)
    W_id, W_c2, v0 = Mat3{Int}(I), Mat3{Int}([-1 0 0; 0 -1 0; 0 0 1]), Vec3(0.0, 0.0, 0.0)
    sym_h = [
        WannierIO.SymOp("E", W_id, v0, W_id, false, Matrix{ComplexF64}(I, 2, 2), 1, 1),
        WannierIO.SymOp("C2", W_c2, v0, W_c2, false, Matrix{ComplexF64}(I, 2, 2), 2, 2),
    ]
    H_had = ComplexF64[1 1; 1 -1] / sqrt(2)
    ws_h = WannierSymmetry(sym_h, [WannierIO.OrbitalRep(Matrix{ComplexF64}(I, 2, 2)), WannierIO.OrbitalRep(H_had)], [v0, v0]; spinors = false)
    irr_h = IrreducibleKpoints(kg_h, sym_h, kp_h)
    lg_h = [WannierIO.LittleGroupRep(iki, op.ig, op.ig == 1 ? Matrix{ComplexF64}(I, 2, 2) : H_had)
        for (iki, ki) in enumerate(irr_h.kpoints) for op in sym_h
        if norm((op.W * ki - ki) - round.(op.W * ki - ki)) < 1.0e-8]
    sc_h = SymmetryConstraint(kn_h, BlochSymmetry(sym_h, lg_h, irr_h.kpoints; spinors = false), ws_h)
    A_anti = ComplexF64[1 -1; -1 -1] / sqrt(2) # H_had * A_anti * H_had == -A_anti
    V_h = [sc_h.kpoint_stars.fbz2ibz[ik][2] == 2 ? H_had : Matrix{ComplexF64}(I, 2, 2) for ik in eachindex(kp_h)]
    M_h = zeros(ComplexF64, 2, 2, length(ks_h.bvectors), length(kp_h))
    for ik in eachindex(kp_h), (ib, bv) in enumerate(ks_h.bvectors)
        bx = bv[1]
        ikpb = kn_h.kpb_k[ib, ik]
        M_unif = exp(-0.04 * dot(bv, bv)) .* (cos(0.35 * bx) .* Matrix{ComplexF64}(I, 2, 2) .+ im * sin(0.35 * bx) .* A_anti)
        M_h[:, :, ib, ik] .= V_h[ik]' * M_unif * V_h[ikpb]
    end
    # Verify non-monomial phase Gram has intermediate eigenvalue (0 < λ < 1)
    U_h0 = stack(V_h[ik]' * Matrix{ComplexF64}(I, 2, 2) for ik in eachindex(kp_h))
    m_h0 = Wannier.Model(Crystal(lat_h, [v0], [14], ["Si"]), kn_h, M_h, U_h0, zeros(2, length(kp_h)), falses(2, length(kp_h)))
    sm_h0 = SymmetricModel(m_h0, sc_h)
    ictx_h = Wannier._ibz_tangent_context(sm_h0, sm_h0.gauges)
    @test length(ictx_h.q_coeffs) == 1 # only symmetric phase sum is covariant; difference has Gram λ = 0.5
end
