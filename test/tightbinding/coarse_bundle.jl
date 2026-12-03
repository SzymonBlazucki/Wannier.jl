@testitem "CoarseBundle shapes, Hermiticity, unitarity, reciprocity, and operator fallbacks" begin
    using LinearAlgebra, Wannier
    using Wannier.Datasets

    tb_si = read_w90_tb(dataset"Si2/outputs/WS/Si2")
    @test_throws ArgumentError coarse_bundle_tensors(tb_si; kgrid = (0, 4, 4))
    @test_throws ArgumentError coarse_bundle_tensors(tb_si; frozen_max = 6.0, frozen_width = 0.0)

    cb0 = coarse_bundle_tensors(tb_si; kgrid = (4, 4, 4))
    @test cb0 isa CoarseBundle{Float64}
    @test cb0.kgrid == (4, 4, 4) && length(cb0.kpoints) == 64
    @test length(cb0.bvectors_frac) == 6 && length(cb0.bvectors_cart) == 6
    @test size(cb0.kpb_k) == (6, 64) && cb0.minus_b == [2, 1, 4, 3, 6, 5]
    @test size(cb0.H) == (8, 8, 64) && size(cb0.A) == (8, 8, 3, 64)
    @test size(cb0.DH) == (8, 8, 3, 64) && size(cb0.M) == (8, 8, 6, 64)
    @test size(cb0.F) == (8, 8, 64) && size(cb0.H_tilde) == (8, 8, 64)
    @test size(cb0.DH_tilde) == (8, 8, 3, 64) && size(cb0.M_tilde) == (8, 8, 6, 64)
    @test cb0.frozen_max === nothing && cb0.energy_shift == 0.0
    @test cb0.H_tilde == cb0.H && cb0.DH_tilde == cb0.DH && cb0.M_tilde == cb0.M
    @test all(ik -> opnorm(cb0.F[:, :, ik] - I) == 0.0, 1:64)

    cb = coarse_bundle_tensors(tb_si; kgrid = [4, 3, 2], frozen_max = 6.5, frozen_width = 0.25, energy_shift_offset = 2.0)
    nk = 24
    @test cb.kgrid == (4, 3, 2) && cb.frozen_max == 6.5 && cb.energy_shift == 8.5
    for ik in 1:nk
        @test opnorm(cb.H[:, :, ik] - cb.H[:, :, ik]') < 1.0e-14
        @test opnorm(cb.F[:, :, ik] - cb.F[:, :, ik]') < 1.0e-14
        @test opnorm(cb.H_tilde[:, :, ik] - cb.H_tilde[:, :, ik]') < 1.0e-14
        for α in 1:3
            @test opnorm(cb.A[:, :, α, ik] - cb.A[:, :, α, ik]') < 1.0e-14
            @test opnorm(cb.DH[:, :, α, ik] - cb.DH[:, :, α, ik]') < 1.0e-14
            @test opnorm(cb.DH_tilde[:, :, α, ik] - cb.DH_tilde[:, :, α, ik]') < 1.0e-14
        end
        for ib in 1:6
            ikpb = cb.kpb_k[ib, ik]
            @test cb.kpb_k[cb.minus_b[ib], ikpb] == ik
            @test opnorm(cb.M[:, :, ib, ik]' * cb.M[:, :, ib, ik] - I) < 1.0e-14
            @test opnorm(cb.M[:, :, cb.minus_b[ib], ikpb] - cb.M[:, :, ib, ik]') < 1.0e-14
            @test opnorm(cb.M_tilde[:, :, cb.minus_b[ib], ikpb] - cb.M_tilde[:, :, ib, ik]') < 1.0e-14
        end
        evals_H = eigvals(Hermitian(cb.H[:, :, ik]))
        evals_Ht = eigvals(Hermitian(cb.H_tilde[:, :, ik]))
        froz_idx = findall(<=(6.5), evals_H)
        if !isempty(froz_idx)
            @test all(<(-0.5), evals_Ht[1:length(froz_idx)])
        end
    end

    # `:position` preference over `:berry_connection`, and `:centers` fallback when neither is present
    tb_pos = TightBindingModel(
        tb_si.crystal, tb_si.centers, tb_si.Rspace,
        (; hamiltonian = tb_si.operators.hamiltonian, position = tb_si.operators.berry_connection), nothing,
    )
    cb_pos = coarse_bundle_tensors(tb_pos; kgrid = (4, 3, 2), frozen_max = 6.5)
    @test cb_pos.A == cb.A && cb_pos.M == cb.M && cb_pos.H_tilde == cb.H_tilde

    tb_cen = TightBindingModel(
        tb_si.crystal, tb_si.centers, tb_si.Rspace,
        (; hamiltonian = tb_si.operators.hamiltonian), nothing,
    )
    @test_throws ArgumentError coarse_bundle_tensors(tb_cen; kgrid = (2, 2, 2), require_position = true)
    @test_logs (:warn, r"falling back to diagonal") coarse_bundle_tensors(tb_cen; kgrid = (2, 2, 2), warn_missing_position = true)
    cb_cen = coarse_bundle_tensors(tb_cen; kgrid = (4, 4, 4))
    for ik in 1:64, ib in 1:6
        S_ref = Wannier._tb_shift_matrix(tb_cen, :centers, cb_cen.kpoints[ik], cb_cen.bvectors_frac[ib])
        @test opnorm(cb_cen.M[:, :, ib, ik] - Matrix(S_ref)) < 1.0e-14
    end

    # O(|b|^3) consistency between midpoint A-average and midpoint k+b/2 evaluation in `_tb_shift_matrix`
    tb_v = read_w90_tb(dataset"Si2_valence/outputs/WS/Si2_valence")
    errs_shift = map((4, 8, 16)) do N
        cb_n = coarse_bundle_tensors(tb_v; kgrid = (N, N, N))
        S_mid = Wannier._tb_shift_matrix(tb_v, :operator, cb_n.kpoints[1], cb_n.bvectors_frac[1])
        opnorm(cb_n.M[:, :, 1, 1] - S_mid)
    end
    @test errs_shift[2] / errs_shift[1] < 0.14 && errs_shift[3] / errs_shift[2] < 0.14
end

@testitem "CoarseBundle exact global U(N_w) covariance and smooth k-dependent Bloch gauge covariance" begin
    using LinearAlgebra, Random, Wannier
    using Wannier.Datasets

    rng = Random.Xoshiro(20260701)
    haar_u(n) = (F = qr(randn(rng, ComplexF64, n, n)); Matrix(F.Q) * Diagonal([F.R[i, i] / abs(F.R[i, i]) for i in 1:n]))
    rel_err(A, B) = norm(A - B) / max(1.0, norm(B))

    # 1. Exact `< 1e-14` two-sided covariance under global / site unitary W ∈ U(8)
    tb_si = read_w90_tb(dataset"Si2/outputs/WS/Si2")
    W = haar_u(8)
    H_rot = similar(tb_si.operators.hamiltonian.coefficients)
    P_src = tb_si.operators.berry_connection.coefficients
    P_rot = similar(P_src)
    for ir in axes(H_rot, 3)
        H_rot[:, :, ir] .= W' * view(tb_si.operators.hamiltonian.coefficients, :, :, ir) * W
        for α in 1:3
            P_rot[:, :, α, ir] .= W' * view(P_src, :, :, α, ir) * W
        end
    end
    tb_W = TightBindingModel(
        tb_si.crystal, tb_si.centers, tb_si.Rspace,
        (;
            hamiltonian = Wannier.WannierOperator(H_rot, tb_si.operators.hamiltonian.law, tb_si.Rspace; hermitian = true),
            position = Wannier.WannierOperator(P_rot, Wannier.PolarVector(Wannier.Even()), tb_si.Rspace; hermitian = true),
        ),
        nothing,
    )
    cb0 = coarse_bundle_tensors(tb_si; kgrid = (4, 4, 4), frozen_max = 6.2)
    cbW = coarse_bundle_tensors(tb_W; kgrid = (4, 4, 4), frozen_max = 6.2)
    sc_H = maximum(ik -> norm(cb0.H[:, :, ik]), 1:64)
    sc_DH = maximum( norm(cb0.DH[:, :, α, ik]) for α in 1:3, ik in 1:64 )
    for ik in 1:64
        @test norm(cbW.H[:, :, ik] - W' * cb0.H[:, :, ik] * W) / sc_H < 1.0e-14
        @test rel_err(cbW.F[:, :, ik], W' * cb0.F[:, :, ik] * W) < 1.0e-14
        @test norm(cbW.H_tilde[:, :, ik] - W' * cb0.H_tilde[:, :, ik] * W) / sc_H < 1.0e-14
        for α in 1:3
            @test rel_err(cbW.A[:, :, α, ik], W' * cb0.A[:, :, α, ik] * W) < 1.0e-14
            @test norm(cbW.DH[:, :, α, ik] - W' * cb0.DH[:, :, α, ik] * W) / sc_DH < 1.0e-14
            @test norm(cbW.DH_tilde[:, :, α, ik] - W' * cb0.DH_tilde[:, :, α, ik] * W) / sc_DH < 1.0e-14
        end
        for ib in 1:6
            @test rel_err(cbW.M[:, :, ib, ik], W' * cb0.M[:, :, ib, ik] * W) < 1.0e-14
            @test rel_err(cbW.M_tilde[:, :, ib, ik], W' * cb0.M_tilde[:, :, ib, ik] * W) < 1.0e-14
        end
    end

    # 2. Smooth non-Abelian k-dependent gauge W(k) = W0 * W1(k1) * W2(k2) * W3(k3) ∈ U(4)
    #    with exact finite Fourier support so `tb_scr` is an exact R-space TightBindingModel!
    tb_v = read_w90_tb(dataset"Si2_valence/outputs/WS/Si2_valence")
    R_sub = [Wannier.Vec3(ix, iy, iz) for ix in -1:1 for iy in -1:1 for iz in -1:1]
    dom0 = Wannier.RSpaceDomain(tb_v.crystal.lattice, R_sub)
    H_c0 = zeros(ComplexF64, 4, 4, length(R_sub))
    P_c0 = zeros(ComplexF64, 4, 4, 3, length(R_sub))
    src_map = Dict(R => ir for (ir, R) in enumerate(tb_v.Rspace.vectors))
    for (ir, R) in enumerate(R_sub)
        isrc = get(src_map, R, 0)
        isrc == 0 && continue
        H_c0[:, :, ir] .= tb_v.operators.hamiltonian.coefficients[:, :, isrc]
        P_c0[:, :, :, ir] .= tb_v.operators.berry_connection.coefficients[:, :, :, isrc]
    end
    for (ir, R) in enumerate(R_sub)
        ir_neg = findfirst(==(-R), R_sub)::Int
        ir > ir_neg && continue
        H_avg = 0.5 .* (H_c0[:, :, ir] .+ H_c0[:, :, ir_neg]')
        H_c0[:, :, ir] .= H_avg; H_c0[:, :, ir_neg] .= H_avg'
        for α in 1:3
            P_avg = 0.5 .* (P_c0[:, :, α, ir] .+ P_c0[:, :, α, ir_neg]')
            P_c0[:, :, α, ir] .= P_avg; P_c0[:, :, α, ir_neg] .= P_avg'
        end
    end
    tb_clean = TightBindingModel(
        tb_v.crystal, tb_v.centers, dom0,
        (;
            hamiltonian = Wannier.WannierOperator(H_c0, tb_v.operators.hamiltonian.law, dom0; hermitian = true),
            position = Wannier.WannierOperator(P_c0, Wannier.PolarVector(Wannier.Even()), dom0; hermitian = true),
        ),
        nothing,
    )

    W0 = haar_u(4)
    us = [normalize(randn(rng, ComplexF64, 4)) for _ in 1:3]
    Ps = [u * u' for u in us]
    L_lat = tb_v.crystal.lattice
    eval_Wk(kf) = begin
        W1 = Matrix{ComplexF64}(I, 4, 4) + (cis(2π * kf[1]) - 1.0) .* Ps[1]
        W2 = Matrix{ComplexF64}(I, 4, 4) + (cis(2π * kf[2]) - 1.0) .* Ps[2]
        W3 = Matrix{ComplexF64}(I, 4, 4) + (cis(2π * kf[3]) - 1.0) .* Ps[3]
        dW_df = (
            W0 * (2π * im * cis(2π * kf[1]) .* Ps[1]) * W2 * W3,
            W0 * W1 * (2π * im * cis(2π * kf[2]) .* Ps[2]) * W3,
            W0 * W1 * W2 * (2π * im * cis(2π * kf[3]) .* Ps[3]),
        )
        Wk = W0 * W1 * W2 * W3
        dW_dc = ntuple(α -> sum((L_lat[α, j] / (2π)) .* dW_df[j] for j in 1:3), 3)
        Wk, dW_dc
    end

    # Exact inverse Fourier transform on 5×5×5 grid -> R ∈ [-2, 2]^3 (exact since degree ∈ [-2, 2]^3)
    R_big = [Wannier.Vec3(ix, iy, iz) for ix in -2:2 for iy in -2:2 for iz in -2:2]
    dom_scr = Wannier.RSpaceDomain(tb_v.crystal.lattice, R_big)
    cb_fft = coarse_bundle_tensors(tb_clean; kgrid = (5, 5, 5))
    nk_fft = length(cb_fft.kpoints)
    H_scr_k = Array{ComplexF64}(undef, 4, 4, nk_fft)
    A_scr_k = Array{ComplexF64}(undef, 4, 4, 3, nk_fft)
    for (ik, kf) in enumerate(cb_fft.kpoints)
        Wk, dW_dc = eval_Wk(kf)
        @test opnorm(Wk' * Wk - I) < 1.0e-14
        H_scr_k[:, :, ik] .= Wk' * cb_fft.H[:, :, ik] * Wk
        for α in 1:3
            A_scr_k[:, :, α, ik] .= Wk' * cb_fft.A[:, :, α, ik] * Wk + im .* (Wk' * dW_dc[α])
        end
    end
    inv_ph = [cis(-2π * dot(kf, R)) / nk_fft for kf in cb_fft.kpoints, R in dom_scr.vectors]
    H_scr_R = reshape(reshape(H_scr_k, 16, nk_fft) * inv_ph, 4, 4, length(dom_scr))
    P_scr_R = reshape(reshape(A_scr_k, 48, nk_fft) * inv_ph, 4, 4, 3, length(dom_scr))
    tb_scr = TightBindingModel(
        tb_v.crystal, tb_v.centers, dom_scr,
        (;
            hamiltonian = Wannier.WannierOperator(H_scr_R, tb_v.operators.hamiltonian.law, dom_scr; hermitian = true),
            position = Wannier.WannierOperator(P_scr_R, Wannier.PolarVector(Wannier.Even()), dom_scr; hermitian = true),
        ),
        nothing,
    )

    err_M = Float64[]
    for N in (4, 8, 16)
        c1 = coarse_bundle_tensors(tb_clean; kgrid = (N, N, N), frozen_max = 4.0)
        c2 = coarse_bundle_tensors(tb_scr; kgrid = (N, N, N), frozen_max = 4.0)
        sH = maximum(ik -> norm(c1.H[:, :, ik]), eachindex(c1.kpoints))
        sDH = maximum(norm(c1.DH[:, :, α, ik]) for α in 1:3, ik in eachindex(c1.kpoints))
        max_H = max_DH = max_Ht = max_DHt = max_M = 0.0
        for (ik, kf) in enumerate(c1.kpoints)
            Wk, _ = eval_Wk(kf)
            max_H = max(max_H, norm(c2.H[:, :, ik] - Wk' * c1.H[:, :, ik] * Wk) / sH)
            max_Ht = max(max_Ht, norm(c2.H_tilde[:, :, ik] - Wk' * c1.H_tilde[:, :, ik] * Wk) / sH)
            for α in 1:3
                max_DH = max(max_DH, norm(c2.DH[:, :, α, ik] - Wk' * c1.DH[:, :, α, ik] * Wk) / sDH)
                max_DHt = max(max_DHt, norm(c2.DH_tilde[:, :, α, ik] - Wk' * c1.DH_tilde[:, :, α, ik] * Wk) / sDH)
            end
            for ib in 1:6
                ikpb = c1.kpb_k[ib, ik]
                Wkpb, _ = eval_Wk(c1.kpoints[ikpb])
                max_M = max(max_M, opnorm(c2.M[:, :, ib, ik] - Wk' * c1.M[:, :, ib, ik] * Wkpb))
            end
        end
        @test max_H < 1.0e-13
        @test max_Ht < 1.0e-13
        @test max_DH < 1.0e-13
        @test max_DHt < 1.0e-13
        push!(err_M, max_M)
    end
    # Midpoint parallel-transport links satisfy O(N_k^{-3}) per-link gauge covariance
    @test err_M[2] / err_M[1] < 0.16 && err_M[3] / err_M[2] < 0.14
end

@testitem "Degenerate-safe Daleckii-Krein ForwardDiff through coarse_bundle_tensors on dia-Si vs FD4" begin
    using LinearAlgebra, ForwardDiff, Wannier

    # Exact O_h-symmetric 8-orbital sp3 diamond-Si tight-binding model:
    # - Exact 3-fold Γ_{25'} valence and 3-fold Γ_{15} conduction degeneracies at k = (0, 0, 0)
    # - Exact 4-fold Wyckoff site-center degeneracies on Si_1 (0,0,0) and Si_2 (1/4,1/4,1/4)
    a0 = 5.43
    L0 = Wannier.Mat3{Float64}([0.0 a0/2 a0/2; a0/2 0.0 a0/2; a0/2 a0/2 0.0])
    τ1, τ2 = Wannier.Vec3(0.0, 0.0, 0.0), Wannier.Vec3(0.25, 0.25, 0.25)
    cryst = Crystal(L0, [τ1, τ2], [14, 14], ["Si1", "Si2"])
    centers = [τ1, τ1, τ1, τ1, τ2, τ2, τ2, τ2]
    R_nn = [Wannier.Vec3(0, 0, 0), Wannier.Vec3(-1, 0, 0), Wannier.Vec3(0, -1, 0), Wannier.Vec3(0, 0, -1)]
    R_all = unique(vcat(R_nn, [-R for R in R_nn]))
    dom = Wannier.RSpaceDomain(L0, R_all)

    function build_dia_si_tb(θ::AbstractVector{T}) where {T <: Real}
        CT = Complex{T}
        nR = length(dom)
        H = zeros(CT, 8, 8, nR)
        P = zeros(CT, 8, 8, 3, nR)
        ir0 = Wannier.index_Rvector(dom, Wannier.Vec3(0, 0, 0))
        es, ep = T(-4.2), T(1.2)
        H[1, 1, ir0] = es; H[5, 5, ir0] = es
        for a in 1:3
            sh = a == 3 ? θ[2] : -θ[2] / 2
            H[1 + a, 1 + a, ir0] = ep + sh
            H[5 + a, 5 + a, ir0] = ep + sh
        end
        H[2, 3, ir0] += θ[3]; H[3, 2, ir0] += θ[3]
        H[6, 7, ir0] += θ[3]; H[7, 6, ir0] += θ[3]

        for i in 1:8, α in 1:3
            P[i, i, α, ir0] = CT((L0 * centers[i])[α])
        end
        for base in (0, 4), a in 1:3
            dsp = θ[4] + (a == 1 ? θ[5] : zero(T))
            P[base + 1, base + 1 + a, a, ir0] += dsp
            P[base + 1 + a, base + 1, a, ir0] += dsp
        end
        P[2, 3, 1, ir0] += T(0.5) * θ[5]; P[3, 2, 1, ir0] += T(0.5) * θ[5]

        v_ss, v_sp, v_pps, v_ppp = T(-2.05) + θ[1], T(2.48) - T(0.7) * θ[1], T(2.72) + T(0.5) * θ[1], T(-0.85)
        for R in R_nn
            ir = Wannier.index_Rvector(dom, R)
            ir_neg = Wannier.index_Rvector(dom, -R)
            d = L0 * (τ2 + Wannier.Vec3{Float64}(R) - τ1)
            u = d / norm(d)
            blk = zeros(CT, 4, 4)
            blk[1, 1] = v_ss
            for a in 1:3
                blk[1, 1 + a] = v_sp * u[a]
                blk[1 + a, 1] = -v_sp * u[a]
                for b in 1:3
                    blk[1 + a, 1 + b] = (a == b ? v_ppp : zero(T)) + (v_pps - v_ppp) * u[a] * u[b]
                end
            end
            H[1:4, 5:8, ir] .+= blk
            H[5:8, 1:4, ir_neg] .+= blk'
            for α in 1:3, a in 1:3
                dip = θ[6] * u[α] * u[a]
                P[1, 5 + a, α, ir] += dip
                P[5 + a, 1, α, ir_neg] += dip
            end
        end
        return TightBindingModel(
            cryst, centers, dom,
            (;
                hamiltonian = Wannier.WannierOperator(H, Wannier.Scalar(Wannier.Even()), dom; hermitian = true),
                position = Wannier.WannierOperator(P, Wannier.PolarVector(Wannier.Even()), dom; hermitian = true),
            ),
            nothing,
        )
    end

    # Evaluate AT θ0 = zeros(6), right on the exact 3-fold Γ_{25'} and 4-fold Wyckoff site degeneracies!
    θ0 = zeros(6)
    cb_at_0 = coarse_bundle_tensors(build_dia_si_tb(θ0); kgrid = (4, 4, 4))
    E_gamma = eigvals(Hermitian(cb_at_0.H[:, :, 1]))
    @test count(e -> abs(e - E_gamma[2]) < 1.0e-13, E_gamma) == 3
    @test count(e -> abs(e - E_gamma[5]) < 1.0e-13, E_gamma) == 3
    X_site = sum(cb_at_0.bvectors_cart[1][α] .* 0.5 .* (cb_at_0.A[:, :, α, 1] .+ cb_at_0.A[:, :, α, cb_at_0.kpb_k[1, 1]]) for α in 1:3)
    E_site = eigvals(Hermitian(X_site))
    @test count(e -> abs(e - E_site[1]) < 1.0e-13, E_site) == 4
    @test count(e -> abs(e - E_site[5]) < 1.0e-13, E_site) == 4

    ef_si = E_gamma[2] + 0.15
    W_probe = [Complex(sin(0.7i + 1.3j), cos(1.1i - 0.5j)) for i in 1:8, j in 1:8]
    function bundle_probe(θ::AbstractVector{T}) where {T <: Real}
        cb = coarse_bundle_tensors(build_dia_si_tb(θ); kgrid = (4, 4, 4), frozen_max = ef_si, frozen_width = 0.25)
        s = zero(T)
        for ik in 1:64
            w = T(1 + 0.03 * ik)
            s += w * real(tr(W_probe' * cb.H_tilde[:, :, ik])) + T(0.4) * w * sum(abs2, cb.F[:, :, ik])
            for α in 1:3
                s += T(0.25 * α) * real(tr(W_probe' * cb.DH_tilde[:, :, α, ik])) + T(0.1 * α) * real(tr(W_probe' * cb.A[:, :, α, ik]))
            end
            for ib in 1:6
                s += T(0.15 * ib) * real(tr(W_probe' * cb.M_tilde[:, :, ib, ik])) + T(0.2 * ib) * real(tr(W_probe' * cb.M[:, :, ib, ik]))
            end
        end
        return s / 64
    end

    g_ad = ForwardDiff.gradient(bundle_probe, θ0)
    @test !any(isnan, g_ad) && norm(g_ad) > 0.1

    h = 5.0e-4
    fd6(fn, x0, p) = begin
        ep = [i == p ? 1.0 : 0.0 for i in eachindex(x0)]
        (-fn(x0 .- 3h .* ep) + 9 * fn(x0 .- 2h .* ep) - 45 * fn(x0 .- h .* ep) + 45 * fn(x0 .+ h .* ep) - 9 * fn(x0 .+ 2h .* ep) + fn(x0 .+ 3h .* ep)) / (60h)
    end
    fd4(fn, x0, p) = begin
        ep = [i == p ? 1.0 : 0.0 for i in eachindex(x0)]
        (fn(x0 .- 2h .* ep) - 8 * fn(x0 .- h .* ep) + 8 * fn(x0 .+ h .* ep) - fn(x0 .+ 2h .* ep)) / (12h)
    end
    g_fd4 = [fd4(bundle_probe, θ0, p) for p in 1:6]
    g_fd6 = [fd6(bundle_probe, θ0, p) for p in 1:6]
    @test norm(g_ad - g_fd4) / norm(g_fd4) < 1.0e-10
    @test norm(g_ad - g_fd6) / norm(g_fd6) < 1.0e-11
    @test maximum(abs, g_ad - g_fd6) < 1.0e-10

    θ1 = [0.08, 1.0e-8, -0.05, 0.18, 1.0e-7, 0.06]
    fn1(v) = bundle_probe(v[1:6]) + sum(abs2, coarse_bundle_tensors(build_dia_si_tb(v[1:6]); kgrid = (3, 3, 3), frozen_max = ef_si + v[7]).H_tilde)
    v0 = vcat(θ1, 0.0)
    g_ad1 = ForwardDiff.gradient(fn1, v0)
    @test !any(isnan, g_ad1)
    g_fd1 = [fd6(fn1, v0, p) for p in 1:7]
    @test norm(g_ad1 - g_fd1) / norm(g_fd1) < 1.0e-11

    # Nested Dual guard (`ArgumentError`, not `StackOverflowError`) + ChainRules `rrule`s
    @test_throws ArgumentError ForwardDiff.hessian(bundle_probe, θ0)

    using ChainRulesCore, Random
    rng_cr = Random.Xoshiro(20260799)
    H_deg = Matrix{ComplexF64}(cb_at_0.H[:, :, 1])
    dH_raw = randn(rng_cr, ComplexF64, 8, 8); dH_herm = 0.5 .* (dH_raw .+ dH_raw')
    Y_bar = randn(rng_cr, ComplexF64, 8, 8)
    Y_val, pb_hf = ChainRulesCore.rrule(Wannier._hermitian_func, sin, cos, H_deg)
    _, _, _, H_bar = pb_hf(Y_bar)
    D1_cr = ForwardDiff.Dual{Nothing, Float64, 1}
    Y_dual = Wannier._hermitian_func(sin, cos, Complex{D1_cr}.(H_deg) .+ D1_cr(0.0, ForwardDiff.Partials((1.0,))) .* Complex{D1_cr}.(dH_herm))
    dY_fwd = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), Y_dual)
    @test isapprox(real(dot(Y_bar, dY_fwd)), real(dot(H_bar, dH_herm)); rtol = 1.0e-11, atol = 1.0e-12)

    tb_cr0 = build_dia_si_tb(θ0)
    cb_cr, pb_cb = ChainRulesCore.rrule(coarse_bundle_tensors, tb_cr0; kgrid = (3, 3, 3), frozen_max = ef_si, frozen_width = 0.25)
    H_t_bar = randn(rng_cr, ComplexF64, size(cb_cr.H_tilde))
    M_t_bar = randn(rng_cr, ComplexF64, size(cb_cr.M_tilde))
    DH_t_bar = randn(rng_cr, ComplexF64, size(cb_cr.DH_tilde))
    F_bar = randn(rng_cr, ComplexF64, size(cb_cr.F))
    _, tb_bar = pb_cb((; H_tilde = H_t_bar, M_tilde = M_t_bar, DH_tilde = DH_t_bar, F = F_bar))
    g_cr = map(1:6) do p
        ep = [i == p ? 1.0 : 0.0 for i in 1:6]
        tb_d = build_dia_si_tb(D1_cr.(θ0, ForwardDiff.Partials.(((e,) for e in ep))))
        dHc = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), tb_d.operators.hamiltonian.coefficients)
        dPc = map(z -> ComplexF64(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)), tb_d.operators.position.coefficients)
        real(dot(tb_bar.operators.hamiltonian.coefficients, dHc)) + real(dot(tb_bar.operators.position.coefficients, dPc))
    end
    fn_cr(v) = begin
        c = coarse_bundle_tensors(build_dia_si_tb(v); kgrid = (3, 3, 3), frozen_max = ef_si, frozen_width = 0.25)
        real(dot(H_t_bar, c.H_tilde)) + real(dot(M_t_bar, c.M_tilde)) + real(dot(DH_t_bar, c.DH_tilde)) + real(dot(F_bar, c.F))
    end
    @test norm(g_cr - ForwardDiff.gradient(fn_cr, θ0)) < 1.0e-10 * max(1.0, norm(g_cr))
end

@testitem "Danskin Envelope Theorem on U(8)-scrambled 3D zb-GaAs with symmetric frozen-window filter" begin
    using LinearAlgebra, Random, ForwardDiff, Wannier
    const Optim = Wannier.Optim

    rng = Random.Xoshiro(20260702)
    haar_u(n) = (F = qr(randn(rng, ComplexF64, n, n)); Matrix(F.Q) * Diagonal([F.R[i, i] / abs(F.R[i, i]) for i in 1:n]))

    a0 = 5.653
    L0 = Wannier.Mat3{Float64}([0.0 a0/2 a0/2; a0/2 0.0 a0/2; a0/2 a0/2 0.0])
    τ_ga, τ_as = Wannier.Vec3(0.0, 0.0, 0.0), Wannier.Vec3(0.25, 0.25, 0.25)
    cryst = Crystal(L0, [τ_ga, τ_as], [31, 33], ["Ga", "As"])
    centers = [τ_ga, τ_ga, τ_ga, τ_ga, τ_as, τ_as, τ_as, τ_as]
    R_nn = [Wannier.Vec3(0, 0, 0), Wannier.Vec3(-1, 0, 0), Wannier.Vec3(0, -1, 0), Wannier.Vec3(0, 0, -1)]
    R_2nn = [Wannier.Vec3(ix, iy, iz) for ix in -1:1 for iy in -1:1 for iz in -1:1 if count(!=(0), (ix, iy, iz)) == 2 && abs(ix + iy + iz) <= 2]
    dom = Wannier.RSpaceDomain(L0, unique(vcat(R_nn, [-R for R in R_nn], R_2nn, [-R for R in R_2nn])))

    function build_gaas_tb(θ::AbstractVector{T}; cond_noise::Float64 = 0.0) where {T <: Real}
        CT = Complex{T}
        H = zeros(CT, 8, 8, length(dom))
        P = zeros(CT, 8, 8, 3, length(dom))
        ir0 = Wannier.index_Rvector(dom, Wannier.Vec3(0, 0, 0))
        H[1, 1, ir0] = T(-5.6) + θ[1]
        H[5, 5, ir0] = T(-8.2) - T(0.5) * θ[1]
        for a in 1:3
            H[1 + a, 1 + a, ir0] = T(2.4 + 0.35 * cond_noise * a) + θ[2]
            H[5 + a, 5 + a, ir0] = T(0.9) - T(0.4) * θ[2]
        end
        for i in 1:8, α in 1:3
            P[i, i, α, ir0] = CT((L0 * centers[i])[α])
        end
        for a in 1:3
            P[1, 1 + a, a, ir0] = θ[5]; P[1 + a, 1, a, ir0] = θ[5]
            P[5, 5 + a, a, ir0] = T(0.22) + T(0.6) * θ[5]; P[5 + a, 5, a, ir0] = T(0.22) + T(0.6) * θ[5]
        end
        v_ss, v_sp, v_ps, v_pps, v_ppp = T(-1.85) + θ[3], T(2.15) + θ[4], T(2.45) - T(0.5) * θ[4], T(2.55) + T(0.4) * θ[3], T(-0.78)
        for R in R_nn
            ir, ir_neg = Wannier.index_Rvector(dom, R), Wannier.index_Rvector(dom, -R)
            d = L0 * (τ_as + Wannier.Vec3{Float64}(R) - τ_ga)
            u = d / norm(d)
            blk = zeros(CT, 4, 4)
            blk[1, 1] = v_ss
            for a in 1:3
                blk[1, 1 + a] = v_sp * u[a]; blk[1 + a, 1] = -v_ps * u[a]
                for b in 1:3
                    blk[1 + a, 1 + b] = (a == b ? v_ppp : zero(T)) + (v_pps - v_ppp) * u[a] * u[b]
                end
            end
            H[1:4, 5:8, ir] .+= blk; H[5:8, 1:4, ir_neg] .+= blk'
            for α in 1:3, a in 1:3
                dip = θ[6] * u[α] * u[a]
                P[1, 5 + a, α, ir] += dip; P[5 + a, 1, α, ir_neg] += dip
            end
        end
        return TightBindingModel(
            cryst, centers, dom,
            (;
                hamiltonian = Wannier.WannierOperator(H, Wannier.Scalar(Wannier.Even()), dom; hermitian = true),
                position = Wannier.WannierOperator(P, Wannier.PolarVector(Wannier.Even()), dom; hermitian = true),
            ),
            nothing,
        )
    end

    θ_true = [0.0, 0.0, 0.0, 0.0, 0.20, 0.08]
    θ_eval = [0.18, -0.14, 0.12, -0.09, 0.25, 0.11]
    ef_gaas, tw_gaas = 3.6, 0.5
    kg = (3, 2, 2)
    cb_ref = coarse_bundle_tensors(build_gaas_tb(θ_true; cond_noise = 1.5); kgrid = kg, frozen_max = ef_gaas, frozen_width = tw_gaas)
    nk = length(cb_ref.kpoints)

    # Scramble target bundle at EVERY k-point by independent random Haar unitaries U_scr[ik] ∈ U(8)
    U_scr = stack(haar_u(8) for _ in 1:nk)
    T_unscr = (H_tilde = cb_ref.H_tilde, DH_tilde = cb_ref.DH_tilde, M_tilde = cb_ref.M_tilde, F = cb_ref.F)
    H_scr = similar(cb_ref.H_tilde); DH_scr = similar(cb_ref.DH_tilde); M_scr = similar(cb_ref.M_tilde); F_scr = similar(cb_ref.F)
    for ik in 1:nk
        Uk = view(U_scr, :, :, ik)
        H_scr[:, :, ik] .= Uk' * view(cb_ref.H_tilde, :, :, ik) * Uk
        F_scr[:, :, ik] .= Uk' * view(cb_ref.F, :, :, ik) * Uk
        for α in 1:3; DH_scr[:, :, α, ik] .= Uk' * view(cb_ref.DH_tilde, :, :, α, ik) * Uk; end
        for ib in 1:6
            Ukpb = view(U_scr, :, :, cb_ref.kpb_k[ib, ik])
            M_scr[:, :, ib, ik] .= Uk' * view(cb_ref.M_tilde, :, :, ib, ik) * Ukpb
        end
    end
    T_scr = (H_tilde = H_scr, DH_tilde = DH_scr, M_tilde = M_scr, F = F_scr)

    λ_v, λ_M, λ_F = 0.35, 1.0, 1.0
    function quotient_loss(cb::CoarseBundle{T}, tgt, W::Array{ComplexF64, 3}) where {T <: Real}
        acc = zero(T)
        for ik in 1:nk
            Wk = view(W, :, :, ik)
            acc += sum(abs2, view(cb.H_tilde, :, :, ik) .- Wk' * view(tgt.H_tilde, :, :, ik) * Wk)
            acc += λ_F * sum(abs2, view(cb.F, :, :, ik) .- Wk' * view(tgt.F, :, :, ik) * Wk)
            for α in 1:3
                acc += λ_v * sum(abs2, view(cb.DH_tilde, :, :, α, ik) .- Wk' * view(tgt.DH_tilde, :, :, α, ik) * Wk)
            end
            for ib in 1:6
                Wkpb = view(W, :, :, cb.kpb_k[ib, ik])
                acc += λ_M * sum(abs2, view(cb.M_tilde, :, :, ib, ik) .- Wk' * view(tgt.M_tilde, :, :, ib, ik) * Wkpb)
            end
        end
        return acc / nk
    end

    function wirtinger_ascent!(G::Array{ComplexF64, 3}, cb::CoarseBundle{Float64}, tgt, W::Array{ComplexF64, 3})
        for ik in 1:nk
            Wk = view(W, :, :, ik)
            Gk = 2.0 .* (view(tgt.H_tilde, :, :, ik) * Wk * view(cb.H_tilde, :, :, ik)') .+
                (2.0 * λ_F) .* (view(tgt.F, :, :, ik) * Wk * view(cb.F, :, :, ik)')
            for α in 1:3
                Gk .+= (2.0 * λ_v) .* (view(tgt.DH_tilde, :, :, α, ik) * Wk * view(cb.DH_tilde, :, :, α, ik)')
            end
            for ib in 1:6
                Wkpb = view(W, :, :, cb.kpb_k[ib, ik])
                Gk .+= (2.0 * λ_M) .* (view(tgt.M_tilde, :, :, ib, ik) * Wkpb * view(cb.M_tilde, :, :, ib, ik)')
            end
            G[:, :, ik] .= Gk
        end
        return G
    end

    function unpack_skew!(X::AbstractMatrix{ComplexF64}, v::AbstractVector{Float64})
        idx = 0
        inv_s2 = inv(√2.0)
        for i in 1:8
            idx += 1; X[i, i] = ComplexF64(0.0, v[idx])
            for j in (i + 1):8
                re_v, im_v = v[idx + 1] * inv_s2, v[idx + 2] * inv_s2; idx += 2
                X[i, j] = ComplexF64(re_v, im_v); X[j, i] = ComplexF64(-re_v, im_v)
            end
        end
        return X
    end

    function pack_skew!(v::AbstractVector{Float64}, S::AbstractMatrix{ComplexF64})
        idx = 0
        s2 = √2.0
        for i in 1:8
            idx += 1; v[idx] = imag(S[i, i])
            for j in (i + 1):8
                v[idx + 1] = s2 * real(S[i, j]); v[idx + 2] = s2 * imag(S[i, j]); idx += 2
            end
        end
        return v
    end

    # Detached Singer spectral synchronization cold-start + Polar-SVD sweeps + exact Cayley L-BFGS polish on U(8)^{N_k}
    function solve_inner_polar_bridge(
            cb::CoarseBundle{Float64},
            tgt;
            W_init::Union{Nothing, Array{ComplexF64, 3}} = nothing,
            sweeps::Int = W_init === nothing ? 32 : 8,
        )
        W = if W_init === nothing
            Up = Array{ComplexF64, 3}(undef, 8, 8, nk)
            Ut = Array{ComplexF64, 3}(undef, 8, 8, nk)
            C_intra = zeros(ComplexF64, 8, 8, nk)
            for ik in 1:nk
                Up[:, :, ik] .= eigen(Hermitian(view(cb.H_tilde, :, :, ik))).vectors
                Ut[:, :, ik] .= eigen(Hermitian(view(tgt.H_tilde, :, :, ik))).vectors
                Upi, Uti = view(Up, :, :, ik), view(Ut, :, :, ik)
                for α in 1:3
                    vp_e = Upi' * view(cb.DH_tilde, :, :, α, ik) * Upi
                    vt_e = Uti' * view(tgt.DH_tilde, :, :, α, ik) * Uti
                    C_intra[:, :, ik] .+= vt_e .* conj.(vp_e)
                end
                for i in 1:8
                    C_intra[i, i, ik] = 0.0 + 0.0im
                end
            end
            d_kb = ones(ComplexF64, nk, 8)
            for b in 1:8
                Kb = zeros(ComplexF64, nk, nk)
                for ik in 1:nk, ib in (1, 3, 5)
                    ikpb = cb.kpb_k[ib, ik]
                    lt = dot(view(Ut, :, b, ik), view(tgt.M_tilde, :, :, ib, ik) * view(Ut, :, b, ikpb))
                    lp = dot(view(Up, :, b, ik), view(cb.M_tilde, :, :, ib, ik) * view(Up, :, b, ikpb))
                    w_e = lt * conj(lp)
                    Kb[ik, ikpb] += w_e
                    Kb[ikpb, ik] += conj(w_e)
                end
                if norm(Kb) > 1.0e-10
                    ub = eigen(Hermitian(0.5 .* (Kb .+ Kb'))).vectors[:, end]
                    for ik in 1:nk
                        m = abs(ub[ik])
                        d_kb[ik, b] = m > 1.0e-12 ? ub[ik] / m : 1.0 + 0.0im
                    end
                end
            end
            B_tot = zeros(ComplexF64, 8, 8)
            for ik in 1:nk
                dk = view(d_kb, ik, :)
                B_tot .+= λ_v .* (Diagonal(conj.(dk)) * view(C_intra, :, :, ik) * Diagonal(dk))
                for ib in (1, 3, 5)
                    ikpb = cb.kpb_k[ib, ik]
                    Lt = view(Ut, :, :, ik)' * view(tgt.M_tilde, :, :, ib, ik) * view(Ut, :, :, ikpb)
                    Lp = view(Up, :, :, ik)' * view(cb.M_tilde, :, :, ib, ik) * view(Up, :, :, ikpb)
                    We = Lt .* conj.(Lp)
                    B_tot .+= λ_M .* (Diagonal(conj.(dk)) * We * Diagonal(view(d_kb, ikpb, :)))
                end
            end
            B_tot .= 0.5 .* (B_tot .+ B_tot')
            for i in 1:8
                B_tot[i, i] = 0.0 + 0.0im
            end
            gamma = ones(ComplexF64, 8)
            for b in 2:8
                zb = dot(conj.(B_tot[b, 1:(b - 1)]), gamma[1:(b - 1)])
                abs(zb) > 1.0e-12 && (gamma[b] = zb / abs(zb))
            end
            for _ in 1:16
                zg = B_tot * gamma
                for b in 1:8
                    abs(zg[b]) > 1.0e-12 && (gamma[b] = zg[b] / abs(zg[b]))
                end
            end
            W0 = Array{ComplexF64, 3}(undef, 8, 8, nk)
            for ik in 1:nk
                ph = d_kb[ik, :] .* gamma
                W0[:, :, ik] .= view(Ut, :, :, ik) * Diagonal(ph) * view(Up, :, :, ik)'
            end
            W0
        else
            copy(W_init)
        end
        G = similar(W)
        # 1. Gauss-Seidel Polar-SVD sweeps (`08_route3` §3.3) normalized by spectral scale
        scale = max(1.0, maximum(ik -> opnorm(cb.H_tilde[:, :, ik])^2, 1:nk))
        η_w = 0.25 / scale
        for _ in 1:sweeps, ik in 1:nk
            Wk = view(W, :, :, ik)
            Gk = 2.0 .* (view(tgt.H_tilde, :, :, ik) * Wk * view(cb.H_tilde, :, :, ik)') .+
                (2.0 * λ_F) .* (view(tgt.F, :, :, ik) * Wk * view(cb.F, :, :, ik)')
            for α in 1:3; Gk .+= (2.0 * λ_v) .* (view(tgt.DH_tilde, :, :, α, ik) * Wk * view(cb.DH_tilde, :, :, α, ik)'); end
            for ib in 1:6; Gk .+= (2.0 * λ_M) .* (view(tgt.M_tilde, :, :, ib, ik) * view(W, :, :, cb.kpb_k[ib, ik]) * view(cb.M_tilde, :, :, ib, ik)'); end
            W[:, :, ik] .= lowdin_orthonormalize(Wk .+ η_w .* Gk)
        end
        # 2. Exact Cayley-map L-BFGS polish (gauge-fixing global U(1) mode x[1] = 0) to `< 1e-14`
        for stage in 1:2
            W0 = copy(W)
            Xk = zeros(ComplexF64, 8, 8)
            invs = Vector{Matrix{ComplexF64}}(undef, nk)
            function fg!(F, grad, x)
                for ik in 1:nk
                    unpack_skew!(Xk, view(x, (64 * (ik - 1) + 1):(64 * ik)))
                    ik == 1 && (Xk[1, 1] = 0.0)
                    inv_m = inv(Matrix{ComplexF64}(I, 8, 8) .- 0.5 .* Xk)
                    invs[ik] = inv_m
                    W[:, :, ik] .= view(W0, :, :, ik) * (inv_m * (Matrix{ComplexF64}(I, 8, 8) .+ 0.5 .* Xk))
                end
                if grad !== nothing
                    wirtinger_ascent!(G, cb, tgt, W)
                    for ik in 1:nk
                        inv_p = invs[ik]'
                        Mk = inv_p * (view(W0, :, :, ik)' * view(G, :, :, ik)) * inv_p
                        Sk = (-1.0 / nk) .* (Mk .- Mk')
                        pack_skew!(view(grad, (64 * (ik - 1) + 1):(64 * ik)), Sk)
                    end
                    grad[1] = 0.0
                end
                return F === nothing ? nothing : quotient_loss(cb, tgt, W)
            end
            res = Optim.optimize(Optim.only_fg!(fg!), zeros(64 * nk), Optim.LBFGS(; m = 24), Optim.Options(g_tol = 1.0e-14, x_abstol = 0.0, f_reltol = 0.0, iterations = 1200))
            fg!(true, nothing, Optim.minimizer(res))
            Optim.g_residual(res) < 1.0e-13 && break
        end
        return copy(W)
    end

    # 1. Exact `< 1e-14` gauge invariance of `min_W J(θ_eval, W)` under independent U(8)^{N_k} scrambling,
    #    both from warm start AND from completely blind Singer spectral synchronization (`W_init = nothing`,
    #    without touching `U_scr`)!
    cb_eval = coarse_bundle_tensors(build_gaas_tb(θ_eval); kgrid = kg, frozen_max = ef_gaas, frozen_width = tw_gaas)
    W_unscr = solve_inner_polar_bridge(cb_eval, T_unscr; W_init = stack(Matrix{ComplexF64}(I, 8, 8) for _ in 1:nk))
    W_cold = solve_inner_polar_bridge(cb_eval, T_scr; W_init = nothing)
    G_cold = similar(W_cold); wirtinger_ascent!(G_cold, cb_eval, T_scr, W_cold)
    @test maximum(ik -> norm(0.5 .* (W_cold[:, :, ik]' * G_cold[:, :, ik] .- G_cold[:, :, ik]' * W_cold[:, :, ik])), 1:nk) < 1.0e-8
    @test abs(quotient_loss(cb_eval, T_scr, W_cold) - quotient_loss(cb_eval, T_unscr, W_unscr)) < 1.0e-13
    W_star = W_cold

    # 2. Danskin's Envelope Theorem: ForwardDiff.gradient at detached W_star vs central FD4 of `min_W J(θ, W)`!
    grad_danskin = ForwardDiff.gradient(
        θ -> quotient_loss(coarse_bundle_tensors(build_gaas_tb(θ); kgrid = kg, frozen_max = ef_gaas, frozen_width = tw_gaas), T_scr, W_star),
        θ_eval,
    )
    @test !any(isnan, grad_danskin) && norm(grad_danskin) > 0.05

    h = 1.0e-4
    bilevel_min_J(θ) = begin
        cb_p = coarse_bundle_tensors(build_gaas_tb(θ); kgrid = kg, frozen_max = ef_gaas, frozen_width = tw_gaas)
        Wp = solve_inner_polar_bridge(cb_p, T_scr; W_init = W_star, sweeps = 0)
        quotient_loss(cb_p, T_scr, Wp)
    end
    grad_bilevel_fd4 = map(1:6) do p
        ep = [i == p ? 1.0 : 0.0 for i in 1:6]
        (bilevel_min_J(θ_eval .- 2h .* ep) - 8 * bilevel_min_J(θ_eval .- h .* ep) + 8 * bilevel_min_J(θ_eval .+ h .* ep) - bilevel_min_J(θ_eval .+ 2h .* ep)) / (12h)
    end
    @test maximum(abs, grad_danskin - grad_bilevel_fd4) < 1.0e-9
    @test norm(grad_danskin - grad_bilevel_fd4) / norm(grad_bilevel_fd4) < 1.0e-10
end
