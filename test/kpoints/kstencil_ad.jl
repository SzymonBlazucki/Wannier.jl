# Derivative of the k-space stencil with respect to the lattice (forward mode).
#
# The finite-difference formulas for centres and spreads rest on the completeness
# condition C = Σ_b w_b b bᵀ = 1. A strained stencil must keep it to first order; then a
# point-like Wannier function at r₀, whose overlaps exp(-i b·r₀) do not change under a
# homogeneous deformation F = 1 + ε S, has the centre derivative S r₀ (closed form).

@testitem "strained k-space stencil keeps completeness to first order, or says it cannot" begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier
    using Wannier: Mat3, Vec3

    D = ForwardDiff.Dual{Nothing, Float64, 1}
    function strained(lattice0, S, kgrid; kwargs...)
        ε = D(0.0, ForwardDiff.Partials((1.0,)))
        lattice = (Mat3{D}(I) + ε * Mat3{D}(S)) * Mat3{D}(lattice0)
        return Wannier.kspace_stencil(
            Wannier.reciprocal_lattice(lattice), kgrid, Wannier.uniform_kpoints(kgrid),
            Wannier.FirstOrderKSpaceStencil(); kwargs...,
        )
    end
    strain(i, j) = (m = zeros(3, 3); m[i, j] += 0.5; m[j, i] += 0.5; Mat3(m))

    a = 4.0
    lattices = (
        fcc = Mat3(a / 2 * [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]),
        bcc = Mat3(a / 2 * [-1.0 1.0 1.0; 1.0 -1.0 1.0; 1.0 1.0 -1.0]),
        sc = Mat3(a * Matrix(1.0I, 3, 3)),
        tetragonal = Mat3([a 0.0 0.0; 0.0 a 0.0; 0.0 0.0 1.3a]),
        hexagonal = Mat3([a -a / 2 0.0; 0.0 a * sqrt(3) / 2 0.0; 0.0 0.0 1.63a]),
        triclinic = Mat3([3.1 0.4 0.3; 0.0 2.7 0.5; 0.0 0.0 3.4]),
    )
    kgrid = [4, 4, 4]
    r0_frac = Vec3(0.13, 0.21, 0.37)

    # (lattice, strain component) pairs whose first shells stay complete at first order
    consistent = [
        (:fcc, (2, 3)), (:fcc, (1, 3)), (:fcc, (1, 2)),
        (:bcc, (1, 1)), (:bcc, (3, 3)), (:bcc, (2, 3)), (:bcc, (1, 2)),
        (:sc, (1, 1)), (:sc, (3, 3)),
        (:tetragonal, (1, 1)), (:tetragonal, (3, 3)),
        (:hexagonal, (1, 1)), (:hexagonal, (3, 3)), (:hexagonal, (1, 2)),
        (:triclinic, (1, 1)), (:triclinic, (2, 3)), (:triclinic, (1, 2)),
    ]
    for (name, (i, j)) in consistent
        S = strain(i, j)
        ks = strained(lattices[name], S, kgrid)
        b, w = ks.bvectors, ks.bweights
        C = sum(w[n] * b[n] * b[n]' for n in eachindex(b))
        @test norm(ForwardDiff.value.(C) - I) < 1.0e-12
        @test norm(ForwardDiff.partials.(C, 1)) < 1.0e-10
        # independent anchor: centre of a point-like Wannier function follows the lattice
        r0 = lattices[name] * r0_frac
        rbar = sum(w[n] * b[n] * dot(ForwardDiff.value.(b[n]), r0) for n in eachindex(b))
        @test ForwardDiff.value.(rbar) ≈ r0
        @test ForwardDiff.partials.(rbar, 1) ≈ S * r0 rtol = 1.0e-9
    end

    # pairs that need further shells once strained: a clear error instead of a wrong
    # derivative (the centre derivative used to come out wrong by 150–200 %)
    inconsistent = [
        (:fcc, (1, 1)), (:fcc, (3, 3)),
        (:sc, (1, 2)), (:sc, (2, 3)),
        (:tetragonal, (1, 2)), (:tetragonal, (1, 3)),
        (:hexagonal, (1, 3)), (:hexagonal, (2, 3)),
    ]
    for (name, (i, j)) in inconsistent
        @test_throws "completeness" strained(lattices[name], strain(i, j), kgrid)
        S = strain(i, j)
        ks = strained(lattices[name], S, kgrid; shell_continuation = :smooth)
        b, w = ks.bvectors, ks.bweights
        C = sum(w[n] * b[n] * b[n]' for n in eachindex(b))
        @test norm(ForwardDiff.value.(C) - I) < 1.0e-12
        @test norm(ForwardDiff.partials.(C, 1)) < 1.0e-10
        r0 = lattices[name] * r0_frac
        rbar = sum(w[n] * b[n] * dot(ForwardDiff.value.(b[n]), r0) for n in eachindex(b))
        @test ForwardDiff.value.(rbar) ≈ r0
        @test ForwardDiff.partials.(rbar, 1) ≈ S * r0 rtol = 1.0e-9
    end

    # Float64 and zero-partial Dual stencils have identical n_bvectors under both :none and :smooth
    kpts_u = Wannier.uniform_kpoints(kgrid)
    ks_f64_sm = Wannier.kspace_stencil(Wannier.reciprocal_lattice(lattices.fcc), kgrid, kpts_u; shell_continuation = :smooth)
    ks_d0_sm = Wannier.kspace_stencil(Wannier.reciprocal_lattice(Mat3{D}(lattices.fcc)), kgrid, kpts_u; shell_continuation = :smooth)
    @test length(ks_f64_sm.bvectors) == length(ks_d0_sm.bvectors)
    @test all(iszero, ForwardDiff.partials.(ks_d0_sm.bweights, 1))

    # an unperturbed lattice of Dual type takes the fast path and has no derivative
    ks0 = Wannier.kspace_stencil(
        Wannier.reciprocal_lattice(Mat3{D}(lattices.fcc)), kgrid, kpts_u,
        Wannier.FirstOrderKSpaceStencil(),
    )
    @test all(iszero, ForwardDiff.partials.(ks0.bweights, 1))
end

@testitem "ChainRulesCore.rrule for kspace_stencil matches FD4" begin
    using LinearAlgebra, Random, ChainRulesCore, ForwardDiff, Wannier
    using Wannier: Mat3, Vec3

    fd4(f, x, h = 1.0e-4) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)
    kgrid = [3, 3, 3]
    kpts = Wannier.uniform_kpoints(kgrid)
    recip0 = Wannier.reciprocal_lattice(Mat3([3.9 0.25 -0.1; 0.2 4.3 0.15; -0.05 0.1 5.1]))
    rng = Random.Xoshiro(19)
    dR = Mat3(randn(rng, 3, 3))
    ks, pb = ChainRulesCore.rrule(Wannier.kspace_stencil, recip0, kgrid, kpts)
    bv_bar = [Vec3(randn(rng, 3)) for _ in ks.bvectors]
    wb_bar = randn(rng, length(ks.bweights))
    rec_bar_in = Mat3(randn(rng, 3, 3))
    _, R_bar, _, _ = pb((; recip_lattice = rec_bar_in, bvectors = bv_bar, bweights = wb_bar))
    d_fd = fd4(0.0) do t
        kst = Wannier.kspace_stencil(recip0 + t .* dR, kgrid, kpts)
        sum(rec_bar_in .* kst.recip_lattice) + sum(dot(bv_bar[i], kst.bvectors[i]) for i in eachindex(bv_bar)) + dot(wb_bar, kst.bweights)
    end
    @test isapprox(sum(R_bar .* dR), d_fd; rtol = 1.0e-10)
end

@testitem "Strained :smooth Fréchet linearity, ForwardDiff==ChainRules parity, :none rrule, and Γ-only stencils" begin
    using LinearAlgebra, Random, ChainRulesCore, ForwardDiff, Wannier
    using Wannier: Mat3, Vec3

    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    d1(x, dx) = D1(x, ForwardDiff.Partials((dx,)))
    S_e1 = Mat3{Float64}([1 0 0; 0 0 0; 0 0 0])
    S_e2 = Mat3{Float64}([0 0 0; 0 1 0; 0 0 0])
    S_hyd = Mat3{Float64}(I)
    S_xy = Mat3{Float64}([0 0.5 0; 0.5 0 0; 0 0 0])
    S_gen = Mat3{Float64}([1.0 0.25 -0.15; 0.25 -0.6 0.3; -0.15 0.3 0.4])

    lattices = (
        fcc = Mat3{Float64}([0.0 2.715 2.715; 2.715 0.0 2.715; 2.715 2.715 0.0]),
        sc  = Mat3{Float64}(3.8 * I),
        bcc = Mat3{Float64}([-1.5 1.5 1.5; 1.5 -1.5 1.5; 1.5 1.5 -1.5]),
        hex = Mat3{Float64}([3.2 -1.6 0.0; 0.0 3.2 * sqrt(3) / 2 0.0; 0.0 0.0 5.1]),
    )
    kgrid = [4, 4, 4]
    kpts = Wannier.uniform_kpoints(kgrid)

    # 1. Exact Fréchet linearity dw(e1 + 2e2) == dw(e1) + 2dw(e2) & zero Shell-2 hydrostatic derivative
    # 2. ForwardDiff JVP == ChainRules VJP parity across uniaxial, shear, hydrostatic, and general strains
    rng = Random.Xoshiro(202612)
    for (name, L0) in pairs(lattices)
        recip0 = Wannier.reciprocal_lattice(L0)
        dw_dir(S) = begin
            Ld = (Mat3{D1}(I) + d1(0.0, 1.0) .* Mat3{D1}(S)) * Mat3{D1}(L0)
            ks = Wannier.kspace_stencil(Wannier.reciprocal_lattice(Ld), kgrid, kpts; shell_continuation = :smooth)
            ForwardDiff.partials.(ks.bweights, 1), ForwardDiff.value.(ks.bweights)
        end
        dw1, w0 = dw_dir(S_e1)
        dw2, _ = dw_dir(S_e2)
        dw12, _ = dw_dir(S_e1 + 2.0 * S_e2)
        @test norm(dw12 - (dw1 + 2.0 * dw2)) < 1.0e-13 * max(1.0, norm(dw12))

        dw_h, _ = dw_dir(S_hyd)
        zero_mask = abs.(w0) .< 1.0e-12
        @test all(x -> abs(x) < 1.0e-13, dw_h[zero_mask])

        ks_cr, pb_sm = ChainRulesCore.rrule(
            Wannier.kspace_stencil, recip0, kgrid, kpts, Wannier.FirstOrderKSpaceStencil();
            shell_continuation = :smooth,
        )
        bv_bar = [Vec3(randn(rng, 3)) for _ in ks_cr.bvectors]
        wb_bar = randn(rng, length(ks_cr.bweights))
        rec_bar = Mat3(randn(rng, 3, 3))
        _, R_bar, _, _, _ = pb_sm((; recip_lattice = rec_bar, bvectors = bv_bar, bweights = wb_bar))
        for S in (S_e1, S_xy, S_hyd, S_gen)
            Ld = (Mat3{D1}(I) + d1(0.0, 1.0) .* Mat3{D1}(S)) * Mat3{D1}(L0)
            Rd = Wannier.reciprocal_lattice(Ld)
            ks_fd = Wannier.kspace_stencil(Rd, kgrid, kpts; shell_continuation = :smooth)
            dR = Mat3{Float64}(ForwardDiff.partials.(Rd, 1))
            jvp = sum(rec_bar .* dR) +
                sum(dot(bv_bar[i], Vec3{Float64}(ForwardDiff.partials.(ks_fd.bvectors[i], 1))) for i in eachindex(bv_bar)) +
                dot(wb_bar, ForwardDiff.partials.(ks_fd.bweights, 1))
            vjp = sum(R_bar .* dR)
            @test isapprox(jvp, vjp; rtol = 1.0e-12, atol = 1.0e-13)
        end

        # 3. Default `:none` rrule rejects rank-deficient lattices (fcc/sc/hex, rank < 6)
        #    and matches ForwardDiff on full-rank bcc (12-vector FCC reciprocal shell, rank == 6)
        ks_n, pb_n = ChainRulesCore.rrule(Wannier.kspace_stencil, recip0, kgrid, kpts)
        wb_iso = ones(length(ks_n.bweights))
        if name === :bcc
            _, R_bar_n, _, _ = pb_n((; recip_lattice = zero(Mat3{Float64}), bvectors = fill(zero(Vec3{Float64}), length(ks_n.bvectors)), bweights = wb_iso))
            Ld_h = (Mat3{D1}(I) + d1(0.0, 1.0) .* Mat3{D1}(S_hyd)) * Mat3{D1}(L0)
            Rd_h = Wannier.reciprocal_lattice(Ld_h)
            ks_h = Wannier.kspace_stencil(Rd_h, kgrid, kpts; shell_continuation = :none)
            dR_h = Mat3{Float64}(ForwardDiff.partials.(Rd_h, 1))
            @test isapprox(sum(R_bar_n .* dR_h), sum(ForwardDiff.partials.(ks_h.bweights, 1)); rtol = 1.0e-12)
        else
            @test_throws ArgumentError pb_n((; recip_lattice = zero(Mat3{Float64}), bvectors = fill(zero(Vec3{Float64}), length(ks_n.bvectors)), bweights = wb_iso))
        end
    end

    # 3b. Default `:none` rrule succeeds and matches ForwardDiff on a full-rank triclinic lattice
    L_tri = Mat3{Float64}([3.4 0.7 -0.4; 0.2 3.9 0.6; -0.3 0.5 4.3])
    recip_tri = Wannier.reciprocal_lattice(L_tri)
    ks_tri, pb_tri = ChainRulesCore.rrule(Wannier.kspace_stencil, recip_tri, kgrid, kpts)
    bv_bar_tri = [Vec3(randn(rng, 3)) for _ in ks_tri.bvectors]
    wb_bar_tri = randn(rng, length(ks_tri.bweights))
    rec_bar_tri = Mat3(randn(rng, 3, 3))
    _, R_bar_tri, _, _ = pb_tri((; recip_lattice = rec_bar_tri, bvectors = bv_bar_tri, bweights = wb_bar_tri))
    for S in (S_e1, S_xy, S_hyd, S_gen)
        Ld = (Mat3{D1}(I) + d1(0.0, 1.0) .* Mat3{D1}(S)) * Mat3{D1}(L_tri)
        Rd = Wannier.reciprocal_lattice(Ld)
        ks_fd = Wannier.kspace_stencil(Rd, kgrid, kpts; shell_continuation = :none)
        dR = Mat3{Float64}(ForwardDiff.partials.(Rd, 1))
        jvp = sum(rec_bar_tri .* dR) +
            sum(dot(bv_bar_tri[i], Vec3{Float64}(ForwardDiff.partials.(ks_fd.bvectors[i], 1))) for i in eachindex(bv_bar_tri)) +
            dot(wb_bar_tri, ForwardDiff.partials.(ks_fd.bweights, 1))
        @test isapprox(jvp, sum(R_bar_tri .* dR); rtol = 1.0e-12, atol = 1.0e-13)
    end

    # 4. Γ-only [1, 1, 1] construction on sc/fcc/bcc/hex and :directional shear S_xy completeness
    kgrid_g = [1, 1, 1]
    kpts_g = Wannier.uniform_kpoints(kgrid_g)
    for (name, L0) in pairs(lattices)
        ks_g = Wannier.kspace_stencil(Wannier.reciprocal_lattice(L0), kgrid_g, kpts_g)
        C_g = sum(w * b * b' for (b, w) in zip(ks_g.bvectors, ks_g.bweights))
        @test norm(C_g - I) < 1.0e-12
    end
    Ld_g = (Mat3{D1}(I) + d1(0.0, 1.0) .* Mat3{D1}(S_xy)) * Mat3{D1}(lattices.sc)
    ks_g_dir = Wannier.kspace_stencil(Wannier.reciprocal_lattice(Ld_g), kgrid_g, kpts_g; shell_continuation = :directional)
    C_gd = sum(w * b * b' for (b, w) in zip(ks_g_dir.bvectors, ks_g_dir.bweights))
    @test norm(ForwardDiff.value.(C_gd) - I) < 1.0e-12
    @test norm(ForwardDiff.partials.(C_gd, 1)) < 1.0e-12
end
