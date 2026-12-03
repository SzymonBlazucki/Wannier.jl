# Restriction of a symmetry constraint to a subgroup of its operations: the
# constraint of the same bands and the same Wannier representation under
# fewer operations, built from the full-group data without new DFT input.
#
# The full-mesh Bloch states of a constraint are the reconstructed states
# ψ(kf) = ĝ₀(kf) ψ(ki) (`reconstruct_overlaps`, `_tb_reconstructed_states`).
# The subgroup H has more irreducible kpoints; at a new representative kf,
# reached from the full-group representative ki by g₀, the little-group
# representation of ĥ ∈ H_kf on those states is
#
#   d_H(ĥ, kf) = ⟨ĝ₀ψ(ki)| ĥ ĝ₀ ψ(ki)⟩ = 𝒦_{g₀}[ ⟨ψ(ki)| ĝ₀⁻¹ ĥ ĝ₀ ψ(ki)⟩ ],
#
# with 𝒦_{g₀} the conjugation when g₀ is antiunitary. The composite
# ĝ₀⁻¹ ĥ ĝ₀ is in the little group of ki; `compose_symops` writes it as
# ±ĝ_{h'} ∘ t_T with a stored operation ĝ_{h'}, the double-group sign and a
# lattice translation t_T, whose Bloch phase on ψ(ki) is e^{−2πi ki·T},
# conjugated when ĝ_{h'} is antiunitary (the convention of `NeighborStars`):
#
#   d_H(ĥ, kf) = 𝒦_{g₀}[ ± 𝒦_{h'}[e^{−2πi ki·T}] d_G(ĝ_{h'}, ki) ].
#
# Everything else of the subgroup constraint (stars, neighbor stars, Schur
# basis, feasibility) follows from the ordinary constructor on these
# representations.
#
# The same conjugation relates the two band gauges of the full mesh. The
# subgroup reconstructs the state at a member q of its star as
# ψ_H(q) = ĥ₀ ψ(kf) = ĥ₀ ĝ₀(kf) ψ(ki), the group as ψ_G(q) = ĝ₀(q) ψ(ki); with
# ĝ₀(q)⁻¹ ĥ₀ ĝ₀(kf) = ± ĝ_{h'} ∘ t_T they differ by the band rotation
#
#   ψ_H(q) = ψ_G(q) V(q),   V(q) = 𝒦_{g₀(q)}[ ± 𝒦_{h'}[e^{−2πi ki·T}] d_G(ĝ_{h'}, ki) ],
#
# which `SymmetricModel(sm, operations)` applies to the ket side of the
# overlaps it slices from the full mesh (V = 1 at the subgroup's
# representatives, whose states are those of the group).

export invariant_subgroup_indices

"""
    SymmetryConstraint(sc::SymmetryConstraint, operations; eigenvalues = nothing, atol_degeneracy = 1e-4)

The constraint of the subgroup `operations` (indices into
`symmetry_operations(sc)`, a set closed under products and inverses that
contains the identity) on the same bands and the same Wannier representation
as `sc`. Its irreducible kpoints are those of the subgroup, with the full-mesh
kpoint of lowest index representing each star, and its little-group
representations are those of the reconstructed states
``ψ(\\mathbf{k}_f) = \\hat g_0 ψ(\\mathbf{k}_i)`` of `sc`, derived from the
full-group ones by conjugation with ``\\hat g_0``; no new Bloch data are
needed. `eigenvalues` are the full-mesh eigenvalues (`n_bands × n_kpoints`),
which extend the covariance projector's band mask to whole energy multiplets
as in the primary constructor.

The usual use is a control calculation under part of the symmetry: time
reversal alone, which keeps a Kramers pairing but no spatial constraint, is
`SymmetryConstraint(sc, findall(op -> op.W == I, symmetry_operations(sc)))`;
the unitary subgroup is `findall(op -> !op.time_reversal, …)`.
[`SymmetricModel(sm, operations)`](@ref) restricts a whole model.
"""
function SymmetryConstraint(
        sc::SymmetryConstraint{T}, operations::AbstractVector{<:Integer};
        eigenvalues::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        atol_degeneracy::Real = 1.0e-4,
        kstencil::KSpaceStencil = sc.neighbor_stars.kstencil,
    ) where {T}
    G = symmetry_operations(sc)
    spinors = isspinor(sc)
    igs = sort(unique(Int.(operations)))
    all(in(eachindex(G)), igs) || throw(ArgumentError("operation indices must be in 1:$(length(G))"))
    H = _subgroup_symops(G, igs, spinors)

    bloch = sc.bloch_symmetry
    kpts_fbz = sc.kpoint_stars.kpoints_fbz
    ibz_H = IrreducibleKpoints(kstencil.kgrid, H, kpts_fbz)
    (; fbz2ibz) = sc.kpoint_stars
    ig2jh = _littlegroup_positions(bloch)

    reps = LittleGroupRep[]
    for (jki, ikf) in enumerate(ibz_H.ibz2fbz)
        kf = kpts_fbz[ikf]
        ig0 = fbz2ibz[ikf][2]
        for (jh, igh) in enumerate(igs)
            isequivalent(rotate_kpoint(kf, G[igh]), kf) || continue
            d = _conjugated_littlegroup_rep(bloch, ig2jh, ig0, igh, ig0, fbz2ibz[ikf][1])
            push!(reps, LittleGroupRep(jki, jh, d))
        end
    end
    bloch_H = BlochSymmetry(H, reps, kpoints(ibz_H); spinors)
    wannier_H = WannierSymmetry(
        H, sc.wannier_symmetry.orbital_reps[igs], sc.wannier_symmetry.centers; spinors
    )
    kneighbors = KpointNeighbors(kstencil, kpts_fbz)
    eig_ibz = eigenvalues === nothing ? nothing : eigenvalues[:, ibz_H.ibz2fbz]
    return SymmetryConstraint(kneighbors, bloch_H, wannier_H; eig_ibz, atol_degeneracy)
end

# ⟨ĝ_a ψ(ki)| ĝ_b ĝ_c ψ(ki)⟩ for the operations `ig_a`, `ig_b`, `ig_c` of the
# full group `bloch`, with ĝ_a⁻¹ ĝ_b ĝ_c in the little group of IBZ kpoint
# `iki`: the matrix 𝒦_a[± 𝒦_{h'}[e^{−2πi ki·T}] d_G(ĝ_{h'}, ki)] of the header.
# `ig2jh` is `_littlegroup_positions(bloch)`.
function _conjugated_littlegroup_rep(bloch::BlochSymmetry, ig2jh, ig_a, ig_b, ig_c, iki)
    G = symmetry_operations(bloch)
    ihp, factor, T_lat = compose_symops(isspinor(bloch), G, [ig_a, ig_b, ig_c], [true, false, false])
    jhp = ig2jh[iki][ihp]
    jhp == 0 && error("the composite operation is not in the little group of IBZ kpoint $iki")
    phase = cispi(-2 * dot(bloch.kpoints_ibz[iki], T_lat))
    G[ihp].time_reversal && (phase = conj(phase))
    d = (factor * phase) .* bloch.littlegroup_d[iki][jhp]
    G[ig_a].time_reversal && (d = conj.(d))
    return Matrix{ComplexF64}(d)
end

"""
The band rotations `V[q]` of the header at every full-mesh kpoint:
`ψ_H(q) = ψ_G(q) V[q]`, the subgroup-reconstructed states of `sc_H` (the
constraint of the operations `igs` of `sc`) in terms of the group-reconstructed
ones of `sc`. The identity at the representatives of `sc_H`.
"""
function _subgroup_band_rotations(sc::SymmetryConstraint, sc_H::SymmetryConstraint, igs::AbstractVector{Int})
    bloch = sc.bloch_symmetry
    ig2jh = _littlegroup_positions(bloch)
    fbz2ibz_G = sc.kpoint_stars.fbz2ibz
    (; fbz2ibz, ibz2fbz) = sc_H.kpoint_stars
    return map(eachindex(fbz2ibz)) do q
        jki, jh0 = fbz2ibz[q]
        ikf = ibz2fbz[jki]
        iki, ig0_q = fbz2ibz_G[q]
        ig0_kf = fbz2ibz_G[ikf][2]
        _conjugated_littlegroup_rep(bloch, ig2jh, ig0_q, igs[jh0], ig0_kf, iki)
    end
end

# The operations `igs` of `G` renumbered as a group of their own, in the order
# of `igs`; throws unless they contain the identity and are closed under
# inverses and products.
function _subgroup_symops(G::AbstractVector{SymOp}, igs::AbstractVector{Int}, spinors::Bool)
    _identity_index(G) in igs || throw(ArgumentError("the subgroup must contain the identity"))
    new_index = Dict(ig => j for (j, ig) in enumerate(igs))
    for ig in igs
        haskey(new_index, G[ig].ig_inv) ||
            throw(ArgumentError("the subgroup is not closed under inverses: the inverse of $(G[ig].comment) is missing"))
    end
    for a in igs, b in igs
        ih, _, _ = compose_symops(spinors, G, [a, b], [false, false])
        haskey(new_index, ih) || throw(
            ArgumentError("the subgroup is not closed under products: $(G[a].comment) ∘ $(G[b].comment) is missing")
        )
    end
    return [
        SymOp(op.comment, op.W, op.v, op.Wk, op.time_reversal, op.u, new_index[op.ig], new_index[op.ig_inv])
            for op in G[igs]
    ]
end

function _multiplet_ranges(v::AbstractVector{Float64}; atol::Real = 1.0e-5)
    n = length(v)
    n == 0 && return UnitRange{Int}[]
    ranges = UnitRange{Int}[]
    s = 1
    for i in 2:n
        if abs(v[i] - v[i - 1]) > atol
            push!(ranges, s:(i - 1))
            s = i
        end
    end
    push!(ranges, s:n)
    return ranges
end

"""
    invariant_subgroup_indices(model::Model, sc::SymmetryConstraint; atol::Real = 1e-7) -> Vector{Int}

Indices `igs ⊆ 1:n_symmetry_operations(sc)` of the symmetry operations of `sc` that preserve
`model.crystal`, `model.kneighbors.kstencil`, `model.eigenvalues`, and `model.overlaps`
(in both primal values and any `ForwardDiff.Dual` partials) within tolerance `atol`.
Pass `check_derivatives = false` to inspect primal values only.
"""
function invariant_subgroup_indices(
        model::Model,
        sc::SymmetryConstraint;
        atol::Real = 1.0e-7,
        check_derivatives::Bool = true,
    )
    n_kpoints(model) == n_kpoints_fbz(sc) ||
        error("model must live on the full mesh of the symmetry constraint")
    kpts0 = [Vec3{Float64}(_primal_real.(k)) for k in kpoints(model)]
    isapprox(kpts0, sc.kpoint_stars.kpoints_fbz) ||
        error("model and symmetry constraint have different kpoints")

    G = symmetry_operations(sc)
    spinors = isspinor(sc)
    id_ig = _identity_index(G)

    pnorm(A) = isempty(A) ? 0.0 : maximum(x -> abs(Float64(_primal_real(x))), A)
    dnorm(A) = (!check_derivatives || isempty(A)) ? 0.0 :
        maximum(x -> Float64(_derivative_norm(x)), A)
    function rdef(x, s0, sd)
        d0 = abs(Float64(_primal_real(x))) / s0
        dd = (check_derivatives && sd > 0.0) ? Float64(_derivative_norm(x)) / sd : 0.0
        return max(d0, dd)
    end

    metric = model.crystal.lattice' * model.crystal.lattice
    sc_g0 = max(1.0, pnorm(metric))
    sc_dg = dnorm(metric)

    pos = model.crystal.atom_positions
    nums = model.crystal.atom_numbers
    labs = model.crystal.atom_labels
    sc_dpos = isempty(pos) ? 0.0 : maximum(dnorm, pos)

    bvecs_frac = [Vec3{Float64}(_primal_real.(b)) for b in bvectors(model; fractional = true)]
    wb = model.kneighbors.kstencil.bweights
    sc_w0 = max(1.0, pnorm(wb))
    sc_dw = dnorm(wb)

    E = model.eigenvalues
    E0 = Float64.(_primal_real.(E))
    sc_E0 = max(1.0, maximum(abs, E0; init = 0.0))
    sc_dE = dnorm(E)
    mults_k = [_multiplet_ranges(view(E0, :, ik)) for ik in axes(E0, 2)]

    M = model.overlaps
    M0 = [ComplexF64(_primal_real(real(z)), _primal_real(imag(z))) for z in M]
    sc_M0 = max(1.0, maximum(abs, M0; init = 0.0))
    sc_dM = check_derivatives ? maximum(
        z -> hypot(Float64(_derivative_norm(real(z))), Float64(_derivative_norm(imag(z)))),
        M;
        init = 0.0,
    ) : 0.0

    (; fbz2ibz, kpoints_ibz) = sc.kpoint_stars
    ig2jh = _littlegroup_positions(sc.bloch_symmetry)
    cov_bands = sc.projector.covariant_bands
    ks_model = model.kneighbors.kstencil
    ks0 = KSpaceStencil{Float64}(
        Mat3{Float64}(_primal_real.(ks_model.recip_lattice)),
        kgrid(model),
        [Vec3{Float64}(_primal_real.(b)) for b in ks_model.bvectors],
        Float64.(_primal_real.(wb)),
    )
    kn0 = KpointNeighbors(ks0, kpts0)
    herm_noise = overlap_hermiticity_residual(
        M0, kn0; bands = [cov_bands[fbz2ibz[ik][1]] for ik in eachindex(kpts0)]
    )
    rep_noise = maximum(
        (
            let cv = findall(cov_bands[iki])
                isempty(cv) ? 0.0 : opnorm(d[cv, cv]' * d[cv, cv] - I)
            end for (iki, ds) in enumerate(sc.bloch_symmetry.littlegroup_d) for d in ds
        );
        init = 0.0,
    )
    atol_M0 = max(Float64(atol), 10 * max(herm_noise, rep_noise) / sc_M0)

    grid = kgrid(model)
    actions = _mesh_actions(grid, G)
    k_xyz, xyz_k = kpoint_mappings(kpts0, grid)

    defects = map(eachindex(G)) do ig
        ig == id_ig && return 0.0
        op = G[ig]
        W_mat = Mat3{Int}(op.W)
        dg = W_mat' * metric * W_mat - metric
        def = maximum(x -> rdef(x, sc_g0, sc_dg), dg)
        def <= atol || return Inf

        for ia in eachindex(pos)
            rp = op.W * pos[ia] + op.v
            best = Inf
            for ja in eachindex(pos)
                (nums[ja] == nums[ia] && labs[ja] == labs[ia]) || continue
                rem_p = (rp - pos[ja]) - round.(Int, _primal_real.(rp - pos[ja]))
                best = min(best, maximum(x -> rdef(x, 1.0, sc_dpos), rem_p))
            end
            def = max(def, best)
            def <= atol || return Inf
        end

        perm_b = [
            findfirst(x -> isapprox(x, rotate_kpoint(bf, op); atol = 1.0e-6), bvecs_frac)
                for bf in bvecs_frac
        ]
        any(isnothing, perm_b) && return Inf
        for ib in eachindex(wb)
            def = max(def, rdef(wb[perm_b[ib]::Int] - wb[ib], sc_w0, sc_dw))
            def <= atol || return Inf
        end

        kmap = [xyz_k[(mod.(actions[ig] * (k_xyz[ik] .- 1), grid) .+ 1)...] for ik in eachindex(kpts0)]
        for ik in eachindex(kpts0)
            ik2 = kmap[ik]
            def = max(def, norm(view(E0, :, ik2) - view(E0, :, ik), Inf) / sc_E0)
            def <= atol || return Inf
            if check_derivatives && sc_dE > 0.0
                for mr in mults_k[ik]
                    dsum = sum(E[b, ik2] - E[b, ik] for b in mr) / length(mr)
                    def = max(def, Float64(_derivative_norm(dsum)) / sc_dE)
                    def <= atol || return Inf
                end
            end
        end

        B_k = Vector{Matrix{ComplexF64}}(undef, length(kpts0))
        for ik in eachindex(kpts0)
            iki, ig_k = fbz2ibz[ik]
            ig_k2 = fbz2ibz[kmap[ik]][2]
            ih, factor, T_lat = compose_symops(spinors, G, [ig_k2, ig, ig_k], [true, false, false])
            jh = ig2jh[iki][ih]
            jh == 0 && return Inf
            phase_tr = _kconj(cispi(-2 * dot(kpoints_ibz[iki], T_lat)), G[ih].time_reversal)
            d_mat = sc.bloch_symmetry.littlegroup_d[iki][jh]
            B_k[ik] = _kconj(factor * phase_tr * d_mat, G[ig_k2].time_reversal)
        end

        @inbounds for ik in eachindex(kpts0)
            ik2 = kmap[ik]
            rows = findall(cov_bands[fbz2ibz[ik][1]])
            for ib in eachindex(bvecs_frac)
                ib2 = perm_b[ib]::Int
                ikpb = model.kneighbors.kpb_k[ib, ik]
                cols = findall(cov_bands[fbz2ibz[ikpb][1]])
                Mp = cispi(-2 * dot(bvecs_frac[ib2], op.v)) .*
                    (B_k[ik] * _kconj(view(M, :, :, ib, ik), op.time_reversal) * B_k[ikpb]')
                Mt = view(M, :, :, ib2, ik2)
                for c_i in cols, r_i in rows
                    dz = Mp[r_i, c_i] - Mt[r_i, c_i]
                    e0 = hypot(
                        Float64(_primal_real(real(dz))),
                        Float64(_primal_real(imag(dz))),
                    ) / sc_M0
                    ed = (check_derivatives && sc_dM > 0.0) ? hypot(
                        Float64(_derivative_norm(real(dz))),
                        Float64(_derivative_norm(imag(dz))),
                    ) / sc_dM : 0.0
                    (e0 <= atol_M0 && ed <= atol) || return Inf
                    def = max(def, min(e0, Float64(atol)), ed)
                end
            end
        end
        return def
    end

    igs = findall(<=(atol), defects)
    changed = true
    while changed
        changed = false
        for ig in copy(igs)
            if !(G[ig].ig_inv in igs)
                filter!(!=(ig), igs)
                changed = true
            end
        end
        for a in copy(igs), b in copy(igs)
            (a in igs && b in igs) || continue
            ih, _, _ = compose_symops(spinors, G, [a, b], [false, false])
            if !(ih in igs)
                drop = defects[a] >= defects[b] ? a : b
                filter!(!=(drop), igs)
                changed = true
                break
            end
        end
    end
    return sort!(igs)
end
