module WannierForwardDiffExt

using LinearAlgebra
using ForwardDiff
using ForwardDiff: Dual, Partials
using Wannier
import Wannier: Mat3, Vec3, Crystal, KSpaceStencil, KpointNeighbors, Model,
    Objective, Layout, ULayout, XYLayout, Frechet, ConstrainedCenters, InvariantSpread,
    default_objective, default_layout,
    Workspace, FullMeshWorkspace, _build_workspace, fg!, localize, riemannian_gradient!,
    project_horizontal!, project_mfroz_rgrad!, project_stiefel_horizontal!,
    project_grassmann_horizontal!,
    solve_gauge_sensitivity, _build_hvp_workspace, _fork_hvp_workspace,
    _riemannian_hvp_isolated!, _riemannian_hvp_stiefel!,
    LaplacianPreconditioner, lowdin_orthonormalize, lowdin_orthonormalize_jvp,
    isisolated, _primal_symmetric_model

# ---------------------------------------------------------------------------
# 1. Dual-stripping primal helpers
# ---------------------------------------------------------------------------

Wannier._primal_real(x::Dual) = ForwardDiff.value(x)
Wannier._derivative_norm(x::Dual) =
    maximum(abs, ForwardDiff.partials(x); init = zero(ForwardDiff.valtype(x)))
Wannier._poison_derivative(x::Dual{T, V, N}) where {T, V, N} =
    Dual{T}(ForwardDiff.value(x), Partials(ntuple(_ -> V(NaN), N)))

_primal(x::Real) = ForwardDiff.value(x)
_primal(z::Complex) = Complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
_primal(v::Vec3) = Vec3(_primal(v[1]), _primal(v[2]), _primal(v[3]))
_primal(m::Mat3) = Mat3(map(_primal, m))
_primal(A::AbstractArray) = map(_primal, A)

function _primal_crystal(c::Crystal{D}) where {D <: Dual}
    V = ForwardDiff.valtype(D)
    return Crystal{V}(
        Mat3{V}(_primal(c.lattice)),
        [Vec3{V}(_primal(p)) for p in c.atom_positions],
        c.atom_numbers,
        c.atom_labels,
    )
end

_dual_crystal(::Type{D}, c::Crystal) where {D <: Dual} =
    Crystal{D}(
        Mat3{D}(c.lattice),
        [Vec3{D}(p) for p in c.atom_positions],
        c.atom_numbers,
        c.atom_labels,
    )

function _primal_kstencil(ks::KSpaceStencil{D}) where {D <: Dual}
    V = ForwardDiff.valtype(D)
    return KSpaceStencil{V}(
        Mat3{V}(_primal(ks.recip_lattice)),
        ks.kgrid,
        [Vec3{V}(_primal(b)) for b in ks.bvectors],
        V.(_primal(ks.bweights)),
    )
end
_primal_kstencil(ks::KSpaceStencil) = ks

function _primal_kneighbors(kn::KpointNeighbors{D}) where {D <: Dual}
    V = ForwardDiff.valtype(D)
    return KpointNeighbors{V}(
        _primal_kstencil(kn.kstencil),
        [Vec3{V}(_primal(k)) for k in kn.kpoints],
    )
end

_primal_model(m::Model{D}) where {D <: Dual} = Model(
    _primal_crystal(m.crystal),
    _primal_kneighbors(m.kneighbors),
    _primal(m.overlaps),
    _primal(m.gauges),
    _primal(m.eigenvalues),
    m.frozen_states,
    m.included_states,
)

function Wannier._primal_symmetric_model(sm::SymmetricModel{D}) where {D <: Dual}
    V = ForwardDiff.valtype(D)
    sc0 = Wannier._convert_constraint(
        V, sm.constraint, _primal_kstencil(sm.constraint.neighbor_stars.kstencil)
    )
    return SymmetricModel(
        _primal_crystal(sm.crystal),
        sc0,
        _primal(sm.overlaps),
        _primal(sm.gauges),
        _primal(sm.eigenvalues),
        sm.frozen_states,
        sm.included_states,
    )
end

Wannier.orbital_reps(
    projections::AbstractVector{<:Wannier.Orbital},
    symops::AbstractVector{Wannier.SymOp},
    lattice::Mat3{D};
    kwargs...,
) where {D <: Dual} = Wannier.orbital_reps(projections, symops, _primal(lattice); kwargs...)

function Wannier.SymmetricModel(
        crystal::Crystal,
        constraint::Wannier.SymmetryConstraint{V},
        overlaps::AbstractArray{Complex{D}, 4},
        gauges::AbstractArray{<:Complex, 3},
        eigenvalues::AbstractMatrix{<:Real},
        frozen_states::AbstractMatrix{Bool},
        included_states::AbstractMatrix{Bool};
        shell_continuation::Symbol = :none,
    ) where {V <: AbstractFloat, D <: Dual}
    ks0 = constraint.neighbor_stars.kstencil
    has_lat_partials = crystal isa Crystal{D} &&
        any(x -> !iszero(ForwardDiff.partials(x)), crystal.lattice)
    ks_d = if has_lat_partials || shell_continuation === :smooth
        recip_d = crystal isa Crystal{D} ?
            Wannier.reciprocal_lattice(crystal.lattice) :
            Mat3{D}(Wannier.reciprocal_lattice(crystal.lattice))
        Wannier.kspace_stencil(
            recip_d,
            ks0.kgrid,
            _primal.(constraint.kpoint_stars.kpoints_fbz);
            shell_continuation,
        )
    else
        KSpaceStencil{D}(ks0)
    end
    return SymmetricModel{D}(
        crystal,
        Wannier._convert_constraint(D, constraint, ks_d),
        overlaps,
        gauges,
        eigenvalues,
        frozen_states,
        included_states,
    )
end

_primal_objective(obj::Objective) = obj

function _primal_objective(obj::ConstrainedCenters{O, D}) where {O <: Objective, D <: Dual}
    V = ForwardDiff.valtype(D)
    return ConstrainedCenters(
        _primal_objective(obj.objective),
        [Vec3{V}(_primal(t)) for t in obj.targets],
        V(_primal(obj.λ)),
    )
end

function _primal_objective(obj::InvariantSpread{M, D}) where {M, D <: Dual}
    V = ForwardDiff.valtype(D)
    m0 = obj.soft_frozen_max === nothing ? nothing : V(_primal(obj.soft_frozen_max))
    return InvariantSpread(
        m0, V(_primal(obj.soft_frozen_width)), V(_primal(obj.soft_frozen_weight))
    )
end

function _extract_partial(A::AbstractArray{Complex{D}}, p::Int) where {D <: Dual}
    V = ForwardDiff.valtype(D)
    return [
        Complex{V}(ForwardDiff.partials(real(z), p), ForwardDiff.partials(imag(z), p))
            for z in A
    ]
end

function _pack_dual_array(
        U0::AbstractArray{Complex{V}},
        dUs::NTuple{N, <:AbstractArray{Complex{V}}},
        ::Type{D},
    ) where {T, V, N, D <: Dual{T, V, N}}
    out = Array{Complex{D}}(undef, size(U0))
    @inbounds for i in eachindex(U0)
        re_p = Partials(ntuple(p -> real(dUs[p][i]), N))
        im_p = Partials(ntuple(p -> imag(dUs[p][i]), N))
        out[i] = Complex(D(real(U0[i]), re_p), D(imag(U0[i]), im_p))
    end
    return out
end

function _slice_model_partial(model::Model{D}, p::Int) where {T, V, N, D <: Dual{T, V, N}}
    D1 = Dual{T, V, 1}
    lat_1 = Mat3{D1}(
        ntuple(i -> D1(ForwardDiff.value(model.crystal.lattice[i]), Partials((ForwardDiff.partials(model.crystal.lattice[i], p),))), 9)
    )
    pos_1 = [
        Vec3{D1}(
            ntuple(α -> D1(ForwardDiff.value(pos[α]), Partials((ForwardDiff.partials(pos[α], p),))), 3)
        ) for pos in model.crystal.atom_positions
    ]
    cryst_1 = Crystal{D1}(lat_1, pos_1, model.crystal.atom_numbers, model.crystal.atom_labels)
    ks = model.kneighbors.kstencil
    recip_1 = Mat3{D1}(
        ntuple(i -> D1(ForwardDiff.value(ks.recip_lattice[i]), Partials((ForwardDiff.partials(ks.recip_lattice[i], p),))), 9)
    )
    bvecs_1 = [
        Vec3{D1}(
            ntuple(α -> D1(ForwardDiff.value(b[α]), Partials((ForwardDiff.partials(b[α], p),))), 3)
        ) for b in ks.bvectors
    ]
    wb_1 = [D1(ForwardDiff.value(w), Partials((ForwardDiff.partials(w, p),))) for w in ks.bweights]
    ks_1 = KSpaceStencil{D1}(recip_1, ks.kgrid, bvecs_1, wb_1)
    kn_1 = KpointNeighbors{D1}(
        ks_1,
        [Vec3{D1}(_primal(k)) for k in model.kneighbors.kpoints],
        model.kneighbors.kpb_k,
        model.kneighbors.kpb_G,
    )
    M0 = _primal(model.overlaps)
    dM = _extract_partial(model.overlaps, p)
    M_1 = _pack_dual_array(M0, (dM,), D1)
    U0 = _primal(model.gauges)
    dU = _extract_partial(model.gauges, p)
    U_1 = _pack_dual_array(U0, (dU,), D1)
    E_1 = [
        D1(ForwardDiff.value(e), Partials((ForwardDiff.partials(e, p),)))
            for e in model.eigenvalues
    ]
    return Model(cryst_1, kn_1, M_1, U_1, E_1, model.frozen_states, model.included_states)
end

function _slice_objective_partial(obj::Objective, ::Int)
    return obj
end

function _slice_objective_partial(
        obj::ConstrainedCenters{O, D}, p::Int
    ) where {O <: Objective, T, V, N, D <: Dual{T, V, N}}
    D1 = Dual{T, V, 1}
    targets_1 = [
        Vec3{D1}(
            ntuple(α -> D1(ForwardDiff.value(t[α]), Partials((ForwardDiff.partials(t[α], p),))), 3)
        ) for t in obj.targets
    ]
    λ_1 = D1(ForwardDiff.value(obj.λ), Partials((ForwardDiff.partials(obj.λ, p),)))
    return ConstrainedCenters(_slice_objective_partial(obj.objective, p), targets_1, λ_1)
end

function _slice_objective_partial(
        obj::InvariantSpread{M, D}, p::Int
    ) where {M, T, V, N, D <: Dual{T, V, N}}
    D1 = Dual{T, V, 1}
    m_1 = obj.soft_frozen_max === nothing ? nothing :
        D1(ForwardDiff.value(obj.soft_frozen_max), Partials((ForwardDiff.partials(obj.soft_frozen_max, p),)))
    w_1 = D1(ForwardDiff.value(obj.soft_frozen_width), Partials((ForwardDiff.partials(obj.soft_frozen_width, p),)))
    λ_1 = D1(ForwardDiff.value(obj.soft_frozen_weight), Partials((ForwardDiff.partials(obj.soft_frozen_weight, p),)))
    return InvariantSpread(m_1, w_1, λ_1)
end

# ---------------------------------------------------------------------------
# 2. Degeneracy-safe Löwdin orthonormalization on Complex{<:Dual}
# ---------------------------------------------------------------------------

function Wannier.lowdin_orthonormalize(
        A::AbstractMatrix{Complex{D}}
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in lowdin_orthonormalize")
    )
    A0 = _primal(A)
    U0 = lowdin_orthonormalize(A0)
    dUs = ntuple(p -> lowdin_orthonormalize_jvp(A0, _extract_partial(A, p))[2], N)
    return _pack_dual_array(U0, dUs, D)
end

function Wannier.lowdin_orthonormalize(A::AbstractArray{Complex{D}, 3}) where {D <: Dual}
    out = similar(A)
    for ik in axes(A, 3)
        out[:, :, ik] .= lowdin_orthonormalize(view(A, :, :, ik))
    end
    return out
end

# ---------------------------------------------------------------------------
# 3. Combinatorial R-space selection, Stengel–Spaldin branches & Fréchet IFT
# ---------------------------------------------------------------------------

for ST in (:MinimumDistance, :WignerSeitz)
    @eval function Wannier._Rspace_selection(
            lattice::Mat3{D}, grid_size, fractional_centers, scheme::Wannier.$ST; kwargs...
        ) where {D <: Dual}
        return Wannier._Rspace_selection(
            _primal(lattice),
            grid_size,
            [_primal(c) for c in fractional_centers],
            scheme;
            kwargs...,
        )
    end
end

function Wannier._obeys_hermiticity_pairing(
        C::AbstractArray{Complex{D}}, half_lattice::Wannier._HalfLattice, rtol::Real
    ) where {D <: Dual}
    return Wannier._obeys_hermiticity_pairing(_primal(C), half_lattice, rtol)
end

Wannier._branch_structure(ks::KSpaceStencil{D}) where {D <: Dual} =
    Wannier._branch_structure(_primal_kstencil(ks))

function _consistent_phases_dual(
        ks::KSpaceStencil,
        z::AbstractMatrix,
        ::Type{D},
    ) where {D <: Dual}
    ks0 = _primal_kstencil(ks)
    z0 = _primal(z)
    θ0 = Wannier._consistent_phases(ks0, z0)
    θ = Matrix{D}(undef, size(z))
    @inbounds for j in axes(z, 2), i in axes(z, 1)
        # Rotate by cis(-θ0[i, j]) so the shifted overlap sits on the positive real axis,
        # avoiding any ±π branch-cut discontinuity in atan.
        w = Complex{D}(z[i, j]) * cis(-θ0[i, j])
        θ[i, j] = θ0[i, j] + atan(imag(w), real(w))
    end
    return θ
end

Wannier._consistent_phases(ks::KSpaceStencil{D}, z::AbstractMatrix) where {D <: Dual} =
    _consistent_phases_dual(ks, z, D)
Wannier._consistent_phases(
    ks::KSpaceStencil{T}, z::AbstractMatrix{Complex{D}}
) where {T <: Real, D <: Dual} = _consistent_phases_dual(ks, z, D)
Wannier._consistent_phases(
    ks::KSpaceStencil{D}, z::AbstractMatrix{Complex{D}}
) where {D <: Dual} = _consistent_phases_dual(ks, z, D)

function _zone_average_centers_dual(
        ks::KSpaceStencil,
        z::AbstractMatrix,
        ::Type{D},
    ) where {D <: Dual}
    bvecs, wb = ks.bvectors, ks.bweights
    θ = Wannier._consistent_phases(ks, z)
    # Static 3 × 3 inverse and solve (closed form): with ForwardDiff 0.10, `inv` and `\`
    # on a `Matrix` of duals whose primal part is diagonal or triangular take the
    # structured LinearAlgebra path and drop partials stored in the zero entries.
    supercell = 2π * inv(ks.recip_lattice)' * Diagonal(Vec3{Int}(ks.kgrid))
    out = Vector{Vec3{D}}(undef, size(z, 1))
    for n in axes(z, 1)
        x = -sum(wb[ib] * bvecs[ib] * θ[n, ib] for ib in axes(z, 2))
        f = supercell \ x
        n_fold = round.(ForwardDiff.value.(f))
        out[n] = Vec3{D}(supercell * (f .- n_fold))
    end
    return out
end

Wannier._zone_average_centers(ks::KSpaceStencil{D}, z::AbstractMatrix) where {D <: Dual} =
    _zone_average_centers_dual(ks, z, D)
Wannier._zone_average_centers(
    ks::KSpaceStencil{T}, z::AbstractMatrix{Complex{D}}
) where {T <: Real, D <: Dual} = _zone_average_centers_dual(ks, z, D)
Wannier._zone_average_centers(
    ks::KSpaceStencil{D}, z::AbstractMatrix{Complex{D}}
) where {D <: Dual} = _zone_average_centers_dual(ks, z, D)

function _frechet_centers_dual(
        kstencil::KSpaceStencil,
        z::AbstractMatrix,
        start::AbstractVector{<:Vec3},
        ::Type{D};
        center_solver::Symbol = :newton,
        atol::Real = 1.0e-10,
        max_iter::Integer = center_solver == :newton ? 500 : 10_000,
    ) where {T, V, N, D <: Dual{T, V, N}}
    ks0 = _primal_kstencil(kstencil)
    z0 = _primal(z)
    start0 = [Vec3{V}(_primal(s)) for s in start]
    r0 = Wannier._frechet_centers(
        ks0,
        z0,
        start0;
        center_solver,
        atol = min(Float64(atol), 1.0e-13),
        max_iter,
    )

    bvecs0, wb0 = ks0.bvectors, ks0.bweights
    bvecs_d = [Vec3{D}(b) for b in kstencil.bvectors]
    wb_d = D.(kstencil.bweights)

    r_out = Vector{Vec3{D}}(undef, length(r0))
    for n in eachindex(r0)
        rn0 = r0[n]
        J0 = zero(Mat3{V})
        F_dual = zero(Vec3{D})
        for ib in eachindex(bvecs0)
            ζ0 = cis(bvecs0[ib] ⋅ rn0) * z0[n, ib]
            J0 += wb0[ib] * real(ζ0) * (bvecs0[ib] * bvecs0[ib]')
            ζ_d = cis(bvecs_d[ib] ⋅ Vec3{D}(rn0)) * Complex{D}(z[n, ib])
            F_dual += wb_d[ib] * imag(ζ_d) * bvecs_d[ib]
        end

        eigJ = eigen(Symmetric(Matrix(J0)))
        λmax = maximum(abs, eigJ.values)
        cutoff = 1.0e-12 * max(λmax, eps(V))
        inv_λ = [abs(λ) > cutoff ? inv(λ) : zero(V) for λ in eigJ.values]
        J_pinv = eigJ.vectors * Diagonal(inv_λ) * eigJ.vectors'

        drs = ntuple(N) do p
            dF_p = Vec3{V}(
                ForwardDiff.partials(F_dual[1], p),
                ForwardDiff.partials(F_dual[2], p),
                ForwardDiff.partials(F_dual[3], p),
            )
            Vec3{V}(-(J_pinv * dF_p))
        end

        r_out[n] = Vec3{D}(
            D(rn0[1], Partials(ntuple(p -> drs[p][1], N))),
            D(rn0[2], Partials(ntuple(p -> drs[p][2], N))),
            D(rn0[3], Partials(ntuple(p -> drs[p][3], N))),
        )
    end
    return r_out
end

Wannier._frechet_centers(
    ks::KSpaceStencil{D}, z::AbstractMatrix, s::AbstractVector{<:Vec3}; kw...
) where {D <: Dual} = _frechet_centers_dual(ks, z, s, D; kw...)
Wannier._frechet_centers(
    ks::KSpaceStencil{T}, z::AbstractMatrix{Complex{D}}, s::AbstractVector{<:Vec3}; kw...
) where {T <: Real, D <: Dual} = _frechet_centers_dual(ks, z, s, D; kw...)
Wannier._frechet_centers(
    ks::KSpaceStencil{D}, z::AbstractMatrix{Complex{D}}, s::AbstractVector{<:Vec3}; kw...
) where {D <: Dual} = _frechet_centers_dual(ks, z, s, D; kw...)

function _symmetric_frechet_centers_dual(
        obj::Frechet,
        kstencil::KSpaceStencil,
        z::AbstractMatrix,
        start::AbstractVector{<:Vec3},
        symmetry::Wannier.WannierSymmetry,
        ::Type{D},
    ) where {D <: Dual}
    groups = Wannier._center_groups(obj, symmetry)
    images = Wannier._center_images(symmetry, groups)
    reps = [a for a in eachindex(groups) if last(images[a]) == 0]
    zg = reduce(vcat, (sum(z[g, :]; dims = 1) for g in groups))
    c = [Vec3{D}(start[first(g)]) for g in groups]
    c[reps] = Wannier._frechet_centers(kstencil, zg[reps, :], c[reps]; obj.center_solver)
    lattice = 2π * inv(Mat3{D}(kstencil.recip_lattice))'
    for (a′, (a, ig)) in enumerate(images)
        ig == 0 && continue
        op = symmetry.symops[ig]
        f = lattice \ c[a]
        t_shift = symmetry.translations[ig][first(groups[a])]
        c[a′] = Vec3{D}(lattice * (op.W * f + op.v - t_shift))
    end
    r = Vector{Vec3{D}}(undef, size(z, 1))
    for (a, g) in enumerate(groups)
        r[g] .= Ref(c[a])
    end
    return r
end

Wannier._symmetric_frechet_centers(
    obj::Frechet,
    ks::KSpaceStencil{D},
    z::AbstractMatrix,
    s::AbstractVector{<:Vec3},
    sym::Wannier.WannierSymmetry,
) where {D <: Dual} = _symmetric_frechet_centers_dual(obj, ks, z, s, sym, D)
Wannier._symmetric_frechet_centers(
    obj::Frechet,
    ks::KSpaceStencil{T},
    z::AbstractMatrix{Complex{D}},
    s::AbstractVector{<:Vec3},
    sym::Wannier.WannierSymmetry,
) where {T <: Real, D <: Dual} = _symmetric_frechet_centers_dual(obj, ks, z, s, sym, D)
Wannier._symmetric_frechet_centers(
    obj::Frechet,
    ks::KSpaceStencil{D},
    z::AbstractMatrix{Complex{D}},
    s::AbstractVector{<:Vec3},
    sym::Wannier.WannierSymmetry,
) where {D <: Dual} = _symmetric_frechet_centers_dual(obj, ks, z, s, sym, D)

function _subshell_system(
        bvecs0::AbstractVector{Vec3{V}},
        w0::AbstractVector{V},
        bvecs_d::AbstractVector{Vec3{D}},
        p::Int,
        atol::Real,
    ) where {V, D <: Dual}
    nb = length(bvecs0)
    triu_idx = (1, 4, 5, 7, 8, 9)
    n0 = [norm(b) for b in bvecs0]
    dn = [ForwardDiff.partials(norm(b), p) for b in bvecs_d]
    ptol = 1.0e-10 * max(maximum(abs, dn; init = zero(V)), eps(V))
    subs = Vector{Int}[]
    sw0 = V[]
    assigned = falses(nb)
    for i in 1:nb
        assigned[i] && continue
        grp = Int[i]
        assigned[i] = true
        for j in (i + 1):nb
            if !assigned[j] &&
                    isapprox(w0[j], w0[i]; atol) &&
                    isapprox(n0[j], n0[i]; atol) &&
                    abs(dn[j] - dn[i]) <= ptol
                push!(grp, j)
                assigned[j] = true
            end
        end
        push!(subs, grp)
        push!(sw0, w0[i])
    end
    B0 = zeros(V, 6, length(subs))
    dB = zeros(V, 6, length(subs))
    for (s, grp) in enumerate(subs), ib in grp
        b0 = bvecs0[ib]
        bd = bvecs_d[ib]
        db = Vec3{V}(
            ForwardDiff.partials(bd[1], p),
            ForwardDiff.partials(bd[2], p),
            ForwardDiff.partials(bd[3], p),
        )
        M0 = b0 * b0'
        dM = db * b0' + b0 * db'
        for (r, idx) in enumerate(triu_idx)
            B0[r, s] += M0[idx]
            dB[r, s] += dM[idx]
        end
    end
    return subs, sw0, B0, dB, dn
end

function _dual_kspace_stencil(
        solve_bweights,
        recip_lattice::Mat3{D},
        kgrid::AbstractVector,
        kpoints::AbstractVector;
        atol = Wannier.default_w90_kmesh_tol(),
        max_shells = Wannier.default_w90_bvectors_search_shells(),
        order::Integer = 1,
        coefficients::AbstractVector = Wannier.higher_order_coefficients(order),
        completeness_rtol::Real = 1.0e-8,
        shell_continuation::Symbol = :none,
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in kspace_stencil")
    )
    shell_continuation in (:smooth, :directional, :none) || throw(
        ArgumentError(
            "shell_continuation must be :smooth, :directional or :none, got :$shell_continuation"
        ),
    )
    if shell_continuation === :directional && N != 1
        throw(
            ArgumentError(
                "shell_continuation = :directional requires a 1-partial ray Dual (got N = $N)"
            ),
        )
    end
    recip0 = Mat3{V}(_primal(recip_lattice))
    inv_recip0 = inv(recip0)
    kpts0 = [Vec3{V}(_primal(k)) for k in kpoints]
    raw = Wannier.search_shells(recip0, kgrid, kpts0; atol, max_shells)
    cand = Wannier.delete_shells(raw, Wannier.check_parallel(raw))
    keep0, w0_sh = solve_bweights(cand; atol)
    shells0 = Wannier.delete_shells(cand, keep0)
    shells0.bweights .= w0_sh
    if all(kgrid .== 1)
        shells0 = Wannier.delete_shells_Γ(shells0)
        shell_continuation !== :none && (cand = Wannier._halfspace_shells_Γ(cand; atol))
    end
    Wannier.check_completeness(shells0; atol)
    ks1_0 = Wannier.sort_bvectors(shells0; atol)
    unused = setdiff(1:length(cand.bvectors), keep0)

    if shell_continuation === :directional
        if !any(x -> !iszero(ForwardDiff.partials(x, 1)), recip_lattice)
            return KSpaceStencil{D}(Wannier._higher_order_stencil(ks1_0, coefficients))
        end
        b1_d = [recip_lattice * (inv_recip0 * b0) for b0 in ks1_0.bvectors]
        subs0, sw0, B0_0, dB_0, _ = _subshell_system(
            ks1_0.bvectors, ks1_0.bweights, b1_d, 1, atol
        )
        f0 = dB_0 * sw0
        dw0 = -(pinv(B0_0; rtol = 1.0e-10) * f0)
        if norm(B0_0 * dw0 + f0) <= completeness_rtol * max(norm(f0), eps(V))
            dw_b = zeros(V, length(ks1_0.bvectors))
            for (s, g) in enumerate(subs0), ib in g
                dw_b[ib] = dw0[s]
            end
            w_d = [D(ks1_0.bweights[i], Partials((dw_b[i],))) for i in eachindex(dw_b)]
            ks_d = KSpaceStencil{D}(recip_lattice, ks1_0.kgrid, b1_d, w_d)
            return Wannier._higher_order_stencil(ks_d, coefficients)
        end
        σ_atol = Wannier.default_w90_bvectors_singular_value_atol()
        sub_b0 = Vector{Vec3{V}}[]
        sub_w0 = V[]
        sub_key = Tuple{Int, V}[]
        w_cand = zeros(V, length(cand.bvectors))
        w_cand[keep0] .= all(kgrid .== 1) ? (2 .* w0_sh) : w0_sh
        for ish in eachindex(cand.bvectors)
            sh_b0 = cand.bvectors[ish]
            sh_bd = [recip_lattice * (inv_recip0 * b) for b in sh_b0]
            subs_i, _, _, _, dn_i = _subshell_system(
                sh_b0, fill(w_cand[ish], length(sh_b0)), sh_bd, 1, atol
            )
            for g in sort(subs_i; by = g -> dn_i[first(g)])
                sh_g = Wannier.KSpaceStencilShells(
                    recip0, kgrid, kpts0, [sh_b0[g]], [w_cand[ish]]
                )
                ks_g = Wannier.sort_bvectors(sh_g; atol)
                push!(sub_b0, ks_g.bvectors)
                push!(sub_w0, w_cand[ish])
                push!(sub_key, (ish, dn_i[first(g)]))
            end
        end
        ord = sortperm(eachindex(sub_b0); by = s -> sub_key[s])
        sub_b0 = sub_b0[ord]
        sub_w0 = sub_w0[ord]
        flat_b0 = reduce(vcat, sub_b0)
        flat_bd = [recip_lattice * (inv_recip0 * b) for b in flat_b0]
        triu_idx = (1, 4, 5, 7, 8, 9)
        ns = length(sub_b0)
        B0 = zeros(V, 6, ns)
        dB = zeros(V, 6, ns)
        off = 0
        for s in 1:ns
            for _ in eachindex(sub_b0[s])
                off += 1
                b0 = flat_b0[off]
                bd = flat_bd[off]
                db = Vec3{V}(
                    ForwardDiff.partials(bd[1], 1),
                    ForwardDiff.partials(bd[2], 1),
                    ForwardDiff.partials(bd[3], 1),
                )
                M0 = b0 * b0'
                dM = db * b0' + b0 * db'
                for (r, idx) in enumerate(triu_idx)
                    B0[r, s] += M0[idx]
                    dB[r, s] += dM[idx]
                end
            end
        end
        forcing = dB * sub_w0
        tol_f = completeness_rtol * max(norm(forcing), eps(V))
        act_ind = Int[]
        z_subs = Int[]
        for s in 1:ns
            if !iszero(sub_w0[s])
                if isempty(act_ind) || last(svdvals(B0[:, [act_ind; s]])) > σ_atol
                    push!(act_ind, s)
                end
            else
                push!(z_subs, s)
            end
        end
        sel = Int[]
        dw_sel = V[]
        if solve_bweights === Wannier.compute_positive_bweights
            m4 = [sum(b -> norm(b)^4, bs) for bs in sub_b0]
            for ki in eachindex(z_subs)
                sK = z_subs[ki]
                best = nothing
                max_r = min(6 - length(act_ind) - 1, ki - 1)
                for r in 0:max_r, oth in Wannier._combinations(ki - 1, r)
                    cand_s = [act_ind; z_subs[oth]; sK]
                    last(svdvals(B0[:, cand_s])) > σ_atol || continue
                    dw_c = -(B0[:, cand_s] \ forcing)
                    norm(B0[:, cand_s] * dw_c + forcing) <= tol_f || continue
                    new_dw = dw_c[(length(act_ind) + 1):end]
                    all(>=(-1.0e-12 * max(norm(dw_c), one(V))), new_dw) || continue
                    new_s = cand_s[(length(act_ind) + 1):end]
                    key = (dot(new_dw, m4[new_s]), sum(length, sub_b0[cand_s]))
                    if isnothing(best) || key < best[1]
                        best = (key, cand_s, dw_c)
                    end
                end
                if !isnothing(best)
                    _, sel, dw_sel = best
                    break
                end
            end
        else
            sel = copy(act_ind)
            for s in z_subs
                last(svdvals(B0[:, [sel; s]])) > σ_atol || continue
                push!(sel, s)
                dw_c = -(B0[:, sel] \ forcing)
                if norm(B0[:, sel] * dw_c + forcing) <= tol_f
                    dw_sel = dw_c
                    break
                end
            end
        end
        isempty(dw_sel) && error("not enough candidate shells to continue stencil along strain ray")
        out_b0 = reduce(vcat, sub_b0[sel])
        out_bd = [recip_lattice * (inv_recip0 * b) for b in out_b0]
        out_w = [
            D(sub_w0[sel[j]], Partials((dw_sel[j],)))
                for j in eachindex(sel) for _ in sub_b0[sel[j]]
        ]
        ks_out = KSpaceStencil{D}(recip_lattice, ks1_0.kgrid, out_bd, out_w)
        return Wannier._higher_order_stencil(ks_out, coefficients)
    end

    k_aug = shell_continuation === :smooth ?
        Wannier._smooth_shell_augmentation_count(shells0, cand, unused; atol) : 0
    ks_aug = if k_aug == 0
        ks1_0
    else
        sh_aug = Wannier.KSpaceStencilShells(
            recip0,
            kgrid,
            kpts0,
            [shells0.bvectors; cand.bvectors[unused[1:k_aug]]],
            [shells0.bweights; zeros(V, k_aug)],
        )
        Wannier._sort_augmented_shells(sh_aug; atol)
    end
    has_any_partial = any(x -> !iszero(ForwardDiff.partials(x)), recip_lattice)
    if !has_any_partial
        return KSpaceStencil{D}(Wannier._higher_order_stencil(ks_aug, coefficients))
    end

    L_map, _, _, _ = Wannier._smooth_linear_weight_map(
        ks_aug, shells0, cand, unused, k_aug; atol
    )
    n_aug = length(ks_aug.bvectors)
    bvecs_dual = [recip_lattice * (inv_recip0 * b0) for b0 in ks_aug.bvectors]
    triu_idx = (1, 4, 5, 7, 8, 9)
    B_aug = zeros(V, 6, n_aug)
    for ib in 1:n_aug
        B_aug[:, ib] .= Wannier._outer6_col(ks_aug.bvectors[ib])
    end

    dw_bvec = ntuple(N) do p
        any(x -> !iszero(ForwardDiff.partials(x, p)), recip_lattice) || return zeros(V, n_aug)
        f_p = zeros(V, 6)
        for ib in 1:n_aug
            w0 = ks_aug.bweights[ib]
            iszero(w0) && continue
            b0 = ks_aug.bvectors[ib]
            bd = bvecs_dual[ib]
            db = Vec3{V}(
                ForwardDiff.partials(bd[1], p),
                ForwardDiff.partials(bd[2], p),
                ForwardDiff.partials(bd[3], p),
            )
            dM = db * b0' + b0 * db'
            for (r, idx) in enumerate(triu_idx)
                f_p[r] += w0 * dM[idx]
            end
        end
        dw_p = -(L_map * f_p)
        res = norm(B_aug * dw_p + f_p)
        if res > completeness_rtol * max(norm(f_p), eps(V))
            if shell_continuation === :none
                rel_res = round(res / max(norm(f_p), eps(V)); sigdigits = 3)
                throw(
                    ArgumentError(
                        "the b-vector shells of the unperturbed k-mesh cannot keep the " *
                            "completeness condition Σ_b w_b b bᵀ = I to first order " *
                            "(partial $p, residual $rel_res); pass shell_continuation = :smooth"
                    ),
                )
            else
                error(
                    "not enough candidate shells (max_shells = $max_shells) to satisfy " *
                        "first-order completeness for partial $p"
                )
            end
        end
        return dw_p
    end
    bweights_dual = [
        D(ks_aug.bweights[ib], Partials(ntuple(p -> dw_bvec[p][ib], N))) for ib in 1:n_aug
    ]
    ks_dual = KSpaceStencil{D}(recip_lattice, ks_aug.kgrid, bvecs_dual, bweights_dual)
    return Wannier._higher_order_stencil(ks_dual, coefficients)
end

function Wannier.kspace_stencil(
        recip_lattice::Mat3{D},
        kgrid::AbstractVector,
        kpoints::AbstractVector,
        ::Wannier.FirstOrderKSpaceStencil;
        kwargs...,
    ) where {D <: Dual}
    return _dual_kspace_stencil(Wannier.compute_bweights, recip_lattice, kgrid, kpoints; kwargs...)
end

function Wannier.kspace_stencil(
        recip_lattice::Mat3{D},
        kgrid::AbstractVector,
        kpoints::AbstractVector,
        ::Wannier.PositiveWeightKSpaceStencil;
        kwargs...,
    ) where {D <: Dual}
    return _dual_kspace_stencil(
        Wannier.compute_positive_bweights, recip_lattice, kgrid, kpoints; kwargs...
    )
end

# ---------------------------------------------------------------------------
# 4. Complex Hermitian Eigendecomposition & Matrix Functions for Complex{<:Dual}
# ---------------------------------------------------------------------------

function _hermitian_eigen_dual_single!(
        E_out::AbstractVector{D},
        V_out::AbstractMatrix{Complex{D}},
        E0::AbstractVector{V},
        V0::AbstractMatrix{Complex{V}},
        H_dual::AbstractMatrix{Complex{D}},
        deg_tol::Real = 1.0e-10,
    ) where {T, V, N, D <: Dual{T, V, N}}
    n = length(E0)
    for j in 1:n
        col = view(V0, :, j)
        imax = argmax(abs2.(col))
        if abs(col[imax]) > 0
            ph = col[imax] / abs(col[imax])
            col .*= conj(ph)
        end
    end

    dHs = ntuple(p -> _extract_partial(H_dual, p), N)
    eff_deg_tol = deg_tol * max(maximum(abs, E0; init = zero(V)), eps(V))

    if N >= 1
        idx = 1
        while idx <= n
            j = idx
            while j < n && abs(E0[j + 1] - E0[idx]) <= eff_deg_tol
                j += 1
            end
            if j > idx
                rng = idx:j
                m_sub = length(rng)
                V_rot = copy(V0[:, rng])
                # Recursively refine degenerate sub-clusters across commuting partials p = 1:N.
                blocks = UnitRange{Int}[1:m_sub]
                for p in 1:N
                    next_blocks = UnitRange{Int}[]
                    for blk in blocks
                        if length(blk) <= 1
                            push!(next_blocks, blk)
                            continue
                        end
                        Vb = V_rot[:, blk]
                        M_p = Vb' * dHs[p] * Vb
                        M_p_herm = Matrix(0.5 .* (M_p .+ M_p'))
                        tr_avg = tr(M_p_herm) / length(blk)
                        norm_Mp = norm(M_p_herm)
                        if norm_Mp > zero(V) && norm(M_p_herm - tr_avg * I) > deg_tol * norm_Mp
                            F_sub = eigen(Hermitian(M_p_herm))
                            V_rot[:, blk] .= Vb * F_sub.vectors
                            sub_tol = deg_tol * max(maximum(abs, F_sub.values; init = zero(V)), eps(V))
                            s1 = 1
                            while s1 <= length(blk)
                                s2 = s1
                                while s2 < length(blk) && abs(F_sub.values[s2 + 1] - F_sub.values[s1]) <= sub_tol
                                    s2 += 1
                                end
                                push!(next_blocks, (first(blk) + s1 - 1):(first(blk) + s2 - 1))
                                s1 = s2 + 1
                            end
                        else
                            push!(next_blocks, blk)
                        end
                    end
                    blocks = next_blocks
                end
                for col_i in axes(V_rot, 2)
                    col = view(V_rot, :, col_i)
                    imax = argmax(abs2.(col))
                    if abs(col[imax]) > 0
                        col .*= conj(col[imax] / abs(col[imax]))
                    end
                end
                if N > 1
                    for p in 1:N
                        M_p = V_rot' * dHs[p] * V_rot
                        off_norm = zero(V)
                        for c2 in 1:m_sub, c1 in 1:m_sub
                            c1 == c2 && continue
                            off_norm = hypot(off_norm, abs(M_p[c1, c2]))
                        end
                        norm_dHp = norm(dHs[p])
                        if norm_dHp > zero(V) && off_norm > 1.0e-8 * norm_dHp
                            throw(
                                ArgumentError(
                                    "non-commuting multi-directional Dual partials (N = $N) at a " *
                                        "$(m_sub)-fold degenerate eigenvalue cluster (E ≈ $(E0[idx])): " *
                                        "sorted individual eigenvalues have a conical singularity and no " *
                                        "joint linear Jacobian. Differentiate smooth subspace BlochOperators " *
                                        "(`hamiltonian_bloch` / `TightBindingModel(scfres, ...)`) or use " *
                                        "directional `ForwardDiff.derivative`."
                                ),
                            )
                        end
                    end
                end
                V0[:, rng] .= V_rot
            end
            idx = j + 1
        end
    end

    dEs = ntuple(N) do p
        dH_eig = V0' * dHs[p] * V0
        real.(diag(dH_eig))
    end

    dVs = ntuple(N) do p
        dH_eig = V0' * dHs[p] * V0
        Omega = zeros(Complex{V}, n, n)
        for m in 1:n, k in 1:n
            if m != k && abs(E0[k] - E0[m]) > eff_deg_tol
                Omega[m, k] = dH_eig[m, k] / (E0[k] - E0[m])
            end
        end
        V0 * Omega
    end

    @inbounds for k in 1:n
        E_out[k] = D(E0[k], Partials(ntuple(p -> dEs[p][k], N)))
        for m in 1:n
            re0 = real(V0[m, k])
            im0 = imag(V0[m, k])
            re_p = Partials(ntuple(p -> real(dVs[p][m, k]), N))
            im_p = Partials(ntuple(p -> imag(dVs[p][m, k]), N))
            V_out[m, k] = Complex(D(re0, re_p), D(im0, im_p))
        end
    end
    return E_out, V_out
end

function Wannier._hermitian_eigen(
        A::Hermitian{Complex{D}, <:AbstractMatrix{Complex{D}}}
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in _hermitian_eigen")
    )
    P = parent(A)
    uplo = A.uplo
    n = size(P, 1)
    H_dual = Matrix{Complex{D}}(undef, n, n)
    H0 = Matrix{Complex{V}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        val = if i == j
            Complex(real(P[i, i]), zero(D))
        elseif (uplo == 'U' && i < j) || (uplo == 'L' && i > j)
            P[i, j]
        else
            conj(P[j, i])
        end
        H_dual[i, j] = val
        H0[i, j] = _primal(val)
    end
    F0 = eigen(Hermitian(H0))
    E_out = Vector{D}(undef, n)
    V_out = Matrix{Complex{D}}(undef, n, n)
    _hermitian_eigen_dual_single!(E_out, V_out, F0.values, F0.vectors, H_dual)
    return Eigen(E_out, V_out)
end

function Wannier._hermitian_func(
        f::F1, df::F2, X::AbstractMatrix{Complex{D}}
    ) where {F1, F2, T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError(
            "nested ForwardDiff.Dual (second+ derivatives) is not supported in _hermitian_func; " *
                "compose ForwardDiff with ChainRulesCore.rrule or finite differences"
        ),
    )
    Xh = Wannier._herm(X)
    E0, V0 = Wannier._herm_eig(Matrix{Complex{V}}(_primal(Xh)))
    Y0 = V0 * Diagonal(Complex{V}.(f.(E0))) * V0'
    K = [
        abs(ei - ej) < V(1.0e-3) ?
            Complex{V}((df(ei) + 4 * df((ei + ej) / 2) + df(ej)) / 6) :
            Complex{V}((f(ei) - f(ej)) / (ei - ej))
            for ei in E0, ej in E0
    ]
    dYs = ntuple(p -> V0 * (K .* (V0' * _extract_partial(Xh, p) * V0)) * V0', N)
    return _pack_dual_array(Y0, dYs, D)
end

function Wannier._HermitianDiagonalizationWorkspace(
        ::Type{Complex{D}}, n_wann::Integer
    ) where {T, V, N, D <: Dual{T, V, N}}
    return Wannier._HermitianDiagonalizationWorkspace(Complex{V}, n_wann)
end

function Wannier._diagonalize_hermitian_batch!(
        eigenvalues::AbstractMatrix{D},
        eigenvectors::AbstractArray{Complex{D}, 3},
        matrices::AbstractArray{Complex{D}, 3},
        workspace::Wannier._HermitianDiagonalizationWorkspace,
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in _diagonalize_hermitian_batch!")
    )
    n_wann = size(matrices, 1)
    n_batch = size(matrices, 3)
    H0_batch = Array{Complex{V}, 3}(undef, n_wann, n_wann, n_batch)
    E0_batch = Matrix{V}(undef, n_wann, n_batch)
    V0_batch = Array{Complex{V}, 3}(undef, n_wann, n_wann, n_batch)

    @inbounds for b in 1:n_batch, j in 1:n_wann, i in 1:n_wann
        H0_batch[i, j, b] = _primal(matrices[i, j, b])
    end
    Wannier._diagonalize_hermitian_batch!(E0_batch, V0_batch, H0_batch, workspace)

    for b in 1:n_batch
        _hermitian_eigen_dual_single!(
            view(eigenvalues, :, b),
            view(eigenvectors, :, :, b),
            view(E0_batch, :, b),
            view(V0_batch, :, :, b),
            view(matrices, :, :, b),
        )
    end
    return eigenvalues, eigenvectors
end

# ---------------------------------------------------------------------------
# 5. Preallocated Riemannian HVP & Implicitly Differentiated Wannier.localize
# ---------------------------------------------------------------------------

struct _SensitivityHVPTag end

struct _DualHVPWorkspace{D1, V, M0 <: Model{V}, O <: Objective, M <: Model{D1}, W <: Workspace}
    model_0::M0
    obj_0::O
    U_c::Array{Complex{V}, 3}
    model_d1::M
    ws_d1::W
    U_dual::Array{Complex{D1}, 3}
    G_dual::Array{Complex{D1}, 3}
    in_buf::Array{Complex{V}, 3}
    r_init::Vector{Vec3{D1}}
end

function _DualHVPWorkspace(
        model_0::Model{V},
        obj::Objective,
        U_star::AbstractArray{<:Complex, 3},
        ::Union{Nothing, Wannier.SymmetryConstraint{V}} = nothing,
    ) where {V <: Real}
    D1 = Dual{_SensitivityHVPTag, V, 1}
    U_c = Array{Complex{V}, 3}(U_star)
    U_dual = Array{Complex{D1}, 3}(U_c)
    model_d1 = Model(
        _dual_crystal(D1, model_0.crystal),
        KpointNeighbors{D1}(model_0.kneighbors),
        Array{Complex{D1}, 4}(model_0.overlaps),
        U_dual,
        Matrix{D1}(model_0.eigenvalues),
        model_0.frozen_states,
        model_0.included_states,
    )
    obj_0 = Wannier._resolve_objective_guides(model_0, _primal_objective(obj))
    ws_d1 = _build_workspace(model_d1, _lift_objective_dual(D1, obj_0), ULayout())
    r_init = if obj_0 isa Union{Frechet, ConstrainedCenters{<:Frechet}}
        f_obj = obj_0 isa ConstrainedCenters ? obj_0.objective : obj_0
        ws0 = _build_workspace(model_0, obj_0, ULayout())
        Wannier.compute_MU_Mt!(ws0, model_0.kneighbors, model_0.overlaps, U_c)
        z0 = Wannier._zone_average_overlaps(ws0.Mt)
        f_start = Wannier._frechet_start(f_obj, model_0.kneighbors.kstencil, z0)
        Vec3{D1}.(
            Wannier._frechet_centers(
                model_0.kneighbors.kstencil, z0, f_start; center_solver = f_obj.center_solver
            )
        )
    else
        copy(ws_d1.r)
    end
    nb, nw, nk = size(U_c)
    G_dual = isisolated(model_0) ? zeros(Complex{D1}, nw, nw, nk) : similar(U_dual)
    in_buf = isisolated(model_0) ? zeros(Complex{V}, nw, nw, nk) : zeros(Complex{V}, nb, nw, nk)
    return _DualHVPWorkspace(
        model_0, obj_0, U_c, model_d1, ws_d1, U_dual, G_dual, in_buf, r_init
    )
end

Wannier._build_hvp_workspace(
    model_0::Model{V},
    obj::Objective,
    U_star::AbstractArray{<:Complex, 3},
    sc::Union{Nothing, Wannier.SymmetryConstraint{V}} = nothing,
) where {V <: Real} = _DualHVPWorkspace(model_0, obj, U_star, sc)

Wannier._fork_hvp_workspace(ws::_DualHVPWorkspace) =
    _DualHVPWorkspace(ws.model_0, ws.obj_0, ws.U_c)

function Wannier._riemannian_hvp_isolated!(
        HW::AbstractArray{Complex{V}, 3},
        hvp_ws::_DualHVPWorkspace{D1, V},
        obj::Objective,
        U_star::AbstractArray{<:Complex, 3},
        W_in::AbstractArray{<:Complex, 3},
    ) where {D1, V <: Real}
    U_c = Array{Complex{V}, 3}(U_star)
    obj_d1 = _lift_objective_dual(D1, _primal_objective(obj))
    W = project_horizontal!(copyto!(hvp_ws.in_buf, W_in))
    dU = similar(U_c)
    @inbounds for ik in axes(U_c, 3)
        mul!(view(dU, :, :, ik), view(U_c, :, :, ik), view(W, :, :, ik))
    end
    copyto!(hvp_ws.U_dual, _pack_dual_array(U_c, (dU,), D1))
    copyto!(hvp_ws.ws_d1.r, hvp_ws.r_init)
    riemannian_gradient!(hvp_ws.G_dual, hvp_ws.model_d1, obj_d1, hvp_ws.U_dual, hvp_ws.ws_d1)
    W_grad = _primal(hvp_ws.G_dual)
    copyto!(HW, _extract_partial(hvp_ws.G_dual, 1))
    @inbounds for ik in axes(HW, 3)
        Wk = view(W, :, :, ik)
        Wgk = view(W_grad, :, :, ik)
        HW[:, :, ik] .+= V(0.5) .* (Wk * Wgk .- Wgk * Wk)
    end
    return project_horizontal!(HW)
end

Wannier._riemannian_hvp_isolated!(
    HW::AbstractArray{Complex{V}, 3},
    hvp_ws::_DualHVPWorkspace{D1, V},
    ::Model{V},
    obj::Objective,
    U_star::AbstractArray{<:Complex, 3},
    W_in::AbstractArray{<:Complex, 3},
) where {D1, V <: Real} = Wannier._riemannian_hvp_isolated!(HW, hvp_ws, obj, U_star, W_in)

Wannier._riemannian_hvp_isolated!(
    HW::AbstractArray{Complex{V}, 3},
    model_0::Model{V},
    obj::Objective,
    U_star::AbstractArray{<:Complex, 3},
    W_in::AbstractArray{<:Complex, 3},
) where {V <: Real} = Wannier._riemannian_hvp_isolated!(
    HW, Wannier._build_hvp_workspace(model_0, obj, U_star), obj, U_star, W_in
)

function Wannier._riemannian_hvp_stiefel!(
        HdU::AbstractArray{Complex{V}, 3},
        hvp_ws::_DualHVPWorkspace{D1, V},
        model_0::Model{V},
        obj::Objective,
        U_star::AbstractArray{<:Complex, 3},
        dU_in::AbstractArray{<:Complex, 3};
        horizontal::Bool = true,
    ) where {D1, V <: Real}
    U_c = Array{Complex{V}, 3}(U_star)
    obj_0 = _primal_objective(obj)
    obj_d1 = _lift_objective_dual(D1, obj_0)
    dU = copyto!(hvp_ws.in_buf, dU_in)
    gr = Wannier._is_grassmann(obj_0)
    if gr
        project_grassmann_horizontal!(dU, U_c, model_0.frozen_states, model_0.included_states)
    elseif horizontal
        project_stiefel_horizontal!(dU, U_c, model_0.frozen_states, model_0.included_states)
    else
        project_mfroz_rgrad!(dU, dU, U_c, model_0.frozen_states, model_0.included_states)
    end
    copyto!(hvp_ws.U_dual, _pack_dual_array(U_c, (dU,), D1))
    copyto!(hvp_ws.ws_d1.r, hvp_ws.r_init)
    fg!(nothing, hvp_ws.ws_d1.GU, hvp_ws.model_d1, obj_d1, hvp_ws.U_dual, hvp_ws.ws_d1)
    if gr
        project_grassmann_horizontal!(
            copyto!(hvp_ws.G_dual, hvp_ws.ws_d1.GU),
            hvp_ws.U_dual,
            model_0.frozen_states,
            model_0.included_states,
        )
    else
        project_mfroz_rgrad!(
            hvp_ws.G_dual,
            hvp_ws.ws_d1.GU,
            hvp_ws.U_dual,
            model_0.frozen_states,
            model_0.included_states,
        )
    end
    copyto!(HdU, _extract_partial(hvp_ws.G_dual, 1))
    if gr
        return project_grassmann_horizontal!(
            HdU, U_c, model_0.frozen_states, model_0.included_states
        )
    elseif horizontal
        return project_stiefel_horizontal!(
            HdU, U_c, model_0.frozen_states, model_0.included_states
        )
    else
        return project_mfroz_rgrad!(
            HdU, HdU, U_c, model_0.frozen_states, model_0.included_states
        )
    end
end

function Wannier._riemannian_hvp_stiefel!(
        HdU::AbstractArray{Complex{V}, 3},
        model_0::Model{V},
        obj::Objective,
        U_star::AbstractArray{<:Complex, 3},
        dU_in::AbstractArray{<:Complex, 3};
        horizontal::Bool = true,
    ) where {V <: Real}
    ws = Wannier._build_hvp_workspace(model_0, obj, U_star)
    return Wannier._riemannian_hvp_stiefel!(HdU, ws, model_0, obj, U_star, dU_in; horizontal)
end

struct _IBZHVPWorkspace{D1, V, O <: Objective}
    sm_0::SymmetricModel{V}
    obj_0::O
    U_c::Array{Complex{V}, 3}
    sm_d1::SymmetricModel{D1}
    ws_d1::Wannier.IBZFactorizedWorkspace{D1}
    included_ibz::BitMatrix
    U_dual::Array{Complex{D1}, 3}
    G_dual::Array{Complex{D1}, 3}
    in_buf::Array{Complex{V}, 3}
    r_init::Vector{Vec3{D1}}
end

function Wannier._build_hvp_workspace(
        sm_0::SymmetricModel{V},
        obj::Objective,
        U_ibz::AbstractArray{<:Complex, 3},
    ) where {V <: Real}
    D1 = Dual{_SensitivityHVPTag, V, 1}
    sc = sm_0.constraint
    U_c = Array{Complex{V}, 3}(U_ibz)
    U_dual = Array{Complex{D1}, 3}(U_c)
    sc_d1 = Wannier._convert_constraint(D1, sc, KSpaceStencil{D1}(sc.neighbor_stars.kstencil))
    sm_d1 = SymmetricModel{D1}(
        _dual_crystal(D1, sm_0.crystal),
        sc_d1,
        Array{Complex{D1}, 4}(sm_0.overlaps),
        U_dual,
        Matrix{D1}(sm_0.eigenvalues),
        sm_0.frozen_states,
        sm_0.included_states,
    )
    inc = sm_0.included_states .& reduce(hcat, sc.projector.covariant_bands)
    ws_d1 = Wannier.IBZFactorizedWorkspace(sm_0.frozen_states, sc_d1, inc)
    obj_0 = _primal_objective(obj)
    obj_res = Wannier._resolve_objective_guides(sm_0, obj_0)
    Wannier._apply_guiding_centers!(ws_d1, obj_res)
    r_init = if obj_0 isa Union{Frechet, ConstrainedCenters{<:Frechet}}
        f_inner = obj_0 isa ConstrainedCenters ? obj_0.objective : obj_0
        Vec3{D1}.(evaluate(sm_0, f_inner, U_c).r)
    else
        copy(ws_d1.frechet_centers)
    end
    return _IBZHVPWorkspace(
        sm_0, obj_res, U_c, sm_d1, ws_d1, inc, U_dual, similar(U_dual), similar(U_c), r_init
    )
end

Wannier._fork_hvp_workspace(ws::_IBZHVPWorkspace) =
    Wannier._build_hvp_workspace(ws.sm_0, ws.obj_0, ws.U_c)

function Wannier._riemannian_hvp_ibz!(
        Y::AbstractArray{Complex{V}, 3},
        hvp_ws::_IBZHVPWorkspace{D1, V},
        sm_0::SymmetricModel{V},
        obj::Objective,
        U_ibz::AbstractArray{<:Complex, 3},
        X_ibz::AbstractArray{Complex{V}, 3},
    ) where {D1, V <: Real}
    U_c = Array{Complex{V}, 3}(U_ibz)
    obj_0 = _primal_objective(obj)
    sc = sm_0.constraint
    gr = Wannier._is_grassmann(obj_0)
    dU = copyto!(hvp_ws.in_buf, X_ibz)
    if gr
        project_grassmann_horizontal!(dU, U_c, sm_0.frozen_states, hvp_ws.included_ibz)
        Wannier.project_covariant!(dU, sc)
        project_grassmann_horizontal!(dU, U_c, sm_0.frozen_states, hvp_ws.included_ibz)
    else
        project_mfroz_rgrad!(dU, dU, U_c, sm_0.frozen_states, hvp_ws.included_ibz)
        Wannier.project_covariant!(dU, sc)
        project_mfroz_rgrad!(dU, dU, U_c, sm_0.frozen_states, hvp_ws.included_ibz)
    end
    copyto!(hvp_ws.U_dual, _pack_dual_array(U_c, (dU,), D1))
    copyto!(hvp_ws.ws_d1.frechet_centers, hvp_ws.r_init)
    fg!(
        nothing,
        hvp_ws.ws_d1.G_ibz,
        hvp_ws.sm_d1,
        _lift_objective_dual(D1, obj_0),
        hvp_ws.U_dual,
        hvp_ws.ws_d1,
    )
    Wannier.project_covariant!(hvp_ws.ws_d1.G_ibz, hvp_ws.sm_d1.constraint)
    @inbounds for i in axes(U_c, 3)
        view(hvp_ws.ws_d1.G_ibz, :, :, i) ./= length(sc.kpoint_stars.members[i])
    end
    if gr
        project_grassmann_horizontal!(
            copyto!(hvp_ws.G_dual, hvp_ws.ws_d1.G_ibz),
            hvp_ws.U_dual,
            sm_0.frozen_states,
            hvp_ws.included_ibz,
        )
        copyto!(Y, _extract_partial(hvp_ws.G_dual, 1))
        Wannier.project_covariant!(Y, sc)
        return project_grassmann_horizontal!(
            Y, U_c, sm_0.frozen_states, hvp_ws.included_ibz
        )
    else
        project_mfroz_rgrad!(
            hvp_ws.G_dual,
            hvp_ws.ws_d1.G_ibz,
            hvp_ws.U_dual,
            sm_0.frozen_states,
            hvp_ws.included_ibz,
        )
        copyto!(Y, _extract_partial(hvp_ws.G_dual, 1))
        return project_mfroz_rgrad!(
            Wannier.project_covariant!(Y, sc), Y, U_c, sm_0.frozen_states, hvp_ws.included_ibz
        )
    end
end

function Wannier._imaglog_det(
        A::AbstractMatrix{Complex{D}},
    ) where {T, V, N, D <: Dual{T, V, N}}
    A0 = Matrix{Complex{V}}(_primal(A))
    F = lu(A0)
    θ0 = Wannier.imaglog(det(F))
    dθs = ntuple(N) do p
        invA_dA = F \ _extract_partial(A, p)
        s = zero(V)
        @inbounds for i in axes(invA_dA, 1)
            s += imag(invA_dA[i, i])
        end
        s
    end
    return D(θ0, Partials(dθs))
end

_lift_objective_dual(::Type{D}, obj::Objective) where {D <: Dual} = obj

function _lift_objective_dual(::Type{D}, obj::ConstrainedCenters) where {D <: Dual}
    targets_d = [Vec3{D}(t) for t in obj.targets]
    return ConstrainedCenters(_lift_objective_dual(D, obj.objective), targets_d, D(obj.λ))
end

function _lift_objective_dual(::Type{D}, obj::InvariantSpread) where {D <: Dual}
    m_d = obj.soft_frozen_max === nothing ? nothing : D(obj.soft_frozen_max)
    return InvariantSpread(m_d, D(obj.soft_frozen_width), D(obj.soft_frozen_weight))
end

function _solve_stiefel_ift_duals(
        G_riem_dual::AbstractArray{Complex{D}, 3},
        hvp!::F1,
        proj!::F2,
        P,
        poisoned::Base.RefValue{Bool};
        rtol::Real,
        atol::Real,
        max_iter::Integer,
        on_failure::Symbol,
        consistency_rtol::Union{Nothing, Real},
        preconditioned::Bool,
        dim::Int = 1,
    ) where {T, V, N, D <: Dual{T, V, N}, F1, F2}
    return ntuple(N) do p
        dim == 0 && return zeros(Complex{V}, size(G_riem_dual))
        rhs_p = proj!(.-_extract_partial(G_riem_dual, p))
        res = solve_gauge_sensitivity(
            hvp!,
            rhs_p;
            project! = proj!,
            preconditioner = P,
            rtol,
            atol,
            max_iter,
            warn = false,
        )
        poisoned[] |= Wannier._check_sensitivity_solve(
            res, on_failure; consistency_rtol, preconditioned, isolated = false
        )
        res.solution
    end
end

function Wannier.localize(
        model::Model{D},
        obj::Objective = default_objective(_primal_model(model)),
        layout::Layout = default_layout(_primal_model(model), _primal_objective(obj));
        ift_rtol::Real = 1.0e-12,
        ift_atol::Real = 0.0,
        ift_max_iter::Integer = 500,
        ift_precondition::Bool = false,
        ift_on_failure::Symbol = :error,
        ift_stationarity_tol::Real = 1.0e-9,
        ift_consistency_rtol::Real = 1.0e-6,
        ift_check_minimum::Bool = true,
        ift_minimum_rtol::Real = 1.0e-8,
        ift_minimum_iterations::Integer = Wannier.DEFAULT_IFT_MINIMUM_ITERATIONS,
        kwargs...,
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in localize")
    )
    layout isa Union{ULayout, XYLayout} || throw(
        ArgumentError(
            "differentiable localize supports ULayout and XYLayout; got $(typeof(layout))"
        ),
    )
    layout isa ULayout && !isisolated(model) && throw(
        ArgumentError("ULayout requires an isolated manifold (n_bands == n_wannier); use XYLayout")
    )
    model_0 = _primal_model(model)
    obj = Wannier._resolve_objective_guides(model_0, obj)
    obj_0 = _primal_objective(obj)

    U_star, primal_failed = Wannier._localize_for_sensitivity(
        model_0,
        obj_0,
        layout;
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        kwargs...,
    )
    poisoned = Ref(primal_failed)

    obj_dual = _lift_objective_dual(D, obj)
    model_at_ustar = Model(model; gauges = Array{Complex{D}, 3}(U_star))
    hvp_ws = Wannier._build_hvp_workspace(model_0, obj_0, U_star)
    poisoned[] |= Wannier._check_minimum_curvature(
        hvp_ws,
        model_0,
        obj_0,
        U_star;
        check_minimum = ift_check_minimum,
        minimum_rtol = ift_minimum_rtol,
        minimum_iterations = ift_minimum_iterations,
        on_failure = ift_on_failure,
    )

    gr = Wannier._is_grassmann(obj_0)
    if isisolated(model_0) && !gr
        U_star_dual = model_at_ustar.gauges
        ws_dual = _build_workspace(model_at_ustar, obj_dual, ULayout())
        W_grad_dual = similar(U_star_dual)
        riemannian_gradient!(W_grad_dual, model_at_ustar, obj_dual, U_star_dual, ws_dual)

        P = ift_precondition ?
            LaplacianPreconditioner(
                model_0, max(10 * abs(spread(model_0, U_star).Ω) / max(Wannier.n_wannier(model_0), 1), V(1.0e-6))
            ) :
            nothing
        hvp!(HW, W) = Wannier._riemannian_hvp_isolated!(HW, hvp_ws, obj_0, U_star, W)

        dUs = ntuple(N) do p
            rhs_p = .-_extract_partial(W_grad_dual, p)
            project_horizontal!(rhs_p)
            res = solve_gauge_sensitivity(
                hvp!,
                rhs_p;
                project! = project_horizontal!,
                preconditioner = P,
                rtol = ift_rtol,
                atol = ift_atol,
                max_iter = ift_max_iter,
                warn = false,
            )
            poisoned[] |= Wannier._check_sensitivity_solve(
                res, ift_on_failure; consistency_rtol = ift_consistency_rtol
            )
            W_star_p = res.solution
            dU_p = similar(U_star)
            for ik in axes(U_star, 3)
                mul!(view(dU_p, :, :, ik), view(U_star, :, :, ik), view(W_star_p, :, :, ik))
            end
            dU_p
        end
        poisoned[] && foreach(dU -> fill!(dU, complex(V(NaN), V(NaN))), dUs)
        return _pack_dual_array(U_star, dUs, D)
    else
        U_star_dual = model_at_ustar.gauges
        ws_dual = _build_workspace(model_at_ustar, obj_dual, ULayout())
        fg!(nothing, ws_dual.GU, model_at_ustar, obj_dual, U_star_dual, ws_dual)
        G_riem_dual = if gr
            project_grassmann_horizontal!(
                copy(ws_dual.GU), U_star_dual, model_0.frozen_states, model_0.included_states
            )
        else
            project_mfroz_rgrad!(
                similar(U_star_dual),
                ws_dual.GU,
                U_star_dual,
                model_0.frozen_states,
                model_0.included_states,
            )
        end
        proj_stiefel!(dU) = if gr
            project_grassmann_horizontal!(
                dU, U_star, model_0.frozen_states, model_0.included_states
            )
        else
            project_stiefel_horizontal!(
                dU, U_star, model_0.frozen_states, model_0.included_states
            )
        end
        hvp_st!(HdU, dU) = Wannier._riemannian_hvp_stiefel!(
            HdU, hvp_ws, model_0, obj_0, U_star, dU
        )
        α_p = 10 * abs(spread(model_0, U_star).Ω) / max(Wannier.n_wannier(model_0), 1)
        P_ent = ift_precondition ?
            Wannier._EntangledBlockPreconditioner(model_0, U_star, α_p) : nothing
        dUs = _solve_stiefel_ift_duals(
            G_riem_dual,
            hvp_st!,
            proj_stiefel!,
            P_ent,
            poisoned;
            rtol = ift_rtol,
            atol = ift_atol,
            max_iter = ift_max_iter,
            on_failure = ift_on_failure,
            consistency_rtol = ift_consistency_rtol,
            preconditioned = ift_precondition,
            dim = Wannier._horizontal_dimension(model_0, U_star, obj_0),
        )
        poisoned[] && foreach(dU -> fill!(dU, complex(V(NaN), V(NaN))), dUs)
        return _pack_dual_array(U_star, dUs, D)
    end
end

function Wannier.localize(
        sm::SymmetricModel{D},
        obj::Objective = default_objective(_primal_symmetric_model(sm)),
        layout::Layout = default_layout(_primal_symmetric_model(sm), _primal_objective(obj));
        ift_rtol::Real = 1.0e-12,
        ift_atol::Real = 0.0,
        ift_max_iter::Integer = 500,
        ift_precondition::Bool = false,
        ift_on_failure::Symbol = :error,
        ift_stationarity_tol::Real = 1.0e-9,
        ift_consistency_rtol::Real = 1.0e-6,
        ift_check_minimum::Bool = true,
        ift_minimum_rtol::Real = 1.0e-8,
        ift_minimum_iterations::Integer = Wannier.DEFAULT_IFT_MINIMUM_ITERATIONS,
        kwargs...,
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in localize(::SymmetricModel)")
    )
    sm_0 = _primal_symmetric_model(sm)
    obj = Wannier._resolve_objective_guides(sm_0, obj)
    obj_0 = _primal_objective(obj)
    layout isa Union{Wannier.SchurLayout, Wannier.SymmetricXYLayout} || throw(
        ArgumentError(
            "differentiable localize on SymmetricModel supports SchurLayout and " *
                "SymmetricXYLayout; got $(typeof(layout))"
        ),
    )
    U_ibz_star, primal_failed = Wannier._localize_for_sensitivity(
        sm_0,
        obj_0,
        layout;
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        kwargs...,
    )
    poisoned = Ref(primal_failed)
    gr = Wannier._is_grassmann(obj_0)
    ictx = Wannier._ibz_tangent_context(sm_0, U_ibz_star; grassmann = gr)
    hvp_ws = Wannier._build_hvp_workspace(sm_0, obj_0, U_ibz_star)
    poisoned[] |= Wannier._check_symmetric_minimum_curvature(
        hvp_ws,
        sm_0,
        ictx,
        obj_0,
        U_ibz_star;
        check_minimum = ift_check_minimum,
        minimum_rtol = ift_minimum_rtol,
        minimum_iterations = ift_minimum_iterations,
        on_failure = ift_on_failure,
    )

    obj_dual = _lift_objective_dual(D, obj)
    sm_at_ustar = SymmetricModel(sm; gauges = Array{Complex{D}, 3}(U_ibz_star))
    ws_ibz_d = Wannier.IBZFactorizedWorkspace(
        sm_0.frozen_states, sm_at_ustar.constraint, ictx.included_ibz
    )
    Wannier._apply_guiding_centers!(ws_ibz_d, obj_dual)
    if obj_0 isa Union{Frechet, ConstrainedCenters{<:Frechet}}
        f_inner = obj_0 isa ConstrainedCenters ? obj_0.objective : obj_0
        ws_ibz_d.frechet_centers .= Vec3{D}.(evaluate(sm_0, f_inner, U_ibz_star).r)
    end
    fg!(nothing, ws_ibz_d.G_ibz, sm_at_ustar, obj_dual, sm_at_ustar.gauges, ws_ibz_d)
    Wannier.project_covariant!(ws_ibz_d.G_ibz, sm_at_ustar.constraint)
    @inbounds for i in axes(ws_ibz_d.G_ibz, 3)
        view(ws_ibz_d.G_ibz, :, :, i) .*= ictx.inv_sqrt_w[i]
    end
    G_tilde_dual = if gr
        project_grassmann_horizontal!(
            copy(ws_ibz_d.G_ibz), sm_at_ustar.gauges, sm_0.frozen_states, ictx.included_ibz
        )
    else
        project_mfroz_rgrad!(
            similar(ws_ibz_d.G_ibz),
            ws_ibz_d.G_ibz,
            sm_at_ustar.gauges,
            sm_0.frozen_states,
            ictx.included_ibz,
        )
    end
    x_buf = similar(U_ibz_star)
    y_buf = similar(U_ibz_star)
    function hvp_tilde!(out, xt)
        @inbounds for i in axes(xt, 3)
            view(x_buf, :, :, i) .= view(xt, :, :, i) .* ictx.inv_sqrt_w[i]
        end
        Wannier._riemannian_hvp_ibz!(y_buf, hvp_ws, sm_0, obj_0, U_ibz_star, x_buf)
        @inbounds for i in axes(out, 3)
            view(out, :, :, i) .= view(y_buf, :, :, i) .* ictx.sqrt_w[i]
        end
        return out
    end
    α_p = 10 * abs(spread(sm_0, U_ibz_star).Ω) / max(Wannier.n_wannier(sm_0), 1)
    P_sym = ift_precondition ?
        Wannier._IBZBlockPreconditioner(sm_0, U_ibz_star, α_p; tilde = true, grassmann = gr) :
        nothing
    dUs_tilde = _solve_stiefel_ift_duals(
        G_tilde_dual,
        hvp_tilde!,
        ictx.proj_tilde!,
        P_sym,
        poisoned;
        rtol = ift_rtol,
        atol = ift_atol,
        max_iter = ift_max_iter,
        on_failure = ift_on_failure,
        consistency_rtol = ift_consistency_rtol,
        preconditioned = ift_precondition,
        dim = ictx.dim_sym,
    )
    dUs_ibz = ntuple(N) do p
        dU = similar(U_ibz_star)
        @inbounds for i in axes(dU, 3)
            view(dU, :, :, i) .= view(dUs_tilde[p], :, :, i) .* ictx.inv_sqrt_w[i]
        end
        poisoned[] && fill!(dU, complex(V(NaN), V(NaN)))
        dU
    end
    return _pack_dual_array(U_ibz_star, dUs_ibz, D)
end

function Wannier.localize(
        model::Model{D},
        constraint::Wannier.SymmetryConstraint,
        obj::Objective = default_objective(_primal_model(model));
        auto_subgroup::Union{Bool, Symbol} = :dual_only,
        atol_symmetry::Real = 1.0e-7,
        atol_degeneracy::Real = 1.0e-4,
        ift_on_failure::Symbol = :error,
        ift_stationarity_tol::Real = 1.0e-9,
        ift_minimum_rtol::Real = 1.0e-8,
        kwargs...,
    ) where {T, V, N, D <: Dual{T, V, N}}
    V <: Dual && throw(
        ArgumentError("nested ForwardDiff.Dual (second+ derivatives) is not supported in localize(::Model, ::SymmetryConstraint)")
    )
    if N == 1
        sm = SymmetricModel(
            model, constraint; auto_subgroup, atol = atol_symmetry, atol_degeneracy
        )
        U_ibz = localize(
            sm, obj;
            ift_on_failure, ift_stationarity_tol, ift_minimum_rtol, kwargs...,
        )
        return Wannier.reconstruct_gauges(U_ibz, sm.constraint)
    end
    # Route each directional partial through its own invariant subgroup G_p
    m0 = _primal_model(model)
    obj0 = _primal_objective(obj)
    sm0 = SymmetricModel(m0, constraint; auto_subgroup, atol = atol_symmetry, atol_degeneracy)
    # Strip IFT-only kwargs before the tight primal solve
    primal_kw = NamedTuple(
        k => v for (k, v) in pairs(kwargs) if !startswith(String(k), "ift_")
    )
    U_ibz_0, primal_failed = Wannier._localize_for_sensitivity(
        sm0, obj0, default_layout(sm0, obj0);
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        primal_kw...,
    )
    U_fbz_0 = Wannier.reconstruct_gauges(U_ibz_0, sm0.constraint)
    poisoned = Ref(primal_failed)
    u0_norm = max(norm(U_fbz_0), one(V))
    dUs = ntuple(N) do p
        m_p = Model(_slice_model_partial(model, p); gauges = Array{Complex{Dual{T, V, 1}}, 3}(U_fbz_0))
        obj_p = _slice_objective_partial(obj, p)
        sm_p = SymmetricModel(
            m_p, constraint; auto_subgroup, atol = atol_symmetry, atol_degeneracy
        )
        U_ibz_p = localize(
            sm_p, obj_p;
            ift_on_failure, ift_stationarity_tol, ift_minimum_rtol, kwargs...,
        )
        U_fbz_p = Wannier.reconstruct_gauges(U_ibz_p, sm_p.constraint)
        jump = norm(_primal(U_fbz_p) - U_fbz_0)
        if jump > 1.0e-5 * u0_norm
            poisoned[] |= Wannier._ift_failure(
                ift_on_failure,
                :primal_not_stationary,
                "directional partial $p broke symmetry G → G_p and drifted away from the " *
                    "G-symmetric basepoint U_0 (‖U_p - U_0‖ = $(round(jump; sigdigits = 3))), " *
                    "indicating a nonzero symmetry-breaking force f_sb > 0 (e.g. non-monomial " *
                    "Wannier representation) where no smooth G_p-branch passes through U_0. " *
                    "Pass `auto_subgroup = false` to differentiate strictly within M^G.",
            )
        end
        _extract_partial(U_fbz_p, 1)
    end
    poisoned[] && foreach(dU -> fill!(dU, complex(V(NaN), V(NaN))), dUs)
    return _pack_dual_array(U_fbz_0, dUs, D)
end

function Wannier.localize(
        model::Model{D},
        constraint::Wannier.SymmetryConstraint,
        solver::Wannier.Solver;
        kwargs...,
    ) where {D <: Dual}
    return Wannier.localize(model, constraint, default_objective(_primal_model(model)), solver; kwargs...)
end

function Wannier.localize(
        model::Model{D},
        constraint::Wannier.SymmetryConstraint,
        obj::Objective,
        solver::Wannier.Solver;
        kwargs...,
    ) where {D <: Dual}
    return Wannier.localize(model, constraint, obj; solver = solver, kwargs...)
end

function Wannier.localize(
        m::Union{Model{D}, SymmetricModel{D}}, s::Wannier.Solver; kw...
    ) where {D <: Dual}
    m0 = m isa Model ? _primal_model(m) : _primal_symmetric_model(m)
    obj = default_objective(m0)
    return Wannier.localize(m, obj, default_layout(m0, obj); solver = s, kw...)
end

function Wannier.localize(
        m::Union{Model{D}, SymmetricModel{D}}, obj::Objective, s::Wannier.Solver; kw...
    ) where {D <: Dual}
    m0 = m isa Model ? _primal_model(m) : _primal_symmetric_model(m)
    return Wannier.localize(m, obj, default_layout(m0, _primal_objective(obj)); solver = s, kw...)
end

function Wannier.localize(
        m::Union{Model{D}, SymmetricModel{D}},
        obj::Objective,
        layout::Layout,
        s::Wannier.Solver;
        kw...,
    ) where {D <: Dual}
    return Wannier.localize(m, obj, layout; solver = s, kw...)
end

end # module WannierForwardDiffExt
