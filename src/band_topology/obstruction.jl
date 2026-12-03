export ObstructionDiagnosis, diagnose_obstruction, slice_chern_numbers,
    wilson_z2_invariants, wilson_euler_number

"""
Pre-flight mesh-resolution and topological obstruction verdict returned by
[`diagnose_obstruction`](@ref).

# Fields
$(FIELDS)
"""
struct ObstructionDiagnosis{T <: Real}
    """categorical verdict (`:trivial`, `:z2_undetermined`, `:incomplete_projections`,
    `:unresolved_mesh`, `:infeasible_symmetry`, `:chern_obstructed`, `:non_orientable`,
    `:euler_obstructed`, `:stiefel_whitney_obstructed`, or `:z2_obstructed`)"""
    status::Symbol

    """`true` when obstructed solely by time-reversal or crystalline symmetry
    (`:z2_obstructed`, `:euler_obstructed`, `:non_orientable`, `:stiefel_whitney_obstructed`)"""
    symmetry_protected::Bool

    """smallest principal-overlap singular value ``\\cos(\\theta_{\\max})``"""
    min_singular_value::T

    """largest neighbor subspace principal angle ``\\theta_{\\max}`` (rad)"""
    max_subspace_angle::T

    """largest elementary plaquette Berry flux ``\\Phi_{\\max}`` (rad)"""
    max_plaquette_flux::T

    """Fukui–Hatsugai–Suzuki integer Chern numbers along principal 2D slice families"""
    chern::NTuple{3, Vector{Int}}

    """maximum deviation of normalized plaquette flux sum from integer"""
    max_chern_residual::T

    """Kramers Wilson-loop ``\\mathbb{Z}_2`` invariants on TRIM slices"""
    z2_slices::NTuple{3, Vector{Union{Nothing, Int}}}

    """3D Fu–Kane–Mele indices ``(\\nu_0, \\nu_1, \\nu_2, \\nu_3)`` when all six TRIM slices are even"""
    z2_indices::Union{Nothing, NTuple{4, Int}}

    """`true` when all requested ``\\mathbb{Z}_2`` TRIM slices lay on the k-mesh and had Kramers pairing"""
    z2_complete::Bool

    """2D real-gauge or Autonne–Takagi Euler class ``|e_2|`` per slice"""
    euler::NTuple{3, Vector{Union{Nothing, Int}}}

    """minimum singular value ``\\sigma_{\\min}(U_k^\\dagger A_k)`` when trial `projections` are supplied"""
    min_projection_sval::Union{Nothing, T}
end

function ObstructionDiagnosis{T}(
        s, sp, sv, θ, Φ, c, cr, z2s, z2i, eu, mp = nothing
    ) where {T <: Real}
    return ObstructionDiagnosis{T}(s, sp, sv, θ, Φ, c, cr, z2s, z2i, true, eu, mp)
end

function Base.show(io::IO, d::ObstructionDiagnosis)
    return @printf(
        io,
        "ObstructionDiagnosis(:%s, σ_min=%.4f, θ_max=%.4f, Φ_max=%.4f)",
        d.status,
        d.min_singular_value,
        d.max_subspace_angle,
        d.max_plaquette_flux,
    )
end

function Base.show(io::IO, ::MIME"text/plain", d::ObstructionDiagnosis{T}) where {T}
    println(
        io,
        "ObstructionDiagnosis{$T}: :$(d.status) " *
            "(symmetry_protected = $(d.symmetry_protected), z2_complete = $(d.z2_complete))",
    )
    @printf(
        io,
        "  mesh:  σ_min = %.4f, θ_max = %.4f rad, Φ_max = %.4f rad\n",
        d.min_singular_value,
        d.max_subspace_angle,
        d.max_plaquette_flux,
    )
    if d.min_projection_sval !== nothing
        @printf(io, "  proj:  σ_min(U†A) = %.4f\n", d.min_projection_sval)
    end
    @printf(io, "  chern: %s (max residual %.2e)\n", string(d.chern), d.max_chern_residual)
    println(io, "  z2:    slices = ", d.z2_slices, ", indices = ", d.z2_indices)
    return print(io, "  euler: ", d.euler)
end

_wrap_pi(x::Real) = mod(Float64(x) + π, 2π) - π
_circle_dist(a::Real, b::Real) = abs(_wrap_pi(a - b))

function _check_isometric_frame(U::AbstractArray{<:Complex, 3}; atol::Real = 1.0e-6)
    for ik in axes(U, 3)
        Uk = view(U, :, :, ik)
        opnorm(Uk' * Uk - I) <= atol || throw(
            ArgumentError(
                "gauge frame `U` at kpoint $ik is not semi-unitary (‖U†U - I‖ = " *
                    "$(round(opnorm(Uk' * Uk - I); sigdigits = 3))); pass an orthonormalized frame"
            ),
        )
    end
    return nothing
end

function _unit_step_path(kn::KpointNeighbors, n, d::Int)
    ib0 = index_bvector(kn, [c == d ? 1 / n[d] : 0.0 for c in 1:3])
    ib0 !== nothing && return Int[ib0]
    target = Vec3{Int}(ntuple(c -> c == d ? 1 : 0, 3))
    steps = [Vec3{Int}(round.(Int, b .* n)) for b in bvectors(kn; fractional = true)]
    queue = [(Vec3(0, 0, 0), Int[])]
    seen = Set([Vec3(0, 0, 0)])
    for (pos, path) in queue, (ib, st) in enumerate(steps)
        next_pos = pos + st
        next_pos == target && return [path; ib]
        if length(path) < 3 && !(next_pos in seen)
            push!(seen, next_pos)
            push!(queue, (next_pos, [path; ib]))
        end
    end
    error("stencil does not generate unit mesh step along axis $d")
end

function _chain_link(U, M, kn::KpointNeighbors, ik::Int, path::Vector{Int})
    step(k, ib) = begin
        k2 = kn.kpb_k[ib, k]
        link = lowdin_orthonormalize(view(U, :, :, k)' * view(M, :, :, ib, k) * view(U, :, :, k2))
        return link, k2
    end
    O, k = step(ik, path[1])
    for s in 2:length(path)
        Os, k = step(k, path[s])
        O = O * Os
    end
    return O
end

function _step_link(U, M, kn, ik::Int, path::Vector{Int})
    length(path) == 1 && return _chain_link(U, M, kn, ik, path)
    return lowdin_orthonormalize(
        _chain_link(U, M, kn, ik, path) + _chain_link(U, M, kn, ik, reverse(path))
    )
end

function _slice_links(
        model::Model, U::AbstractArray{<:Complex, 3}, xyz_k, n, plane::Int, slice::Int
    )
    a = mod1(plane + 1, 3)
    b = mod1(plane + 2, 3)
    M, kn = model.overlaps, model.kneighbors
    pa = _unit_step_path(kn, n, a)
    pb = _unit_step_path(kn, n, b)
    ik(ia, ib) = xyz_k[ntuple(c -> c == plane ? slice : (c == a ? ia : ib), 3)...]
    Oa = [_step_link(U, M, kn, ik(ia, ib), pa) for ia in 1:n[a], ib in 1:n[b]]
    Ob = [_step_link(U, M, kn, ik(ia, ib), pb) for ia in 1:n[a], ib in 1:n[b]]
    return Oa, Ob
end

function _slice_chern_flux(Oa, Ob)
    na, nb = size(Oa)
    flux = 0.0
    Φ_max = 0.0
    for ib in 1:nb, ia in 1:na
        P = Oa[ia, ib] * Ob[mod1(ia + 1, na), ib] * Oa[ia, mod1(ib + 1, nb)]' * Ob[ia, ib]'
        flux += angle(det(P))
        Φ_max = max(Φ_max, maximum(abs, angle.(eigvals(P))))
    end
    q = flux / (2π)
    c = round(Int, q)
    return c, abs(q - c), Φ_max
end

function _mesh_kpoint_mappings(kpts::AbstractVector, n::AbstractVector; atol::Real = 1.0e-5)
    k0 = first(kpts)
    is_gamma_centered = all(d -> abs(k0[d] * n[d] - round(k0[d] * n[d])) <= atol * n[d], 1:3)
    shifted = is_gamma_centered ? kpts : [k - k0 for k in kpts]
    return kpoint_mappings(shifted, n; atol)
end

function _chern_and_flux(model::Model, U::AbstractArray{<:Complex, 3})
    n = kgrid(model)
    _, xyz_k = _mesh_kpoint_mappings(kpoints(model), n)
    max_res = 0.0
    Φ_max = 0.0
    chern = ntuple(3) do p
        a = mod1(p + 1, 3)
        b = mod1(p + 2, 3)
        (n[a] > 1 && n[b] > 1) || return Int[]
        return map(1:n[p]) do s
            c, r, Φ = _slice_chern_flux(_slice_links(model, U, xyz_k, n, p, s)...)
            max_res = max(max_res, r)
            Φ_max = max(Φ_max, Φ)
            return c
        end
    end
    return chern, max_res, Φ_max
end

"""
Fukui–Hatsugai–Suzuki integer Chern numbers `(chern, max_residual)` across
principal 2D torus slices `1:3`.
"""
function slice_chern_numbers(model::Model, U::AbstractArray{<:Complex, 3} = model.gauges)
    _check_isometric_frame(U)
    return _chern_and_flux(model, U)[1:2]
end

function _is_kramers_paired(θ::AbstractVector{Float64}, tol::Real)
    rmax = length(θ) ÷ 2
    g1 = maximum(r -> _circle_dist(θ[2r - 1], θ[2r]), 1:rmax)
    if rmax == 1
        return g1 <= tol
    end
    g2_inner = maximum(r -> _circle_dist(θ[2r], θ[2r + 1]), 1:(rmax - 1))
    g2 = max(g2_inner, _circle_dist(θ[end], θ[1]))
    return min(g1, g2) <= tol
end

function _largest_gap_center(θ::AbstractVector{Float64})
    nw = length(θ)
    gaps = [m < nw ? (θ[m + 1] - θ[m]) : (θ[1] + 2π - θ[nw]) for m in 1:nw]
    m = argmax(gaps)
    return _wrap_pi(θ[m] + 0.5001 * gaps[m])
end

function _slice_z2(model::Model, U, xyz_k, n, plane::Int, slice::Int, kramers_tol::Real)
    nw = size(U, 2)
    a = mod1(plane + 1, 3)
    b = mod1(plane + 2, 3)
    (iseven(nw) && nw >= 2 && iseven(n[a]) && n[a] >= 2 && n[b] >= 2) || return nothing
    # Require slice and ia = 1 to sit on TRIMs (2*k ∈ ℤ), otherwise the half-BZ
    # endpoints ia = 1 and ia = n[a] ÷ 2 + 1 are not time-reversal invariant.
    ik0 = xyz_k[ntuple(c -> c == plane ? slice : 1, 3)...]
    k0 = kpoints(model)[ik0]
    (abs(2 * k0[a] - round(2 * k0[a])) <= 1.0e-5 && abs(2 * k0[plane] - round(2 * k0[plane])) <= 1.0e-5) ||
        return nothing
    _, Ob = _slice_links(model, U, xyz_k, n, plane, slice)
    nhalf = n[a] ÷ 2 + 1
    θ = stack(1:nhalf) do ia
        W_loop = foldl(*, (Ob[ia, ib] for ib in 1:n[b]))
        sort!([_wrap_pi(angle(λ)) for λ in eigvals(W_loop)])
    end
    if !(_is_kramers_paired(view(θ, :, 1), kramers_tol) &&
            _is_kramers_paired(view(θ, :, nhalf), kramers_tol))
        return nothing
    end
    φ = [_largest_gap_center(view(θ, :, ia)) for ia in 1:nhalf]
    crossings = 0
    for ia in 1:(nhalf - 1)
        dφ = _wrap_pi(φ[ia + 1] - φ[ia])
        s = argmin(0:(nw - 1)) do shift
            sum(_circle_dist(θ[m, ia], θ[mod1(m + shift, nw), ia + 1]) for m in 1:nw)
        end
        for m in 1:nw
            u0 = _wrap_pi(θ[m, ia] - φ[ia])
            u1 = u0 + _wrap_pi(θ[mod1(m + s, nw), ia + 1] - θ[m, ia]) - dφ
            crossings += abs(floor(Int, u1 / (2π)) - floor(Int, u0 / (2π)))
        end
    end
    return mod(crossings, 2)
end

"""
Directed largest-gap-center Kramers Wilson-loop ``\\mathbb{Z}_2`` slice invariants
and 3D Fu–Kane ``(\\nu_0, \\nu_1, \\nu_2, \\nu_3)`` indices.
"""
function wilson_z2_invariants(
        model::Model,
        U::AbstractArray{<:Complex, 3} = model.gauges;
        kramers_tol::Real = 1.0e-2,
    )
    _check_isometric_frame(U)
    n = kgrid(model)
    _, xyz_k = _mesh_kpoint_mappings(kpoints(model), n)
    z2_slices = ntuple(3) do p
        slices = if n[p] == 1
            [1]
        elseif iseven(n[p]) && n[p] >= 2
            [1, n[p] ÷ 2 + 1]
        else
            Int[]
        end
        return Union{Nothing, Int}[_slice_z2(model, U, xyz_k, n, p, s, kramers_tol) for s in slices]
    end
    z2_indices = if all(p -> length(z2_slices[p]) == 2 && all(!isnothing, z2_slices[p]), 1:3)
        s1 = Int.(z2_slices[1])
        s2 = Int.(z2_slices[2])
        s3 = Int.(z2_slices[3])
        ν0 = mod(s3[1] + s3[2], 2)
        if mod(s1[1] + s1[2], 2) == ν0 && mod(s2[1] + s2[2], 2) == ν0
            (ν0, s1[2], s2[2], s3[2])
        else
            nothing
        end
    else
        nothing
    end
    return z2_slices, z2_indices
end

function _z2_mesh_is_complete(n, nw::Int, z2_slices)
    (iseven(nw) && nw >= 2) || return false
    has_2d_plane = false
    for p in 1:3
        a = mod1(p + 1, 3)
        b = mod1(p + 2, 3)
        (n[a] > 1 && n[b] > 1) || continue
        has_2d_plane = true
        (iseven(n[a]) && (n[p] == 1 || iseven(n[p]))) || return false
        (isempty(z2_slices[p]) || any(isnothing, z2_slices[p])) && return false
    end
    return has_2d_plane
end

function _real_so_lift_links(Oa, Ob, real_tol::Real)
    first(_slice_chern_flux(Oa, Ob)) == 0 || return :complex, nothing, nothing
    imag_err = max(
        maximum(O -> maximum(abs ∘ imag, O), Oa),
        maximum(O -> maximum(abs ∘ imag, O), Ob),
    )
    imag_err <= real_tol || return :complex, nothing, nothing
    na, nb = size(Oa)
    nw = size(Oa[1, 1], 1)
    Ra = [Matrix{Float64}(lowdin_orthonormalize(real.(Oa[ia, ib]))) for ia in 1:na, ib in 1:nb]
    Rb = [Matrix{Float64}(lowdin_orthonormalize(real.(Ob[ia, ib]))) for ia in 1:na, ib in 1:nb]
    s = ones(Float64, na, nb)
    for ia in 1:(na - 1)
        s[ia + 1, 1] = det(Ra[ia, 1]) > 0 ? s[ia, 1] : -s[ia, 1]
    end
    for ia in 1:na, ib in 1:(nb - 1)
        s[ia, ib + 1] = det(Rb[ia, ib]) > 0 ? s[ia, ib] : -s[ia, ib]
    end
    flip_diag(sv) = Diagonal([i < nw ? 1.0 : sv for i in 1:nw])
    for ib in 1:nb, ia in 1:na
        ia1 = mod1(ia + 1, na)
        ib1 = mod1(ib + 1, nb)
        Ra[ia, ib] = flip_diag(s[ia, ib]) * Ra[ia, ib] * flip_diag(s[ia1, ib])
        Rb[ia, ib] = flip_diag(s[ia, ib]) * Rb[ia, ib] * flip_diag(s[ia, ib1])
        (det(Ra[ia, ib]) > 0 && det(Rb[ia, ib]) > 0) || return :non_orientable, nothing, nothing
    end
    return :ok, Ra, Rb
end

function _clifford_gammas(nw::Int)
    m = nw ÷ 2
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -im; im 0]
    sz = ComplexF64[1 0; 0 -1]
    id2 = Matrix{ComplexF64}(I, 2, 2)
    kron_all(mats) = reduce(kron, mats)
    gammas = Matrix{ComplexF64}[]
    for j in 1:m
        pref = fill(sz, j - 1)
        suff = fill(id2, m - j)
        push!(gammas, kron_all([pref; [sx]; suff]))
        push!(gammas, kron_all([pref; [sy]; suff]))
    end
    if isodd(nw)
        push!(gammas, kron_all(fill(sz, m)))
    end
    return gammas
end

function _so_log_skew(R::Matrix{Float64})
    nw = size(R, 1)
    F = schur(R)
    T = F.T
    Z = F.Z
    X_schur = zeros(Float64, nw, nw)
    i = 1
    while i <= nw
        if i < nw && abs(T[i + 1, i]) > 1.0e-12
            θ = atan(T[i + 1, i], T[i, i])
            X_schur[i, i + 1] = -θ
            X_schur[i + 1, i] = θ
            i += 2
        else
            i += 1
        end
    end
    # Pair any leftover -1 real eigenvalues into 2×2 π-rotations
    neg_idx = [j for j in 1:nw if (j == nw || abs(T[j + 1, j]) <= 1.0e-12) && (j == 1 || abs(T[j, j - 1]) <= 1.0e-12) && T[j, j] < 0]
    for k in 1:2:(length(neg_idx) - 1)
        i1, i2 = neg_idx[k], neg_idx[k + 1]
        X_schur[i1, i2] = -π
        X_schur[i2, i1] = π
    end
    X = Z * X_schur * Z'
    return 0.5 .* (X .- X')
end

function _spin_lift(R::Matrix{Float64}, gammas::Vector{Matrix{ComplexF64}})
    nw = size(R, 1)
    X = _so_log_skew(R)
    dim = size(gammas[1], 1)
    gen = zeros(ComplexF64, dim, dim)
    for a in 1:(nw - 1), b in (a + 1):nw
        xab = X[a, b]
        iszero(xab) && continue
        gen .+= (0.5 * xab) .* (gammas[a] * gammas[b])
    end
    return exp(gen)
end

function _real_bundle_slice_status(Oa, Ob, real_tol::Real)
    tag, Ra, Rb = _real_so_lift_links(Oa, Ob, real_tol)
    tag !== :ok && return tag, nothing
    na, nb = size(Ra)
    nw = size(Ra[1, 1], 1)
    if nw == 2
        flux = sum(1:na) do ia
            sum(1:nb) do ib
                P = Ra[ia, ib] * Rb[mod1(ia + 1, na), ib] * Ra[ia, mod1(ib + 1, nb)]' * Rb[ia, ib]'
                atan(P[2, 1], P[1, 1])
            end
        end
        return :ok, abs(round(Int, flux / (2π)))
    elseif 3 <= nw <= 8
        gammas = _clifford_gammas(nw)
        Sa = [_spin_lift(Ra[ia, ib], gammas) for ia in 1:na, ib in 1:nb]
        Sb = [_spin_lift(Rb[ia, ib], gammas) for ia in 1:na, ib in 1:nb]
        sign_prod = 1
        for ib in 1:nb, ia in 1:na
            ia1 = mod1(ia + 1, na)
            ib1 = mod1(ib + 1, nb)
            P = Ra[ia, ib] * Rb[ia1, ib] * Ra[ia, ib1]' * Rb[ia, ib]'
            Sp = _spin_lift(P, gammas)
            Wp = Sa[ia, ib] * Sb[ia1, ib] * Sa[ia, ib1]' * Sb[ia, ib]'
            tr_val = real(tr(Sp' * Wp))
            tr_val < 0 && (sign_prod = -sign_prod)
        end
        return :ok, (sign_prod < 0 ? 1 : 0)
    else
        return :complex, nothing
    end
end

"""
`O(2) → SO(2)` plaquette Euler class ``|e_2| \\in \\mathbb{Z}_{\\ge 0}`` for a
2-Wannier real orientable subbundle (`C = 0`, `w_1 = 0`).
"""
function wilson_euler_number(
        model::Model,
        U::AbstractArray{<:Complex, 3} = model.gauges;
        plane::Integer = 3,
        slice::Integer = 1,
        real_tol::Real = 1.0e-4,
    )
    _check_isometric_frame(U)
    n = kgrid(model)
    a = mod1(plane + 1, 3)
    b = mod1(plane + 2, 3)
    (size(U, 2) == 2 && 1 <= plane <= 3 && 1 <= slice <= n[plane] && n[a] > 1 && n[b] > 1) ||
        return nothing
    _, xyz_k = _mesh_kpoint_mappings(kpoints(model), n)
    Oa, Ob = _slice_links(model, U, xyz_k, n, Int(plane), Int(slice))
    tag, val = _real_bundle_slice_status(Oa, Ob, real_tol)
    return tag === :ok ? val : nothing
end

function _min_proj_sval(
        ::Type{T},
        U::AbstractArray{<:Complex, 3},
        A::Union{Nothing, AbstractArray{<:Complex, 3}},
    ) where {T <: Real}
    A === nothing && return nothing
    (size(A, 1) == size(U, 1) && size(A, 3) == size(U, 3) && size(A, 2) >= size(U, 2)) ||
        throw(DimensionMismatch("projections $(size(A)) incompatible with gauge $(size(U))"))
    return T(minimum(last(svdvals(view(U, :, :, ik)' * view(A, :, :, ik))) for ik in axes(U, 3)))
end

function _obstruction_verdict(
        σ_proj, proj_tol, θ_max, Φ_max, chern, z2_slices, z2_complete,
        euler, angle_tol, flux_tol, check_z2, check_euler;
        non_orientable::Bool = false,
        stiefel_whitney_obstructed::Bool = false,
    )
    (σ_proj !== nothing && σ_proj < proj_tol) && return :incomplete_projections
    (θ_max >= angle_tol || Φ_max >= flux_tol) && return :unresolved_mesh
    any(c -> any(!iszero, c), chern) && return :chern_obstructed
    non_orientable && return :non_orientable
    # Check real-gauge Euler / Stiefel-Whitney class before Z2 so spinless real bundles
    # (whose second Stiefel-Whitney number w2 = 1 has paired real Wilson phases)
    # are never misclassified as Kramers Z2 TIs.
    check_euler && any(s -> any(x -> x isa Int && x > 0, s), euler) && return :euler_obstructed
    stiefel_whitney_obstructed && return :stiefel_whitney_obstructed
    check_z2 && any(s -> any(x -> x === 1, s), z2_slices) && return :z2_obstructed
    check_z2 && !z2_complete && return :z2_undetermined
    return :trivial
end

function _symmetric_slice_real_status(
        model::Model, U_fbz, sc::SymmetryConstraint, plane::Int, slice::Int, real_tol::Real
    )
    n = kgrid(model)
    a = mod1(plane + 1, 3)
    b = mod1(plane + 2, 3)
    _, xyz_k = _mesh_kpoint_mappings(kpoints(model), n)
    iks = vec(
        [xyz_k[ntuple(c -> c == plane ? slice : (c == a ? ia : ib), 3)...] for ia in 1:n[a], ib in 1:n[b]]
    )
    bloch = sc.bloch_symmetry
    G = symmetry_operations(bloch)
    ig2jh = _littlegroup_positions(bloch)
    (; kpoints_fbz, fbz2ibz) = sc.kpoint_stars
    for (ig, op) in enumerate(G)
        (op.time_reversal && -op.Wk[:, a] == (1:3 .== a) && -op.Wk[:, b] == (1:3 .== b)) || continue
        isequivalent(rotate_kpoint(kpoints_fbz[iks[1]], op), kpoints_fbz[iks[1]]) || continue
        U_rot = copy(U_fbz)
        ok = true
        for ikf in iks
            iki, ig0 = fbz2ibz[ikf]
            Uk = view(U_fbz, :, :, ikf)
            Sk = Uk' * _conjugated_littlegroup_rep(bloch, ig2jh, ig0, ig, ig0, iki) * conj(Uk)
            if !(opnorm(Sk * conj(Sk) - I) <= 1.0e-2 && opnorm(Sk - transpose(Sk)) <= 1.0e-2)
                ok = false
                break
            end
            S_sym = Matrix(lowdin_orthonormalize((Sk + transpose(Sk)) / 2))
            U_rot[:, :, ikf] = Uk * _takagi_unitary(S_sym)
        end
        if ok
            Oa, Ob = _slice_links(model, U_rot, xyz_k, n, plane, slice)
            # For shifted-origin / nonsymmorphic PT = {W_g | v_g} Θ, Autonne-Takagi links satisfy
            # conj(M̃(k, b)) = exp(+2πi b_frac · v_g) M̃(k, b), so multiplying by exp(+πi b_frac · v_g)
            # restores strict O(N_w) reality without altering any closed plaquette holonomy.
            phase_a = cispi(op.v[a] / n[a])
            phase_b = cispi(op.v[b] / n[b])
            Oa_real = [phase_a .* O for O in Oa]
            Ob_real = [phase_b .* O for O in Ob]
            tag, val = _real_bundle_slice_status(Oa_real, Ob_real, real_tol)
            tag !== :complex && return tag, val
        end
    end
    return :complex, nothing
end

_symmetric_slice_euler(model::Model, U_fbz, sc::SymmetryConstraint, plane::Int, slice::Int, real_tol::Real) = begin
    tag, val = _symmetric_slice_real_status(model, U_fbz, sc, plane, slice, real_tol)
    tag === :ok ? val : nothing
end

"""
    diagnose_obstruction(model::Model, U = model.gauges;
                         angle_tol = 0.45π, flux_tol = 0.85π, kramers_tol = 1e-2,
                         real_tol = 1e-4, check_z2 = false, check_euler = (n_wann == 2),
                         projections = nothing, proj_tol = 0.15, warn_odd_z2 = true)
    diagnose_obstruction(sm::SymmetricModel, U_ibz = _initial_U_ibz(sm);
                         check_z2 = has_spinor_trs(sm), kwargs...)

Pre-flight mesh-resolution and topological obstruction diagnosis for a
[`Model`](@ref) or [`SymmetricModel`](@ref).

Priority verdict order: `:infeasible_symmetry` → `:incomplete_projections` →
`:unresolved_mesh` → `:chern_obstructed` → `:non_orientable` → `:euler_obstructed` →
`:stiefel_whitney_obstructed` → `:z2_obstructed` → `:z2_undetermined` → `:trivial`.

On an unconstrained [`Model`](@ref), `check_z2` defaults to `false`: a
``\\mathbb{Z}_2`` topological insulator has vanishing Chern numbers and admits
exponentially localized Wannier functions once time-reversal symmetry is allowed
to break (`Model` also carries no spinor/Kramers metadata). Pass `check_z2 = true`
to evaluate Kramers Wilson-loop ``\\mathbb{Z}_2`` invariants explicitly; if odd
k-grid axes omit the ``k_a = 1/2`` TRIM slices or Kramers pairing is broken while all
other invariants vanish, `status` is returned as `:z2_undetermined` (`z2_complete = false`).
"""
function diagnose_obstruction(
        model::Model{T},
        U::AbstractArray{<:Complex, 3} = model.gauges;
        angle_tol::Real = 0.45 * π,
        flux_tol::Real = 0.85 * π,
        kramers_tol::Real = 1.0e-2,
        real_tol::Real = 1.0e-4,
        check_z2::Bool = false,
        check_euler::Bool = (size(U, 2) == 2),
        projections::Union{Nothing, AbstractArray{<:Complex, 3}} = nothing,
        proj_tol::Real = 0.15,
        warn_odd_z2::Bool = true,
    ) where {T <: Real}
    Uc = eltype(U) === Complex{T} ? U : Complex{T}.(U)
    _check_isometric_frame(Uc)
    σ_proj = _min_proj_sval(T, Uc, projections)
    n = kgrid(model)
    nw = size(Uc, 2)
    kn = model.kneighbors
    _, xyz_k = _mesh_kpoint_mappings(kpoints(model), n)
    chern, chern_res, Φ_fb = _chern_and_flux(model, Uc)
    θ_max = T(maximum(subspace_angles(model, Uc)))
    has_direct_steps = all(1:3) do d
        n[d] <= 1 || index_bvector(kn, [c == d ? 1 / n[d] : 0.0 for c in 1:3]) !== nothing
    end
    k0 = first(kpoints(model))
    is_gamma_centered = all(d -> abs(k0[d] * n[d] - round(k0[d] * n[d])) <= 1.0e-5 * n[d], 1:3)
    Φ_max = (has_direct_steps && is_gamma_centered) ? T(maximum(plaquette_flux(model, Uc))) : T(Φ_fb)
    z2_slices, z2_indices = check_z2 ? wilson_z2_invariants(model, Uc; kramers_tol) :
        (ntuple(_ -> Union{Nothing, Int}[], 3), nothing)
    z2_complete = !check_z2 || _z2_mesh_is_complete(n, nw, z2_slices)
    non_orientable = false
    stiefel_whitney_obstructed = false
    euler = ntuple(3) do p
        a = mod1(p + 1, 3)
        b = mod1(p + 2, 3)
        if n[a] > 1 && n[b] > 1 && ((check_euler && nw == 2) || (3 <= nw <= 8))
            vals = Union{Nothing, Int}[]
            for s in 1:n[p]
                Oa, Ob = _slice_links(model, Uc, xyz_k, n, p, s)
                tag, val = _real_bundle_slice_status(Oa, Ob, real_tol)
                tag === :non_orientable && (non_orientable = true)
                if nw == 2
                    push!(vals, tag === :ok ? val : nothing)
                else
                    tag === :ok && val === 1 && (stiefel_whitney_obstructed = true)
                end
            end
            nw == 2 ? vals : Union{Nothing, Int}[]
        else
            Union{Nothing, Int}[]
        end
    end
    status = _obstruction_verdict(
        σ_proj, proj_tol, θ_max, Φ_max, chern, z2_slices, z2_complete,
        euler, angle_tol, flux_tol, check_z2, check_euler;
        non_orientable, stiefel_whitney_obstructed,
    )
    if status === :z2_undetermined && warn_odd_z2
        odd_axes = [d for d in 1:3 if n[d] > 1 && isodd(n[d])]
        @warn "diagnose_obstruction: Z2 invariants could not be certified on kgrid = $n " *
            "(odd axes $odd_axes omit TRIM k = 1/2 slices, or Kramers pairing is broken in U). " *
            "Use an even k-mesh to certify Z2 triviality, or pass `check_z2 = false`." maxlog = 3
    end
    return ObstructionDiagnosis{T}(
        status,
        status in (:z2_obstructed, :euler_obstructed, :non_orientable, :stiefel_whitney_obstructed),
        cos(θ_max),
        θ_max,
        Φ_max,
        chern,
        T(chern_res),
        z2_slices,
        z2_indices,
        z2_complete,
        euler,
        σ_proj,
    )
end

function diagnose_obstruction(
        sm::SymmetricModel{T},
        U_ibz::AbstractArray{<:Complex, 3} = _initial_U_ibz(sm);
        angle_tol::Real = 0.45 * π,
        flux_tol::Real = 0.85 * π,
        kramers_tol::Real = 1.0e-2,
        real_tol::Real = 1.0e-4,
        check_z2::Bool = any(op -> op.time_reversal, sm.constraint.wannier_symmetry.symops) &&
            isspinor(sm.constraint.wannier_symmetry),
        check_euler::Bool = (n_wannier(sm) == 2),
        projections::Union{Nothing, AbstractArray{<:Complex, 3}} = nothing,
        proj_tol::Real = 0.15,
        warn_odd_z2::Bool = true,
    ) where {T <: Real}
    feasible = isfeasible(wannier_feasibility(sm))
    sc = sm.constraint
    model_fbz = Model(sm)
    U_ibz_n = feasible ? lowdin_orthonormalize(U_ibz) : U_ibz
    U_fbz = reconstruct_gauges(U_ibz_n, sc)
    full_rank_fbz = all(ik -> last(svdvals(view(U_fbz, :, :, ik))) > 1.0e-12, axes(U_fbz, 3))
    if !feasible && !full_rank_fbz && size(U_fbz, 1) > size(U_fbz, 2)
        return ObstructionDiagnosis{T}(
            :infeasible_symmetry,
            false,
            zero(T),
            T(NaN),
            T(NaN),
            (Int[], Int[], Int[]),
            zero(T),
            (Union{Nothing, Int}[], Union{Nothing, Int}[], Union{Nothing, Int}[]),
            nothing,
            !check_z2,
            (Union{Nothing, Int}[], Union{Nothing, Int}[], Union{Nothing, Int}[]),
            nothing,
        )
    end
    U_fbz_diag = feasible ? U_fbz : lowdin_orthonormalize(U_fbz)
    σ_proj = if projections === nothing
        nothing
    elseif size(projections, 3) == size(U_ibz_n, 3)
        _min_proj_sval(T, U_ibz_n, projections)
    else
        _min_proj_sval(T, U_fbz_diag, projections)
    end
    d = diagnose_obstruction(
        model_fbz, U_fbz_diag;
        angle_tol, flux_tol, kramers_tol, real_tol, check_z2, check_euler, warn_odd_z2 = false,
    )
    euler = d.euler
    non_orientable = d.status === :non_orientable
    stiefel_whitney_obstructed = d.status === :stiefel_whitney_obstructed
    nw = n_wannier(sm)
    if (check_euler && nw == 2) || (3 <= nw <= 8)
        n = kgrid(sm)
        for p in 1:3
            a = mod1(p + 1, 3)
            b = mod1(p + 2, 3)
            (n[a] > 1 && n[b] > 1) || continue
            for s in 1:n[p]
                d.chern[p][s] == 0 || continue
                if nw == 2 && euler[p][s] === nothing
                    tag, val = _symmetric_slice_real_status(model_fbz, U_fbz_diag, sc, p, s, real_tol)
                    if tag === :non_orientable
                        non_orientable = true
                    elseif tag === :ok
                        euler[p][s] = val
                    end
                elseif 3 <= nw <= 8 && !non_orientable && !stiefel_whitney_obstructed
                    tag, val = _symmetric_slice_real_status(model_fbz, U_fbz_diag, sc, p, s, real_tol)
                    tag === :non_orientable && (non_orientable = true)
                    tag === :ok && val === 1 && (stiefel_whitney_obstructed = true)
                end
            end
        end
    end
    status = if !feasible
        :infeasible_symmetry
    else
        _obstruction_verdict(
            σ_proj, proj_tol, d.max_subspace_angle, d.max_plaquette_flux,
            d.chern, d.z2_slices, d.z2_complete, euler, angle_tol, flux_tol,
            check_z2, check_euler;
            non_orientable, stiefel_whitney_obstructed,
        )
    end
    if status === :z2_undetermined && warn_odd_z2
        n = kgrid(sm)
        odd_axes = [d_ax for d_ax in 1:3 if n[d_ax] > 1 && isodd(n[d_ax])]
        @warn "diagnose_obstruction: Z2 invariants could not be certified on SymmetricModel " *
            "with kgrid = $n (odd axes $odd_axes omit TRIM k = 1/2 slices, or Kramers pairing is broken). " *
            "Use an even k-mesh to certify Z2 triviality." maxlog = 3
    end
    return ObstructionDiagnosis{T}(
        status,
        status in (:z2_obstructed, :euler_obstructed, :non_orientable, :stiefel_whitney_obstructed),
        d.min_singular_value,
        d.max_subspace_angle,
        d.max_plaquette_flux,
        d.chern,
        d.max_chern_residual,
        d.z2_slices,
        d.z2_indices,
        d.z2_complete,
        euler,
        σ_proj,
    )
end
