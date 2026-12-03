export CoarseBundle, coarse_bundle_tensors

"""
Covariant coarse-grid Bloch bundle `(H, A, DH, M)` and symmetric Fermi–Dirac
frozen-window filtered `(F, H_tilde, DH_tilde, M_tilde)` returned by
[`coarse_bundle_tensors`](@ref).

# Fields
$(FIELDS)
"""
struct CoarseBundle{T <: Real}
    """uniform coarse k-point grid `(n1, n2, n3)`"""
    kgrid::NTuple{3, Int}
    """fractional k-point coordinates on the uniform mesh"""
    kpoints::Vector{Vec3{Float64}}
    """fractional nearest-neighbor steps `(±1/n1, ±1/n2, ±1/n3)`"""
    bvectors_frac::Vector{Vec3{Float64}}
    """Cartesian nearest-neighbor b-vectors (Å⁻¹)"""
    bvectors_cart::Vector{Vec3{T}}
    """neighbor index map `kpb_k[ib, ik]`"""
    kpb_k::Matrix{Int}
    """partner b-vector index `-b` for `ib in 1:6`"""
    minus_b::SVector{6, Int}
    """Wannier-gauge Hamiltonian `H(k)` (`n_wann × n_wann × n_k`)"""
    H::Array{Complex{T}, 3}
    """Wannier-gauge Berry connection `A_α(k)` (`n_wann × n_wann × 3 × n_k`)"""
    A::Array{Complex{T}, 4}
    """gauge-covariant derivative `D_α H(k) = ∂_α H + i[H, A_α]`"""
    DH::Array{Complex{T}, 4}
    """unitary parallel-transport links `M_{k,b} = exp(-i b · (A_k + A_{k+b})/2)`"""
    M::Array{Complex{T}, 4}
    """smooth Fermi–Dirac subspace filter `F(k)`"""
    F::Array{Complex{T}, 3}
    """filtered shifted Hamiltonian `F(k) (H(k) - E_shift I) F(k)`"""
    H_tilde::Array{Complex{T}, 3}
    """filtered covariant derivative `F(k) DH_α(k) F(k)`"""
    DH_tilde::Array{Complex{T}, 4}
    """filtered parallel-transport links `F(k) M_{k,b} F(k+b)`"""
    M_tilde::Array{Complex{T}, 4}
    """frozen-window cutoff energy (eV), or `nothing` when unfiltered"""
    frozen_max::Union{Nothing, T}
    """Fermi–Dirac filter width (eV)"""
    frozen_width::T
    """spectral origin shift `E_shift` applied inside `H_tilde` (eV)"""
    energy_shift::T
end

@inline function _f_win(x)
    u = exp(-abs(x))
    num = x > zero(x) ? exp(-x / 2) : one(x)
    return num / sqrt(one(x) + u)
end

@inline function _df_win(x)
    u = exp(-abs(x))
    num = x > zero(x) ? exp(-x / 2) : u
    return -num / (2 * (one(x) + u) * sqrt(one(x) + u))
end

"""
    coarse_bundle_tensors(tb::TightBindingModel; kgrid = (4, 4, 4),
                          frozen_max = nothing, frozen_width = 0.25,
                          energy_shift_offset = 2.0, require_position = false,
                          warn_missing_position = false)

Evaluate covariant coarse-grid Wannier bundle tensors `(H, A, DH, M)` and optional
Fermi–Dirac filtered tensors `(F, H_tilde, DH_tilde, M_tilde)`.

For exact global ``U(N_w)`` gauge covariance, build `tb` with off-diagonal position
matrix elements (`operators = (; position = BerryConnection())`). When neither
`:position` nor `:berry_connection` is stored in `tb.operators`, `A` falls back to
the diagonal tight-binding centers `tb.centers` unless `require_position = true`.
"""
function coarse_bundle_tensors(
        tb::TightBindingModel;
        kgrid = (4, 4, 4),
        frozen_max::Union{Nothing, Real} = nothing,
        frozen_width::Real = 0.25,
        energy_shift_offset::Real = 2.0,
        require_position::Bool = false,
        warn_missing_position::Bool = false,
    )
    (length(kgrid) == 3 && all(>(0), kgrid)) ||
        throw(ArgumentError("kgrid must have 3 positive integers, got $kgrid"))
    haskey(tb.operators, :hamiltonian) ||
        throw(ArgumentError("tb requires a :hamiltonian operator"))
    frozen_max === nothing || _primal_real(frozen_width) > 0 ||
        throw(ArgumentError("frozen_width must be positive"))

    hop_op = tb.operators.hamiltonian
    pos_op = get(tb.operators, :position, get(tb.operators, :berry_connection, nothing))
    if pos_op === nothing
        require_position && throw(
            ArgumentError(
                "coarse_bundle_tensors with `require_position = true` requires `:position` " *
                    "or `:berry_connection` in `tb.operators` (e.g. `operators = (; position = BerryConnection())`)"
            ),
        )
        warn_missing_position && @warn(
            "tb.operators has no `:position` or `:berry_connection`; falling back to diagonal " *
                "`tb.centers`, which drops off-diagonal Berry connections and breaks general U(N_w) covariance.",
            maxlog = 1,
        )
    end

    kg = (Int(kgrid[1]), Int(kgrid[2]), Int(kgrid[3]))
    TA = pos_op === nothing ? eltype(tb.crystal.lattice) : real(eltype(pos_op.coefficients))
    TF = frozen_max === nothing ? Bool :
        promote_type(typeof(frozen_max), typeof(frozen_width), typeof(energy_shift_offset))
    T = float(
        promote_type(
            eltype(tb.crystal.lattice),
            eltype(eltype(tb.centers)),
            real(eltype(hop_op.coefficients)),
            TA,
            TF,
        )
    )
    CT = Complex{T}
    nw = n_wannier(tb)
    nR = n_Rvectors(tb)

    kpts = uniform_kpoints(Vec3(kg))
    nk = length(kpts)
    k_xyz, xyz_k = kpoint_mappings(kpts, collect(kg))
    steps = (
        Vec3(1, 0, 0), Vec3(-1, 0, 0),
        Vec3(0, 1, 0), Vec3(0, -1, 0),
        Vec3(0, 0, 1), Vec3(0, 0, -1),
    )
    bvectors_frac = [Vec3{Float64}(s ./ Vec3(kg)) for s in steps]
    recip = reciprocal_lattice(Mat3{T}(tb.crystal.lattice))
    bvectors_cart = [Vec3{T}(recip * b) for b in bvectors_frac]
    kpb_k = [xyz_k[mod1.(k_xyz[ik] .+ steps[ib], Vec3(kg))...] for ib in 1:6, ik in 1:nk]
    phase = [cis(2π * dot(k, R)) for R in tb.Rspace.vectors, k in kpts]

    H_mat = reshape(hop_op.coefficients, nw * nw, nR)
    H_raw = reshape(Array{CT}(H_mat * phase), nw, nw, nk)
    H = stack(_herm(view(H_raw, :, :, ik)) for ik in 1:nk)

    A = if pos_op !== nothing
        A_raw = reshape(Array{CT}(reshape(pos_op.coefficients, nw * nw * 3, nR) * phase), nw, nw, 3, nk)
        [
            begin
                z = (A_raw[i, j, α, ik] + conj(A_raw[j, i, α, ik])) / 2
                z
            end for i in 1:nw, j in 1:nw, α in 1:3, ik in 1:nk
        ]
    else
        [
            i == j ? CT((tb.crystal.lattice * tb.centers[i])[α]) : zero(CT)
                for i in 1:nw, j in 1:nw, α in 1:3, _ in 1:nk
        ]
    end

    DH_cols = map(1:3) do α
        d_phase = [im * tb.Rspace.vectors_cart[iR][α] * phase[iR, ik] for iR in 1:nR, ik in 1:nk]
        dHα = reshape(H_mat * d_phase, nw, nw, nk)
        stack(1:nk) do ik
            Hk = view(H, :, :, ik)
            Ak = view(A, :, :, α, ik)
            _herm(view(dHα, :, :, ik) .+ im .* (Hk * Ak .- Ak * Hk))
        end
    end
    DH = Array{CT}(undef, nw, nw, 3, nk)
    for α in 1:3, ik in 1:nk
        DH[:, :, α, ik] .= view(DH_cols[α], :, :, ik)
    end

    M = Array{CT}(undef, nw, nw, 6, nk)
    for ik in 1:nk, ib in 1:6
        ikpb = kpb_k[ib, ik]
        bA = sum(
            bvectors_cart[ib][α] .* ((view(A, :, :, α, ik) .+ view(A, :, :, α, ikpb)) ./ 2)
                for α in 1:3
        )
        M[:, :, ib, ik] .= _hermitian_func(x -> cis(-x), x -> -im * cis(-x), bA)
    end

    minus_b = SVector(2, 1, 4, 3, 6, 5)
    if frozen_max === nothing
        F_id = stack(Matrix{CT}(I, nw, nw) for _ in 1:nk)
        return CoarseBundle{T}(
            kg, kpts, bvectors_frac, bvectors_cart, kpb_k, minus_b,
            H, A, DH, M, F_id, copy(H), copy(DH), copy(M),
            nothing, T(frozen_width), zero(T),
        )
    end

    ef = T(frozen_max)
    tw = T(frozen_width)
    eshift = ef + T(energy_shift_offset)
    F = Array{CT}(undef, nw, nw, nk)
    H_tilde = Array{CT}(undef, nw, nw, nk)
    DH_tilde = Array{CT}(undef, nw, nw, 3, nk)
    M_tilde = Array{CT}(undef, nw, nw, 6, nk)
    for ik in 1:nk
        Hk = view(H, :, :, ik)
        Fk = _herm(_hermitian_func(_f_win, _df_win, (Hk - ef * I) ./ tw))
        F[:, :, ik] .= Fk
        H_tilde[:, :, ik] .= _herm(Fk * (Hk - eshift * I) * Fk)
        for α in 1:3
            DH_tilde[:, :, α, ik] .= _herm(Fk * view(DH, :, :, α, ik) * Fk)
        end
    end
    for ik in 1:nk, ib in 1:6
        M_tilde[:, :, ib, ik] .= view(F, :, :, ik) * view(M, :, :, ib, ik) * view(F, :, :, kpb_k[ib, ik])
    end
    return CoarseBundle{T}(
        kg, kpts, bvectors_frac, bvectors_cart, kpb_k, minus_b,
        H, A, DH, M, F, H_tilde, DH_tilde, M_tilde, ef, tw, eshift,
    )
end
