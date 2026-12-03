module WannierDFTKExt

using LinearAlgebra
using ForwardDiff
using DFTK
using Wannier
import Wannier: Mat3, Vec3, Crystal, KSpaceStencil, KpointNeighbors, Model,
    TightBindingModel, BlochOperator, BerryConnection, Scalar, Even,
    MarzariVanderbilt, Objective, RSpaceScheme, MinimumDistance, WignerSeitz,
    uniform_kpoints, kspace_stencil, reciprocal_lattice, bvectors,
    lowdin_orthonormalize, localize, center, real_lattice, n_wannier, imaglog

const BOHR_TO_ANG = Wannier.Bohr
const HA_TO_EV = 27.211386245988

_primal_val(x::Real) = ForwardDiff.value(x)
_primal_val(v::AbstractArray) = map(_primal_val, v)

"""
Convert a lattice matrix `L` (in Bohr) to a `DFTK.Mat3` safe for `DFTK.model_DFT` /
`DFTK.model_LDA` under `ForwardDiff.Dual` perturbations, without pirating internal
`DFTK` methods.

In `DFTK` 0.6, `compute_unit_cell_volume` slices `lattice[1:n_dim, 1:n_dim]` into a dense
`Matrix{Dual}`, where `LinearAlgebra.det` / `inv` dispatch to `UpperTriangular` or
`LowerTriangular` whenever primal off-diagonal entries are `0.0` (`iszero(Dual(0.0, d))` is
`true`), silently dropping shear partials on upper-triangular or hexagonal cells. Seeding
`floatmin(V)` (`~2.2e-308`, bit-neutral in IEEE-754 arithmetic) on structural zeros that
carry nonzero `Dual` partials keeps `iszero` false while leaving true zero columns (`1D`/`2D`)
and all primal values unchanged.
"""
Wannier.dftk_lattice(lattice::AbstractMatrix) = DFTK.Mat3(lattice)

function Wannier.dftk_lattice(
        lattice::AbstractMatrix{D}
    ) where {Tag, V <: AbstractFloat, N, D <: ForwardDiff.Dual{Tag, V, N}}
    return DFTK.Mat3{D}(
        ntuple(9) do k
            x = lattice[k]
            if iszero(ForwardDiff.value(x)) && !iszero(ForwardDiff.partials(x))
                ForwardDiff.Dual{Tag, V, N}(floatmin(V), ForwardDiff.partials(x))
            else
                x
            end
        end,
    )
end

"""
    compute_overlaps_dftk(basis::PlaneWaveBasis, ψ, kneighbors::KpointNeighbors{T}, bands::AbstractUnitRange)

Compute the neighbor overlap matrices ``M_{mn}^{(\\mathbf{k},\\mathbf{b})} = \\langle u_{m\\mathbf{k}} | u_{n,\\mathbf{k}+\\mathbf{b}} \\rangle``
directly in reciprocal space from `DFTK` plane-wave coefficients `ψ`, preserving any
`ForwardDiff.Dual` partials from DFTK's Sternheimer AD-DFPT solver.
"""
function compute_overlaps_dftk(
        basis::DFTK.PlaneWaveBasis,
        ψ::AbstractVector,
        kneighbors::KpointNeighbors{T},
        bands::AbstractUnitRange,
    ) where {T <: Real}
    CT = promote_type(Complex{T}, eltype(first(ψ)))
    RT = real(CT)
    nk = length(basis.kpoints)
    nbvecs = size(kneighbors.kpb_k, 1)
    nbands = length(bands)
    M = zeros(CT, nbands, nbands, nbvecs, nk)

    G_dicts = Vector{Dict{Vec3{Int}, Int}}(undef, nk)
    for ik in 1:nk
        G_vecs = DFTK.G_vectors(basis, basis.kpoints[ik])
        d = Dict{Vec3{Int}, Int}()
        sizehint!(d, length(G_vecs))
        for (ig, G) in enumerate(G_vecs)
            d[Vec3{Int}(G[1], G[2], G[3])] = ig
        end
        G_dicts[ik] = d
    end

    for ik in 1:nk
        G_k = DFTK.G_vectors(basis, basis.kpoints[ik])
        ψ_k = view(ψ[ik], :, bands)
        for ib in 1:nbvecs
            ikpb = kneighbors.kpb_k[ib, ik]
            G_shift = kneighbors.kpb_G[ib, ik]
            shift_sv = Vec3{Int}(G_shift[1], G_shift[2], G_shift[3])
            dict_kpb = G_dicts[ikpb]
            ψ_kpb = view(ψ[ikpb], :, bands)

            idx_k = Int[]
            idx_kpb = Int[]
            for (ig, G) in enumerate(G_k)
                G_target = Vec3{Int}(G[1] + shift_sv[1], G[2] + shift_sv[2], G[3] + shift_sv[3])
                ig_kpb = get(dict_kpb, G_target, 0)
                if ig_kpb != 0
                    push!(idx_k, ig)
                    push!(idx_kpb, ig_kpb)
                end
            end
            M[:, :, ib, ik] .= view(ψ_k, idx_k, :)' * view(ψ_kpb, idx_kpb, :)
        end
    end
    return M, RT
end

@inline function _gaussian_harmonic_factor(orb::Symbol, ux, uy, uz)
    orb === :s && return one(ux) + 0im
    orb === :px && return -im * sqrt(2) * ux
    orb === :py && return -im * sqrt(2) * uy
    orb === :pz && return -im * sqrt(2) * uz
    orb === :dxy && return (-2 * ux * uy) + 0im
    orb === :dxz && return (-2 * ux * uz) + 0im
    orb === :dyz && return (-2 * uy * uz) + 0im
    orb === :dx2_y2 && return (-(ux^2 - uy^2)) + 0im
    orb === :dz2 && return (-(2 * uz^2 - ux^2 - uy^2) / sqrt(3)) + 0im
    throw(
        ArgumentError(
            "unsupported trial orbital symbol :$orb; expected one of " *
                "(:s, :px, :py, :pz, :dz2, :dxz, :dyz, :dx2_y2, :dxy)"
        ),
    )
end

_parse_trial_spec(pos::AbstractVector) = (Vec3(pos[1], pos[2], pos[3]), :s)
_parse_trial_spec(spec::Tuple{<:AbstractVector, Symbol}) = (Vec3(spec[1][1], spec[1][2], spec[1][3]), spec[2])

"""
    compute_gaussian_projections_dftk(basis::PlaneWaveBasis, ψ, trials::AbstractVector, bands::AbstractUnitRange; σ_bohr = 1.5)

Compute continuum ``L^2(\\mathbb{R}^3)``-normalized Gaussian real-spherical-harmonic trial
orbital projections ``A_{mn}(\\mathbf{k}) = \\langle \\psi_{m\\mathbf{k}} | g_n \\rangle`` in
reciprocal space.

Each element of `trials` may be either a fractional position `τ` (defaulting to `:s`) or a
`(τ, orbital)` tuple with `orbital ∈ (:s, :px, :py, :pz, :dz2, :dxz, :dyz, :dx2_y2, :dxy)`.
Includes the exact unit-cell volume factor ``(4\\pi\\sigma^2)^{3/4} / \\sqrt{\\Omega_{\\mathrm{cell}}}``
so relative ``s, p, d`` weights and strain derivatives are independent of plane-wave cutoff.
"""
function compute_gaussian_projections_dftk(
        basis::DFTK.PlaneWaveBasis,
        ψ::AbstractVector,
        trials::AbstractVector,
        bands::AbstractUnitRange;
        σ_bohr::Real = 1.5,
    )
    nk = length(basis.kpoints)
    nbands = length(bands)
    nwann = length(trials)
    parsed = map(_parse_trial_spec, trials)
    CT_trials = isempty(parsed) ? ComplexF64 :
        mapreduce(p -> Complex{eltype(p[1])}, promote_type, parsed)
    CT = promote_type(
        eltype(first(ψ)),
        Complex{eltype(basis.model.lattice)},
        Complex{typeof(σ_bohr)},
        CT_trials,
    )
    A = zeros(CT, nbands, nwann, nk)
    # keep the lattice as a static 3×3 matrix: `inv` and `det` of a dense `Matrix` of
    # ForwardDiff 0.10 duals take the triangular/diagonal shortcuts of LinearAlgebra when
    # the primal lattice has that structure and then drop the partials of the structural
    # zeros (a sheared cubic, hexagonal or QR-oriented cell)
    lat_bohr = Mat3(basis.model.lattice)
    cell_vol = abs(det(lat_bohr))
    norm_prefactor = (4 * π * σ_bohr^2)^0.75 / sqrt(cell_vol)
    recip_bohr = 2π * inv(lat_bohr)'

    for ik in 1:nk
        kpt = basis.kpoints[ik]
        k_frac = kpt.coordinate
        G_k = DFTK.G_vectors(basis, kpt)
        n_gk = length(G_k)
        G_trial = Matrix{CT}(undef, n_gk, nwann)
        for n in 1:nwann
            τ, orb = parsed[n]
            for (ig, G) in enumerate(G_k)
                q_frac = k_frac .+ G
                q_cart = recip_bohr * q_frac
                ux = σ_bohr * q_cart[1]
                uy = σ_bohr * q_cart[2]
                uz = σ_bohr * q_cart[3]
                u2 = ux^2 + uy^2 + uz^2
                phase = cis(-2π * dot(q_frac, τ))
                harm = _gaussian_harmonic_factor(orb, ux, uy, uz)
                G_trial[ig, n] = norm_prefactor * phase * harm * exp(-0.5 * u2)
            end
        end
        ψ_k = view(ψ[ik], :, bands)
        A[:, :, ik] .= ψ_k' * G_trial
    end
    return A
end

function _dftk_hamiltonian(scfres::NamedTuple)
    basis = scfres.basis
    if eltype(basis.model.lattice) <: ForwardDiff.Dual &&
            any(x -> !iszero(ForwardDiff.partials(x)), basis.model.lattice)
        # In DFTK 0.6 (`forwarddiff_rules.jl`), `scfres.ρ` omits the unit-cell volume
        # Jacobian `-(δΩ/Ω) ρ` when packing `δresults.δρ`, leaving `scfres.ham` inconsistent
        # with `scfres.eigenvalues` under lattice strain. Recomputing `ρ` via `compute_density`
        # restores `diag(ψ† H ψ) == scfres.eigenvalues` to machine precision without piracy.
        ρ_consistent = DFTK.compute_density(basis, scfres.ψ, scfres.occupation)
        return DFTK.energy_hamiltonian(
            basis,
            scfres.ψ,
            scfres.occupation;
            ρ = ρ_consistent,
            scfres.eigenvalues,
            scfres.εF,
        ).ham
    end
    return scfres.ham
end

"""
    _dftk_subspace_hamiltonian_ha(scfres::NamedTuple, ψ::AbstractVector, bands::AbstractUnitRange)

Evaluate the smooth ``n_{\\mathrm{bands}} \\times n_{\\mathrm{bands}} \\times n_k`` Kohn–Sham subspace
Hamiltonian ``H_{\\mathrm{sub}}(\\mathbf{k}) = \\psi_{\\mathbf{k}}^\\dagger \\hat{H}_{\\mathrm{KS}}(\\mathbf{k}) \\psi_{\\mathbf{k}}``
(in Hartree) in the frame `ψ`.
"""
function _dftk_subspace_hamiltonian_ha(
        scfres::NamedTuple,
        ψ::AbstractVector,
        bands::AbstractUnitRange,
    )
    nk = length(scfres.basis.kpoints)
    nbands = length(bands)
    CT = eltype(first(ψ))
    ham = _dftk_hamiltonian(scfres)
    H_sub = Array{CT, 3}(undef, nbands, nbands, nk)
    for ik in 1:nk
        ψ_k = view(ψ[ik], :, bands)
        Hk = Matrix{CT}(ψ_k' * (ham.blocks[ik] * ψ_k))
        H_sub[:, :, ik] .= 0.5 .* (Hk .+ Hk')
    end
    return H_sub
end

function _canonicalize_dftk_subspace(scfres::NamedTuple, bands::AbstractUnitRange)
    nk = length(scfres.basis.kpoints)
    nbands = length(bands)
    CT = eltype(first(scfres.ψ))
    RT = real(CT)
    H_sub = _dftk_subspace_hamiltonian_ha(scfres, scfres.ψ, bands)
    ψ_eig = Vector{Matrix{CT}}(undef, nk)
    eigvals_ha = Matrix{RT}(undef, nbands, nk)
    for ik in 1:nk
        ψ_k = view(scfres.ψ[ik], :, bands)
        F_k = Wannier._hermitian_eigen(Hermitian(Matrix(view(H_sub, :, :, ik))))
        ψ_eig[ik] = ψ_k * F_k.vectors
        eigvals_ha[:, ik] .= F_k.values
    end
    return ψ_eig, eigvals_ha
end

_is_multidirectional_dual(::Type{<:ForwardDiff.Dual{T, V, N}}) where {T, V, N} = N > 1
_is_multidirectional_dual(::Type) = false

_poison_partials(x::ForwardDiff.Dual{T, V, N}) where {T, V, N} =
    ForwardDiff.Dual{T}(ForwardDiff.value(x), ForwardDiff.Partials(ntuple(_ -> V(NaN), N)))
_poison_partials(x::Real) = x

_kgrid_size(basis) = (
    kg = hasproperty(basis.kgrid, :kgrid_size) ? basis.kgrid.kgrid_size : basis.kgrid;
    Vec3{Int}(kg[1], kg[2], kg[3])
)

"The leading bands that are fully occupied at every k-point."
function _occupied_bands(scfres::NamedTuple)
    filled = DFTK.filled_occupation(scfres.basis.model)
    n_occ = minimum(scfres.occupation) do occ_k
        n = findfirst(o -> abs(_primal_val(o) - filled) > 1.0e-8 * filled, occ_k)
        isnothing(n) ? length(occ_k) : n - 1
    end
    n_occ > 0 || throw(ArgumentError("no band of this scfres is fully occupied at every k-point"))
    return 1:n_occ
end

"""
Refuse the DFTK results this bridge cannot represent, instead of returning a model with
meaningless overlaps or (for `ForwardDiff.Dual` results) silently wrong derivatives.
"""
function _check_scfres(scfres::NamedTuple, bands::AbstractUnitRange)
    basis = scfres.basis
    model = basis.model
    model.n_spin_components == 1 || throw(
        ArgumentError(
            "the DFTK bridge supports spin-unpolarized calculations only: with collinear spin " *
                "the k-point list holds both spin channels, and the b-vector neighbors would " *
                "connect orbitals of different spin"
        )
    )
    n_full = prod(_kgrid_size(basis))
    length(basis.kpoints) == n_full || throw(
        ArgumentError(
            "the scfres holds $(length(basis.kpoints)) k-points, not the full " *
                "$(n_full)-point mesh: build the DFTK basis without symmetry reduction " *
                "(`symmetries = false` in the DFTK model)"
        )
    )
    checkbounds(Bool, 1:size(scfres.ψ[1], 2), bands) || throw(
        ArgumentError("bands $bands are outside the $(size(scfres.ψ[1], 2)) computed bands")
    )
    if eltype(model.lattice) <: ForwardDiff.Dual && model.n_dim == 3
        vol_exact = abs(det(DFTK.Mat3(model.lattice)))
        vol_stored = model.unit_cell_volume
        vol_scale = max(
            abs(_primal_val(vol_exact)),
            norm(ForwardDiff.partials(vol_exact)),
            eps(typeof(_primal_val(vol_exact))),
        )
        vol_pdiff = norm(ForwardDiff.partials(vol_stored) - ForwardDiff.partials(vol_exact))
        vol_pdiff <= 1.0e-10 * vol_scale || throw(
            ArgumentError(
                "the Dual unit-cell volume stored in `scfres.basis.model` disagrees with " *
                    "`abs(det(Mat3(model.lattice)))` in its derivatives (difference " *
                    "$(round(vol_pdiff; sigdigits = 3))). With DFTK 0.6 and ForwardDiff, " *
                    "`DFTK.compute_unit_cell_volume` drops shear derivatives on triangular or " *
                    "hexagonal cells unless the lattice is wrapped with `dftk_lattice(L)` " *
                    "before building `model_DFT` / `model_LDA`."
            )
        )
    end
    if real(eltype(first(scfres.ψ))) <: ForwardDiff.Dual
        # DFTK's response fills δψ for occupied orbitals only (unoccupied ones get exactly
        # zero), and its finite-temperature gauge is not the one assumed here
        filled = DFTK.filled_occupation(model)
        for (ik, occ_k) in enumerate(scfres.occupation), b in bands
            occ = _primal_val(occ_k[b])
            abs(occ - filled) <= 1.0e-8 * filled || throw(
                ArgumentError(
                    "derivatives are available for fully occupied bands only: band $b has " *
                        "occupation $(round(occ; sigdigits = 4)) at k-point $ik. DFTK returns no " *
                        "response for unoccupied orbitals, so a model that includes them " *
                        "(disentanglement, conduction bands, metals, smearing) would carry wrong " *
                        "derivatives. Restrict `bands` to the occupied manifold of an insulator " *
                        "at zero temperature."
                )
            )
        end
        # DFTK's response of an occupied orbital is orthogonal to all occupied orbitals
        # (the occupied–occupied part does not change the density, and is set to zero).
        # The derivative of the subspace spanned by a subset of the occupied bands needs
        # exactly that part: its mixing with the occupied bands left out.
        n_occ = last(_occupied_bands(scfres))
        (first(bands) == 1 && last(bands) == n_occ) || throw(
            ArgumentError(
                "derivatives are available for the complete set of occupied bands 1:$n_occ " *
                    "only, not for the window $bands: DFTK returns no response between " *
                    "occupied orbitals, so the derivative of the subspace spanned by a subset " *
                    "of them would miss its mixing with the occupied bands that are left out " *
                    "(for example semicore states) and be wrong. Take all occupied bands."
            )
        )
        # the derivative is that of the Hamiltonian DFTK rebuilds in dual arithmetic; it
        # must be the Hamiltonian of the self-consistent calculation
        ham_chk = _dftk_hamiltonian(scfres)
        mismatch = maximum(eachindex(scfres.ψ)) do ik
            ψ_k = view(scfres.ψ[ik], :, bands)
            h = real(diag(ψ_k' * (ham_chk.blocks[ik] * ψ_k)))
            maximum(abs.(_primal_val.(h) .- _primal_val.(view(scfres.eigenvalues[ik], bands))))
        end
        mismatch <= 1.0e-8 || @warn(
            "the Kohn–Sham Hamiltonian evaluated in dual arithmetic differs from the " *
                "self-consistent one by $(round(mismatch; sigdigits = 2)) Ha in its band energies. " *
                "With DFTK 0.6 this is the LDA correlation, evaluated with other PW92 constants " *
                "than libxc on the dual code path: derivatives are then those of a slightly " *
                "different functional (relative deviations of about 1e-7 against finite " *
                "differences). Use pure-Julia functionals for exact consistency.",
            maxlog = 1,
        )
    end
    return nothing
end

"""
    Wannier.Model(scfres::NamedTuple; bands = 1:n_occupied, trial_centers = ..., σ_bohr = 1.5, eigenbasis = nothing)

Construct an in-memory [`Wannier.Model`](@ref) directly from a converged `DFTK.self_consistent_field`
result `scfres`, preserving `ForwardDiff.Dual` tangent numbers on atomic positions or lattice vectors.

Requirements: a spin-unpolarized calculation on the full k-point mesh (no symmetry
reduction). `bands` defaults to the bands that are fully occupied at every k-point. For a
`Dual` result `bands` must be exactly that set: DFTK computes the response of occupied
orbitals only, and only its part outside the occupied subspace, so neither unoccupied
bands nor a subset of the occupied ones (a window that leaves out semicore states) can be
differentiated; these cases throw an `ArgumentError`.

With `eigenbasis = false` and a `Dual` result, the derivative parts of `model.eigenvalues`
are set to `NaN`: in that frame the eigenvalues are only the diagonal of the subspace
Hamiltonian, whose derivative is not diagonal. Use `TightBindingModel(scfres, model, U)`,
which transforms the full subspace Hamiltonian.

When `eigenbasis = true` (default for primal `Float64` and single-directional `N = 1` `Dual`),
rotates into the adiabatic Kohn–Sham eigenbasis. When `eigenbasis = false` (or automatically
for multi-directional `N > 1` `Dual`s where degenerate points such as ``\\Gamma_{15}`` have
conical eigenvalue intersections), retains `DFTK`'s smooth Grassmannian parallel-transport
frame; pair with `TightBindingModel(scfres; ...)` or `TightBindingModel(scfres, wmodel, U)`
to transform the full smooth subspace Hamiltonian ``H_{\\mathrm{sub}}(\\mathbf{k})`` without
``1/(\\varepsilon_n - \\varepsilon_m)`` singularities.
"""
function Wannier.Model(
        scfres::NamedTuple;
        bands::AbstractUnitRange = _occupied_bands(scfres),
        trial_centers::AbstractVector = [Vec3(pos...) for pos in scfres.basis.model.positions],
        σ_bohr::Real = 1.5,
        eigenbasis::Union{Nothing, Bool} = nothing,
        shell_continuation::Symbol = :none,
    )
    _check_scfres(scfres, bands)
    basis = scfres.basis
    dftk_model = basis.model
    lattice_ang = Mat3(Matrix(dftk_model.lattice) .* BOHR_TO_ANG)
    positions_frac = [Vec3(p[1], p[2], p[3]) for p in dftk_model.positions]
    labels = [string(at.symbol) for at in dftk_model.atoms]

    kgrid_size = _kgrid_size(basis)
    kpts = [Vec3(k.coordinate[1], k.coordinate[2], k.coordinate[3]) for k in basis.kpoints]
    kpts_0 = [Vec3{Float64}(_primal_val(k)) for k in kpts]

    nbands = length(bands)
    RT_psi = real(eltype(first(scfres.ψ)))
    use_eigenbasis = isnothing(eigenbasis) ? !_is_multidirectional_dual(RT_psi) : eigenbasis

    if use_eigenbasis
        ψ_frame, eigvals_ha = _canonicalize_dftk_subspace(scfres, bands)
        band_range = 1:nbands
    else
        ψ_frame = scfres.ψ
        H_sub_ha = _dftk_subspace_hamiltonian_ha(scfres, scfres.ψ, bands)
        eigvals_ha = Matrix{RT_psi}(undef, nbands, length(kpts))
        for ik in eachindex(kpts), b in 1:nbands
            # only the diagonal of the subspace Hamiltonian: its value is the band energy,
            # its derivative is not the derivative of anything used downstream
            eigvals_ha[b, ik] = _poison_partials(real(H_sub_ha[b, b, ik]))
        end
        band_range = bands
    end

    A = compute_gaussian_projections_dftk(basis, ψ_frame, trial_centers, band_range; σ_bohr)
    U0 = lowdin_orthonormalize(A)

    T = promote_type(eltype(lattice_ang), RT_psi, real(eltype(U0)), eltype(eigvals_ha))
    eigvals_eV = Matrix{T}(eigvals_ha .* HA_TO_EV)

    # Build the (possibly Dual / smooth-continued) stencil FIRST and extract its
    # primal counterpart so `M` and `kneighbors_T` always share identical b-vectors!
    recip_T = reciprocal_lattice(Mat3{T}(lattice_ang))
    kstencil_T = kspace_stencil(recip_T, kgrid_size, kpts_0; shell_continuation)
    kstencil_0 = KSpaceStencil{Float64}(
        Mat3{Float64}(_primal_val(recip_T)),
        kgrid_size,
        [Vec3{Float64}(_primal_val(b)) for b in kstencil_T.bvectors],
        Float64[_primal_val(w) for w in kstencil_T.bweights],
    )
    kneighbors_0 = KpointNeighbors(kstencil_0, kpts_0)
    M, _ = compute_overlaps_dftk(basis, ψ_frame, kneighbors_0, band_range)
    kneighbors_T = KpointNeighbors{T}(kstencil_T, [Vec3{T}(_primal_val(k)) for k in kpts])

    crystal_T = Crystal(Mat3{T}(lattice_ang), [Vec3{T}(p) for p in positions_frac], labels)
    frozen = falses(nbands, length(kpts))
    return Model(crystal_T, kneighbors_T, M, U0, eigvals_eV, frozen)
end

"""
    Wannier.TightBindingModel(scfres::NamedTuple, model::Model, U::AbstractArray{<:Complex, 3}; bands = 1:n_occupied, eigenbasis = nothing, operators = (;), Rspace_scheme = WignerSeitz())
    Wannier.TightBindingModel(scfres::NamedTuple; bands = ..., trial_centers = ..., σ_bohr = 1.5, localize_gauge = true, objective = MarzariVanderbilt(), operators = (;), Rspace_scheme = WignerSeitz(), kwargs...)

Construct a [`TightBindingModel`](@ref) from `scfres` using `DFTK`'s smooth parallel-transport
subspace Hamiltonian ``H_{\\mathrm{sub}}(\\mathbf{k}) = \\psi_{\\mathbf{k}}^\\dagger \\hat{H}_{\\mathrm{KS}}(\\mathbf{k}) \\psi_{\\mathbf{k}}``
as a 3D [`BlochOperator`](@ref). Because this avoids diagonalizing degenerate Kohn–Sham subspaces
(such as 3-fold ``\\Gamma_{15}`` in cubic semiconductors), multi-directional `ForwardDiff.jacobian`
(`N > 1`) is ``C^\\infty`` smooth across band degeneracies.

In the three-argument form, `bands` and `eigenbasis` must be the ones `model` was built
with by `Model(scfres; bands, eigenbasis)`; both have the same defaults there and here.
A model in the eigenbasis already carries its Hamiltonian in `model.eigenvalues`, and is
transformed from those; a model in DFTK's frame is transformed from the full subspace
Hamiltonian. `bands` is checked against the band energies stored in `model`.
"""
function Wannier.TightBindingModel(
        scfres::NamedTuple,
        model::Model,
        U::AbstractArray{<:Complex, 3} = model.gauges;
        bands::AbstractUnitRange = _occupied_bands(scfres),
        eigenbasis::Union{Nothing, Bool} = nothing,
        operators::NamedTuple = (;),
        Rspace_scheme::RSpaceScheme = WignerSeitz(),
    )
    _check_scfres(scfres, bands)
    length(bands) == size(U, 1) == size(model.eigenvalues, 1) || throw(
        ArgumentError(
            "`bands` = $bands does not have the $(size(U, 1)) bands of the model; " *
                "pass the `bands` the model was built with"
        )
    )
    H_sub_eV = _dftk_subspace_hamiltonian_ha(scfres, scfres.ψ, bands) .* HA_TO_EV
    for ik in axes(H_sub_eV, 3)
        e_sub = sort!([_primal_val(real(H_sub_eV[b, b, ik])) for b in axes(H_sub_eV, 1)])
        e_model = sort!([_primal_val(e) for e in view(model.eigenvalues, :, ik)])
        maximum(abs.(e_sub .- e_model)) <= 1.0e-4 || throw(
            ArgumentError(
                "the band energies of `bands` = $bands differ from those stored in the model " *
                    "(by up to $(round(maximum(abs.(e_sub .- e_model)); sigdigits = 3)) eV at " *
                    "k-point $ik): pass the `bands` the model was built with"
            )
        )
    end
    RT_psi = real(eltype(first(scfres.ψ)))
    use_eigenbasis = isnothing(eigenbasis) ? !_is_multidirectional_dual(RT_psi) : eigenbasis
    if use_eigenbasis
        # the gauge refers to the eigenframe, in which the Hamiltonian is `model.eigenvalues`
        return TightBindingModel(Model(model; gauges = U); operators, Rspace_scheme)
    end
    H_bloch = BlochOperator(H_sub_eV; law = Scalar(time_reversal = Even()), hermitian = true)
    return TightBindingModel(
        Model(model; gauges = U);
        operators,
        Rspace_scheme,
        hamiltonian_bloch = H_bloch,
    )
end

function Wannier.TightBindingModel(
        scfres::NamedTuple;
        bands::AbstractUnitRange = _occupied_bands(scfres),
        trial_centers::AbstractVector = [Vec3(pos...) for pos in scfres.basis.model.positions],
        σ_bohr::Real = 1.5,
        localize_gauge::Bool = true,
        objective::Objective = MarzariVanderbilt(),
        operators::NamedTuple = (;),
        Rspace_scheme::RSpaceScheme = WignerSeitz(),
        shell_continuation::Symbol = :none,
        kwargs...,
    )
    wmodel = Model(scfres; bands, trial_centers, σ_bohr, eigenbasis = false, shell_continuation)
    U = localize_gauge ? localize(wmodel, objective; kwargs...) : wmodel.gauges
    return TightBindingModel(scfres, wmodel, U; bands, eigenbasis = false, operators, Rspace_scheme)
end

end # module WannierDFTKExt
