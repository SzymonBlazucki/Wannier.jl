# -----------------------------------------------------------------------------
# Tight-binding models as Wannierization inputs.
#
# A `TightBindingModel` holds Wannier operators in a localized orthonormal
# basis; this file turns one into a full-mesh `Model` (eigenvalues, overlaps,
# projections) so that the localization machinery can be applied to analytic
# or numerical (`tb.dat`/`hr.dat`) tight-binding Hamiltonians.
#
# Conventions (Wannier90 Bloch sums, no orbital-position phases):
#   |χ_αk⟩ = N^{-1/2} Σ_R e^{ik·R} |Rα⟩,           H(k) = Σ_R e^{ik·R} H(R),
#   |ψ_nk⟩ = Σ_α C_{αn}(k) |χ_αk⟩,                  C(k + G) = C(k),
#   M^{(k,b)} = ⟨u_{mk}|u_{n,k+b}⟩ = C(k)† ⟨χ_k| e^{-ib·r} |χ_{k+b}⟩ C(k+b),
# where for a basis of orthonormal orbitals that are eigenstates of the position
# operator restricted to the basis, ⟨χ_αk| e^{-ib·r} |χ_{β,k+b}⟩ = δ_αβ e^{-ib·τ_α}
# (`position = :centers`). With position matrix elements r(R) available
# (`position = :operator`) the exponential of the Hermitian operator
# r̂(k) = Σ_R e^{ik·R} r(R) is used instead; both reduce to the same expression
# for on-site position operators and both keep the exact periodic gauge.
# -----------------------------------------------------------------------------

export bloch_hamiltonians, subspace_hamiltonian

"""
    bloch_hamiltonians(tb::TightBindingModel, kpoints)

`H(k) = Σ_R e^{ik·R} H(R)` for the fractional `kpoints`, as an
`n × n × n_kpoints` array.
"""
function bloch_hamiltonians(tb::TightBindingModel, kpoints::AbstractVector)
    kpts = [Vec3{Float64}(k) for k in kpoints]
    return _evaluate_wannier_operator(tb.operators.hamiltonian, tb.Rspace, kpts, 1:length(kpts))
end

"""
Occupied-band coefficients `C(k)` (`n_orbitals × n_bands`) and eigenvalues on
`kpoints` for the band indices `bands`, from an eigensolver with ascending
eigenvalues. Errors when the selected bands are not separated from the rest
by at least `min_gap` at some kpoint.
"""
function _tb_bloch_states(
        tb::TightBindingModel{T},
        bands::AbstractUnitRange,
        kpoints::AbstractVector;
        min_gap = 1.0e-8,
        reference_states::Union{Nothing, AbstractVector{<:AbstractMatrix}} = nothing,
    ) where {T <: Real}
    Hk = bloch_hamiltonians(tb, kpoints)
    n = size(Hk, 1)
    checkbounds(Bool, 1:n, bands) || throw(ArgumentError("bands $bands outside 1:$n"))
    C = Vector{Matrix{Complex{T}}}(undef, length(kpoints))
    E = zeros(T, length(bands), length(kpoints))
    for ik in eachindex(kpoints)
        F = _hermitian_eigen(Hermitian(Hk[:, :, ik]))
        C_ik = F.vectors[:, bands]
        if reference_states !== nothing
            C_ik = C_ik * lowdin_orthonormalize(C_ik' * reference_states[ik])
        end
        C[ik] = C_ik
        E[:, ik] .= F.values[bands]
        below = first(bands) > 1 ? F.values[first(bands)] - F.values[first(bands) - 1] : Inf
        above = last(bands) < n ? F.values[last(bands) + 1] - F.values[last(bands)] : Inf
        min(below, above) > min_gap ||
            error("bands $bands are not isolated at kpoint $ik (gap $(min(below, above)))")
    end
    return C, E
end

# hooks for dual numbers (methods in WannierForwardDiffExt)
_derivative_norm(x::Real) = zero(x)       # largest partial of a dual number
_poison_derivative(x::Real) = x           # the same value with NaN partials

"""
    subspace_hamiltonian(tb, kgrid; bands, reference_states = nothing)

The Hamiltonian of `tb` in the Bloch frame that `Model(tb, kgrid; bands, reference_states)`
uses, as a matrix-valued [`BlochOperator`](@ref) `C(k)† H(k) C(k)`. With `reference_states`
that frame is rotated inside the selected bands and is no longer the eigenbasis; pass this
operator as `hamiltonian_bloch` to `TightBindingModel(model, U; hamiltonian_bloch)`.
"""
function subspace_hamiltonian(
        tb::TightBindingModel{T},
        kgrid::AbstractVector{<:Integer};
        bands::AbstractUnitRange = 1:n_wannier(tb),
        reference_states::Union{Nothing, AbstractVector{<:AbstractMatrix}} = nothing,
    ) where {T <: Real}
    kpts = uniform_kpoints(kgrid)
    C, _ = _tb_bloch_states(tb, bands, kpts; reference_states)
    Hk = bloch_hamiltonians(tb, kpts)
    H_sub = zeros(Complex{T}, length(bands), length(bands), length(kpts))
    for ik in eachindex(kpts)
        Hs = C[ik]' * view(Hk, :, :, ik) * C[ik]
        H_sub[:, :, ik] .= (Hs .+ Hs') ./ 2
    end
    return BlochOperator(H_sub; law = Scalar(time_reversal = Even()), hermitian = true)
end

"""
With `reference_states` the Bloch frame `C(k)` is rotated inside the selected bands, so
`C† H C` is not diagonal and the eigenvalues stored in a `Model` are not the Hamiltonian
in that frame: `TightBindingModel(model, U)` would then be built in another gauge than the
overlaps and centers of the model. Warn when that happens. For dual numbers the
off-diagonal part can vanish in value and not in derivative (at the reference point, when
the perturbation couples the bands); the derivative of the stored eigenvalues is then set
to `NaN` so that it cannot be used unnoticed.
"""
function _check_reference_frame!(E::AbstractMatrix, tb::TightBindingModel, kpts, C)
    Hk = bloch_hamiltonians(tb, kpts)
    off_value = 0.0
    off_derivative = 0.0
    for ik in eachindex(kpts)
        Hs = C[ik]' * view(Hk, :, :, ik) * C[ik]
        for j in axes(Hs, 2), i in axes(Hs, 1)
            i == j && continue
            for x in (real(Hs[i, j]), imag(Hs[i, j]))
                off_value = max(off_value, abs(Float64(_primal_real(x))))
                off_derivative = max(off_derivative, Float64(_derivative_norm(x)))
            end
        end
    end
    scale = max(1.0, maximum(e -> abs(Float64(_primal_real(e))), E))
    if off_value > 1.0e-8 * scale
        @warn "`reference_states` rotated the Bloch frame inside the selected bands \
            (off-diagonal Hamiltonian elements up to $(round(off_value; sigdigits = 3))): \
            `model.eigenvalues` is not the Hamiltonian in that frame. Pass the subspace Hamiltonian \
            positionally as `TightBindingModel(model, U, subspace_hamiltonian(tb, kgrid; bands, reference_states))` \
            (or keyword `hamiltonian_bloch` for primal/forward-mode only)." maxlog = 1
    end
    if off_derivative > 1.0e-10 * scale
        E .= _poison_derivative.(E)
        @warn "the perturbation couples the selected bands, so the derivative of the Bloch \
            frame fixed by `reference_states` is not that of the eigenbasis: the derivatives \
            of `model.eigenvalues` are set to NaN. Pass the subspace Hamiltonian positionally as \
            `TightBindingModel(model, U, subspace_hamiltonian(tb, kgrid; bands, reference_states))` \
            (or keyword `hamiltonian_bloch` for primal/forward-mode only)." maxlog = 1
    end
    return E
end

"""
Orbital-space matrix of `e^{-ib·r}` between Bloch sums at `k` and `k + b`
(`b` fractional). `:centers` gives `diag(e^{-2πi b·τ})`; `:operator` evaluates
the matrix exponential of the link-midpoint position operator
`r̂(k + b/2) = Σ_R e^{2πi (k + b/2)·R} r(R)` so link Hermiticity
`M^{(k,b)} = [M^{(k+b,-b)}]†` holds to machine precision and degeneracies are
differentiable across multi-directional perturbations.
"""
function _tb_shift_matrix(
        tb::TightBindingModel{T},
        position::Symbol,
        k::AbstractVector,
        b::AbstractVector,
    ) where {T <: Real}
    if position == :centers
        return Diagonal([exp(-2π * im * dot(b, τ)) for τ in tb.centers])
    elseif position == :operator
        pos_op = if haskey(tb.operators, :position)
            tb.operators.position
        elseif haskey(tb.operators, :berry_connection)
            tb.operators.berry_connection
        else
            throw(
                ArgumentError(
                    "position = :operator requires a :position or :berry_connection operator in the model"
                ),
            )
        end
        bcart = reciprocal_lattice(tb.crystal.lattice) * Vec3{T}(b)
        TK = promote_type(T, eltype(k), eltype(b))
        k_mid = Vec3{TK}(k .+ b ./ 2)
        rk = _evaluate_wannier_operator(pos_op, tb.Rspace, [k_mid], 1:1)
        rb = sum(bcart[i] .* view(rk, :, :, i, 1) for i in 1:3)
        return _hermitian_func(x -> cis(-x), x -> -im * cis(-x), _herm(rb))
    end
    throw(ArgumentError("position must be :centers or :operator, got $position"))
end

"""
Trial-function coefficients in the orbital basis at `k`: a vector of orbital
indices selects basis orbitals (`|0α⟩`, no k dependence); a function
`k -> n_orbitals × n_wannier` matrix gives general (k-dependent) trial states.
"""
_tb_trial_matrix(::Type{T}, projections::AbstractVector{<:Integer}, n::Integer, k) where {T} =
    Matrix{Complex{T}}(I, n, n)[:, projections]
_tb_trial_matrix(::Type{T}, projections::Function, n::Integer, k) where {T} =
    Matrix{Complex{T}}(projections(k))
_tb_trial_matrix(projections, n::Integer, k) = _tb_trial_matrix(Float64, projections, n, k)

"""
    Model(tb::TightBindingModel, kgrid; bands, projections, position = :centers)

Full-mesh Wannierization input for the tight-binding model `tb` on the
Γ-centered `kgrid = [n1, n2, n3]` mesh: eigenvalues and eigenvectors of
`H(k)` for the band indices `bands` (default: all), neighbor overlaps from the
position operator (see `_tb_shift_matrix`), and the Löwdin-orthonormalized
projections onto `projections` (orbital indices, default all, or a function
of `k`) as the initial gauge.
"""
function Model(
        tb::TightBindingModel{T},
        kgrid::AbstractVector{<:Integer};
        bands::AbstractUnitRange = 1:n_wannier(tb),
        projections::Union{AbstractVector{<:Integer}, Function} = 1:length(bands),
        position::Symbol = :centers,
        reference_states::Union{Nothing, AbstractVector{<:AbstractMatrix}} = nothing,
        shell_continuation::Symbol = :none,
    ) where {T <: Real}
    lattice = tb.crystal.lattice
    kpts = uniform_kpoints(kgrid)
    kstencil = kspace_stencil(reciprocal_lattice(lattice), kgrid, kpts; shell_continuation)
    kneighbors = KpointNeighbors{T}(KSpaceStencil{T}(kstencil), kpts)
    C, E = _tb_bloch_states(tb, bands, kpts; reference_states)
    reference_states === nothing || _check_reference_frame!(E, tb, kpts, C)
    n = n_wannier(tb)
    # overlaps with the stencil's b-vectors, the same at every kpoint
    bvecs = bvectors(kneighbors; fractional = true)
    n_bvecs = length(bvecs)
    n_bands = length(bands)
    M = zeros(Complex{T}, n_bands, n_bands, n_bvecs, length(kpts))
    for (ik, k) in enumerate(kpts), ib in 1:n_bvecs
        ikpb = kneighbors.kpb_k[ib, ik]
        b = bvecs[ib]
        M[:, :, ib, ik] .= C[ik]' * _tb_shift_matrix(tb, position, k, b) * C[ikpb]
    end
    T0 = _tb_trial_matrix(T, projections, n, kpts[1])
    A = zeros(Complex{T}, n_bands, size(T0, 2), length(kpts))
    for (ik, k) in enumerate(kpts)
        A[:, :, ik] .= C[ik]' * _tb_trial_matrix(T, projections, n, k)
    end
    frozen = falses(n_bands, length(kpts))
    return Model(tb.crystal, kneighbors, M, lowdin_orthonormalize(A), E, frozen)
end
