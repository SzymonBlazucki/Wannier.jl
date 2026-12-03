export lowdin_orthonormalize, lowdin_orthonormalize_jvp, lowdin_orthonormalize_vjp
export isunitary, isequivalent

"""
    $(SIGNATURES)

Return the imaginary part of the logarithm of `z`.
"""
imaglog(z::Complex) = atan(imag(z), real(z))

"""
Degeneracy-safe Hermitian eigendecomposition hook (overloaded for `ForwardDiff.Dual`
in `WannierForwardDiffExt`).
"""
_hermitian_eigen(A::Hermitian) = eigen(A)

@inline _herm(X::AbstractMatrix) = (X .+ X') ./ 2

function _herm_eig(X::AbstractMatrix{<:LinearAlgebra.BlasFloat})
    return LAPACK.syev!('V', 'U', Matrix(_herm(X)))
end

function _herm_eig(X::AbstractMatrix)
    F = eigen(Hermitian(Matrix(_herm(X))))
    return (F.values, F.vectors)
end

"""
Evaluate a smooth spectral matrix function ``f(H)`` on a Hermitian matrix `X`
(with derivative `df`, used by the Daleckii–Krein divided-difference overload
in `WannierForwardDiffExt` and `WannierChainRulesExt`).
"""
function _hermitian_func(f::F1, df::F2, X::AbstractMatrix) where {F1, F2}
    E, V = _herm_eig(X)
    return V * Diagonal(Complex{eltype(E)}.(f.(E))) * V'
end

"""
    $(SIGNATURES)

Lowdin orthonormalize a matrix `U` to be (semi-)unitary.

If `U` is a matrix with orthogonal columns and `V` a non-singular matrix,
then Lowdin-orthogonalizing `U*V` is equivalent to computing `U*lowdin_orthonormalize(V)`.
"""
function lowdin_orthonormalize(U::AbstractMatrix)
    A, S, B = svd(U)
    # @assert U ≈ A * Diagonal(S) * B'
    return A * B'
end

"""
    $(SIGNATURES)

Lowdin orthonormalize a series of matrices `U`.
"""
lowdin_orthonormalize(U::AbstractVector) = lowdin_orthonormalize.(U)

function lowdin_orthonormalize(U::AbstractArray{T, 3}) where {T}
    U2 = similar(U)
    for ik in axes(U, 3)
        U2[:, :, ik] .= lowdin_orthonormalize(view(U, :, :, ik))
    end
    return U2
end

"""
    $(SIGNATURES)

Exact forward-mode Jacobian-vector product (Fréchet derivative) `(U, dU)` of
[`lowdin_orthonormalize`](@ref) ``U = A (A^\\dagger A)^{-1/2}`` at `A` along tangent `dA`,
computed directly from the thin singular value decomposition ``A = U_0 \\Sigma V^\\dagger``
via the Sylvester equation ``Q \\, \\mathrm{d}Q + \\mathrm{d}Q \\, Q = A^\\dagger \\mathrm{d}A + \\mathrm{d}A^\\dagger A``
for ``Q = V \\Sigma V^\\dagger``.

Unlike differentiating individual singular vectors, the Sylvester denominator
``\\sigma_i + \\sigma_j \\ge 2 \\sigma_{\\min}(A) > 0`` is strictly positive whenever `A`
has full column rank, avoiding both ``0/0`` singularities at degenerate singular values
(``\\sigma_i = \\sigma_j``, as occur at high-symmetry kpoints) and the ``\\kappa(A)^2``
conditioning loss of forming ``A^\\dagger A``.
"""
function _checked_polar_singular_values(S::AbstractVector{T}, fname::AbstractString) where {T <: Real}
    isempty(S) && throw(DomainError(zero(T), "$fname: input matrix has zero columns"))
    smax = maximum(S)
    smin = minimum(S)
    tol = 100 * eps(T) * smax
    (iszero(smax) || smin <= tol) && throw(
        DomainError(
            smin,
            "$fname: input matrix is rank-deficient (σ_min = $smin, σ_max = $smax); " *
                "the polar factor U = A (A†A)^(-1/2) is not differentiable when σ_min = 0",
        ),
    )
    return S
end

function lowdin_orthonormalize_jvp(
        A::AbstractMatrix{<:Complex}, dA::AbstractMatrix{<:Complex}
    )
    F = svd(A)
    U0, V, Vt = F.U, F.V, F.Vt
    U = U0 * Vt
    s = _checked_polar_singular_values(F.S, "lowdin_orthonormalize_jvp")
    M = U0' * dA * V
    dU = U0 * ((M - M') ./ (s .+ s')) * Vt
    size(A, 1) > size(A, 2) && (dU .+= (dA - U0 * (U0' * dA)) * (V * Diagonal(inv.(s)) * Vt))
    return U, dU
end

function lowdin_orthonormalize_jvp(
        A::AbstractArray{<:Complex, 3}, dA::AbstractArray{<:Complex, 3}
    )
    U = similar(A)
    dU = similar(dA)
    for ik in axes(A, 3)
        U[:, :, ik], dU[:, :, ik] = lowdin_orthonormalize_jvp(
            view(A, :, :, ik), view(dA, :, :, ik)
        )
    end
    return U, dU
end

"""
    $(SIGNATURES)

Exact reverse-mode vector-Jacobian product (pullback) `(U, A_bar)` of
[`lowdin_orthonormalize`](@ref) at `A` given incoming cotangent `U_bar`, under the
real Euclidean inner product ``\\langle X, Y \\rangle = \\operatorname{Re}\\operatorname{Tr}(X^\\dagger Y)``,
computed directly from the thin SVD ``A = U_0 \\Sigma V^\\dagger``.
"""
function lowdin_orthonormalize_vjp(
        A::AbstractMatrix{<:Complex}, U_bar::AbstractMatrix{<:Complex}
    )
    F = svd(A)
    U0, V, Vt = F.U, F.V, F.Vt
    U = U0 * Vt
    s = _checked_polar_singular_values(F.S, "lowdin_orthonormalize_vjp")
    N = U0' * U_bar * V
    A_bar = U0 * ((N - N') ./ (s .+ s')) * Vt
    size(A, 1) > size(A, 2) && (A_bar .+= (U_bar - U0 * (U0' * U_bar)) * (V * Diagonal(inv.(s)) * Vt))
    return U, A_bar
end

function lowdin_orthonormalize_vjp(
        A::AbstractArray{<:Complex, 3}, U_bar::AbstractArray{<:Complex, 3}
    )
    U = similar(A)
    A_bar = similar(A)
    for ik in axes(A, 3)
        U[:, :, ik], A_bar[:, :, ik] = lowdin_orthonormalize_vjp(
            view(A, :, :, ik), view(U_bar, :, :, ik)
        )
    end
    return U, A_bar
end

function orthonormalize_cholesky(U)
    return U / chol(U'U)
end

"""
    $(SIGNATURES)

Return a factor to fix the global phase of wavefunction,
such that the point having max norm is real.

# Arguments
- `W`: usually `size(W) = nx * ny * nz`

!!! note

    This follows the same logic as `Wannier90` when computing the ratio for real space WFs.
"""
function fix_global_phase(W::AbstractArray)
    f = 1.0 + 0.0im
    # I use abs2 and findmax (returns the 1st maximum)
    # to exactly reproduce W90 behavior
    m, idx = findmax(abs2, W)
    if m > 0
        f = conj(W[idx]) / sqrt(m)
    end
    return f
end

"""
    $(SIGNATURES)

Compute Im/Re ratio of the wavefunction.

!!! note

    This follows the same logic as `Wannier90` when computing the ratio for real space WFs.
"""
function compute_imre_ratio(W::AbstractArray)
    # only calculate real >= 0.01 elements, same as W90
    V = W[abs.(real(W)) .>= 0.01]
    if isempty(V)
        return 0.0
    end
    r = maximum(abs.(imag(V) ./ real(V)))
    return r
end

# TODO cleanup this, seems not used anymore
"""
Power of a unitary (or at least, normal) matrix `U`.
"""
function powm(U::AbstractMatrix{T}, p::F) where {T <: Union{Complex, Real}, F <: Real}
    # Workaround, eigen incompatible with lazy adjoint.
    d, V = eigen(Matrix(U))

    V = lowdin_orthonormalize(V)
    # accuracy = norm(V * Diagonal(d) * V' - U)
    # @assert accuracy < 1e-10

    return V * Diagonal(d .^ p) * V'
end

"""
    eig_log(O; tol=0.01)

Eigendecomposition-based matrix logarithm of a (near-)unitary matrix `O`.

Return `(V, logd)` such that `log(O) ≈ V * Diagonal(logd) * V'`, with `V`
Löwdin-orthonormalized so the reconstruction is robust to degenerate
eigenvalues. Since the eigenvector column phases cancel in `V * D * V'`, this
matches the raw `eigen` result in the non-degenerate case.

The branch of the logarithm uses the principal value `angle(d) ∈ (-π, π]`, but
eigenphases within `tol` of `-π` are lifted by `+2π` to keep a cluster of
eigenvalues near `-1` on the same side of the cut.

!!! note

    A purely spectral branch choice (e.g. placing the cut in the largest empty
    arc of the eigenvalue distribution) is *not* generally better here: the
    branch that yields the smoothest gauge in [`parallel_transport`](@ref)
    depends on the propagation history, not on the spectrum of `O` alone.
"""
function eig_log(O::AbstractMatrix; tol::Real = 0.01)
    d, V = eigen(Matrix(O))
    V = lowdin_orthonormalize(V)
    θ = angle.(d)
    # principal branch, keeping near-(-π) eigenphases on the +π side
    θ = @. θ + 2π * (θ < -π + tol)
    return V, im .* θ
end

"""
    $(SIGNATURES)

Check if matrix is unitary or semi-unitary for all the kpoints.

I.e. if it has orthogonal columns.
"""
function isunitary(U::AbstractArray{T, 3}; atol = 1.0e-10) where {T}
    for ik in axes(U, 3)
        u = view(U, :, :, ik)
        if norm(u' * u - I) > atol
            @debug "not unitary" ik norm(u' * u - I)
            return false
        end
    end
    return true
end

"""
    $(SIGNATURES)

The total projectability (summed over all the orbitals) at each kpoint.

The projections (gauge matrices) are <ψ|ϕ> where |ψ> is the Bloch state and
|ϕ> is the projection orbital. The projectability ∈ [0, 1] is given by |<ψ|ϕ>|^2.
The ϕ should be properly normalized, otherwise the projectability can
be larger than 1.

# Arguments
- `U`: `n_bands × n_wann × n_kpts` gauge matrices, indexed by `U[m, n, k]`
    where `m`, `n`, `k` are the indices of bands, WFs, and kpoints,
    respectively.

# Returns
- `P`: `n_bands × n_kpts` total projectabilities
    ``p_{m k} = \\sum_{n} |U_{m n k}|^2``
"""
function total_projectability(U::AbstractArray{<:Number, 3})
    return dropdims(sum(abs2, U; dims = 2); dims = 2)
end

"""
    $(SIGNATURES)

Sum the projectability for the given indices of orbitals.

# Arguments
- `U`: `n_bands × n_wann × n_kpts` gauge matrices, indexed by `U[m, n, k]`
    where `m`, `n`, `k` are the indices of bands, WFs, and kpoints,
    respectively.
- `index_map`: a series of indices of orbitals to be summed over, e.g.,
    `[[1, 2], [3, 4, 5, 6]]` for summing the first two orbitals into a new one,
    and the last four orbitals into another new one.

# Returns
- `P`: `n_bands × length(index_map) × n_kpts` orbital-resolved
    projectabilities, indexed by `P[m, i, k]`
    ``p_{m i k} = \\sum_{n \\in \\text{index\\_map}[i]} |U_{m n k}|^2``
    where `m` is the index of band, `i` is the index of new orbital,
    `k` is the index of kpoint, and `n` is the index of Wannier function.
"""
function projectability(
        U::AbstractArray{<:Number, 3}, index_map::AbstractVector{<:AbstractVector{<:Integer}}
    )
    nbands, nprojs, nkpts = size(U)
    1 <= minimum(minimum.(index_map)) <= maximum(maximum.(index_map)) <= nprojs ||
        error("Indices out of bounds")
    P = zeros(real(eltype(U)), nbands, length(index_map), nkpts)
    for ik in 1:nkpts, (i, idx) in enumerate(index_map), n in idx, m in 1:nbands
        P[m, i, ik] += abs2(U[m, n, ik])
    end
    return P
end

"""
Projectability of each eigenstate onto each orbital, `P[m, n, k] = |U[m, n, k]|²`.
"""
projectability(U::AbstractArray{<:Number, 3}) = abs2.(U)

"""
    $(SIGNATURES)

Sum the projectability over unique labels.

# Arguments
- `P`: `n_bands × n_projs × n_kpts` projectability indexed by `P[m, i, k]`
    where `m`, `i`, `k` are the indices of bands, orbitals, and kpoints,
    respectively. Note this is NOT the gauge matrices, they should be
    real-valued.
- `labels`: the labels of the orbitals, indexed by `labels[i]` where `i` is the
    index of orbital. Orbitals with the same label will be summed together.
    e.g., `["s", "p", "p", "p"]` for keeping the first orbital as "s", and summing the last three orbitals into "p".
    One can also use `["Si1:s", "Si1:p", "Si1:p", "Si1:p", "Si2:s", "Si2:p", "Si2:p", "Si2:p"]`
    for summing the orbitals of same angular momentum on the same atom, but
    keeping the orbitals of different atoms separate.

# Returns
- `P_new`: `n_bands × length(labels_new) × n_kpts` summed projectability
- `labels_new`: the unique labels
"""
function sum_projectability(P::AbstractArray{<:Real, 3}, labels::AbstractVector)
    labels_new = unique(labels)
    P_new = similar(P, size(P, 1), length(labels_new), size(P, 3))
    for (i, lab) in enumerate(labels_new)
        idx = findall(==(lab), labels)
        P_new[:, i, :] .= dropdims(sum(view(P, :, idx, :); dims = 2); dims = 2)
    end
    return P_new, labels_new
end

"""
Sum projectability over all orbitals, returning an `n_bands × n_kpts` matrix.
"""
sum_projectability(P::AbstractArray{<:Real, 3}) = dropdims(sum(P; dims = 2); dims = 2)

"""Compare two structs recursively using `isapprox`."""
function isapprox_struct(a, b; kwargs...)
    for f in propertynames(a)
        va = getproperty(a, f)
        vb = getproperty(b, f)

        if va isa Vector{String}
            all(va == vb) || return false
        elseif va isa Vector
            all(isapprox.(va, vb; kwargs...)) || return false
        elseif va isa String
            va == vb || return false
        else
            isapprox(va, vb; kwargs...) || return false
        end
    end
    return true
end

"""
    $(SIGNATURES)

Check if two vectors are equivalent within a tolerance, optionally considering periodicity.

# Arguments
- `v1`: first vector
- `v2`: second vector

# Keyword Arguments
- `atol`: absolute tolerance for comparison (default: `1e-6`)
- `periodic`: whether to consider periodic boundary conditions (default: `true`)
"""
function isequivalent(v1::AbstractVector, v2::AbstractVector; atol::AbstractFloat = 1.0e-6, periodic::Bool = true)
    d = v1 - v2
    if periodic
        d -= round.(d)
    end
    return all(isapprox.(d, 0; atol))
end

"""
    $(SIGNATURES)

Create a function that compares its argument to `x` using [`isequivalent`](@ref), i.e.
a function equivalent to `y -> isequivalent(y, x)`.
"""
isequivalent(y; kwargs...) = x -> isequivalent(x, y; kwargs...)
# Cannot use the following as I want to also fix the keyword arguments.
# isequivalent(x) = Base.Fix2(isequivalent, x)
