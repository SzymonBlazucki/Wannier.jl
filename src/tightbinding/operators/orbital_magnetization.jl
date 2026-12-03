export HamiltonianPosition, PositionHamiltonianPosition

struct _HamiltonianPositionLaw <: OperatorLaw end
struct _PositionHamiltonianPositionLaw <: OperatorLaw end

component_size(::_HamiltonianPositionLaw) = (3,)
component_size(::_PositionHamiltonianPositionLaw) = (3, 3)
_law_label(::_HamiltonianPositionLaw) = "⟨0m|H(r - R)|Rn⟩"
_law_label(::_PositionHamiltonianPositionLaw) = "⟨0m|r H(r - R)|Rn⟩"

"""
    HamiltonianPosition(hamiltonian_bloch = nothing)

Construct the Wannier-gauge matrix elements
``\\langle\\mathbf{0}m|H(\\mathbf{r}-\\mathbf{R})|\\mathbf{R}n\\rangle``
needed by [`OrbitalMagnetization`](@ref). Supply the recipe as the
`:hamiltonian_position` entry of `TightBindingModel(...; operators = ...)`.

When `hamiltonian_bloch` is omitted, `TightBindingModel` automatically forwards its
own `hamiltonian_bloch` argument if provided, and otherwise falls back to
`Diagonal(model.eigenvalues)` (valid only when `model` is in the Bloch eigenbasis).
"""
struct HamiltonianPosition{H <: Union{Nothing, BlochOperator}}
    hamiltonian_bloch::H
end

HamiltonianPosition() = HamiltonianPosition(nothing)

_bind_hamiltonian_bloch(::HamiltonianPosition{Nothing}, hb::BlochOperator) =
    HamiltonianPosition(hb)
_bind_hamiltonian_bloch(op, ::BlochOperator) = op

_operator_description(::HamiltonianPosition) = (;
    law = _HamiltonianPositionLaw(), hermitian = false,
)

function _validate_operator_input(
        name::Symbol,
        hp::HamiltonianPosition,
        n_bands::Integer,
        n_kpts::Integer,
    )
    if !isnothing(hp.hamiltonian_bloch)
        _validate_operator_input(name, hp.hamiltonian_bloch, n_bands, n_kpts)
    end
    return nothing
end

_has_nan_or_partial_nan(x::Real) =
    isnan(x) || (hasfield(typeof(x), :partials) && any(_has_nan_or_partial_nan, getfield(x, :partials)))

function _transform_operator_input(hp::HamiltonianPosition, model::Model)
    kneighbors = model.kneighbors
    hamiltonian_overlap = if isnothing(hp.hamiltonian_bloch)
        any(_has_nan_or_partial_nan, model.eigenvalues) && throw(
            ArgumentError(
                "`HamiltonianPosition` cannot use `model.eigenvalues` because the model " *
                    "is in a rotated (non-eigen) Bloch frame whose eigenvalue derivatives " *
                    "are undefined (`NaN`). Pass `hamiltonian_bloch` (e.g. from " *
                    "`subspace_hamiltonian`) to `TightBindingModel` or `HamiltonianPosition(H_sub)`."
            )
        )
        _hamiltonian_times_position_kspace(
            model.overlaps,
            kneighbors.kpb_k,
            kneighbors.kpb_G,
            model.eigenvalues,
        )
    else
        _hamiltonian_times_position_kspace(
            model.overlaps,
            kneighbors.kpb_k,
            kneighbors.kpb_G,
            hp.hamiltonian_bloch,
        )
    end
    wannier_hamiltonian_overlap = transform_gauge(
        hamiltonian_overlap, kneighbors.kpb_k, model.gauges
    )

    n_wann = n_wannier(model)
    n_kpts = n_kpoints(model)
    T = promote_type(
        eltype(wannier_hamiltonian_overlap),
        Complex{real(eltype(kneighbors.kstencil.bweights))},
        Complex{real(eltype(eltype(kneighbors.kstencil.bvectors)))},
    )
    values = zeros(T, n_wann, n_wann, 3, n_kpts)
    # the stencil's b-vectors, the same at every kpoint (see the note on kpoint
    # coordinate precision in the `KSpaceStencil` docstring)
    for ik in 1:n_kpts
        for neighbor_index in 1:n_bvectors(model)
            neighbor_vector = kneighbors.kstencil.bvectors[neighbor_index]
            weight = kneighbors.kstencil.bweights[neighbor_index]
            matrix = view(
                wannier_hamiltonian_overlap,
                :,
                :,
                neighbor_index,
                ik,
            )
            for component_index in 1:3
                view(values, :, :, component_index, ik) .+=
                    (im * weight * neighbor_vector[component_index]) .* matrix
            end
        end
    end
    return values
end

"""
    PositionHamiltonianPosition(uHu; force_hermiticity = true)

Construct the Wannier-gauge matrix elements
``\\langle\\mathbf{0}m|r_\\alpha H(r_\\beta-R_\\beta)|\\mathbf{R}n\\rangle``
needed by [`OrbitalMagnetization`](@ref). `uHu` is the neighbor-pair matrix
returned as `read_uHu(path).uHu`, which indexes the neighbors of each kpoint
in the per-kpoint order of wannier90 ([`w90_bvector_order`](@ref)); it is
matched to the b-vectors of the model's stencil. Supply the recipe as the
`:position_hamiltonian_position` entry of `TightBindingModel(...;
operators = ...)`.

# Fields
$(FIELDS)
"""
struct PositionHamiltonianPosition{U}
    """neighbor-pair matrix `read_uHu(path).uHu`: per kpoint, an
    `n_bvectors × n_bvectors` table of `n_bands × n_bands` matrices, with
    neighbors in the per-kpoint order of wannier90"""
    uHu::U

    """if set, make the matrix elements Hermitian: each (α, β) block with
    β ≤ α is overwritten by the adjoint of the (β, α) block"""
    force_hermiticity::Bool
end

function PositionHamiltonianPosition(
        uHu;
        force_hermiticity::Bool = default_w90_berry_duHdu_force_hermiticity(),
    )
    return PositionHamiltonianPosition(uHu, force_hermiticity)
end

_operator_description(::PositionHamiltonianPosition) = (;
    law = _PositionHamiltonianPositionLaw(), hermitian = false,
)

function _validate_operator_input(
        name::Symbol,
        operator::PositionHamiltonianPosition,
        n_bands::Integer,
        n_kpts::Integer,
    )
    uHu = operator.uHu
    length(uHu) == n_kpts || throw(
        DimensionMismatch(
            "operator :$name needs $n_kpts uHu k points, got $(length(uHu))",
        ),
    )
    for neighbor_pairs in uHu
        size(neighbor_pairs, 1) == size(neighbor_pairs, 2) || throw(
            DimensionMismatch("operator :$name needs square neighbor-pair tables"),
        )
        for matrix in neighbor_pairs
            size(matrix) == (n_bands, n_bands) || throw(
                DimensionMismatch(
                    "operator :$name uHu matrices must have size " *
                        "($n_bands, $n_bands)",
                ),
            )
        end
    end
    return nothing
end

function _hermitize_position_hamiltonian_position!(values::AbstractArray)
    n_wann = size(values, 1)
    n_kpts = size(values, 5)
    for ik in 1:n_kpts
        for column in 1:n_wann, row in 1:n_wann
            for first_component in 1:3, second_component in 1:first_component
                values[row, column, first_component, second_component, ik] =
                    conj(
                    values[
                        column,
                        row,
                        second_component,
                        first_component,
                        ik,
                    ],
                )
            end
        end
    end
    return values
end

function _transform_operator_input(
        operator::PositionHamiltonianPosition,
        model::Model,
    )
    kneighbors = model.kneighbors
    number_neighbors = n_bvectors(model)
    all(
        size(neighbor_pairs) == (number_neighbors, number_neighbors)
            for neighbor_pairs in operator.uHu
    ) || throw(
        DimensionMismatch(
            "uHu neighbor-pair tables must have size " *
                "($number_neighbors, $number_neighbors)",
        ),
    )

    n_wann = n_wannier(model)
    n_kpts = n_kpoints(model)
    sample = first(first(operator.uHu))
    T = promote_type(eltype(sample), eltype(model.gauges))
    values = zeros(T, n_wann, n_wann, 3, 3, n_kpts)
    # position of each stencil b-vector in the wannier90 order of the uHu file
    file_position = mapslices(invperm, w90_bvector_order(kneighbors); dims = 1)
    for ik in 1:n_kpts
        for second_neighbor in 1:number_neighbors, first_neighbor in 1:number_neighbors
            first_kpoint = kneighbors.kpb_k[first_neighbor, ik]
            second_kpoint = kneighbors.kpb_k[second_neighbor, ik]
            # the stencil's b-vectors, the same at every kpoint
            first_vector = kneighbors.kstencil.bvectors[first_neighbor]
            second_vector = kneighbors.kstencil.bvectors[second_neighbor]
            first_gauge = view(model.gauges, :, :, first_kpoint)
            second_gauge = view(model.gauges, :, :, second_kpoint)
            rotated =
                first_gauge' *
                operator.uHu[ik][
                file_position[first_neighbor, ik],
                file_position[second_neighbor, ik],
            ] *
                second_gauge
            weight =
                kneighbors.kstencil.bweights[first_neighbor] *
                kneighbors.kstencil.bweights[second_neighbor]
            for second_component in 1:3, first_component in 1:3
                factor =
                    weight *
                    first_vector[first_component] *
                    second_vector[second_component]
                view(
                    values,
                    :,
                    :,
                    first_component,
                    second_component,
                    ik,
                ) .+= factor .* rotated
            end
        end
    end
    operator.force_hermiticity &&
        _hermitize_position_hamiltonian_position!(values)
    return values
end
