export riemannian_gradient!, project_horizontal!, project_stiefel_horizontal!,
    solve_gauge_sensitivity, GaugeSensitivityResult, GaugeSensitivityError,
    gauge_hessian_extremes
export berry_phase_polarization, wannier_center_polarization

# Internal extension hooks shared by WannierForwardDiffExt and WannierChainRulesExt
function _build_hvp_workspace end
function _fork_hvp_workspace end
function _riemannian_hvp_isolated! end
function _riemannian_hvp_stiefel! end
function _riemannian_hvp_ibz! end

const DEFAULT_IFT_MINIMUM_ITERATIONS = 64

_imaglog_det(A::AbstractMatrix{<:Complex}) = imaglog(det(Matrix(A)))

"""
    GaugeSensitivityResult

Result returned by [`solve_gauge_sensitivity`](@ref) for the Riemannian Implicit
Function Theorem linear system on the horizontal gauge tangent space.

When `preconditioner === nothing`, `smallest_ritz_eigenvalue` and
`largest_ritz_eigenvalue` are Lanczos Ritz estimates of the extreme eigenvalues
of the horizontal Riemannian Hessian ``\\operatorname{Hess}_\\perp \\Omega(U^\\star)``
on the explored Krylov subspace; when a preconditioner ``P`` is supplied, they
estimate the extreme eigenvalues of the preconditioned operator ``P^{-1} \\operatorname{Hess}_\\perp \\Omega(U^\\star)``.

# Fields
$(FIELDS)
"""
struct GaugeSensitivityResult{A, T <: Real}
    """horizontal tangent solution (`W_star` with `dU_star = U_star * W_star` for isolated bands, or ambient `dU_star` for entangled bands)"""
    solution::A

    """Euclidean residual norm of the horizontal Riemannian Hessian system"""
    residual_norm::T

    """number of Conjugate Gradient iterations taken"""
    iterations::Int

    """whether the linear solver converged within `rtol`/`atol` at positive curvature"""
    converged::Bool

    """Lanczos Ritz estimate of the smallest extreme eigenvalue on the CG Krylov subspace"""
    smallest_ritz_eigenvalue::T

    """Lanczos Ritz estimate of the largest extreme eigenvalue on the CG Krylov subspace"""
    largest_ritz_eigenvalue::T

    """why the solve stopped: `:converged`, `:negative_curvature`, `:iteration_limit`
    or `:breakdown` (the preconditioned iteration lost its search direction)"""
    status::Symbol

    """true relative residual ``\\|b - A x\\| / \\|b\\|`` of the returned solution, where
    ``b`` is the projected right-hand side (`NaN` when the solve did not converge).
    The solver returns the minimum-norm least-squares solution, so this is the fraction
    of ``b`` that lies in the null space of the Hessian: it is at rounding level when
    the system is consistent, and of order one when the right-hand side has a
    component along a zero mode."""
    inconsistency::T
end

"""
    GaugeSensitivityError(reason, message)

Thrown by the differentiable `localize` (a `Model` with `ForwardDiff.Dual` entries, or
the `ChainRulesCore` rules) when the derivative of the localized gauge cannot be
trusted. `reason` is one of

- `:primal_not_stationary`: the localization stopped with a gradient norm above
  `ift_stationarity_tol`, so the implicit function theorem does not apply;
- `:saddle_point`: `gauge_hessian_extremes` found negative horizontal curvature
  (`λ_min < -ift_minimum_rtol * |λ_max|`), so `U*` is a saddle point (for example a
  symmetry-trapped Palais stationary point) rather than a local minimum;
- `:degenerate_minimum`: `gauge_hessian_extremes` found a vanishing horizontal
  curvature (`|λ_min| <= ift_minimum_rtol * |λ_max|`), so the minimizer has a
  continuous symmetry beyond the per-band phases that a general perturbation can
  lift at second order;
- `:negative_curvature`: the Hessian has negative curvature along the linear-response
  Krylov subspace;
- `:linear_solve_not_converged`: the Hessian system did not reach `ift_rtol`/`ift_atol`
  within `ift_max_iter` iterations;
- `:rhs_not_in_range`: the right-hand side has a component along a zero mode of the
  horizontal Hessian (`inconsistency > ift_consistency_rtol`), either because the
  perturbation breaks a continuous symmetry at first order (forward mode), because
  the downstream loss is not invariant under that symmetry (reverse mode), or because
  `g_tol` was too loose for the gauge to be stationary.

Pass `ift_check_minimum = false` when differentiating along a known symmetry-preserving
perturbation on a symmetric stationary branch or spin-degenerate valley. The keyword
`ift_on_failure` selects what happens on failure:
`:error` (default) throws; `:warn` logs a warning and returns the unreliable derivative;
`:nan` logs a warning and returns a derivative filled with `NaN`, so that everything
computed from it is visibly invalid.
"""
struct GaugeSensitivityError <: Exception
    reason::Symbol
    message::String
end

Base.showerror(io::IO, e::GaugeSensitivityError) =
    print(io, "GaugeSensitivityError(:", e.reason, "): ", e.message)

function _check_ift_on_failure(on_failure::Symbol)
    on_failure in (:error, :warn, :nan) || throw(
        ArgumentError("`ift_on_failure` must be :error, :warn or :nan; got :$on_failure")
    )
    return on_failure
end

"""
Report that a derivative of the localized gauge cannot be trusted, as `on_failure`
asks. Returns `true` when the caller must fill its derivative with `NaN`.
"""
function _ift_failure(on_failure::Symbol, reason::Symbol, message::AbstractString)
    _check_ift_on_failure(on_failure)
    on_failure === :error && throw(GaugeSensitivityError(reason, String(message)))
    consequence = on_failure === :nan ? "the derivative is returned as NaN" :
        "the derivative returned is not reliable"
    @warn "gauge sensitivity (:$reason): $message With `ift_on_failure = :$on_failure` $consequence."
    return on_failure === :nan
end

"""
Localization for the differentiable entry points: tight default tolerances, and the
stationarity of the result is checked, because the implicit function theorem is only
valid at a stationary point. Returns the gauge and whether the derivative must be
filled with `NaN`.
"""
_tighten_solver(s::ManoptTrustRegions, minimum_rtol::Real = 1.0e-8) = ManoptTrustRegions(
    min(s.g_tol, 1.0e-13),
    s.max_iter,
    s.sub_max_iter,
    s.perturbation,
    s.seed,
    s.precondition,
    s.precondition_alpha,
    s.min_overlap,
    s.check_saddle,
    min(s.saddle_tol, 0.1 * Float64(minimum_rtol)),
    s.store_trace,
    0,
)
_tighten_solver(s::ManoptLBFGS, ::Real = 1.0e-8) = ManoptLBFGS(
    min(s.g_tol, 1.0e-13),
    s.max_iter,
    s.memory_size,
    s.perturbation,
    s.seed,
    s.precondition,
    s.precondition_alpha,
    s.min_overlap,
    s.store_trace,
    0,
)
_tighten_solver(s::Solver, ::Real = 1.0e-8) = s

function _localize_for_sensitivity(
        model, obj::Objective, layout::Layout;
        on_failure::Symbol, stationarity_tol::Real, minimum_rtol::Real = 1.0e-8, kwargs...,
    )
    _check_ift_on_failure(on_failure)
    kw = Dict{Symbol, Any}(pairs(kwargs))
    evaluation = pop!(kw, :evaluation, default_evaluation(model, obj, layout))
    solver = pop!(kw, :solver, nothing)
    if isnothing(solver)
        get!(kw, :g_tol, 1.0e-13)
        get!(kw, :spread_tol, 0.0)
        get!(kw, :show_every, 0)
        result = solve(Problem(model, obj, layout; evaluation), OptimLBFGS(; kw...))
    else
        result = solve(Problem(model, obj, layout; evaluation), _tighten_solver(solver, minimum_rtol))
    end
    poisoned = false
    if result.termination_reason === :vanishing_overlap ||
            result.termination_reason === :saddle_point ||
            !(result.gradient_norm <= stationarity_tol)
        poisoned = _ift_failure(
            on_failure,
            result.termination_reason === :saddle_point ? :saddle_point : :primal_not_stationary,
            "the localization stopped after $(result.iterations) iterations " *
                "(:$(result.termination_reason)) with gradient norm " *
                "$(round(result.gradient_norm; sigdigits = 3)) vs `ift_stationarity_tol` = " *
                "$(stationarity_tol), so the gauge is not a valid minimum of the objective. " *
                "Raise `max_iter`, tighten `g_tol`, or choose another initial gauge."
        )
    end
    return result.solution, poisoned
end

"""
Check the outcome of [`solve_gauge_sensitivity`](@ref) for an implicit derivative.
`consistency_rtol` checks whether the right-hand side lies in the range of the
horizontal Hessian: in forward mode (`mode = :forward`) a non-zero null-space
fraction means the perturbation breaks a continuous symmetry at first order; in
reverse mode (`mode = :adjoint`) it means the downstream loss is not invariant under
that symmetry. Note that a perturbation lifting a continuous valley at second order
has a consistent first-order right-hand side and is caught instead by
`_check_minimum_curvature` (`ift_check_minimum = true`).
Returns whether the derivative must be filled with `NaN`.
"""
function _check_sensitivity_solve(
        res::GaugeSensitivityResult,
        on_failure::Symbol;
        consistency_rtol::Union{Nothing, Real} = nothing,
        mode::Symbol = :forward,
        preconditioned::Bool = false,
        isolated::Bool = true,
    )
    if res.status === :negative_curvature
        return _ift_failure(
            on_failure, :negative_curvature,
            "the Hessian has negative curvature (Ritz value " *
                "$(round(res.smallest_ritz_eigenvalue; sigdigits = 4))) along the response " *
                "direction, so the gauge is a saddle point and not a local minimum. " *
                "Restart the localization from another initial gauge."
        )
    elseif !res.converged
        precond_hint = !preconditioned ? ", or pass `ift_precondition = true`" : ""
        return _ift_failure(
            on_failure, :linear_solve_not_converged,
            "the Hessian solve stopped after $(res.iterations) iterations (:$(res.status)) " *
                "with residual norm $(round(res.residual_norm; sigdigits = 3)). " *
                "Raise `ift_max_iter`$(precond_hint)."
        )
    elseif !isnothing(consistency_rtol) && !(res.inconsistency <= consistency_rtol)
        cause = mode === :adjoint ?
            "the downstream loss is not invariant under a continuous symmetry of the " *
            "minimizer (or `g_tol` was too loose for the gauge to be stationary)" :
            "the minimizer is continuously degenerate and the perturbation does not " *
            "preserve that degeneracy at first order (or `g_tol` was too loose for the " *
            "gauge to be stationary)"
        return _ift_failure(
            on_failure, :rhs_not_in_range,
            "a fraction $(round(res.inconsistency; sigdigits = 3)) of the right-hand side lies " *
                "in the null space of the Hessian (`ift_consistency_rtol` = $(consistency_rtol)): " *
                "$cause, so the derivative of the gauge is not defined here."
        )
    end
    return false
end

"""
    $(SIGNATURES)

Project a body-frame gauge tangent array `W` (`n_wannier × n_wannier × n_kpoints`)
onto the horizontal subspace ``\\mathcal{V}_0^\\perp \\subset \\mathfrak{u}(N_{\\mathrm{wann}})^{N_k}``
orthogonal to the ``N_{\\mathrm{wann}}``-dimensional global phase kernel
``W_{nn}(\\mathbf{k}) = i \\varphi_n`` (constant in ``\\mathbf{k}``).
"""
function project_horizontal!(W::AbstractArray{<:Complex, 3})
    nw, _, nk = size(W)
    @inbounds for ik in 1:nk
        Wk = view(W, :, :, ik)
        for n in 1:nw
            Wk[n, n] = im * imag(Wk[n, n])
            for m in (n + 1):nw
                val = 0.5 * (Wk[m, n] - conj(Wk[n, m]))
                Wk[m, n] = val
                Wk[n, m] = -conj(val)
            end
        end
    end
    @inbounds for n in 1:nw
        mean_im = sum(imag(W[n, n, ik]) for ik in 1:nk) / nk
        for ik in 1:nk
            W[n, n, ik] -= im * mean_im
        end
    end
    return W
end

function _build_workspace(model::Model, obj::Objective, layout::Layout = ULayout())
    obj_r = _resolve_objective_guides(model, obj)
    ws = allocate_workspace(model, obj_r, layout, nothing)
    _apply_guiding_centers!(ws, obj_r)
    return ws
end

"""
    $(SIGNATURES)

Evaluate the Riemannian gradient of `obj` on `model` at gauge `U`.

For an isolated manifold (`n_bands == n_wannier`), writes the body-frame
anti-Hermitian Riemannian gradient
``W(\\mathbf{k}) = \\frac{1}{2}\\big(U(\\mathbf{k})^\\dagger G_U(\\mathbf{k}) - G_U(\\mathbf{k})^\\dagger U(\\mathbf{k})\\big) \\in \\mathfrak{u}(N_{\\mathrm{wann}})``
into `W`, projected onto the horizontal subspace ``\\mathcal{V}_0^\\perp``.
"""
function riemannian_gradient!(
        W::AbstractArray{Complex{T}, 3},
        model::Model{T},
        obj::Objective,
        U::AbstractArray{Complex{T}, 3},
        ws::Workspace = _build_workspace(model, obj, ULayout()),
    ) where {T <: Real}
    fg!(nothing, ws.GU, model, obj, U, ws)
    @inbounds for ik in axes(U, 3)
        Uk = view(U, :, :, ik)
        GUk = view(ws.GU, :, :, ik)
        Wk = view(W, :, :, ik)
        mul!(Wk, Uk', GUk)
        Wk .= 0.5 .* (Wk .- Wk')
    end
    return project_horizontal!(W)
end

"""
    project_mfroz_rgrad!(G_riem, GU, U, frozen_states, included_states)

Project an ambient array `GU` (`n_bands × n_wannier × n_kpoints`, which may alias
`G_riem`) orthogonally onto the constrained Stiefel tangent space
``T_U \\mathcal{M}_{\\mathrm{froz}}`` at every k-point:

1. Excluded outer-window rows (`!included_states[b, ik]`) are zeroed.
2. Intra-subspace rotations are projected onto ``U_k \\mathfrak{u}(N_w)``.
3. When `n_bands > n_wannier` and frozen inner-window states exist at `ik`, the
   Grassmannian complement ``Z_k = (I - U_k U_k^\\dagger)\\tilde{G}_k`` is right-projected
   via ``Z_k (I_{N_w} - X_{\\mathrm{froz},k} X_{\\mathrm{froz},k}^\\dagger)`` with
   ``X_{\\mathrm{froz},k} = U_k[\\mathrm{froz}, :]^\\dagger``, enforcing
   ``\\mathrm{d}(U_k U_k^\\dagger) e_b = 0`` for every frozen state ``b``.

Works generically for both floating-point and `ForwardDiff.Dual` element types, so
applying it inside a `Dual` evaluation preserves the exact Weingarten curvature of
both the Stiefel manifold and the frozen-subspace constraint.
"""
function project_mfroz_rgrad!(
        G_riem::AbstractArray{<:Complex, 3},
        GU::AbstractArray{<:Complex, 3},
        U::AbstractArray{<:Complex, 3},
        frozen_states::AbstractMatrix{Bool} = falses(size(U, 1), size(U, 3)),
        included_states::AbstractMatrix{Bool} = trues(size(U, 1), size(U, 3)),
    )
    nb, nw, nk = size(U)
    CT = promote_type(eltype(G_riem), eltype(GU), eltype(U))
    Gk_buf = Matrix{CT}(undef, nb, nw)
    Ut_G = Matrix{CT}(undef, nw, nw)
    Omega_k = Matrix{CT}(undef, nw, nw)
    Z_k = Matrix{CT}(undef, nb, nw)

    @inbounds for ik in 1:nk
        Uk = view(U, :, :, ik)
        for j in 1:nw, b in 1:nb
            Gk_buf[b, j] = included_states[b, ik] ? CT(GU[b, j, ik]) : zero(CT)
        end
        mul!(Ut_G, Uk', Gk_buf)
        for j in 1:nw, i in 1:nw
            Omega_k[i, j] = 0.5 * (Ut_G[i, j] - conj(Ut_G[j, i]))
        end
        if nb > nw
            copyto!(Z_k, Gk_buf)
            mul!(Z_k, Uk, Ut_G, -one(CT), one(CT))
            if any(view(frozen_states, :, ik))
                froz_rows = findall(view(frozen_states, :, ik))
                Xf = Matrix{CT}(Uk[froz_rows, :]')
                ZXf = Z_k * Xf
                mul!(Z_k, ZXf, Xf', -one(CT), one(CT))
            end
            mul!(Gk_buf, Uk, Omega_k)
            Gk_buf .+= Z_k
        else
            mul!(Gk_buf, Uk, Omega_k)
        end
        copyto!(view(G_riem, :, :, ik), Gk_buf)
    end
    return G_riem
end

"""
    $(SIGNATURES)

Project an ambient Stiefel tangent array `dU` (`n_bands × n_wannier × n_kpoints`)
onto the horizontal tangent space ``T_U \\mathcal{M}_{\\mathrm{froz}} \\cap \\mathcal{V}_0^\\perp``,
respecting frozen inner-window states (`frozen_states`), excluded outer-window
states (`!included_states`), and orthogonality to the ``N_w`` constant-in-``\\mathbf{k}``
Wannier phase modes.
"""
function project_stiefel_horizontal!(
        dU::AbstractArray{<:Complex, 3},
        U::AbstractArray{<:Complex, 3},
        frozen_states::AbstractMatrix{Bool} = falses(size(U, 1), size(U, 3)),
        included_states::AbstractMatrix{Bool} = trues(size(U, 1), size(U, 3)),
    )
    nb, nw, nk = size(U)
    project_mfroz_rgrad!(dU, dU, U, frozen_states, included_states)
    RT = real(eltype(dU))
    @inbounds for n in 1:nw
        s = zero(RT)
        for ik in 1:nk, b in 1:nb
            s += imag(conj(U[b, n, ik]) * dU[b, n, ik])
        end
        mean_im = s / nk
        for ik in 1:nk, b in 1:nb
            dU[b, n, ik] -= (im * mean_im) * U[b, n, ik]
        end
    end
    return dU
end

function _stencil_laplacian_filter(model::Model{T}, α::T) where {T <: Real}
    grid = Tuple(kgrid(model))
    lattice = real_lattice(model)
    bvecs = model.kneighbors.kstencil.bvectors
    wb = model.kneighbors.kstencil.bweights
    filter = zeros(T, grid...)
    @inbounds for idx in CartesianIndices(filter)
        m1 = (idx[1] - 1) > (grid[1] ÷ 2) ? (idx[1] - 1 - grid[1]) : (idx[1] - 1)
        m2 = (idx[2] - 1) > (grid[2] ÷ 2) ? (idx[2] - 1 - grid[2]) : (idx[2] - 1)
        m3 = (idx[3] - 1) > (grid[3] ÷ 2) ? (idx[3] - 1 - grid[3]) : (idx[3] - 1)
        R = lattice * Vec3{T}(m1, m2, m3)
        sym = zero(T)
        for ib in eachindex(wb)
            sym += 2 * wb[ib] * (one(T) - cos(dot(bvecs[ib], R)))
        end
        filter[idx] = one(T) + max(zero(T), sym) / α
    end
    return filter
end

function _axis_step_bpath(kn::KpointNeighbors, grid::NTuple{3, Int}, d::Int)
    nd = grid[d]
    nd <= 1 && return Int[]
    target = ntuple(c -> c == d ? 1 : 0, 3)
    bvecs_f = bvectors(kn; fractional = true)
    steps = [ntuple(c -> round(Int, b[c] * grid[c]), 3) for b in bvecs_f]
    ib_dir = findfirst(==(target), steps)
    ib_dir !== nothing && return Int[ib_dir]
    # BFS on the periodic 3D mesh displacement graph to express +e_d as a short
    # sequence of stencil b-vectors (e.g. 2 hops on FCC/BCC meshes).
    origin = (0, 0, 0)
    queue = Tuple{NTuple{3, Int}, Vector{Int}}[(origin, Int[])]
    visited = Set{NTuple{3, Int}}((origin,))
    head = 1
    while head <= length(queue)
        pos, path = queue[head]
        head += 1
        length(path) >= 4 && continue
        for (ib, s) in enumerate(steps)
            nxt = ntuple(c -> mod(pos[c] + s[c], grid[c]), 3)
            nxt in visited && continue
            npath = vcat(path, ib)
            nxt == target && return npath
            push!(visited, nxt)
            push!(queue, (nxt, npath))
        end
    end
    return Int[]
end

function _unitary_power(H::AbstractMatrix{Complex{T}}, p::T) where {T <: Real}
    # Schur decomposition of a unitary matrix H = Z * T * Z' guarantees Z is unitary
    # to machine precision even at exact eigenvalue degeneracies.
    F = schur(Matrix{Complex{T}}(H))
    n = size(F.T, 1)
    d = Vector{Complex{T}}(undef, n)
    @inbounds for i in 1:n
        d[i] = cis(p * angle(F.T[i, i]))
    end
    return F.Z * Diagonal(d) * F.Z'
end

function _build_bloch_transport_frame(model::Model{T}) where {T <: Real}
    nb, nk = n_bands(model), n_kpoints(model)
    CT = Complex{T}
    grid = Tuple(kgrid(model))
    T_frame = Array{CT, 3}(undef, nb, nb, nk)
    if nk == 1 || nb == 0
        for ik in 1:nk
            T_frame[:, :, ik] .= Matrix{CT}(I, nb, nb)
        end
        return T_frame
    end
    kn, M = model.kneighbors, model.overlaps
    _, xyz_k = kpoint_mappings(kpoints(model), collect(grid))
    bpaths = ntuple(d -> _axis_step_bpath(kn, grid, d), 3)

    function step_overlap(ik_start::Int, path::Vector{Int})
        isempty(path) && return Matrix{CT}(I, nb, nb)
        cur = ik_start
        P = Matrix{CT}(view(M, :, :, path[1], cur))
        cur = kn.kpb_k[path[1], cur]
        for j in 2:length(path)
            ib = path[j]
            P = P * view(M, :, :, ib, cur)
            cur = kn.kpb_k[ib, cur]
        end
        return P
    end

    function transport_line!(coords_of, n_axis::Int, path::Vector{Int}, T_start::Matrix{Complex{T}})
        if n_axis == 1
            T_frame[:, :, coords_of(1)] .= T_start
            return
        end
        T_raw = Vector{Matrix{CT}}(undef, n_axis + 1)
        T_raw[1] = T_start
        for j in 1:n_axis
            ik_j = coords_of(j)
            M_step = step_overlap(ik_j, path)
            T_raw[j + 1] = lowdin_orthonormalize(M_step' * T_raw[j])
        end
        H_hol = T_raw[n_axis + 1]' * T_raw[1]
        F_hol = schur(Matrix{CT}(H_hol))
        θ = T[angle(F_hol.T[i, i]) for i in 1:nb]
        inv_n = inv(T(n_axis))
        for j in 1:n_axis
            if j == 1
                T_frame[:, :, coords_of(1)] .= T_raw[1]
            else
                frac = T(j - 1) * inv_n
                Hp = F_hol.Z * Diagonal(cis.(frac .* θ)) * F_hol.Z'
                T_frame[:, :, coords_of(j)] .= T_raw[j] * Hp
            end
        end
        return
    end

    I_nb = Matrix{CT}(I, nb, nb)
    transport_line!(i1 -> xyz_k[i1, 1, 1], grid[1], bpaths[1], I_nb)
    for i1 in 1:grid[1]
        transport_line!(i2 -> xyz_k[i1, i2, 1], grid[2], bpaths[2], T_frame[:, :, xyz_k[i1, 1, 1]])
    end
    for i1 in 1:grid[1], i2 in 1:grid[2]
        transport_line!(i3 -> xyz_k[i1, i2, i3], grid[3], bpaths[3], T_frame[:, :, xyz_k[i1, i2, 1]])
    end
    return T_frame
end

function _apply_mesh_filter!(
        out::AbstractArray{Complex{T}, 3},
        filter::Array{T, 3},
        kperm::Vector{Int},
        g::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    X = similar(g, size(g, 1), size(g, 2), size(filter)...)
    Xf = reshape(X, size(g, 1), size(g, 2), :)
    @inbounds for (l, ik) in enumerate(kperm)
        copyto!(view(Xf, :, :, l), view(g, :, :, ik))
    end
    Ĝ = _mesh_dft(X, false)
    Ĝ ./= reshape(filter, 1, 1, size(filter)...)
    Y = reshape(_mesh_dft(Ĝ, true), size(g, 1), size(g, 2), :)
    @inbounds for (l, ik) in enumerate(kperm)
        copyto!(view(out, :, :, ik), view(Y, :, :, l))
    end
    return out
end

function _project_z_sector!(
        Z::AbstractArray{Complex{T}, 3},
        U::AbstractArray{Complex{T}, 3},
        frozen::AbstractMatrix{Bool},
        included::AbstractMatrix{Bool},
        UtZ::Matrix{Complex{T}},
        Pf::Matrix{Complex{T}},
        Z_tmp::Matrix{Complex{T}},
    ) where {T <: Real}
    nb, nw, nk = size(U)
    CT = Complex{T}
    @inbounds for ik in 1:nk
        Uk = view(U, :, :, ik)
        Zk = view(Z, :, :, ik)
        for j in 1:nw, b in 1:nb
            included[b, ik] || (Zk[b, j] = zero(CT))
        end
        mul!(UtZ, Uk', Zk)
        mul!(Zk, Uk, UtZ, -one(CT), one(CT))
        has_froz = false
        for b in 1:nb
            if frozen[b, ik]
                has_froz = true
                break
            end
        end
        if has_froz
            fill!(Pf, zero(CT))
            for b in 1:nb
                frozen[b, ik] || continue
                for j in 1:nw, i in 1:nw
                    Pf[i, j] += conj(Uk[b, i]) * Uk[b, j]
                end
            end
            mul!(Z_tmp, Zk, Pf)
            Zk .-= Z_tmp
            for j in 1:nw, b in 1:nb
                frozen[b, ik] && (Zk[b, j] = zero(CT))
            end
        end
        for j in 1:nw, b in 1:nb
            included[b, ik] || (Zk[b, j] = zero(CT))
        end
    end
    return Z
end

struct _EntangledBlockPreconditioner{T <: Real}
    lap::LaplacianPreconditioner{T}
    filter_Z::Array{T, 3}
    T_frame::Array{Complex{T}, 3}
    U_ref::Array{Complex{T}, 3}
    frozen::Matrix{Bool}
    included::Matrix{Bool}
    W_in::Array{Complex{T}, 3}
    W_out::Array{Complex{T}, 3}
    Z_buf::Array{Complex{T}, 3}
    UtZ::Matrix{Complex{T}}
    Pf::Matrix{Complex{T}}
    Z_tmp::Matrix{Complex{T}}
    horizontal::Bool
end

function _EntangledBlockPreconditioner(
        model::Model{T}, U::AbstractArray{Complex{T}, 3}, alpha::Real; horizontal::Bool = true
    ) where {T <: Real}
    α = max(T(alpha), T(1.0e-6))
    nb, nw, nk = size(U)
    CT = Complex{T}
    T_frame = nb > nw ? _build_bloch_transport_frame(model) : Array{CT, 3}(undef, 0, 0, 0)
    return _EntangledBlockPreconditioner{T}(
        LaplacianPreconditioner(model, α),
        _stencil_laplacian_filter(model, α),
        T_frame,
        Array{CT, 3}(U),
        Matrix{Bool}(model.frozen_states),
        Matrix{Bool}(model.included_states),
        zeros(CT, nw, nw, nk),
        zeros(CT, nw, nw, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nw, nw),
        zeros(CT, nw, nw),
        zeros(CT, nb, nw),
        horizontal,
    )
end

function _apply_entangled_precond!(
        out::AbstractArray{Complex{T}, 3}, P::_EntangledBlockPreconditioner{T},
        U::AbstractArray{Complex{T}, 3}, V::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    nb, nw, nk = size(U)
    CT = Complex{T}
    @inbounds for ik in 1:nk
        Uk, Vk, Wk = view(U, :, :, ik), view(V, :, :, ik), view(P.W_in, :, :, ik)
        mul!(Wk, Uk', Vk)
        if !P.horizontal
            for j in 1:nw, i in 1:nw
                Wk[i, j] = T(0.5) * (Wk[i, j] - conj(Wk[j, i]))
            end
        end
    end
    P.horizontal && project_horizontal!(P.W_in)
    ldiv!(P.W_out, P.lap, P.W_in)
    if P.horizontal
        project_horizontal!(P.W_out)
    else
        @inbounds for ik in 1:nk
            Wk = view(P.W_out, :, :, ik)
            for j in 1:nw, i in 1:nw
                Wk[i, j] = T(0.5) * (Wk[i, j] - conj(Wk[j, i]))
            end
        end
    end
    if nb > nw
        copyto!(P.Z_buf, V)
        _project_z_sector!(P.Z_buf, U, P.frozen, P.included, P.UtZ, P.Pf, P.Z_tmp)
        @inbounds for ik in 1:nk
            mul!(view(out, :, :, ik), view(P.T_frame, :, :, ik)', view(P.Z_buf, :, :, ik))
        end
        _apply_mesh_filter!(P.Z_buf, P.filter_Z, P.lap.kperm, out)
        @inbounds for ik in 1:nk
            mul!(view(out, :, :, ik), view(P.T_frame, :, :, ik), view(P.Z_buf, :, :, ik))
        end
        _project_z_sector!(out, U, P.frozen, P.included, P.UtZ, P.Pf, P.Z_tmp)
    else
        fill!(out, zero(CT))
    end
    @inbounds for ik in 1:nk
        mul!(view(out, :, :, ik), view(U, :, :, ik), view(P.W_out, :, :, ik), one(CT), one(CT))
    end
    return out
end

LinearAlgebra.ldiv!(out::AbstractArray{Complex{T}, 3}, P::_EntangledBlockPreconditioner{T}, V::AbstractArray{Complex{T}, 3}) where {T <: Real} =
    _apply_entangled_precond!(out, P, P.U_ref, V)

function _lanczos_ritz_extremes(αs::Vector{Float64}, βs::Vector{Float64})
    isempty(αs) && return (NaN, NaN)
    m = min(length(αs), length(βs) + 1)
    m == 0 && return (NaN, NaN)
    (all(isfinite, view(αs, 1:m)) && all(isfinite, view(βs, 1:(m - 1)))) || return (NaN, NaN)
    m == 1 && return (αs[1], αs[1])
    T_mat = SymTridiagonal(view(αs, 1:m), view(βs, 1:(m - 1)))
    vals = eigvals(T_mat)
    return (first(vals), last(vals))
end

"Symmetric orthogonal Givens reflection `[c s; s -c] * [a; b] = [r; 0]`, `r >= 0` (Choi–Paige–Saunders 2011)."
@inline function _sym_ortho(a::T, b::T) where {T <: AbstractFloat}
    if iszero(b)
        return (iszero(a) ? one(T) : copysign(one(T), a)), zero(T), abs(a)
    elseif iszero(a)
        return zero(T), copysign(one(T), b), abs(b)
    elseif abs(b) >= abs(a)
        τ = a / b
        s = copysign(inv(sqrt(one(T) + τ * τ)), b)
        c = s * τ
        return c, s, b / s
    else
        τ = b / a
        c = copysign(inv(sqrt(one(T) + τ * τ)), a)
        s = c * τ
        return c, s, a / c
    end
end

"O(m) zero-allocation Sturm pivot check: true iff `SymTridiagonal(αs, βs)` has an eigenvalue `< -tol`."
function _sturm_has_negative_eigenvalue(αs::Vector{Float64}, βs::Vector{Float64}, tol::Float64)
    m = length(αs)
    m == 0 && return false
    q = αs[1] + tol
    q < 0.0 && return true
    @inbounds for i in 2:m
        denom = abs(q) < floatmin(Float64) ? copysign(floatmin(Float64), q) : q
        b = βs[i - 1]
        q = (αs[i] + tol) - (b * b) / denom
        q < 0.0 && return true
    end
    return false
end

@inline _qlp_inv_diag(γ::Float64, cutoff::Float64) = abs(γ) > cutoff ? 1.0 / γ : 0.0

"""
Short-recurrence `O(1)`-memory MINRES-QLP (Choi, Paige & Saunders, SIAM J. Sci. Comput.
33, 1810, 2011) on the horizontal gauge tangent space, recording scalar Lanczos
coefficients `(lanczos_α, lanczos_β)` without storing the `O(max_iter)` Krylov basis.
"""
function _minres_qlp_solve!(
        W::AbstractArray{Complex{T}, 3},
        apply_A!::F1,
        b_rhs::AbstractArray{Complex{T}, 3},
        project!::F2,
        lanczos_α::Vector{Float64},
        lanczos_β::Vector{Float64};
        rtol::Real = 1.0e-12,
        atol::Real = 1.0e-14,
        max_iter::Integer = 500,
        check_negative::Bool = true,
        warn::Bool = true,
    ) where {T <: Real, F1, F2}
    fill!(W, zero(Complex{T}))
    empty!(lanczos_α)
    empty!(lanczos_β)

    r2 = project!(copy(b_rhs))
    β1 = Float64(sqrt(real(dot(r2, r2))))
    if β1 <= Float64(atol)
        return zero(T), 0, true, false
    end
    tol = max(Float64(atol), Float64(rtol) * β1)

    r1 = zero(W)
    r3 = similar(W)
    v_k = similar(W)
    v_tilde = similar(W)
    W_base = zero(W)
    w_km2 = zero(W)
    w_km1 = zero(W)
    w_k = zero(W)

    β = β1
    β_old = 1.0
    c_km2, s_km2 = -1.0, 0.0
    c_km1, s_km1 = -1.0, 0.0
    τ_tilde = β1
    τ_km2, τ_km1 = 0.0, 0.0

    γ_km2, γ_km1 = 0.0, 0.0
    η_km2, η_km1, η_k = 0.0, 0.0, 0.0
    θ_km2, θ_km1, θ_k = 0.0, 0.0, 0.0
    μ_km4, μ_km3, μ_km2 = 0.0, 0.0, 0.0

    Anorm2 = 0.0
    gmin = Inf
    gmin_perm = Inf
    iters = 0

    for k in 1:max_iter
        iters = k
        v_k .= (inv(T(β))) .* r2
        apply_A!(r3, v_k)
        k > 1 && (r3 .-= T(β / β_old) .* r1)
        α = Float64(real(dot(v_k, r3)))
        r3 .-= T(α / β) .* r2
        project!(r3)
        copyto!(r1, r2)
        copyto!(r2, r3)
        β_old = β
        β = Float64(sqrt(real(dot(r2, r2))))

        k > 1 && push!(lanczos_β, β_old)
        push!(lanczos_α, α)

        scale_cur = max(sqrt(Anorm2 + α * α + β * β), floatmin(Float64))
        if check_negative && _sturm_has_negative_eigenvalue(lanczos_α, lanczos_β, 100 * eps(Float64) * scale_cur)
            λ_min_k, _ = _lanczos_ritz_extremes(lanczos_α, lanczos_β)
            warn && @warn(
                "solve_gauge_sensitivity encountered negative horizontal Hessian curvature " *
                    "(Rayleigh quotient = $(round(λ_min_k; sigdigits = 4))) at iteration $k: " *
                    "U* is likely a saddle point rather than a strict local minimum. " *
                    "Warm-start from a strict minimizer or pass a positive `shift`."
            )
            return T(abs(τ_tilde)), k, false, true
        end

        ϵ_k = k >= 3 ? s_km2 * β_old : 0.0
        δ_k2 = k == 1 ? 0.0 : (-c_km1 * c_km2 * β_old + s_km1 * α)
        γ_k1 = k == 1 ? α : (-s_km1 * c_km2 * β_old - c_km1 * α)

        Anorm2 += α * α + β * β + (k > 1 ? β_old * β_old : 0.0)
        Anorm = max(sqrt(Anorm2), floatmin(Float64))
        Acond_est = (isfinite(gmin) && gmin > 0.0) ? Anorm / gmin : 1.0
        cutoff = max(1000.0 * eps(Float64) * min(Acond_est, 1.0e4), 1.0e-10) * Anorm

        c_k, s_k, γ_k2 = _sym_ortho(γ_k1, β)
        τ_k = c_k * τ_tilde
        τ_tilde = s_k * τ_tilde

        copyto!(v_tilde, v_k)
        δ_k3 = δ_k2
        γ_k3 = γ_k2
        θ_k = 0.0
        if k >= 3
            cr1, sr1, γ_km2 = _sym_ortho(γ_km2, ϵ_k)
            @inbounds for idx in eachindex(w_km2)
                w_old = w_km2[idx]
                vt = v_tilde[idx]
                w_km2[idx] = cr1 * w_old + sr1 * vt
                v_tilde[idx] = sr1 * w_old - cr1 * vt
            end
            η_km1_new = cr1 * η_km1 + sr1 * δ_k2
            δ_k3 = sr1 * η_km1 - cr1 * δ_k2
            η_km1 = η_km1_new
            θ_k = sr1 * γ_k2
            γ_k3 = -cr1 * γ_k2
            abs(γ_km2) > cutoff && (gmin_perm = min(gmin_perm, abs(γ_km2)))
        end
        if k >= 2
            cr2, sr2, γ_km1 = _sym_ortho(γ_km1, δ_k3)
            @inbounds for idx in eachindex(w_km1)
                w_old = w_km1[idx]
                vt = v_tilde[idx]
                w_km1[idx] = cr2 * w_old + sr2 * vt
                w_k[idx] = sr2 * w_old - cr2 * vt
            end
            η_k = sr2 * γ_k3
            γ_k_mid = -cr2 * γ_k3
        else
            copyto!(w_k, v_tilde)
            η_k = 0.0
            γ_k_mid = γ_k3
        end

        gmin = gmin_perm
        k >= 2 && abs(γ_km1) > cutoff && (gmin = min(gmin, abs(γ_km1)))
        abs(γ_k_mid) > cutoff && (gmin = min(gmin, abs(γ_k_mid)))

        ls_null_tol = sqrt(eps(Float64)) * Anorm
        if k >= 3
            num_km2 = τ_km2 - η_km2 * μ_km3 - θ_km2 * μ_km4
            eff_cut_km2 = abs(num_km2) > 10.0 * tol ? max(cutoff, ls_null_tol) : cutoff
            μ_km2 = num_km2 * _qlp_inv_diag(γ_km2, eff_cut_km2)
            W_base .+= T(μ_km2) .* w_km2
        end
        μ_km1_tent = if k >= 2
            num_km1 = τ_km1 - η_km1 * μ_km2 - θ_km1 * μ_km3
            eff_cut_km1 = abs(num_km1) > 10.0 * tol ? max(cutoff, ls_null_tol) : cutoff
            num_km1 * _qlp_inv_diag(γ_km1, eff_cut_km1)
        else
            0.0
        end
        num_k = τ_k - η_k * μ_km1_tent - θ_k * μ_km2
        incons_null_step = abs(num_k) > 10.0 * tol && abs(γ_k_mid) <= ls_null_tol
        eff_cut_k = incons_null_step ? max(cutoff, ls_null_tol) : cutoff
        μ_k_tent = num_k * _qlp_inv_diag(γ_k_mid, eff_cut_k)

        if k == 1
            W .= T(μ_k_tent) .* w_k
        else
            W .= W_base .+ T(μ_km1_tent) .* w_km1 .+ T(μ_k_tent) .* w_k
        end
        project!(W)

        if abs(τ_tilde) <= tol || β <= ls_null_tol || incons_null_step
            apply_A!(r3, W)
            r3 .= b_rhs .- r3
            true_res = Float64(sqrt(real(dot(r3, r3))))
            if true_res <= tol || β <= 1.0e-10 * Anorm || (abs(τ_tilde) <= 0.1 * tol && true_res <= max(10.0 * tol, 1.0e-6 * β1))
                return T(true_res), k, true, false
            end
            apply_A!(v_tilde, r3)
            Ar_true = Float64(sqrt(real(dot(v_tilde, v_tilde))))
            if Ar_true <= 10.0 * ls_null_tol * max(true_res, eps(Float64))
                return T(true_res), k, true, false
            end
        end

        k >= 2 && ((μ_km4, μ_km3) = (μ_km3, μ_km2))
        copyto!(w_km2, w_km1)
        copyto!(w_km1, w_k)
        γ_km2, γ_km1 = γ_km1, γ_k_mid
        η_km2, η_km1 = η_km1, η_k
        θ_km2, θ_km1 = θ_km1, θ_k
        τ_km2, τ_km1 = τ_km1, τ_k
        c_km2, s_km2 = c_km1, s_km1
        c_km1, s_km1 = c_k, s_k
    end

    return T(abs(τ_tilde)), iters, false, false
end

"""
    $(SIGNATURES)

Solve the horizontal Riemannian Hessian linear system
``\\big(\\Pi_{\\mathcal{V}_0^\\perp} \\operatorname{Hess}_{\\mathcal{M}} \\Omega(U^\\star) \\Pi_{\\mathcal{V}_0^\\perp} + \\sigma I\\big)[W^\\star] = \\Pi_{\\mathcal{V}_0^\\perp}(\\mathrm{rhs})``
using short-recurrence `O(1)`-memory MINRES-QLP (when `preconditioner === nothing`) or
preconditioned Conjugate Gradient (PCG, when `preconditioner` is supplied) with
Lanczos Ritz eigenvalue estimation.

`hvp!(HW, W)` writes the horizontal Hessian-vector product ``\\operatorname{Hess}_{\\mathcal{M}}\\Omega(U^\\star)[W]``
into `HW`. If `preconditioner` is provided (e.g. [`LaplacianPreconditioner`](@ref)),
it is applied via `ldiv!(z, preconditioner, r)` followed by `project!`.
"""
function solve_gauge_sensitivity(
        hvp!::Function,
        rhs::AbstractArray{Complex{T}, 3};
        project!::Function = project_horizontal!,
        preconditioner = nothing,
        rtol::Real = 1.0e-12,
        atol::Real = 1.0e-14,
        max_iter::Integer = 500,
        shift::Real = 0.0,
        warn::Bool = true,
    ) where {T <: Real}
    W = zeros(Complex{T}, size(rhs))
    r = project!(copy(rhs))
    r0_norm = sqrt(real(dot(r, r)))
    if r0_norm <= atol
        return GaugeSensitivityResult(W, r0_norm, 0, true, T(NaN), T(NaN), :converged, zero(T))
    end
    tol = max(T(atol), T(rtol) * r0_norm)

    α_cg_prev = NaN
    β_cg_prev = 0.0
    lanczos_α = Float64[]
    lanczos_β = Float64[]

    iters = 0
    converged = false
    negative_curvature = false
    r_norm = r0_norm
    inconsistency = T(NaN)

    apply_A!(out, x) = begin
        project!(x)
        hvp!(out, x)
        if !iszero(shift)
            out .+= shift .* x
        end
        project!(out)
    end

    if isnothing(preconditioner)
        w0 = similar(r)
        apply_A!(w0, r)
        w0_norm = sqrt(real(dot(w0, w0)))
        rw0 = real(dot(r, w0))
        scale0 = max(one(T), w0_norm / r0_norm)
        rayleigh0 = rw0 / (r0_norm^2)
        if rayleigh0 < -100 * eps(T) * scale0
            negative_curvature = true
            push!(lanczos_α, Float64(rayleigh0))
            warn && @warn(
                "solve_gauge_sensitivity encountered negative horizontal Hessian curvature " *
                    "(Rayleigh quotient = $(round(rayleigh0; sigdigits = 4))) at iteration 1: " *
                    "U* is likely a saddle point rather than a strict local minimum. " *
                    "Warm-start from a strict minimizer or pass a positive `shift`."
            )
            λ_min, λ_max = _lanczos_ritz_extremes(lanczos_α, lanczos_β)
            return GaugeSensitivityResult(
                W, r_norm, 1, false, T(λ_min), T(λ_max), :negative_curvature, T(NaN),
            )
        end
        if w0_norm <= max(T(atol), 100 * eps(T) * r0_norm)
            # A b = 0: the right-hand side lies entirely in the null space
            return GaugeSensitivityResult(W, zero(T), 1, true, zero(T), zero(T), :converged, one(T))
        end

        r_norm, iters, converged, negative_curvature = _minres_qlp_solve!(
            W, apply_A!, r, project!, lanczos_α, lanczos_β;
            rtol, atol, max_iter, check_negative = true, warn,
        )

        if converged
            apply_A!(w0, W)
            r_true = r .- w0
            inconsistency = sqrt(real(dot(r_true, r_true))) / r0_norm
            # If `r` had a non-zero null-space component `r_true ∈ ker(A)`, `b_ran = A W`
            # lies strictly in `ran(A)`; one consistent pass removes any null-space leak
            # so `W` is the exact minimum-norm Moore–Penrose solution `A⁺ b ⊥ ker(A)`.
            if inconsistency > 100 * max(T(rtol), eps(T))
                rtol_step = max(Float64(rtol), 1.0e-6)
                b_ran = copy(w0)
                g_ran = similar(w0)
                apply_A!(g_ran, r_true)
                if sqrt(real(dot(g_ran, g_ran))) > 10 * eps(T) * max(r0_norm, w0_norm)
                    y_corr = zero(W)
                    _, it_corr, conv_corr, _ = _minres_qlp_solve!(
                        y_corr, apply_A!, g_ran, project!, Float64[], Float64[];
                        rtol = rtol_step, atol = zero(T), max_iter, check_negative = false, warn = false,
                    )
                    if conv_corr
                        b_ran .+= y_corr
                        iters = min(max_iter, iters + it_corr)
                        apply_A!(w0, y_corr)
                        g_ran .-= w0
                        if sqrt(real(dot(g_ran, g_ran))) > 10 * eps(T) * max(r0_norm, w0_norm)
                            dy = zero(W)
                            _, it_c2, conv_c2, _ = _minres_qlp_solve!(
                                dy, apply_A!, g_ran, project!, Float64[], Float64[];
                                rtol = rtol_step, atol = zero(T), max_iter, check_negative = false, warn = false,
                            )
                            if conv_c2
                                b_ran .+= dy
                                iters = min(max_iter, iters + it_c2)
                            end
                        end
                    end
                end
                lanczos_α_clean = Float64[]
                lanczos_β_clean = Float64[]
                _, iters2, conv2, _ = _minres_qlp_solve!(
                    W, apply_A!, b_ran, project!, lanczos_α_clean, lanczos_β_clean;
                    rtol = rtol_step, atol = zero(T), max_iter, check_negative = false, warn = false,
                )
                if conv2
                    dW = zero(W)
                    for _ in 1:3
                        apply_A!(w0, W)
                        res_ran = b_ran .- w0
                        sqrt(real(dot(res_ran, res_ran))) <= tol && break
                        _, it_ref, conv_ref, _ = _minres_qlp_solve!(
                            dW, apply_A!, res_ran, project!, Float64[], Float64[];
                            rtol = rtol_step, atol = zero(T), max_iter, check_negative = false, warn = false,
                        )
                        conv_ref || break
                        W .+= dW
                        project!(W)
                        iters2 += it_ref
                    end
                    apply_A!(w0, W)
                    w0 .= r .- w0
                    r_norm = sqrt(real(dot(w0, w0)))
                    inconsistency = r_norm / r0_norm
                    iters = min(max_iter, iters + iters2)
                end
            else
                r_norm = inconsistency * r0_norm
                if r_norm > tol
                    rtol_step = max(Float64(rtol), 1.0e-6)
                    dW = zero(W)
                    for _ in 1:3
                        r_norm <= tol && break
                        _, it_ref, conv_ref, _ = _minres_qlp_solve!(
                            dW, apply_A!, r_true, project!, Float64[], Float64[];
                            rtol = rtol_step, atol = zero(T), max_iter, check_negative = false, warn = false,
                        )
                        conv_ref || break
                        W .+= dW
                        project!(W)
                        apply_A!(w0, W)
                        r_true .= r .- w0
                        r_norm = sqrt(real(dot(r_true, r_true)))
                        inconsistency = r_norm / r0_norm
                        iters += it_ref
                    end
                    converged = (r_norm <= tol)
                end
            end
        end
    else
        r0 = copy(r)
        z = similar(r)
        ldiv!(z, preconditioner, r)
        project!(z)
        p = copy(z)
        Ap = similar(r)
        rz = real(dot(r, z))

        if isfinite(rz) && rz > 0
            for it in 1:max_iter
                iters = it
                apply_A!(Ap, p)

                p_norm_sq = real(dot(p, p))
                if !(isfinite(p_norm_sq) && p_norm_sq > floatmin(T))
                    converged = (r_norm <= tol)
                    break
                end
                scale = isempty(lanczos_α) ? one(T) : max(one(T), maximum(abs, lanczos_α))
                pAp = real(dot(p, Ap))
                rayleigh = pAp / p_norm_sq
                if !isfinite(rayleigh) || rayleigh <= 100 * eps(T) * scale
                    if isfinite(rayleigh) && rayleigh < -100 * eps(T) * scale
                        negative_curvature = true
                        push!(lanczos_α, Float64(rayleigh))
                        warn && @warn(
                            "solve_gauge_sensitivity encountered negative horizontal Hessian curvature " *
                                "(Rayleigh quotient = $(round(rayleigh; sigdigits = 4))) at iteration $it: " *
                                "U* is likely a saddle point rather than a strict local minimum. " *
                                "Warm-start from a strict minimizer or pass a positive `shift`."
                        )
                    end
                    break
                end
                α = rz / pAp
                isfinite(α) && α > 0 || break
                W .+= α .* p
                r .-= α .* Ap
                project!(r)

                r_norm = sqrt(real(dot(r, r)))
                α_lanczos = (it == 1 || isnan(α_cg_prev)) ? Float64(1 / α) :
                    Float64(1 / α + β_cg_prev / α_cg_prev)
                isfinite(α_lanczos) || break
                push!(lanczos_α, α_lanczos)

                if r_norm <= tol
                    converged = true
                    break
                end

                ldiv!(z, preconditioner, r)
                project!(z)
                rz_new = real(dot(r, z))
                if !(isfinite(rz_new) && rz_new > 0 && isfinite(rz) && rz > 0)
                    break
                end
                β = rz_new / rz
                β_lanczos = Float64(sqrt(β) / α)
                isfinite(β_lanczos) || break
                push!(lanczos_β, β_lanczos)
                α_cg_prev = α
                β_cg_prev = β

                p .= z .+ β .* p
                rz = rz_new
            end
        end
        if converged
            inconsistency = r_norm / r0_norm
        elseif !negative_curvature && iters < max_iter
            # PCG broke down before `max_iter` (the quadratic objective is unbounded below
            # when `r0` has a non-zero component in `ker(A)`). Fall back to short-recurrence
            # MINRES-QLP to recover the minimum-norm least-squares solution `A⁺ r0` and
            # report the exact null-space fraction `inconsistency` (`:rhs_not_in_range`).
            qlp_α = Float64[]
            qlp_β = Float64[]
            r_qlp, it_qlp, conv_qlp, neg_qlp = _minres_qlp_solve!(
                W, apply_A!, r0, project!, qlp_α, qlp_β;
                rtol, atol, max_iter, check_negative = true, warn,
            )
            if neg_qlp
                negative_curvature = true
                lanczos_α = qlp_α
                lanczos_β = qlp_β
            elseif conv_qlp
                apply_A!(Ap, W)
                r .= r0 .- Ap
                r_norm = sqrt(real(dot(r, r)))
                inconsistency = r_norm / r0_norm
                if inconsistency > 100 * max(T(rtol), eps(T))
                    b_ran = copy(Ap)
                    g_ran = similar(Ap)
                    apply_A!(g_ran, r)
                    if sqrt(real(dot(g_ran, g_ran))) > 10 * eps(T) * r0_norm
                        y_corr = zero(W)
                        _, it_corr, conv_corr, _ = _minres_qlp_solve!(
                            y_corr, apply_A!, g_ran, project!, Float64[], Float64[];
                            rtol, atol = zero(T), max_iter, check_negative = false, warn = false,
                        )
                        if conv_corr
                            b_ran .+= y_corr
                            it_qlp += it_corr
                        end
                    end
                    _, it2, conv2, _ = _minres_qlp_solve!(
                        W, apply_A!, b_ran, project!, Float64[], Float64[];
                        rtol, atol = zero(T), max_iter, check_negative = false, warn = false,
                    )
                    if conv2
                        apply_A!(Ap, W)
                        res_ran = b_ran .- Ap
                        if sqrt(real(dot(res_ran, res_ran))) > tol
                            dW = zero(W)
                            _, it_ref, conv_ref, _ = _minres_qlp_solve!(
                                dW, apply_A!, res_ran, project!, Float64[], Float64[];
                                rtol, atol = zero(T), max_iter, check_negative = false, warn = false,
                            )
                            if conv_ref
                                W .+= dW
                                project!(W)
                                it2 += it_ref
                            end
                        end
                        apply_A!(Ap, W)
                        r .= r0 .- Ap
                        r_norm = sqrt(real(dot(r, r)))
                        inconsistency = r_norm / r0_norm
                        it_qlp += it2
                    end
                end
                converged = true
                iters = min(max_iter, iters + it_qlp)
                lanczos_α = qlp_α
                lanczos_β = qlp_β
            end
        end
    end

    if !converged && !negative_curvature && warn
        precond_hint = isnothing(preconditioner) ? " or enable `ift_precondition = true`" : ""
        @warn(
            "solve_gauge_sensitivity did not reach tolerance $(round(tol; sigdigits = 3)) " *
                "within $iters iterations (residual norm = $(round(r_norm; sigdigits = 3))). " *
                "Raise `ift_max_iter`$(precond_hint)."
        )
    end

    status = converged ? :converged : negative_curvature ? :negative_curvature :
        iters >= max_iter ? :iteration_limit : :breakdown
    λ_min, λ_max = _lanczos_ritz_extremes(lanczos_α, lanczos_β)
    return GaugeSensitivityResult(
        W, r_norm, iters, converged, T(λ_min), T(λ_max), status, T(inconsistency),
    )
end

"""
Exact real dimension of the horizontal gauge tangent space
(`T_U M_froz ∩ V_0^⊥` for entangled models, `u(N_w)^{N_k} ∩ V_0^⊥` for isolated models).
"""
function _horizontal_dimension(model::Model, U::AbstractArray{<:Complex, 3}, obj::Objective = MarzariVanderbilt())
    _, nw, nk = size(U)
    (nw == 0 || nk == 0) && return 0
    if _is_grassmann(obj)
        return sum((2 * max(0, count(view(model.included_states, :, ik)) - nw) * max(0, nw - count(view(model.frozen_states, :, ik))) for ik in 1:nk); init = 0)
    end
    if isisolated(model)
        return max(0, nk * nw * nw - nw)
    end
    d = 0
    @inbounds for ik in 1:nk
        n_inc = count(view(model.included_states, :, ik))
        n_froz = count(view(model.frozen_states, :, ik))
        d += nw * nw + 2 * max(0, n_inc - nw) * max(0, nw - n_froz)
    end
    return max(0, d - nw)
end

function _subspace_hessian_extremes(
        hvp!::F1,
        project!::F2,
        d::Int,
        shape::NTuple{3, Int},
        ::Type{T};
        iterations::Integer = 80,
        rng::AbstractRNG = Random.Xoshiro(0x5eed),
        eigenvector::Bool = false,
        early_exit_negative_rtol::Union{Nothing, Real} = nothing,
    ) where {T <: Real, F1, F2}
    if d <= 0 || iterations <= 0
        return eigenvector ?
            (; λ_min = T(NaN), λ_max = T(NaN), v_min = zeros(Complex{T}, shape), residual = T(NaN)) :
            (T(NaN), T(NaN))
    end
    max_steps = min(Int(iterations), d)

    # When the horizontal space itself is tiny (`d <= 32`) and `iterations >= d`,
    # building an orthonormal basis of the full `d`-dimensional space costs the same
    # `d` HVPs as Lanczos while avoiding invariant-subspace breakdown on degenerate
    # eigenspaces and symmetrizing any non-stationary/Γ-half-stencil skew part.
    if d <= 32 && max_steps == d
        basis_full = Array{Complex{T}, 3}[]
        sizehint!(basis_full, d)
        prod(shape) > 512 && for _ in 1:(2 * d)
            length(basis_full) == d && break
            cand = project!(randn(rng, Complex{T}, shape))
            for _ in 1:2, ej in basis_full
                cand .-= real(dot(ej, cand)) .* ej
            end
            project!(cand)
            nrm = sqrt(real(dot(cand, cand)))
            nrm > 100 * eps(T) && push!(basis_full, cand ./ nrm)
        end
        for idx in 1:prod(shape)
            length(basis_full) == d && break
            for part in (one(Complex{T}), Complex{T}(0, 1))
                length(basis_full) == d && break
                cand = zeros(Complex{T}, shape)
                cand[idx] = part
                project!(cand)
                for _ in 1:2, ej in basis_full
                    cand .-= real(dot(ej, cand)) .* ej
                end
                project!(cand)
                nrm = sqrt(real(dot(cand, cand)))
                nrm > 100 * eps(T) && push!(basis_full, cand ./ nrm)
            end
        end
        attempts = 0
        max_attempts = 16 * d + 64
        while length(basis_full) < d && attempts < max_attempts
            attempts += 1
            cand = project!(randn(rng, Complex{T}, shape))
            for _ in 1:2, ej in basis_full
                cand .-= real(dot(ej, cand)) .* ej
            end
            project!(cand)
            nrm = sqrt(real(dot(cand, cand)))
            nrm > 100 * eps(T) && push!(basis_full, cand ./ nrm)
        end
        d_eff = length(basis_full)
        if d_eff == 0
            return eigenvector ?
                (; λ_min = T(NaN), λ_max = T(NaN), v_min = zeros(Complex{T}, shape), residual = T(NaN)) :
                (T(NaN), T(NaN))
        end
        H_mat = zeros(Float64, d_eff, d_eff)
        w_tmp = similar(basis_full[1])
        for j in 1:d_eff
            hvp!(w_tmp, copy(basis_full[j]))
            project!(w_tmp)
            for i in 1:d_eff
                H_mat[i, j] = Float64(real(dot(basis_full[i], w_tmp)))
            end
        end
        H_sym = Symmetric(0.5 .* (H_mat .+ H_mat'))
        if !eigenvector
            vals_d = eigvals(H_sym)
            return (T(first(vals_d)), T(last(vals_d)))
        end
        F_d = eigen(H_sym)
        λ_min, λ_max = T(F_d.values[1]), T(F_d.values[end])
        v_body = zero(w_tmp)
        @inbounds for j in 1:d_eff
            v_body .+= T(F_d.vectors[j, 1]) .* basis_full[j]
        end
        project!(v_body)
        v_body ./= sqrt(real(dot(v_body, v_body)))
        hvp!(w_tmp, copy(v_body))
        project!(w_tmp)
        w_tmp .-= λ_min .* v_body
        return (; λ_min, λ_max, v_min = v_body, residual = T(sqrt(real(dot(w_tmp, w_tmp)))))
    end

    v = project!(randn(rng, Complex{T}, shape))
    v_norm = sqrt(real(dot(v, v)))
    v_attempts = 0
    while v_norm <= floatmin(T) && v_attempts < 64
        v_attempts += 1
        v = project!(randn(rng, Complex{T}, shape))
        v_norm = sqrt(real(dot(v, v)))
    end
    if !(isfinite(v_norm) && v_norm > floatmin(T))
        return eigenvector ?
            (; λ_min = T(NaN), λ_max = T(NaN), v_min = zeros(Complex{T}, shape), residual = T(NaN)) :
            (T(NaN), T(NaN))
    end
    v ./= v_norm

    basis = [v]
    αs = Float64[]
    βs = Float64[]
    w = similar(v)

    for it in 1:max_steps
        hvp!(w, copy(basis[it]))
        project!(w)
        push!(αs, Float64(real(dot(basis[it], w))))
        for _ in 1:2
            for vj in basis
                w .-= real(dot(vj, w)) .* vj
            end
            project!(w)
        end
        β = Float64(sqrt(real(dot(w, w))))
        if !isnothing(early_exit_negative_rtol) && !eigenvector
            vals_it = length(αs) == 1 ? (αs[1], αs[1]) :
                (ev_it = eigvals(SymTridiagonal(αs, βs)); (first(ev_it), last(ev_it)))
            scale_it = max(abs(vals_it[1]), abs(vals_it[2]), Float64(eps(T)))
            vals_it[1] < -Float64(early_exit_negative_rtol) * scale_it && break
        end
        scale_α = max(1.0, maximum(abs, αs))
        (it == max_steps || β <= 100 * eps(Float64) * scale_α) && break
        push!(βs, β)
        v_next = w ./ T(β)
        project!(v_next)
        v_next ./= sqrt(real(dot(v_next, v_next)))
        push!(basis, v_next)
    end

    if !eigenvector
        vals = length(αs) == 1 ? (αs[1], αs[1]) :
            (ev = eigvals(SymTridiagonal(αs, βs)); (first(ev), last(ev)))
        return (T(vals[1]), T(vals[2]))
    end

    if length(αs) == 1
        λ_min, λ_max = T(αs[1]), T(αs[1])
        v_body = copy(basis[1])
    else
        F = eigen(SymTridiagonal(αs, βs))
        λ_min, λ_max = T(F.values[1]), T(F.values[end])
        v_body = zero(v)
        @inbounds for j in eachindex(basis)
            v_body .+= T(F.vectors[j, 1]) .* basis[j]
        end
        project!(v_body)
        v_body ./= sqrt(real(dot(v_body, v_body)))
    end

    hvp!(w, copy(v_body))
    project!(w)
    w .-= λ_min .* v_body
    return (; λ_min, λ_max, v_min = v_body, residual = T(sqrt(real(dot(w, w)))))
end

function _gauge_hessian_extremes(
        hvp_ws,
        model::Model{T},
        obj::Objective,
        U::AbstractArray{Complex{T}, 3};
        iterations::Integer = 80,
        rng::AbstractRNG = Random.Xoshiro(0x5eed),
        eigenvector::Bool = false,
        early_exit_negative_rtol::Union{Nothing, Real} = nothing,
    ) where {T <: Real}
    d = _horizontal_dimension(model, U, obj)
    gr = _is_grassmann(obj)
    isolated = isisolated(model) && !gr
    nw, nk = size(U, 2), size(U, 3)
    shape = isolated ? (nw, nw, nk) : size(U)
    project!(x) = isolated ? project_horizontal!(x) :
        (gr ? project_grassmann_horizontal!(x, U, model.frozen_states, model.included_states) : project_stiefel_horizontal!(x, U, model.frozen_states, model.included_states))
    hvp!(out, x) = isolated ? _riemannian_hvp_isolated!(out, hvp_ws, obj, U, x) :
        _riemannian_hvp_stiefel!(out, hvp_ws, model, obj, U, x)
    res = _subspace_hessian_extremes(
        hvp!, project!, d, shape, T; iterations, rng, eigenvector, early_exit_negative_rtol,
    )
    (eigenvector && isolated && d > 0 && iterations > 0) || return res
    out_amb = similar(U)
    @inbounds for ik in 1:nk
        mul!(view(out_amb, :, :, ik), view(U, :, :, ik), view(res.v_min, :, :, ik))
    end
    return (; res.λ_min, res.λ_max, v_min = out_amb, res.residual)
end

"""
    gauge_hessian_extremes(model, obj = default_objective(model), U = model.gauges;
                           iterations = 80, rng = Random.Xoshiro(0x5eed),
                           eigenvector = false)

Lanczos estimates of the extreme eigenvalues of the Riemannian Hessian of `obj` at the
gauge `U`, on the horizontal tangent space (the per-band phase modes are excluded).
The iteration starts from a random tangent, so every symmetry sector of the Hessian is
sampled; `λ_min` is an upper bound that converges quickly to the lowest eigenvalue, and
is exact once `iterations` reaches the horizontal dimension `d`.

When `d == 0` (for example `n_wannier == 1` at a single k-point), returns `(NaN, NaN)`
(or `NaN` fields when `eigenvector = true`).

When `eigenvector = false` (default), returns `(λ_min, λ_max)`. When `eigenvector = true`,
returns `(; λ_min, λ_max, v_min, residual)` where `v_min` (`size(U)`) is the unit-norm
ambient horizontal Stiefel tangent vector (`dU` with `U_k' dU_k + dU_k' U_k = 0`) of the
lowest Ritz value and `residual = ‖Hess_⊥ Ω(U)[v_min] - λ_min v_min‖`. Stepping along
`U ± η v_min` followed by Stiefel retraction escapes symmetry-trapped saddle points.
Requires `ForwardDiff` to be loaded.
"""
function gauge_hessian_extremes(
        model::Model{T},
        obj::Objective = default_objective(model),
        U::AbstractArray{Complex{T}, 3} = model.gauges;
        iterations::Integer = 80,
        rng::AbstractRNG = Random.Xoshiro(0x5eed),
        eigenvector::Bool = false,
    ) where {T <: Real}
    hvp_ws = _build_hvp_workspace(model, obj, U)
    return _gauge_hessian_extremes(
        hvp_ws, model, obj, U; iterations, rng, eigenvector
    )
end

function _check_extremes_curvature(
        λ_min::T, λ_max::T, minimum_rtol::Real, on_failure::Symbol,
    ) where {T <: Real}
    if !(isfinite(λ_min) && isfinite(λ_max))
        return _ift_failure(
            on_failure, :breakdown,
            "horizontal Hessian curvature check returned non-finite Ritz values " *
                "(λ_min = $λ_min, λ_max = $λ_max) on a positive-dimensional horizontal tangent space.",
        )
    end
    scale = max(abs(λ_max), abs(λ_min), eps(T))
    thresh = T(minimum_rtol) * scale
    if λ_min < -thresh
        return _ift_failure(
            on_failure, :saddle_point,
            "the horizontal Hessian at the converged gauge has negative curvature " *
                "(lowest Lanczos Ritz value $(round(λ_min; sigdigits = 4)), " *
                "largest $(round(λ_max; sigdigits = 4))), so `U*` is a saddle point " *
                "rather than a local minimum. Escape along `gauge_hessian_extremes(...; " *
                "eigenvector = true).v_min` and re-localize, or pass `ift_check_minimum = false` " *
                "if differentiating along a known symmetry-preserving branch."
        )
    elseif λ_min <= thresh
        return _ift_failure(
            on_failure, :degenerate_minimum,
            "the horizontal Hessian at the converged gauge has a near-zero mode " *
                "(lowest Lanczos Ritz value $(round(λ_min; sigdigits = 4)), ratio " *
                "$(round(λ_min / scale; sigdigits = 3)) <= `ift_minimum_rtol` = $(minimum_rtol)), " *
                "so the minimizer is continuously degenerate beyond the per-band phases. " *
                "A general perturbation can shift the minimizer along the valley at second " *
                "order without leaving a first-order residual; pass `ift_check_minimum = false` " *
                "only if the perturbation preserves the degeneracy."
        )
    end
    return false
end

"""
Verify that `U` is a strict local minimum on the horizontal gauge quotient before
applying the implicit function theorem (`ift_check_minimum = true`). Exits immediately
as soon as a negative Ritz value is detected. Returns `true` when `on_failure === :nan`
requires poisoning the output derivative with `NaN`.
"""
function _check_minimum_curvature(
        hvp_ws,
        model::Model{T},
        obj::Objective,
        U::AbstractArray{Complex{T}, 3};
        check_minimum::Bool = true,
        minimum_rtol::Real = 1.0e-8,
        minimum_iterations::Integer = DEFAULT_IFT_MINIMUM_ITERATIONS,
        on_failure::Symbol = :error,
    ) where {T <: Real}
    _check_ift_on_failure(on_failure)
    check_minimum || return false
    _horizontal_dimension(model, U, obj) == 0 && return false

    λ_min, λ_max = _gauge_hessian_extremes(
        hvp_ws, model, obj, U;
        iterations = minimum_iterations,
        rng = Random.Xoshiro(0x5eed),
        eigenvector = false,
        early_exit_negative_rtol = minimum_rtol,
    )
    return _check_extremes_curvature(λ_min, λ_max, minimum_rtol, on_failure)
end

function _check_minimum_curvature(
        hvp_ws,
        model::Model{T},
        U::AbstractArray{Complex{T}, 3};
        kwargs...,
    ) where {T <: Real}
    obj = hasproperty(hvp_ws, :obj) ? getproperty(hvp_ws, :obj) : default_objective(model)
    return _check_minimum_curvature(hvp_ws, model, obj, U; kwargs...)
end

"""
    $(SIGNATURES)

Compute the stencil-weighted electronic polarization dipole sum
``-g_s \\sum_{n} \\mathbf{r}_n = \\frac{g_s}{N_k} \\sum_{\\mathbf{k},\\mathbf{b}} w_{\\mathbf{b}}\\, \\mathbf{b}\\, \\operatorname{Im}\\ln\\det\\tilde{M}^{(\\mathbf{k},\\mathbf{b})}``
(in units of `e·Å` per unit cell, with `spin_degeneracy = g_s`).

!!! note "Smooth-gauge requirement"
    Because `imaglog(det(M̃(k, b)))` is evaluated on the principal branch `(-π, π]`
    individually on each `(k, b)` stencil link rather than around closed 1D
    King-Smith–Vanderbilt k-strings, both the value and lattice-strain derivatives are
    gauge-invariant only within smooth gauges where `|arg det M̃(k, b)| < π` on every link
    (e.g. localized `U*` or smooth projected `U0`, not arbitrary per-`k` random phases).
"""
function berry_phase_polarization(
        model::Model{T},
        U::AbstractArray{<:Complex, 3} = model.gauges;
        spin_degeneracy::Real = 2,
    ) where {T <: Real}
    kn = model.kneighbors
    bvecs = kn.kstencil.bvectors
    wb = kn.kstencil.bweights
    M = model.overlaps
    nk = size(M, 4)
    nbvecs = size(M, 3)

    RT = promote_type(T, real(eltype(U)))
    r_sum = zero(Vec3{RT})
    for ik in 1:nk, ib in 1:nbvecs
        ikpb = kn.kpb_k[ib, ik]
        Uk = view(U, :, :, ik)
        Ukpb = view(U, :, :, ikpb)
        M_u = Uk' * view(M, :, :, ib, ik) * Ukpb
        r_sum -= (wb[ib] / nk) * _imaglog_det(M_u) * bvecs[ib]
    end
    return -spin_degeneracy * r_sum
end

"""
    $(SIGNATURES)

Compute the electronic polarization dipole `-spin_degeneracy * sum_n r_n` (in `e·Å`)
from the Wannier centers of gauge `U`.
"""
function wannier_center_polarization(
        model::Model{T},
        U::AbstractArray{<:Complex, 3} = model.gauges;
        spin_degeneracy::Real = 2,
    ) where {T <: Real}
    rs = center(model.kneighbors, model.overlaps, U)
    return -spin_degeneracy * sum(rs)
end
