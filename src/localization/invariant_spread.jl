export InvariantSpread, InvariantSpreadValue, project_onto_trial, project_grassmann_horizontal!

_primal_c64(A) = map(z -> ComplexF64(_primal_real(real(z)), _primal_real(imag(z))), A)

function _frechet_guide_centers(model::Model)
    ks = model.kneighbors.kstencil
    ks0 = KSpaceStencil{Float64}(
        Mat3{Float64}(_primal_real.(ks.recip_lattice)),
        ks.kgrid,
        [Vec3{Float64}(_primal_real.(b)) for b in ks.bvectors],
        Float64.(_primal_real.(ks.bweights)),
    )
    kn0 = KpointNeighbors{Float64}(
        ks0,
        [Vec3{Float64}(_primal_real.(k)) for k in model.kneighbors.kpoints],
        model.kneighbors.kpb_k,
        model.kneighbors.kpb_G,
    )
    M0 = _primal_c64(model.overlaps)
    U0 = _primal_c64(model.gauges)
    MU, Mt = _alloc_mu_mt_packed(Float64, size(M0, 4), size(M0, 3), size(M0, 1), size(U0, 2))
    compute_MU_Mt!(MU, Mt, kn0, M0, U0)
    return _omega_frechet_fg!(nothing, Frechet(), kn0, M0, U0, Mt, MU)[3]
end

function _frechet_guide_centers(sm::SymmetricModel)
    sm0 = if sm isa SymmetricModel{Float64}
        sm
    else
        c0 = Crystal{Float64}(
            Mat3{Float64}(_primal_real.(sm.crystal.lattice)),
            [Vec3{Float64}(_primal_real.(p)) for p in sm.crystal.atom_positions],
            sm.crystal.atom_numbers,
            sm.crystal.atom_labels,
        )
        SymmetricModel(
            c0,
            _convert_constraint(Float64, sm.constraint),
            _primal_c64(sm.overlaps),
            _primal_c64(sm.gauges),
            Float64.(_primal_real.(sm.eigenvalues)),
            sm.frozen_states,
            sm.included_states,
        )
    end
    ws = IBZFactorizedWorkspace(sm0.frozen_states, sm0.constraint, sm0.included_states)
    copyto!(ws.U_ibz, _initial_U_ibz(sm0))
    solve_fn = _symmetric_frechet_centers(Frechet(), sm0.constraint)
    return _fg_factorized_frechet!(nothing, nothing, Frechet(), sm0.overlaps, sm0.constraint, ws; solve_centers = solve_fn)[3]
end

function evaluate(sm::SymmetricModel, obj::MarzariVanderbilt{Symbol}, U_ibz::AbstractArray{<:Complex, 3})
    return spread(sm, U_ibz; guiding_centers = _resolve_guides(sm, obj.guiding_centers))
end

"""
Evaluated components of [`InvariantSpread`](@ref): total objective `Ω = ΩI + Ωsoft`,
gauge-invariant Marzari–Vanderbilt spread `ΩI` (Å²), and soft Fermi–Dirac frozen-window
penalty `Ωsoft`.

# Fields
$(FIELDS)
"""
struct InvariantSpreadValue{T <: Real} <: AbstractSpread
    """total Grassmann objective `ΩI + Ωsoft`"""
    Ω::T
    """gauge-invariant spread `ΩI` (Å²)"""
    ΩI::T
    """soft Fermi–Dirac frozen-window penalty"""
    Ωsoft::T
end

_progress_columns(s::InvariantSpreadValue, _) = ("Ω" => s.Ω, "ΩI" => s.ΩI, "Ωsoft" => s.Ωsoft)

function Base.show(io::IO, ::MIME"text/plain", s::InvariantSpreadValue)
    return show_labelled_values(io, ["Ω", "ΩI", "Ωsoft"], [s.Ω, s.ΩI, s.Ωsoft])
end

"""
    InvariantSpread(; soft_frozen_max = nothing, soft_frozen_width = 0.25, soft_frozen_weight = 0.0)

Gauge-invariant Grassmann subspace spread ``\\Omega_{\\mathrm{I}}(P)`` plus an optional smooth
Fermi–Dirac frozen-window penalty ``\\Omega_{\\mathrm{soft}}``. Works on both [`Model`](@ref)
and [`SymmetricModel`](@ref).

# Fields
$(FIELDS)
"""
struct InvariantSpread{M <: Union{Nothing, Real}, T <: Real} <: Objective
    """Fermi-window upper energy threshold (eV), or `nothing` to disable"""
    soft_frozen_max::M
    """Fermi–Dirac smearing width (eV)"""
    soft_frozen_width::T
    """penalty weight multiplying missing subspace weight below `soft_frozen_max`"""
    soft_frozen_weight::T
end

function InvariantSpread(;
        soft_frozen_max::Union{Nothing, Real} = nothing,
        soft_frozen_width::Real = 0.25,
        soft_frozen_weight::Real = 0.0,
    )
    _primal_real(soft_frozen_width) > 0 || throw(ArgumentError("soft_frozen_width must be positive"))
    _primal_real(soft_frozen_weight) >= 0 || throw(ArgumentError("soft_frozen_weight must be nonnegative"))
    T = float(
        promote_type(
            typeof(soft_frozen_width),
            typeof(soft_frozen_weight),
            soft_frozen_max === nothing ? typeof(soft_frozen_width) : typeof(soft_frozen_max),
        )
    )
    m_val = soft_frozen_max === nothing ? nothing : T(soft_frozen_max)
    return InvariantSpread(m_val, T(soft_frozen_width), T(soft_frozen_weight))
end

_is_grassmann(::InvariantSpread) = true
_stops_on_vanishing_overlap(::InvariantSpread) = false

default_layout(::Model, ::InvariantSpread) = XYLayout()
allocate_workspace(model::Model, ::InvariantSpread, ::Layout; backend = CPU()) = FullMeshWorkspace(model)

default_layout(sm::SymmetricModel, ::InvariantSpread) = SchurLayout(sm)
default_evaluation(::SymmetricModel, ::InvariantSpread, ::Layout) = IBZEvaluation()

function allocate_workspace(
        sm::SymmetricModel, ::InvariantSpread, ::SymmetricXYLayout, ::FBZEvaluation; backend = CPU()
    )
    return SymmetricFullMeshWorkspace(Model(sm), sm.constraint)
end

function allocate_workspace(
        sm::SymmetricModel, ::InvariantSpread, ::SymmetricXYLayout, ::IBZEvaluation; backend = CPU()
    )
    return IBZFactorizedWorkspace(sm.frozen_states, sm.constraint, sm.included_states)
end

function allocate_workspace(
        sm::SymmetricModel, obj::InvariantSpread, layout::SchurLayout, evaluation::SymmetricEvaluation; backend = CPU()
    )
    inner = allocate_workspace(sm, obj, SymmetricXYLayout(), evaluation; backend)
    return SchurWorkspace(inner, layout.basis)
end

@inline function _fermi_window(ε, e_max::Real, width::Real)
    x = (ε - e_max) / width
    return ifelse(x > zero(x), (e = exp(-x); e / (one(e) + e)), inv(one(x) + exp(x)))
end

function _invariant_spread_fg!(
        F,
        GU,
        model::Model,
        obj::InvariantSpread{MType, TO},
        U::AbstractArray{<:Complex, 3},
        ws::FullMeshWorkspace,
    ) where {MType, TO}
    kn, M = model.kneighbors, model.overlaps
    wb = kn.kstencil.bweights
    kpb_k = kn.kpb_k
    nb, nw, nk = size(U)
    nbv = length(wb)
    compute_MU_Mt!(ws, kn, M, U)
    has_soft = (MType !== Nothing) && (_primal_real(obj.soft_frozen_weight) > 0)
    if GU !== nothing
        CT = eltype(GU)
        fill!(GU, zero(CT))
        MdU = Matrix{CT}(undef, nb, nw)
        @inbounds for ik in 1:nk, ib in 1:nbv
            α = CT(-(2 * wb[ib] / nk))
            Mtkb = view(ws.Mt, :, :, ib, ik)
            mul!(view(GU, :, :, ik), view(ws.MU, :, :, ib, ik), Mtkb', α, one(CT))
            mul!(MdU, view(M, :, :, ib, ik)', view(U, :, :, ik))
            mul!(view(GU, :, :, kpb_k[ib, ik]), MdU, Mtkb, α, one(CT))
        end
        if has_soft
            e_max = obj.soft_frozen_max
            w_f = obj.soft_frozen_width
            λ_f = obj.soft_frozen_weight
            @inbounds for ik in 1:nk, b in 1:nb
                cs = -(2 * λ_f / nk) * _fermi_window(model.eigenvalues[b, ik], e_max, w_f)
                for n in 1:nw
                    GU[b, n, ik] += cs * U[b, n, ik]
                end
            end
        end
    end
    F === nothing && return nothing
    FT = MType === Nothing ?
        promote_type(eltype(wb), real(eltype(ws.Mt))) :
        promote_type(eltype(wb), real(eltype(ws.Mt)), eltype(model.eigenvalues), MType, TO)
    ΩI_acc = zero(FT)
    @inbounds for ik in 1:nk, ib in 1:nbv
        s2 = zero(FT)
        for j in 1:nw, i in 1:nw
            s2 += abs2(ws.Mt[i, j, ib, ik])
        end
        ΩI_acc += wb[ib] * (FT(nw) - s2)
    end
    ΩI = ΩI_acc / nk
    Ωsoft = zero(FT)
    if has_soft
        e_max = obj.soft_frozen_max
        w_f = obj.soft_frozen_width
        λ_f = obj.soft_frozen_weight
        soft_acc = zero(FT)
        @inbounds for ik in 1:nk, b in 1:nb
            u2 = zero(FT)
            for n in 1:nw
                u2 += abs2(U[b, n, ik])
            end
            soft_acc += _fermi_window(model.eigenvalues[b, ik], e_max, w_f) * (one(FT) - u2)
        end
        Ωsoft = (λ_f / nk) * soft_acc
    end
    return ΩI, Ωsoft
end

function fg!(
        F, GU, model::Model, obj::InvariantSpread, U::AbstractArray{<:Complex, 3}, ws::FullMeshWorkspace
    )
    res = _invariant_spread_fg!(F, GU, model, obj, U, ws)
    return res === nothing ? nothing : res[1] + res[2]
end

function evaluate(model::Model, obj::InvariantSpread, U::AbstractArray{<:Complex, 3} = model.gauges)
    ws = FullMeshWorkspace(
        model.kneighbors, model.overlaps, U, model.frozen_states, model.included_states
    )
    ΩI, Ωsoft = _invariant_spread_fg!(true, nothing, model, obj, U, ws)
    return InvariantSpreadValue(ΩI + Ωsoft, ΩI, Ωsoft)
end

# SymmetricModel evaluation & gradient for InvariantSpread (both FBZ and IBZ-factorized)

function _invariant_spread_ibz_fg!(
        F,
        G_ibz,
        sm::SymmetricModel,
        obj::InvariantSpread{MType, TO},
        ws::IBZFactorizedWorkspace,
    ) where {MType, TO}
    sc = sm.constraint
    M_ibz = sm.overlaps
    nb, nw, nki, nkf, nbv = n_bands(sc), n_wannier(sc), n_kpoints(sc), n_kpoints_fbz(sc), n_bvectors(sc)
    (; fbz2ibz, trev, members) = sc.kpoint_stars
    (; ibi_of, ikpb_fbz) = sc.neighbor_stars
    (; Lmat) = sc.kpoint_star_reps
    wb = sc.neighbor_stars.kstencil.bweights

    # Accumulate total FBZ weight per IBZ link (ibi, iki)
    CT = eltype(ws.U_ibz)
    RT = real(CT)
    WT = eltype(wb)
    w_link = zeros(WT, nbv, nki)
    @inbounds for ikf in 1:nkf, ibf in 1:nbv
        w_link[ibi_of[ibf, ikf], fbz2ibz[ikf][1]] += wb[ibf]
    end

    # Compute U(ki + bi), MU_i = M^{(ki,bi)} U(ki+bi), and Mt_i = U(ki)† MU_i on IBZ links
    @inbounds for iki in 1:nki, ibi in 1:nbv
        iszero(_primal_real(w_link[ibi, iki])) && iszero(w_link[ibi, iki]) && continue
        ikpb = ikpb_fbz[ibi, iki]
        kb = first(fbz2ibz[ikpb])
        Ukpb = view(ws.Ukb, :, :, ibi, iki)
        mul!(Ukpb, view(ws.U_ibz, :, :, kb), Lmat[ikpb])
        trev[ikpb] && (Ukpb .= conj.(Ukpb))
        MU_i = view(ws.MU, :, :, ibi, iki)
        mul!(MU_i, view(M_ibz, :, :, ibi, iki), Ukpb)
        mul!(view(ws.Mt, :, :, ibi, iki), view(ws.U_ibz, :, :, iki)', MU_i)
    end

    has_soft = (MType !== Nothing) && (_primal_real(obj.soft_frozen_weight) > 0)
    if G_ibz !== nothing
        fill!(G_ibz, zero(CT))
        MdU = Matrix{CT}(undef, nb, nw)
        pull_buf = Matrix{CT}(undef, nb, nw)
        @inbounds for iki in 1:nki, ibi in 1:nbv
            wl = w_link[ibi, iki]
            iszero(_primal_real(wl)) && iszero(wl) && continue
            α = CT(-(2 * wl / nkf))
            Mti = view(ws.Mt, :, :, ibi, iki)
            # Bra contribution at iki
            mul!(view(G_ibz, :, :, iki), view(ws.MU, :, :, ibi, iki), Mti', α, one(CT))
            # Ket contribution at ikpb = (kb, Lmat[ikpb], trev[ikpb]), pulled back to kb
            ikpb = ikpb_fbz[ibi, iki]
            kb = first(fbz2ibz[ikpb])
            mul!(MdU, view(M_ibz, :, :, ibi, iki)', view(ws.U_ibz, :, :, iki))
            mul!(pull_buf, MdU, Mti)
            pull_buf .*= α
            trev[ikpb] && (pull_buf .= conj.(pull_buf))
            mul!(view(G_ibz, :, :, kb), pull_buf, Lmat[ikpb]', one(CT), one(CT))
        end
        if has_soft
            e_max = obj.soft_frozen_max
            w_f = obj.soft_frozen_width
            λ_f = obj.soft_frozen_weight
            @inbounds for iki in 1:nki
                star_w = length(members[iki])
                for b in 1:nb
                    cs = -(2 * λ_f * star_w / nkf) * _fermi_window(sm.eigenvalues[b, iki], e_max, w_f)
                    for n in 1:nw
                        G_ibz[b, n, iki] += cs * ws.U_ibz[b, n, iki]
                    end
                end
            end
        end
    end

    F === nothing && return nothing
    FT = MType === Nothing ?
        promote_type(WT, RT) :
        promote_type(WT, RT, eltype(sm.eigenvalues), MType, TO)
    ΩI_acc = zero(FT)
    @inbounds for iki in 1:nki, ibi in 1:nbv
        wl = w_link[ibi, iki]
        iszero(_primal_real(wl)) && iszero(wl) && continue
        s2 = zero(FT)
        for j in 1:nw, i in 1:nw
            s2 += abs2(ws.Mt[i, j, ibi, iki])
        end
        ΩI_acc += wl * (FT(nw) - s2)
    end
    ΩI = ΩI_acc / nkf
    Ωsoft = zero(FT)
    if has_soft
        e_max = obj.soft_frozen_max
        w_f = obj.soft_frozen_width
        λ_f = obj.soft_frozen_weight
        soft_acc = zero(FT)
        @inbounds for iki in 1:nki
            sw = length(members[iki])
            for b in 1:nb
                u2 = zero(FT)
                for n in 1:nw
                    u2 += abs2(ws.U_ibz[b, n, iki])
                end
                soft_acc += sw * _fermi_window(sm.eigenvalues[b, iki], e_max, w_f) * (one(FT) - u2)
            end
        end
        Ωsoft = (λ_f / nkf) * soft_acc
    end
    return ΩI, Ωsoft
end

function fg!(
        F, G_ibz, sm::SymmetricModel, obj::InvariantSpread,
        U_ibz::AbstractArray{<:Complex, 3}, ws::IBZFactorizedWorkspace,
    )
    U_ibz === ws.U_ibz || copyto!(ws.U_ibz, U_ibz)
    res = _invariant_spread_ibz_fg!(F, G_ibz, sm, obj, ws)
    return res === nothing ? nothing : res[1] + res[2]
end

function fg!(
        F, G_ibz, sm::SymmetricModel, obj::InvariantSpread,
        U_ibz::AbstractArray{<:Complex, 3}, ws::SymmetricFullMeshWorkspace,
    )
    U_ibz === ws.U_ibz || copyto!(ws.U_ibz, U_ibz)
    reconstruct_gauges!(ws.full.U, ws.U_ibz, sm.constraint)
    GU = G_ibz === nothing ? nothing : ws.full.GU
    res = _invariant_spread_fg!(F, GU, ws.model, obj, ws.full.U, ws.full)
    G_ibz === nothing || pullback_gauges!(G_ibz, ws.full.GU, sm.constraint)
    return res === nothing ? nothing : res[1] + res[2]
end

function fg!(
        F, G_ibz, sm::SymmetricModel, obj::InvariantSpread,
        U_ibz::AbstractArray{<:Complex, 3}, ws::SchurWorkspace,
    )
    return fg!(F, G_ibz, sm, obj, U_ibz, ws.inner)
end

function evaluate(
        sm::SymmetricModel, obj::InvariantSpread, U_ibz::AbstractArray{<:Complex, 3} = _initial_U_ibz(sm)
    )
    ws = IBZFactorizedWorkspace(sm.frozen_states, sm.constraint, sm.included_states)
    copyto!(ws.U_ibz, U_ibz)
    ΩI, Ωsoft = _invariant_spread_ibz_fg!(true, nothing, sm, obj, ws)
    return InvariantSpreadValue(ΩI + Ωsoft, ΩI, Ωsoft)
end

function _mgs_orthonormal_cols(A::AbstractMatrix{CT}; rtol::Float64 = 1.0e-12) where {CT <: Complex}
    cols = Vector{CT}[]
    max_n0 = maximum(j -> _primal_real(norm(view(A, :, j))), axes(A, 2); init = 1.0)
    tol = rtol * max(max_n0, 1.0)
    for j in axes(A, 2)
        v = Vector{CT}(view(A, :, j))
        for q in cols
            v .-= dot(q, v) .* q
        end
        n_sq = sum(abs2, v)
        if _primal_real(n_sq) > tol^2
            v ./= sqrt(n_sq)
            push!(cols, v)
        end
    end
    return isempty(cols) ? zeros(CT, size(A, 1), 0) : stack(cols)
end

"""
    project_grassmann_horizontal!(X, U, [frozen_states], [included_states])

Project `X` orthogonally onto the Grassmann horizontal space ``\\mathcal{H}_{\\mathrm{Gr}}``
(`U_k† X_k = 0`, `X_k[frozen, :] = 0`, `X_k F_k = 0`, and `X_k[!included, :] = 0`).
"""
function project_grassmann_horizontal!(
        X::AbstractArray{<:Complex, 3},
        U::AbstractArray{<:Complex, 3},
        frozen_states::AbstractMatrix{Bool} = falses(size(U, 1), size(U, 3)),
        included_states::AbstractMatrix{Bool} = trues(size(U, 1), size(U, 3)),
    )
    nb, nw, nk = size(U)
    nb <= nw && return fill!(X, zero(eltype(X)))
    CT = promote_type(eltype(X), eltype(U))
    Xk = Matrix{CT}(undef, nb, nw)
    UtX = Matrix{CT}(undef, nw, nw)
    Pf = Matrix{CT}(undef, nw, nw)
    Xtmp = Matrix{CT}(undef, nb, nw)
    froz_buf = Vector{Int}(undef, nb)
    @inbounds for ik in 1:nk
        Uk = view(U, :, :, ik)
        nf = 0
        for b in 1:nb
            if frozen_states[b, ik]
                nf += 1
                froz_buf[nf] = b
            end
        end
        for j in 1:nw, b in 1:nb
            Xk[b, j] = included_states[b, ik] ? CT(X[b, j, ik]) : zero(CT)
        end
        if nf == 0
            mul!(UtX, Uk', Xk)
            mul!(Xk, Uk, UtX, -one(CT), one(CT))
        else
            # Fast zero-alloc Frobenius check for frozen-row orthonormality:
            # ‖U_k[froz,:] U_k[froz,:]† - I‖_F <= 1e-10 (bounds spectral norm too).
            gram_err2 = 0.0
            for ia in 1:nf
                ba = froz_buf[ia]
                for ib in 1:nf
                    bb = froz_buf[ib]
                    acc_re = 0.0
                    acc_im = 0.0
                    for n in 1:nw
                        ua = Uk[ba, n]
                        ub = Uk[bb, n]
                        ar, ai = Float64(_primal_real(real(ua))), Float64(_primal_real(imag(ua)))
                        br, bi = Float64(_primal_real(real(ub))), Float64(_primal_real(imag(ub)))
                        acc_re += ar * br + ai * bi
                        acc_im += ai * br - ar * bi
                    end
                    ia == ib && (acc_re -= 1.0)
                    gram_err2 += acc_re * acc_re + acc_im * acc_im
                end
            end
            if gram_err2 <= 1.0e-20
                mul!(UtX, Uk', Xk)
                mul!(Xk, Uk, UtX, -one(CT), one(CT))
                fill!(Pf, zero(CT))
                for ia in 1:nf
                    b = froz_buf[ia]
                    for j in 1:nw, i in 1:nw
                        Pf[i, j] += conj(Uk[b, i]) * Uk[b, j]
                    end
                end
                mul!(Xtmp, Xk, Pf)
                Xk .-= Xtmp
                for j in 1:nw, ia in 1:nf
                    Xk[froz_buf[ia], j] = zero(CT)
                end
            else
                froz_idx = view(froz_buf, 1:nf)
                Xf = Matrix{CT}(Uk[froz_idx, :]')
                A_span = zeros(CT, nb, nw + nf)
                A_span[:, 1:nw] .= Uk
                for c in 1:nf
                    A_span[froz_buf[c], nw + c] = one(CT)
                end
                Q = _mgs_orthonormal_cols(A_span)
                size(Q, 2) > 0 && (Xk .-= Q * (Q' * Xk))
                Qf = _mgs_orthonormal_cols(Xf)
                size(Qf, 2) > 0 && (Xk .-= (Xk * Qf) * Qf')
            end
        end
        for j in 1:nw, b in 1:nb
            included_states[b, ik] || (Xk[b, j] = zero(CT))
        end
        copyto!(view(X, :, :, ik), Xk)
    end
    return X
end

"""
    project_onto_trial(U, A)
    project_onto_trial(sm::SymmetricModel, U_ibz, [A_ibz])

Canonical trial-orbital projection ``U_{\\mathrm{can}}(\\mathbf{k}) = U_{\\mathbf{k}} \\operatorname{polar}(U_{\\mathbf{k}}^\\dagger A_{\\mathbf{k}})``.
"""
project_onto_trial(U::AbstractMatrix{<:Complex}, A::AbstractMatrix{<:Complex}) =
    U * lowdin_orthonormalize(U' * A)

function project_onto_trial(U::AbstractArray{<:Complex, 3}, A::AbstractArray{<:Complex, 3})
    (size(U, 1) == size(A, 1) && size(U, 3) == size(A, 3)) ||
        throw(DimensionMismatch("U $(size(U)) and A $(size(A)) must share band and kpoint axes"))
    return stack(project_onto_trial(view(U, :, :, ik), view(A, :, :, ik)) for ik in axes(U, 3))
end

function project_onto_trial(
        sm::SymmetricModel,
        U_ibz::AbstractArray{<:Complex, 3},
        A_ibz::AbstractArray{<:Complex, 3} = sm.gauges,
    )
    U_proj = project_onto_trial(U_ibz, A_ibz)
    project_covariant!(U_proj, sm.constraint)
    return lowdin_orthonormalize(U_proj)
end
