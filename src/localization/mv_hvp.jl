# Analytical zero-Dual Riemannian HVPs for `MarzariVanderbilt` and `ConstrainedCenters{<:MarzariVanderbilt}`.

const _MVLike = Union{MarzariVanderbilt, ConstrainedCenters{<:MarzariVanderbilt}}

function _resolve_mv_guiding_centers(
        model::Union{Model{T}, SymmetricModel{T}}, obj, _ = nothing
    ) where {T <: Real}
    obj_res = _resolve_objective_guides(model, obj)
    return _guiding_centers_vector(guiding_centers(obj_res), n_wannier(model), T)
end

@inline function _mv_q_dc(tn, dtn, b, rgn, r_eff, dr_eff)
    iszero(tn) && throw(DomainError(abs(tn), "MV HVP: vanishing diagonal overlap M̃_nn = 0"))
    qn = imaglog_guided(tn, b ⋅ rgn) + (r_eff ⋅ b)
    dqn = imag(dtn / tn) + (dr_eff ⋅ b)
    c = -im * qn / tn - conj(tn)
    dc = -im * (dqn * tn - qn * dtn) / (tn * tn) - conj(dtn)
    return c, dc
end

struct _MVScratch{T <: Real}
    bn1::Matrix{Complex{T}}
    bn2::Matrix{Complex{T}}
    bn3::Matrix{Complex{T}}
    ww1::Matrix{Complex{T}}
    ww2::Matrix{Complex{T}}
    ww3::Matrix{Complex{T}}
end

function _MVScratch(::Type{T}, nb::Int, nw::Int) where {T <: Real}
    CT = Complex{T}
    return _MVScratch{T}(
        zeros(CT, nb, nw),
        zeros(CT, nb, nw),
        zeros(CT, nb, nw),
        zeros(CT, nw, nw),
        zeros(CT, nw, nw),
        zeros(CT, nw, nw),
    )
end

function _fill_froz_proj!(Pf::Matrix{Complex{T}}, Uk, frozen_k) where {T <: Real}
    has_f = any(frozen_k)
    has_f || return false
    fill!(Pf, zero(Complex{T}))
    nw = size(Pf, 1)
    @inbounds for b in eachindex(frozen_k)
        frozen_k[b] || continue
        for j in 1:nw, i in 1:nw
            Pf[i, j] += conj(Uk[b, i]) * Uk[b, j]
        end
    end
    return true
end

function _project_mfroz_ws!(
        out::AbstractArray{Complex{T}, 3},
        X::AbstractArray{<:Complex, 3},
        U::AbstractArray{<:Complex, 3},
        frozen::AbstractMatrix{Bool},
        included::AbstractMatrix{Bool},
        s::_MVScratch{T},
    ) where {T <: Real}
    nb, nw, nk = size(U)
    CT = Complex{T}
    (; bn1, bn2, ww1, ww2, ww3) = s
    @inbounds for ik in 1:nk
        Uk = view(U, :, :, ik)
        for j in 1:nw, b in 1:nb
            bn1[b, j] = included[b, ik] ? CT(X[b, j, ik]) : zero(CT)
        end
        mul!(ww1, Uk', bn1)
        for j in 1:nw, i in 1:nw
            ww2[i, j] = T(0.5) * (ww1[i, j] - conj(ww1[j, i]))
        end
        if nb > nw
            copyto!(bn2, bn1)
            mul!(bn2, Uk, ww1, -one(CT), one(CT))
            if _fill_froz_proj!(ww3, Uk, view(frozen, :, ik))
                mul!(bn1, bn2, ww3)
                bn2 .-= bn1
            end
            mul!(bn1, Uk, ww2)
            bn1 .+= bn2
        else
            mul!(bn1, Uk, ww2)
        end
        copyto!(view(out, :, :, ik), bn1)
    end
    return out
end

function _strip_stiefel_phases!(
        dU::AbstractArray{Complex{T}, 3}, U::AbstractArray{<:Complex, 3}
    ) where {T <: Real}
    nb, nw, nk = size(U)
    inv_nk = inv(T(nk))
    @inbounds for n in 1:nw
        acc = zero(T)
        for ik in 1:nk, b in 1:nb
            acc += imag(conj(U[b, n, ik]) * dU[b, n, ik])
        end
        c = im * (acc * inv_nk)
        for ik in 1:nk, b in 1:nb
            dU[b, n, ik] -= c * U[b, n, ik]
        end
    end
    return dU
end

function _apply_mfroz_weingarten!(
        Y::AbstractArray{Complex{T}, 3},
        G::AbstractArray{Complex{T}, 3},
        dG::AbstractArray{Complex{T}, 3},
        U::AbstractArray{<:Complex, 3},
        dU::AbstractArray{Complex{T}, 3},
        frozen::AbstractMatrix{Bool},
        included::AbstractMatrix{Bool},
        s::_MVScratch{T},
    ) where {T <: Real}
    nb, nw, nk = size(U)
    CT = Complex{T}
    (; bn1, bn2, bn3, ww1, ww2, ww3) = s
    @inbounds for ik in 1:nk
        Uk = view(U, :, :, ik)
        Xk = view(dU, :, :, ik)
        for n in 1:nw, b in 1:nb
            inc = included[b, ik]
            bn1[b, n] = inc ? G[b, n, ik] : zero(CT)
            bn2[b, n] = inc ? dG[b, n, ik] : zero(CT)
        end
        mul!(ww1, Uk', bn1)
        for j in 1:nw, i in 1:nw
            ww2[i, j] = T(0.5) * (ww1[i, j] + conj(ww1[j, i]))
        end
        mul!(bn2, Xk, ww2, -one(CT), one(CT))
        if nb > nw && _fill_froz_proj!(ww3, Uk, view(frozen, :, ik))
            mul!(bn1, Uk, ww1, -one(CT), one(CT))
            mul!(bn3, bn1, ww3)
            mul!(ww1, Uk', Xk)
            copyto!(bn1, Xk)
            mul!(bn1, Uk, ww1, -one(CT), one(CT))
            mul!(ww2, bn1', bn3)
            mul!(bn2, Uk, ww2, one(CT), one(CT))
            mul!(bn2, bn3, ww1, -one(CT), one(CT))
        end
        copyto!(view(Y, :, :, ik), bn2)
    end
    return _project_mfroz_ws!(Y, Y, U, frozen, included, s)
end

struct _MVHVPWorkspace{T <: Real}
    model::Model{T}
    U_cache::Array{Complex{T}, 3}
    has_cache::Base.RefValue{Bool}
    readonly_basepoint::Bool
    last_obj_hash::Base.RefValue{UInt}
    MU::Array{Complex{T}, 4}
    Mt::Array{Complex{T}, 4}
    dt::Array{Complex{T}, 3}
    G::Array{Complex{T}, 3}
    dG::Array{Complex{T}, 3}
    in_buf::Array{Complex{T}, 3}
    w_buf::Array{Complex{T}, 3}
    sc_buf::_MVScratch{T}
    rg::Vector{Vec3{T}}
    r::Vector{Vec3{T}}
    dr::Vector{Vec3{T}}
    r_init::Vector{Vec3{T}}
end

function _build_hvp_workspace(
        model::Model{T},
        ::_MVLike,
        U::AbstractArray{<:Complex, 3},
        ::Union{Nothing, SymmetryConstraint{T}} = nothing,
    ) where {T <: Real}
    nb, nw, nk, nbv = n_bands(model), n_wannier(model), n_kpoints(model), n_bvectors(model)
    CT = Complex{T}
    return _MVHVPWorkspace{T}(
        model,
        Array{CT, 3}(U),
        Ref(false),
        false,
        Ref(UInt(0)),
        zeros(CT, nb, nw, nbv, nk),
        zeros(CT, nw, nw, nbv, nk),
        zeros(CT, nw, nbv, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nw, nw, nk),
        _MVScratch(T, nb, nw),
        zeros(Vec3{T}, nw),
        zeros(Vec3{T}, nw),
        zeros(Vec3{T}, nw),
        zeros(Vec3{T}, nw),
    )
end

"""
Create a thread-private clone of `ws` that shares its read-only basepoint arrays
`(MU, Mt, G, rg, r)` while owning independent Krylov directional scratch buffers.
If `ws` already has a warmed basepoint, the fork is marked read-only so concurrent
tasks cannot race on shared basepoint buffers; otherwise fresh basepoint arrays are
allocated for the fork.
"""
function _fork_hvp_workspace(ws::_MVHVPWorkspace{T}) where {T <: Real}
    nb, nw, nk = size(ws.U_cache)
    nbv = size(ws.MU, 3)
    CT = Complex{T}
    warmed = ws.has_cache[]
    return _MVHVPWorkspace{T}(
        ws.model,
        warmed ? ws.U_cache : copy(ws.U_cache),
        Ref(warmed),
        warmed,
        Ref(ws.last_obj_hash[]),
        warmed ? ws.MU : zeros(CT, nb, nw, nbv, nk),
        warmed ? ws.Mt : zeros(CT, nw, nw, nbv, nk),
        zeros(CT, nw, nbv, nk),
        warmed ? ws.G : zeros(CT, nb, nw, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nb, nw, nk),
        zeros(CT, nw, nw, nk),
        _MVScratch(T, nb, nw),
        warmed ? ws.rg : zeros(Vec3{T}, nw),
        warmed ? ws.r : zeros(Vec3{T}, nw),
        zeros(Vec3{T}, nw),
        copy(ws.r_init),
    )
end

function _ensure_mv_basepoint!(
        ws::_MVHVPWorkspace{T},
        model::Model{T},
        obj::_MVLike,
        U::AbstractArray{<:Complex, 3},
    ) where {T <: Real}
    oh = hash(obj)
    if !(ws.has_cache[] && model === ws.model && oh == ws.last_obj_hash[] && all(isfinite, U) && U == ws.U_cache)
        ws.readonly_basepoint && throw(
            ArgumentError(
                "_fork_hvp_workspace created a read-only basepoint snapshot; " *
                    "re-warm before forking or construct a fresh `_build_hvp_workspace` for a new basepoint"
            ),
        )
        kn, M = model.kneighbors, model.overlaps
        pen = obj isa ConstrainedCenters ? center_penalty(obj.targets, obj.λ) : ((rn, _) -> rn)
        ws.rg .= _resolve_mv_guiding_centers(model, obj)
        compute_MU_Mt!(ws.MU, ws.Mt, kn, M, U)
        _omega_grad!(pen, ws.G, ws.r, kn, M, ws.Mt, ws.MU; rg = ws.rg, U)
        copyto!(ws.U_cache, U)
        ws.last_obj_hash[] = oh
        ws.has_cache[] = all(isfinite, U)
    end
    return ws
end

function _mv_dgrad!(
        ws::_MVHVPWorkspace{T},
        model::Model{T},
        obj::_MVLike,
        U::AbstractArray{<:Complex, 3},
        dU::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    _ensure_mv_basepoint!(ws, model, obj, U)
    kn, M = model.kneighbors, model.overlaps
    dMU = ws.sc_buf.bn1
    pen = obj isa ConstrainedCenters ? center_penalty(obj.targets, obj.λ) : ((rn, _) -> rn)
    bvecs, wb, kpb_k = kn.kstencil.bvectors, kn.kstencil.bweights, kn.kpb_k
    nb, nw, nk = size(U)
    nbv = length(wb)
    inv_nk = inv(T(nk))
    sym_stencil = _is_symmetric_stencil(bvecs)
    mult = sym_stencil ? T(4) : T(2)
    MdU = ws.sc_buf.bn2
    fill!(ws.dr, zero(Vec3{T}))
    fill!(ws.dG, zero(Complex{T}))
    @inbounds for ik in 1:nk, ib in 1:nbv
        ikpb = kpb_k[ib, ik]
        Mkb = view(M, :, :, ib, ik)
        mul!(dMU, Mkb, view(dU, :, :, ikpb))
        !sym_stencil && mul!(MdU, Mkb', view(dU, :, :, ik))
        MUkb = view(ws.MU, :, :, ib, ik)
        b = bvecs[ib]
        w = wb[ib] * inv_nk
        for n in 1:nw
            tn = ws.Mt[n, n, ib, ik]
            dtn = dot(view(dU, :, n, ik), view(MUkb, :, n)) + dot(view(U, :, n, ik), view(dMU, :, n))
            ws.dt[n, ib, ik] = dtn
            ws.dr[n] -= (w * imag(dtn / tn)) * b
            cn, _ = _mv_q_dc(tn, zero(tn), b, ws.rg[n], pen(ws.r[n], n), zero(Vec3{T}))
            sc = mult * w * cn
            for m in 1:nb
                ws.dG[m, n, ik] += sc * dMU[m, n]
            end
            if !sym_stencil
                sc_c = mult * w * conj(cn)
                for m in 1:nb
                    ws.dG[m, n, ikpb] += sc_c * MdU[m, n]
                end
            end
        end
    end
    dr_scale = obj isa ConstrainedCenters ? (one(T) - T(obj.λ)) : one(T)
    @inbounds for ik in 1:nk, ib in 1:nbv
        ikpb = kpb_k[ib, ik]
        MUkb = view(ws.MU, :, :, ib, ik)
        !sym_stencil && mul!(MdU, view(M, :, :, ib, ik)', view(U, :, :, ik))
        b = bvecs[ib]
        fac = mult * wb[ib] * inv_nk
        for n in 1:nw
            _, dcn = _mv_q_dc(
                ws.Mt[n, n, ib, ik], ws.dt[n, ib, ik], b, ws.rg[n],
                pen(ws.r[n], n), dr_scale * ws.dr[n],
            )
            sc = fac * dcn
            for m in 1:nb
                ws.dG[m, n, ik] += sc * MUkb[m, n]
            end
            if !sym_stencil
                sc_c = fac * conj(dcn)
                for m in 1:nb
                    ws.dG[m, n, ikpb] += sc_c * MdU[m, n]
                end
            end
        end
    end
    return ws.dG
end

function _riemannian_hvp_isolated!(
        Y::AbstractArray{Complex{T}, 3},
        ws::_MVHVPWorkspace{T},
        model::Model{T},
        obj::_MVLike,
        U::AbstractArray{<:Complex, 3},
        W_in::AbstractArray{<:Complex, 3},
    ) where {T <: Real}
    W = project_horizontal!(copyto!(ws.w_buf, W_in))
    (; ww1, ww2, ww3) = ws.sc_buf
    @inbounds for ik in axes(U, 3)
        mul!(view(ws.in_buf, :, :, ik), view(U, :, :, ik), view(W, :, :, ik))
    end
    _mv_dgrad!(ws, model, obj, U, ws.in_buf)
    nw = size(W, 1)
    @inbounds for ik in axes(Y, 3)
        Uk = view(U, :, :, ik)
        Wk = view(W, :, :, ik)
        Yk = view(Y, :, :, ik)
        mul!(ww1, Uk', view(ws.G, :, :, ik))
        mul!(ww2, Uk', view(ws.dG, :, :, ik))
        for j in 1:nw, i in 1:nw
            ww3[i, j] = T(0.5) * (ww1[i, j] + conj(ww1[j, i]))
        end
        mul!(ww2, Wk, ww3, -one(Complex{T}), one(Complex{T}))
        for j in 1:nw, i in 1:nw
            Yk[i, j] = T(0.5) * (ww2[i, j] - conj(ww2[j, i]))
        end
    end
    return project_horizontal!(Y)
end

function _riemannian_hvp_isolated!(
        Y::AbstractArray{<:Complex, 3},
        ws::_MVHVPWorkspace,
        obj::_MVLike,
        U::AbstractArray{<:Complex, 3},
        W::AbstractArray{<:Complex, 3},
    )
    return _riemannian_hvp_isolated!(Y, ws, ws.model, obj, U, W)
end

function _riemannian_hvp_stiefel!(
        Y::AbstractArray{Complex{T}, 3},
        ws::_MVHVPWorkspace{T},
        model::Model{T},
        obj::_MVLike,
        U::AbstractArray{<:Complex, 3},
        X_in::AbstractArray{<:Complex, 3};
        horizontal::Bool = true,
    ) where {T <: Real}
    dU = _project_mfroz_ws!(ws.in_buf, X_in, U, model.frozen_states, model.included_states, ws.sc_buf)
    horizontal && _strip_stiefel_phases!(dU, U)
    _mv_dgrad!(ws, model, obj, U, dU)
    _apply_mfroz_weingarten!(
        Y, ws.G, ws.dG, U, dU, model.frozen_states, model.included_states, ws.sc_buf
    )
    return horizontal ? _strip_stiefel_phases!(Y, U) : Y
end

struct _IBZMVHVPWorkspace{T <: Real}
    sm::SymmetricModel{T}
    ws0::IBZFactorizedWorkspace{T}
    included_ibz::BitMatrix
    derived::BitMatrix
    U_cache::Array{Complex{T}, 3}
    has_cache::Base.RefValue{Bool}
    readonly_basepoint::Bool
    last_obj_hash::Base.RefValue{UInt}
    sc_buf::_MVScratch{T}
    dMU::Array{Complex{T}, 4}
    dMt::Array{Complex{T}, 4}
    dK::Array{Complex{T}, 4}
    dt::Array{Complex{T}, 3}
    G_scaled::Array{Complex{T}, 3}
    dG_scaled::Array{Complex{T}, 3}
    in_buf::Array{Complex{T}, 3}
    dTn::Vector{Complex{T}}
    dr::Vector{Vec3{T}}
    r_init::Vector{Vec3{T}}
end

function _build_hvp_workspace(
        sm::SymmetricModel{T}, ::_MVLike, U_ibz::AbstractArray{<:Complex, 3}
    ) where {T <: Real}
    sc = sm.constraint
    nb, nw = n_bands(sc), n_wannier(sc)
    nki, nkf, nbv = n_kpoints(sc), n_kpoints_fbz(sc), n_bvectors(sc)
    inc = sm.included_states .& reduce(hcat, sc.projector.covariant_bands)
    CT = Complex{T}
    return _IBZMVHVPWorkspace{T}(
        sm,
        IBZFactorizedWorkspace(sm.frozen_states, sc, inc),
        inc,
        _derived_links(sc),
        Array{CT, 3}(U_ibz),
        Ref(false),
        false,
        Ref(UInt(0)),
        _MVScratch(T, nb, nw),
        zeros(CT, nb, nw, nbv, nki),
        zeros(CT, nw, nw, nbv, nki),
        zeros(CT, nw, nw, nbv, nki),
        zeros(CT, nw, nbv, nkf),
        zeros(CT, nb, nw, nki),
        zeros(CT, nb, nw, nki),
        zeros(CT, nb, nw, nki),
        zeros(CT, nw),
        zeros(Vec3{T}, nw),
        zeros(Vec3{T}, nw),
    )
end

function _ensure_ibz_mv_basepoint!(
        ws::_IBZMVHVPWorkspace{T},
        sm::SymmetricModel{T},
        obj::_MVLike,
        U_ibz::AbstractArray{<:Complex, 3},
    ) where {T <: Real}
    oh = hash(obj)
    if !(ws.has_cache[] && sm === ws.sm && oh == ws.last_obj_hash[] && all(isfinite, U_ibz) && U_ibz == ws.U_cache)
        ws.readonly_basepoint && throw(
            ArgumentError(
                "_fork_hvp_workspace created a read-only IBZ basepoint snapshot; " *
                    "re-warm before forking or construct a fresh `_build_hvp_workspace` for a new basepoint"
            ),
        )
        sc, ws0 = sm.constraint, ws.ws0
        nki = n_kpoints(sc)
        pen = obj isa ConstrainedCenters ? center_penalty(obj.targets, obj.λ) : ((rn, _) -> rn)
        ws0.guiding_centers .= _resolve_mv_guiding_centers(sm, obj)
        copyto!(ws0.U_ibz, U_ibz)
        _fg_factorized_core!(nothing, ws0.G_ibz, pen, sm.overlaps, sc, ws0)
        copyto!(ws.G_scaled, ws0.G_ibz)
        project_covariant!(ws.G_scaled, sc)
        @inbounds for i in 1:nki
            view(ws.G_scaled, :, :, i) ./= length(sc.kpoint_stars.members[i])
        end
        copyto!(ws.U_cache, U_ibz)
        ws.last_obj_hash[] = oh
        ws.has_cache[] = all(isfinite, U_ibz)
    end
    return ws
end

function _fork_hvp_workspace(ws::_IBZMVHVPWorkspace{T}) where {T <: Real}
    sc = ws.sm.constraint
    nb, nw = n_bands(sc), n_wannier(sc)
    nki, nkf, nbv = n_kpoints(sc), n_kpoints_fbz(sc), n_bvectors(sc)
    CT = Complex{T}
    warmed = ws.has_cache[]
    return _IBZMVHVPWorkspace{T}(
        ws.sm,
        warmed ? ws.ws0 : IBZFactorizedWorkspace(ws.sm.frozen_states, sc, ws.included_ibz),
        ws.included_ibz,
        ws.derived,
        warmed ? ws.U_cache : copy(ws.U_cache),
        Ref(warmed),
        warmed,
        Ref(ws.last_obj_hash[]),
        _MVScratch(T, nb, nw),
        zeros(CT, nb, nw, nbv, nki),
        zeros(CT, nw, nw, nbv, nki),
        zeros(CT, nw, nw, nbv, nki),
        zeros(CT, nw, nbv, nkf),
        warmed ? ws.G_scaled : zeros(CT, nb, nw, nki),
        zeros(CT, nb, nw, nki),
        zeros(CT, nb, nw, nki),
        zeros(CT, nw),
        zeros(Vec3{T}, nw),
        copy(ws.r_init),
    )
end

function _riemannian_hvp_ibz!(
        Y::AbstractArray{Complex{T}, 3},
        ws::_IBZMVHVPWorkspace{T},
        sm::SymmetricModel{T},
        obj::_MVLike,
        U_ibz::AbstractArray{<:Complex, 3},
        X_ibz::AbstractArray{<:Complex, 3},
    ) where {T <: Real}
    _ensure_ibz_mv_basepoint!(ws, sm, obj, U_ibz)
    sc, ws0, sb = sm.constraint, ws.ws0, ws.sc_buf
    _, nw = n_bands(sc), n_wannier(sc)
    nki, nkf, nbv = n_kpoints(sc), n_kpoints_fbz(sc), n_bvectors(sc)
    pen = obj isa ConstrainedCenters ? center_penalty(obj.targets, obj.λ) : ((rn, _) -> rn)

    _project_mfroz_ws!(ws.in_buf, X_ibz, U_ibz, sm.frozen_states, ws.included_ibz, sb)
    project_covariant!(ws.in_buf, sc)
    dU = _project_mfroz_ws!(ws.in_buf, ws.in_buf, U_ibz, sm.frozen_states, ws.included_ibz, sb)

    (; fbz2ibz, trev) = sc.kpoint_stars
    (; ibi_of, ikpb_fbz, minus_b, phase) = sc.neighbor_stars
    (; Lmat) = sc.kpoint_star_reps
    (; Rmat) = sc.neighbor_star_reps
    bvecs, wb = sc.neighbor_stars.kstencil.bvectors, sc.neighbor_stars.kstencil.bweights

    @inbounds for iki in 1:nki, ibi in 1:nbv
        ikpb = ikpb_fbz[ibi, iki]
        mul!(sb.bn1, view(dU, :, :, first(fbz2ibz[ikpb])), Lmat[ikpb])
        trev[ikpb] && (sb.bn1 .= conj.(sb.bn1))
        mul!(view(ws.dMU, :, :, ibi, iki), view(sm.overlaps, :, :, ibi, iki), sb.bn1)
        if !ws.derived[ibi, iki]
            dMtv = view(ws.dMt, :, :, ibi, iki)
            mul!(dMtv, view(dU, :, :, iki)', view(ws0.MU, :, :, ibi, iki))
            mul!(dMtv, view(U_ibz, :, :, iki)', view(ws.dMU, :, :, ibi, iki), one(Complex{T}), one(Complex{T}))
        end
    end
    @inbounds for iki in 1:nki, ibi in 1:nbv
        ws.derived[ibi, iki] || continue
        ikpb = ikpb_fbz[ibi, iki]
        ib2 = minus_b[ibi]
        p_ibi = ibi_of[ib2, ikpb]
        p_iki = first(fbz2ibz[ikpb])
        mul!(sb.ww1, Rmat[ib2, ikpb]', view(ws.dMt, :, :, p_ibi, p_iki)')
        Mq = mul!(view(ws.dMt, :, :, ibi, iki), sb.ww1, Lmat[ikpb])
        trev[ikpb] && (Mq .= conj.(Mq))
        Mq .*= conj(phase[ib2, ikpb])
    end

    rg = ws0.guiding_centers
    fill!(ws.dr, zero(Vec3{T}))
    @inbounds for ikf in 1:nkf
        iki = fbz2ibz[ikf][1]
        tr_f = trev[ikf]
        L = Lmat[ikf]
        Lrv, Lnz = rowvals(L), nonzeros(L)
        for ibf in 1:nbv
            R = Rmat[ibf, ikf]
            Rrv, Rnz = rowvals(R), nonzeros(R)
            dMt = view(ws.dMt, :, :, ibi_of[ibf, ikf], iki)
            for n in 1:nw
                dtn = zero(Complex{T})
                for iL in nzrange(L, n), iR in nzrange(R, n)
                    dtn += conj(Lnz[iL]) * dMt[Lrv[iL], Rrv[iR]] * Rnz[iR]
                end
                tr_f && (dtn = conj(dtn))
                dtn *= phase[ibf, ikf]
                ws.dt[n, ibf, ikf] = dtn
                ws.dr[n] -= (wb[ibf] * imag(dtn / ws0.tdiag[n, ibf, ikf])) * bvecs[ibf]
            end
        end
    end
    ws.dr ./= nkf
    dr_scale = obj isa ConstrainedCenters ? (one(T) - T(obj.λ)) : one(T)

    fill!(ws.dK, zero(Complex{T}))
    @inbounds for ikf in 1:nkf
        iki = fbz2ibz[ikf][1]
        tr_f = trev[ikf]
        L = Lmat[ikf]
        for ibf in 1:nbv
            ibi = ibi_of[ibf, ikf]
            b = bvecs[ibf]
            fac = 4 * wb[ibf] / nkf
            ph = _kconj(phase[ibf, ikf], tr_f)
            for n in 1:nw
                _, dc = _mv_q_dc(
                    ws0.tdiag[n, ibf, ikf], ws.dt[n, ibf, ikf], b,
                    rg[n], pen(ws0.r[n], n), dr_scale * ws.dr[n],
                )
                ws.dTn[n] = fac * ph * _kconj(dc, tr_f)
            end
            _add_seed!(view(ws.dK, :, :, ibi, iki), Rmat[ibf, ikf], L, ws.dTn)
        end
    end

    fill!(ws.dG_scaled, zero(Complex{T}))
    @inbounds for iki in 1:nki
        dGi = view(ws.dG_scaled, :, :, iki)
        for ibi in 1:nbv
            mul!(dGi, view(ws.dMU, :, :, ibi, iki), view(ws0.K, :, :, ibi, iki), one(Complex{T}), one(Complex{T}))
            mul!(dGi, view(ws0.MU, :, :, ibi, iki), view(ws.dK, :, :, ibi, iki), one(Complex{T}), one(Complex{T}))
        end
        dGi ./= length(sc.kpoint_stars.members[iki])
    end
    project_covariant!(ws.dG_scaled, sc)
    _apply_mfroz_weingarten!(Y, ws.G_scaled, ws.dG_scaled, U_ibz, dU, sm.frozen_states, ws.included_ibz, sb)
    project_covariant!(Y, sc)
    return _project_mfroz_ws!(Y, Y, U_ibz, sm.frozen_states, ws.included_ibz, sb)
end
