module WannierChainRulesExt

using LinearAlgebra
using ChainRulesCore
import ChainRulesCore: frule, rrule, NoTangent, ZeroTangent, Tangent, @thunk, unthunk
using ForwardDiff
using ForwardDiff: Dual, Partials
using Wannier
import Wannier: Mat3, Vec3, Crystal, KSpaceStencil, KpointNeighbors, Model,
    Objective, Layout, ULayout, XYLayout,
    MarzariVanderbilt, StengelSpaldin, Frechet, Quartic, ConstrainedCenters, InvariantSpread,
    TightBindingModel, WannierOperator, RSpaceDomain, RSpaceScheme, MinimumDistance, WignerSeitz,
    BlochOperator, BandEnergy, BandVelocity, Observable, interpolate,
    default_objective, default_layout, _build_workspace, fg!,
    lowdin_orthonormalize, lowdin_orthonormalize_jvp, lowdin_orthonormalize_vjp,
    localize, riemannian_gradient!, project_horizontal!, project_stiefel_horizontal!,
    project_grassmann_horizontal!,
    solve_gauge_sensitivity, _build_hvp_workspace, _fork_hvp_workspace,
    _riemannian_hvp_isolated!, _riemannian_hvp_stiefel!,
    LaplacianPreconditioner, spread, center, center_penalty,
    n_wannier, isisolated, imaglog_guided, real_lattice

struct _AdjointIFTTag end
struct _ForwardIFTTag end

function _field_tangent(dx, name::Symbol)
    dx isa Union{NoTangent, ZeroTangent} && return nothing
    if dx isa Tangent
        bk = ChainRulesCore.backing(dx)
        hasproperty(bk, name) || return nothing
        val = getproperty(bk, name)
        return val isa Union{NoTangent, ZeroTangent} ? nothing : unthunk(val)
    elseif hasproperty(dx, name)
        val = getproperty(dx, name)
        return val isa Union{NoTangent, ZeroTangent} ? nothing : unthunk(val)
    end
    return nothing
end

const AbstractZero = ChainRulesCore.AbstractZero

"A `Vec3` cotangent given as a vector, a structural `Tangent`, or a zero tangent."
_vec3_cotangent(::Type{T}, rb::AbstractZero) where {T} = zero(Vec3{T})
function _vec3_cotangent(::Type{T}, rb::Tangent) where {T}
    data = _field_tangent(rb, :data)
    isnothing(data) && return zero(Vec3{T})
    return Vec3{T}(ntuple(i -> data[i] isa AbstractZero ? zero(T) : T(data[i]), 3))
end
_vec3_cotangent(::Type{T}, rb) where {T} = Vec3{T}(rb)

_warm_hvp_workspace!(ws::Wannier._MVHVPWorkspace, model, obj, U) =
    Wannier._ensure_mv_basepoint!(ws, model, obj, U)
_warm_hvp_workspace!(ws, _, _, _) = ws

_warm_ibz_hvp_workspace!(ws::Wannier._IBZMVHVPWorkspace, sm, obj, U_ibz) =
    Wannier._ensure_ibz_mv_basepoint!(ws, sm, obj, U_ibz)
_warm_ibz_hvp_workspace!(ws, _, _, _) = ws

# ---------------------------------------------------------------------------
# 1. ChainRulesCore.frule and rrule for Löwdin, trial projection & _hermitian_func
# ---------------------------------------------------------------------------

function ChainRulesCore.frule(
        (_, dA)::Tuple,
        ::typeof(lowdin_orthonormalize),
        A::AbstractMatrix{<:Complex},
    )
    da = unthunk(dA)
    da isa AbstractZero && return lowdin_orthonormalize(A), ZeroTangent()
    return lowdin_orthonormalize_jvp(A, da)
end

function ChainRulesCore.frule(
        (_, dA)::Tuple,
        ::typeof(lowdin_orthonormalize),
        A::AbstractArray{<:Complex, 3},
    )
    da = unthunk(dA)
    da isa AbstractZero && return lowdin_orthonormalize(A), ZeroTangent()
    return lowdin_orthonormalize_jvp(A, da)
end

function ChainRulesCore.rrule(
        ::typeof(lowdin_orthonormalize),
        A::AbstractMatrix{<:Complex},
    )
    U = lowdin_orthonormalize(A)
    function lowdin_pullback(U_bar_thunk)
        U_bar = unthunk(U_bar_thunk)
        U_bar isa AbstractZero && return NoTangent(), ZeroTangent()
        _, A_bar = lowdin_orthonormalize_vjp(A, U_bar)
        return NoTangent(), A_bar
    end
    return U, lowdin_pullback
end

function ChainRulesCore.rrule(
        ::typeof(lowdin_orthonormalize),
        A::AbstractArray{<:Complex, 3},
    )
    U = lowdin_orthonormalize(A)
    function lowdin_3d_pullback(U_bar_thunk)
        U_bar = unthunk(U_bar_thunk)
        U_bar isa AbstractZero && return NoTangent(), ZeroTangent()
        _, A_bar = lowdin_orthonormalize_vjp(A, U_bar)
        return NoTangent(), A_bar
    end
    return U, lowdin_3d_pullback
end

function ChainRulesCore.frule(
        (_, dU, dA)::Tuple,
        ::typeof(Wannier.project_onto_trial),
        U::AbstractMatrix{<:Complex},
        A::AbstractMatrix{<:Complex},
    )
    du = unthunk(dU)
    da = unthunk(dA)
    S = U' * A
    dS = (du isa AbstractZero ? zero(S) : du' * A) +
        (da isa AbstractZero ? zero(S) : U' * da)
    W, dW = lowdin_orthonormalize_jvp(S, dS)
    Y = U * W
    dY = (du isa AbstractZero ? zero(Y) : du * W) + U * dW
    return Y, dY
end

function ChainRulesCore.frule(
        (_, dU, dA)::Tuple,
        ::typeof(Wannier.project_onto_trial),
        U::AbstractArray{<:Complex, 3},
        A::AbstractArray{<:Complex, 3},
    )
    du = unthunk(dU)
    da = unthunk(dA)
    pairs = map(axes(U, 3)) do ik
        du_k = du isa AbstractZero ? ZeroTangent() : view(du, :, :, ik)
        da_k = da isa AbstractZero ? ZeroTangent() : view(da, :, :, ik)
        frule(
            (NoTangent(), du_k, da_k),
            Wannier.project_onto_trial,
            view(U, :, :, ik),
            view(A, :, :, ik),
        )
    end
    return stack(first, pairs), stack(last, pairs)
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.project_onto_trial),
        U::AbstractMatrix{<:Complex},
        A::AbstractMatrix{<:Complex},
    )
    S = U' * A
    W = lowdin_orthonormalize(S)
    function project_trial_mat_pullback(C_bar_thunk)
        Cb = unthunk(C_bar_thunk)
        Cb isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        _, Sb = lowdin_orthonormalize_vjp(S, U' * Cb)
        return NoTangent(), Cb * W' + A * Sb', U * Sb
    end
    return U * W, project_trial_mat_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.project_onto_trial),
        U::AbstractArray{<:Complex, 3},
        A::AbstractArray{<:Complex, 3},
    )
    Y = Wannier.project_onto_trial(U, A)
    function project_trial_3d_pullback(C_bar_thunk)
        Cb = unthunk(C_bar_thunk)
        Cb isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        U_bar = similar(U)
        A_bar = similar(A)
        for ik in axes(U, 3)
            Uk = view(U, :, :, ik)
            Ak = view(A, :, :, ik)
            Cbk = view(Cb, :, :, ik)
            W, S_bar = lowdin_orthonormalize_vjp(Uk' * Ak, Uk' * Cbk)
            U_bar[:, :, ik] .= Cbk * W' .+ Ak * S_bar'
            A_bar[:, :, ik] .= Uk * S_bar
        end
        return NoTangent(), U_bar, A_bar
    end
    return Y, project_trial_3d_pullback
end

struct _HermitianFuncPullback{T <: Real}
    V0::Matrix{Complex{T}}
    K_conj::Matrix{Complex{T}}
end

function (pb::_HermitianFuncPullback{T})(Y_bar_thunk) where {T <: Real}
    Yb = unthunk(Y_bar_thunk)
    Yb isa AbstractZero && return NoTangent(), NoTangent(), NoTangent(), ZeroTangent()
    M = pb.V0 * (pb.K_conj .* (pb.V0' * Yb * pb.V0)) * pb.V0'
    return NoTangent(), NoTangent(), NoTangent(), Wannier._herm(M)
end

function ChainRulesCore.rrule(
        ::typeof(Wannier._hermitian_func),
        f::F1,
        df::F2,
        X::AbstractMatrix{Complex{T}},
    ) where {F1, F2, T <: Real}
    Xh = Wannier._herm(X)
    E0, V0 = Wannier._herm_eig(Xh)
    Y = V0 * Diagonal(Complex{T}.(f.(E0))) * V0'
    K_conj = [
        conj(
            abs(ei - ej) < T(1.0e-3) ?
                Complex{T}((df(ei) + 4 * df((ei + ej) / 2) + df(ej)) / 6) :
                Complex{T}((f(ei) - f(ej)) / (ei - ej))
        ) for ei in E0, ej in E0
    ]
    return Y, _HermitianFuncPullback{T}(V0, K_conj)
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.kspace_stencil),
        recip_lattice::Mat3{T},
        kgrid::AbstractVector,
        kpoints::AbstractVector,
        alg::Union{Wannier.FirstOrderKSpaceStencil, Wannier.PositiveWeightKSpaceStencil};
        atol = Wannier.default_w90_kmesh_tol(),
        max_shells = Wannier.default_w90_bvectors_search_shells(),
        order::Integer = 1,
        coefficients::AbstractVector = Wannier.higher_order_coefficients(order),
        shell_continuation::Symbol = :none,
    ) where {T <: Real}
    shell_continuation in (:smooth, :none) || throw(
        ArgumentError(
            "rrule(kspace_stencil, ...) supports shell_continuation = :none or :smooth " *
                "(got :$shell_continuation; :directional is a 1-ray forward-mode derivative)"
        ),
    )
    solve_bweights = alg isa Wannier.PositiveWeightKSpaceStencil ?
        Wannier.compute_positive_bweights : Wannier.compute_bweights
    raw = Wannier.search_shells(recip_lattice, kgrid, kpoints; atol, max_shells)
    cand = Wannier.delete_shells(raw, Wannier.check_parallel(raw))
    keep0, w0_sh = solve_bweights(cand; atol)
    shells0 = Wannier.delete_shells(cand, keep0)
    shells0.bweights .= w0_sh
    if all(kgrid .== 1)
        shells0 = Wannier.delete_shells_Γ(shells0; atol)
        shell_continuation === :smooth && (cand = Wannier._halfspace_shells_Γ(cand; atol))
    end
    Wannier.check_completeness(shells0; atol)
    unused = setdiff(1:length(cand.bvectors), keep0)
    k_aug = shell_continuation === :smooth ?
        Wannier._smooth_shell_augmentation_count(shells0, cand, unused; atol) : 0
    ks1 = if k_aug == 0
        Wannier.sort_bvectors(shells0; atol)
    else
        sh_aug = Wannier.KSpaceStencilShells(
            recip_lattice,
            kgrid,
            kpoints,
            [shells0.bvectors; cand.bvectors[unused[1:k_aug]]],
            [shells0.bweights; zeros(T, k_aug)],
        )
        Wannier._sort_augmented_shells(sh_aug; atol)
    end
    ks = Wannier._higher_order_stencil(ks1, coefficients)
    inv_recip = inv(recip_lattice)
    b_frac = [inv_recip * b for b in ks.bvectors]
    b1_frac = [inv_recip * b for b in ks1.bvectors]
    n1 = length(ks1.bvectors)
    L_map, rank_total, rank_base, _ = Wannier._smooth_linear_weight_map(
        ks1, shells0, cand, unused, k_aug; atol
    )
    function kspace_stencil_pullback(ks_bar_thunk)
        ks_bar = unthunk(ks_bar_thunk)
        ks_bar isa AbstractZero &&
            return NoTangent(), ZeroTangent(), NoTangent(), NoTangent(), NoTangent()
        recip_bar_in = _field_tangent(ks_bar, :recip_lattice)
        bvecs_bar_in = _field_tangent(ks_bar, :bvectors)
        wb_bar_in = _field_tangent(ks_bar, :bweights)
        recip_bar = isnothing(recip_bar_in) ? zeros(T, 3, 3) : Matrix{T}(recip_bar_in)
        if !isnothing(bvecs_bar_in)
            for ib in eachindex(ks.bvectors)
                recip_bar .+= _vec3_cotangent(T, bvecs_bar_in[ib]) * b_frac[ib]'
            end
        end
        if !isnothing(wb_bar_in)
            wb1_bar = zeros(T, n1)
            for m in 1:order
                cm = T(coefficients[m])
                off = (m - 1) * n1
                for ib in 1:n1
                    val = wb_bar_in[off + ib]
                    val isa AbstractZero || (wb1_bar[ib] += cm * T(val))
                end
            end
            if any(!iszero, wb1_bar)
                if shell_continuation === :none && rank_base < 6
                    throw(
                        ArgumentError(
                            "the b-vector shells of the unperturbed k-mesh have rank " *
                                "$rank_base < 6 and cannot maintain first-order completeness " *
                                "across all 6 Voigt strains in reverse mode; pass shell_continuation = :smooth"
                        ),
                    )
                elseif rank_total < 6
                    error(
                        "not enough candidate shells (max_shells = $max_shells) to satisfy " *
                            "full-rank first-order completeness in rrule(kspace_stencil)"
                    )
                end
                f_bar = -(L_map' * wb1_bar)
                F_mat = Mat3{T}(
                    2 * f_bar[1], f_bar[2], f_bar[4],
                    f_bar[2], 2 * f_bar[3], f_bar[5],
                    f_bar[4], f_bar[5], 2 * f_bar[6],
                )
                for ib in 1:n1
                    w0 = ks1.bweights[ib]
                    iszero(w0) && continue
                    recip_bar .+= (w0 .* (F_mat * ks1.bvectors[ib])) * b1_frac[ib]'
                end
            end
        end
        return NoTangent(), Mat3{T}(recip_bar), NoTangent(), NoTangent(), NoTangent()
    end
    return ks, kspace_stencil_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.kspace_stencil),
        recip_lattice::Mat3{T},
        kgrid::AbstractVector,
        kpoints::AbstractVector;
        kwargs...,
    ) where {T <: Real}
    ks, pb = rrule(
        Wannier.kspace_stencil,
        recip_lattice,
        kgrid,
        kpoints,
        Wannier.default_kstencil_algo();
        kwargs...,
    )
    return ks, ks_bar -> pb(ks_bar)[1:4]
end

# ---------------------------------------------------------------------------
# 2. ChainRulesCore.frule and rrule for Wannier.center
# ---------------------------------------------------------------------------

function _lift_kneighbors_d1(kn::KpointNeighbors{T}, dkn) where {T <: Real}
    D1 = Dual{_ForwardIFTTag, T, 1}
    ks = kn.kstencil
    dks = _field_tangent(dkn, :kstencil)
    dbvecs = _field_tangent(dks, :bvectors)
    dwb = _field_tangent(dks, :bweights)
    drecip = _field_tangent(dks, :recip_lattice)
    recip_d1 = isnothing(drecip) ? Mat3{D1}(ks.recip_lattice) :
        Mat3{D1}(ntuple(i -> D1(ks.recip_lattice[i], Partials((drecip[i],))), 9))
    bvecs_d1 = [
        Vec3{D1}(
            ntuple(
                α -> D1(ks.bvectors[ib][α], Partials((isnothing(dbvecs) ? zero(T) : dbvecs[ib][α],))),
                3,
            )
        ) for ib in eachindex(ks.bvectors)
    ]
    wb_d1 = [
        D1(ks.bweights[ib], Partials((isnothing(dwb) ? zero(T) : dwb[ib],)))
            for ib in eachindex(ks.bweights)
    ]
    ks_d1 = KSpaceStencil{D1}(recip_d1, ks.kgrid, bvecs_d1, wb_d1)
    return KpointNeighbors{D1}(ks_d1, [Vec3{D1}(k) for k in kn.kpoints], kn.kpb_k, kn.kpb_G)
end

function _lift_complex_array_d1(A::AbstractArray{Complex{T}}, dA) where {T <: Real}
    D1 = Dual{_ForwardIFTTag, T, 1}
    (isnothing(dA) || dA isa Union{NoTangent, ZeroTangent}) && return Array{Complex{D1}}(A)
    flat = [
        Complex(
            D1(real(A[i]), Partials((real(dA[i]),))),
            D1(imag(A[i]), Partials((imag(dA[i]),))),
        ) for i in eachindex(A)
    ]
    return reshape(flat, size(A))
end

function ChainRulesCore.frule(
        (_, dkn, dM, dU)::Tuple,
        ::typeof(center),
        kneighbors::KpointNeighbors{T},
        M::AbstractArray{Complex{T}, 4},
        U::AbstractArray{Complex{T}, 3};
        fractional::Bool = false,
    ) where {T <: Real}
    kn_d1 = _lift_kneighbors_d1(kneighbors, unthunk(dkn))
    M_d1 = _lift_complex_array_d1(M, unthunk(dM))
    U_d1 = _lift_complex_array_d1(U, unthunk(dU))
    r_d1 = center(kn_d1, M_d1, U_d1; fractional)
    rs = [Vec3{T}(ForwardDiff.value.(c)) for c in r_d1]
    drs = [Vec3{T}(ntuple(α -> ForwardDiff.partials(c[α], 1), 3)) for c in r_d1]
    return rs, drs
end

function ChainRulesCore.rrule(
        ::typeof(center),
        kneighbors::KpointNeighbors{T},
        M::AbstractArray{Complex{T}, 4},
        U::AbstractArray{Complex{T}, 3};
        fractional::Bool = false,
    ) where {T <: Real}
    rs_cart = center(kneighbors, M, U; fractional = false)
    inv_lat = fractional ? inv(real_lattice(kneighbors)) : Mat3{T}(I)
    rs = fractional ? [inv_lat * c for c in rs_cart] : rs_cart

    function center_pullback(r_bar_thunk)
        r_bar_in = unthunk(r_bar_thunk)
        r_bar_in isa AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent()
        r_bar = fractional ? [inv_lat' * _vec3_cotangent(T, rb) for rb in r_bar_in] :
            [_vec3_cotangent(T, rb) for rb in r_bar_in]

        ks = kneighbors.kstencil
        bvecs = ks.bvectors
        wb = ks.bweights
        kpb_k = kneighbors.kpb_k
        nb, nw, nk = size(U)
        nbvecs = length(wb)

        M_bar = zeros(Complex{T}, size(M))
        U_bar = zeros(Complex{T}, size(U))
        bvecs_bar = zeros(Vec3{T}, nbvecs)
        wb_bar = zeros(T, nbvecs)

        @inbounds for ik in 1:nk, ib in 1:nbvecs
            ikpb = kpb_k[ib, ik]
            b = bvecs[ib]
            w_b = wb[ib]
            Mkb = view(M, :, :, ib, ik)
            M_bar_kb = view(M_bar, :, :, ib, ik)
            for n in 1:nw
                uk = view(U, :, n, ik)
                ukpb = view(U, :, n, ikpb)
                Mukpb = Mkb * ukpb
                Mdag_uk = Mkb' * uk
                t = dot(uk, Mukpb)
                imlog_t = Wannier.imaglog(t)
                cb = real(dot(r_bar[n], b))

                bvecs_bar[ib] -= (w_b * imlog_t / nk) * r_bar[n]
                wb_bar[ib] -= (imlog_t / nk) * cb

                t_bar = -(w_b / nk) * cb * (im / conj(t))
                view(U_bar, :, n, ik) .+= conj(t_bar) .* Mukpb
                view(U_bar, :, n, ikpb) .+= t_bar .* Mdag_uk
                for q_idx in 1:nb, p_idx in 1:nb
                    M_bar_kb[p_idx, q_idx] += t_bar * uk[p_idx] * conj(ukpb[q_idx])
                end
            end
        end

        recip_bar = if fractional
            sum(rs_cart[n] * _vec3_cotangent(T, r_bar_in[n])' for n in 1:nw) ./ (2 * T(π))
        else
            NoTangent()
        end

        ks_tangent = Tangent{typeof(ks)}(;
            recip_lattice = recip_bar,
            kgrid = NoTangent(),
            bvectors = bvecs_bar,
            bweights = wb_bar,
        )
        kn_tangent = Tangent{typeof(kneighbors)}(;
            kstencil = ks_tangent,
            kpoints = NoTangent(),
            kpb_k = NoTangent(),
            kpb_G = NoTangent(),
        )
        return NoTangent(), kn_tangent, M_bar, U_bar
    end
    return rs, center_pullback
end

# ---------------------------------------------------------------------------
# 3. Objective-generic & manifold-generic VJPs for Wannier.localize
# ---------------------------------------------------------------------------

"""
Compute `M_bar` for `MarzariVanderbilt` and `ConstrainedCenters{<:MarzariVanderbilt}`
for both isolated and entangled/frozen manifolds (`Lambda` has shape `nb × nw × nk`).
"""
function _overlap_vjp_mv_like(
        model::Model{T},
        obj::Union{MarzariVanderbilt, ConstrainedCenters{<:MarzariVanderbilt}},
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    M = model.overlaps
    kn = model.kneighbors
    kpb_k = kn.kpb_k
    bvecs = kn.kstencil.bvectors
    wb = kn.kstencil.bweights
    nb, nw, nk = size(U_star)
    nbvecs = length(wb)
    rg = _build_workspace(model, obj, ULayout()).guiding_centers
    pen_fn, λ_pen = if obj isa ConstrainedCenters
        (center_penalty(obj.targets, obj.λ), T(obj.λ))
    else
        (((r, _) -> r), zero(T))
    end
    sym_stencil = Wannier._is_symmetric_stencil(bvecs)
    mult = sym_stencil ? T(4) : T(2)
    t_arr = zeros(Complex{T}, nw, nbvecs, nk)
    s_arr = zeros(Complex{T}, nw, nbvecs, nk)
    r_vec = zeros(Vec3{T}, nw)
    g_r = zeros(Vec3{T}, nw)

    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        Mkb = view(M, :, :, ib, ik)
        b = bvecs[ib]
        w_b = wb[ib]
        for n in 1:nw
            Mukpb = Mkb * view(U_star, :, n, ikpb)
            t = dot(view(U_star, :, n, ik), Mukpb)
            s = dot(view(Lambda, :, n, ik), Mukpb)
            if !sym_stencil
                s += dot(view(U_star, :, n, ik), Mkb * view(Lambda, :, n, ikpb))
            end
            t_arr[n, ib, ik] = t
            s_arr[n, ib, ik] = s
            r_vec[n] -= (w_b / nk) * imaglog_guided(t, b ⋅ rg[n]) * b
        end
    end
    @inbounds for ik in 1:nk, ib in 1:nbvecs, n in 1:nw
        fac = (one(T) - λ_pen) * ((mult * wb[ib] / nk) * real(s_arr[n, ib, ik] * (-im / t_arr[n, ib, ik])))
        g_r[n] += fac * bvecs[ib]
    end

    M_bar = zeros(Complex{T}, size(M))
    D2 = Dual{_AdjointIFTTag, T, 2}
    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        b = bvecs[ib]
        w_b = wb[ib]
        M_bar_kb = view(M_bar, :, :, ib, ik)
        for n in 1:nw
            t = t_arr[n, ib, ik]
            s = s_arr[n, ib, ik]
            pen_rn = pen_fn(r_vec[n], n)
            gr_n = g_r[n]
            gp = b ⋅ rg[n]
            q = imaglog_guided(t, gp) + (pen_rn ⋅ b)
            s_bar = (mult * w_b / nk) * conj(-im * q / t - conj(t))
            t_d2 = Complex(
                D2(real(t), Partials((one(T), zero(T)))),
                D2(imag(t), Partials((zero(T), one(T)))),
            )
            imlog_d2 = imaglog_guided(t_d2, gp)
            q_d2 = imlog_d2 + (pen_rn ⋅ b)
            val_d2 = (mult * w_b / nk) * real(Complex{D2}(s) * (-im * q_d2 / t_d2 - conj(t_d2))) -
                (w_b / nk) * (gr_n ⋅ b) * imlog_d2
            t_bar = Complex{T}(ForwardDiff.partials(val_d2, 1), ForwardDiff.partials(val_d2, 2))
            uk = view(U_star, :, n, ik)
            ukpb = view(U_star, :, n, ikpb)
            duk = view(Lambda, :, n, ik)
            if sym_stencil
                for q_idx in 1:nb, p_idx in 1:nb
                    M_bar_kb[p_idx, q_idx] += (s_bar * duk[p_idx] + t_bar * uk[p_idx]) * conj(ukpb[q_idx])
                end
            else
                dukpb = view(Lambda, :, n, ikpb)
                for q_idx in 1:nb, p_idx in 1:nb
                    M_bar_kb[p_idx, q_idx] +=
                        (s_bar * duk[p_idx] + t_bar * uk[p_idx]) * conj(ukpb[q_idx]) +
                        s_bar * uk[p_idx] * conj(dukpb[q_idx])
                end
            end
        end
    end
    return M_bar
end

_chord_seed_for_vjp(
    ks::KSpaceStencil,
    ::StengelSpaldin,
    z::AbstractMatrix,
    r_start::AbstractVector{<:Vec3},
    nk::Integer,
    sc = nothing,
) = Wannier._stengel_spaldin_seed(ks, z, nk)

function _chord_seed_for_vjp(
        ks::KSpaceStencil,
        obj::ConstrainedCenters{<:StengelSpaldin},
        z::AbstractMatrix,
        r_start::AbstractVector{<:Vec3},
        nk::Integer,
        sc = nothing,
    )
    K = Wannier._stengel_spaldin_seed(ks, z, nk)
    K .+= Wannier._stengel_spaldin_center_penalty_seed(ks, z, (obj.targets, obj.λ), nk)
    return K
end

function _chord_seed_for_vjp(
        ks::KSpaceStencil,
        obj::Frechet,
        z::AbstractMatrix,
        r_start::AbstractVector{<:Vec3},
        nk::Integer,
        sc = nothing,
    )
    r = if isnothing(sc)
        Wannier._frechet_centers(ks, z, r_start; center_solver = obj.center_solver)
    else
        Wannier._symmetric_frechet_centers(obj, ks, z, r_start, sc.wannier_symmetry)
    end
    return Wannier._frechet_seed(ks, r, nk)
end

function _chord_seed_for_vjp(
        ks::KSpaceStencil,
        obj::ConstrainedCenters{<:Frechet},
        z::AbstractMatrix,
        r_start::AbstractVector{<:Vec3},
        nk::Integer,
        sc = nothing,
    )
    f_obj = obj.objective
    r = if isnothing(sc)
        Wannier._frechet_centers(ks, z, r_start; center_solver = f_obj.center_solver)
    else
        Wannier._symmetric_frechet_centers(f_obj, ks, z, r_start, sc.wannier_symmetry)
    end
    K = Wannier._frechet_seed(ks, r, nk)
    groups = isnothing(sc) ? [[n] for n in eachindex(obj.targets)] :
        Wannier._center_groups(f_obj, sc.wannier_symmetry)
    K .+= Wannier._frechet_center_penalty_seed(ks, z, r, (obj.targets, obj.λ, groups), nk)
    return K
end

"""
Compute `M_bar` for zone-averaged chord objectives (`StengelSpaldin`, `Frechet`,
and their `ConstrainedCenters` wrappers) in `O(N_b^2 N_bvec N_k)` time.
"""
function _overlap_vjp_chord(
        model::Model{T},
        obj::Union{StengelSpaldin, Frechet, ConstrainedCenters{<:StengelSpaldin}, ConstrainedCenters{<:Frechet}},
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
        sc = nothing,
    ) where {T <: Real}
    M, kn = model.overlaps, model.kneighbors
    ks, kpb_k = kn.kstencil, kn.kpb_k
    nb, nw, nk = size(U_star)
    nbvecs = length(ks.bweights)

    ws0 = _build_workspace(model, obj, ULayout())
    Wannier.compute_MU_Mt!(ws0, kn, M, U_star)
    fg!(nothing, ws0.GU, model, obj, U_star, ws0)
    r_start = if !isnothing(sc) && obj isa Union{Frechet, ConstrainedCenters{<:Frechet}}
        f_inner = obj isa ConstrainedCenters ? obj.objective : obj
        z_init = Wannier._zone_average_overlaps(ws0.Mt)
        Wannier._symmetric_frechet_centers(
            f_inner, ks, z_init, Wannier._frechet_start(f_inner, ks, z_init), sc.wannier_symmetry
        )
    else
        copy(ws0.r)
    end

    z0 = zeros(Complex{T}, nw, nbvecs)
    S_tilde = zeros(Complex{T}, nw, nbvecs)

    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        Mkb = view(M, :, :, ib, ik)
        for n in 1:nw
            uk = view(U_star, :, n, ik)
            ukpb = view(U_star, :, n, ikpb)
            lk = view(Lambda, :, n, ik)
            lkpb = view(Lambda, :, n, ikpb)
            Mukpb = Mkb * ukpb
            Mlkpb = Mkb * lkpb
            z0[n, ib] += dot(uk, Mukpb)
            S_tilde[n, ib] += dot(lk, Mukpb) + dot(uk, Mlkpb)
        end
    end
    z0 ./= nk

    K0 = _chord_seed_for_vjp(ks, obj, z0, r_start, nk, sc)

    z_vec0 = Vector{T}(undef, 2 * nw * nbvecs)
    idx = 0
    for ib in 1:nbvecs, n in 1:nw
        z_vec0[idx + 1] = real(z0[n, ib])
        z_vec0[idx + 2] = imag(z0[n, ib])
        idx += 2
    end

    function psi_of_z(zv::AbstractVector{Tz}) where {Tz <: Real}
        z_mat = Matrix{Complex{Tz}}(undef, nw, nbvecs)
        pos = 0
        for ib in 1:nbvecs, n in 1:nw
            z_mat[n, ib] = Complex{Tz}(zv[pos + 1], zv[pos + 2])
            pos += 2
        end
        K_z = _chord_seed_for_vjp(ks, obj, z_mat, r_start, nk, sc)
        acc = zero(Tz)
        for ib in 1:nbvecs, n in 1:nw
            acc += 2 * real(conj(K_z[n, ib]) * Complex{Tz}(S_tilde[n, ib]))
        end
        return acc
    end

    grad_z_vec = ForwardDiff.gradient(psi_of_z, z_vec0)
    z_bar = Matrix{Complex{T}}(undef, nw, nbvecs)
    idx = 0
    for ib in 1:nbvecs, n in 1:nw
        z_bar[n, ib] = Complex{T}(grad_z_vec[idx + 1], grad_z_vec[idx + 2])
        idx += 2
    end

    M_bar = zeros(Complex{T}, size(M))
    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        M_bar_kb = view(M_bar, :, :, ib, ik)
        for n in 1:nw
            s_bar = 2 * K0[n, ib]
            t_bar = z_bar[n, ib] / nk
            uk = view(U_star, :, n, ik)
            ukpb = view(U_star, :, n, ikpb)
            lk = view(Lambda, :, n, ik)
            lkpb = view(Lambda, :, n, ikpb)
            for q_idx in 1:nb, p_idx in 1:nb
                M_bar_kb[p_idx, q_idx] +=
                    (s_bar * lk[p_idx] + t_bar * uk[p_idx]) * conj(ukpb[q_idx]) +
                    s_bar * uk[p_idx] * conj(lkpb[q_idx])
            end
        end
    end
    return M_bar
end

"""
Compute `M_bar` for `Quartic` (`:actual`, `:raw`, `:fixed`) in `O(N_b^2 N_bvec N_k)` time.
"""
function _overlap_vjp_quartic(
        model::Model{T},
        obj::Quartic,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    M = model.overlaps
    kn = model.kneighbors
    ks = kn.kstencil
    bvecs = ks.bvectors
    wb = ks.bweights
    kpb_k = kn.kpb_k
    nb, nw, nk = size(U_star)
    nbvecs = length(wb)

    ws = _build_workspace(model, obj, ULayout())
    rg = ws.guiding_centers

    t_arr = zeros(Complex{T}, nw, nbvecs, nk)
    s_tilde = zeros(Complex{T}, nw, nbvecs, nk)
    r_mv = zeros(Vec3{T}, nw)

    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        Mkb = view(M, :, :, ib, ik)
        b = bvecs[ib]
        w_b = wb[ib]
        for n in 1:nw
            uk = view(U_star, :, n, ik)
            ukpb = view(U_star, :, n, ikpb)
            lk = view(Lambda, :, n, ik)
            lkpb = view(Lambda, :, n, ikpb)
            Mukpb = Mkb * ukpb
            Mlkpb = Mkb * lkpb
            t = dot(uk, Mukpb)
            t_arr[n, ib, ik] = t
            s_tilde[n, ib, ik] = dot(lk, Mukpb) + dot(uk, Mlkpb)
            r_mv[n] -= (w_b / nk) * imaglog_guided(t, b ⋅ rg[n]) * b
        end
    end

    c_vec = Wannier._quartic_centers(obj.centering, obj.references, r_mv)

    ρ = zeros(T, nk)
    @inbounds for ik in 1:nk, ib in 1:nbvecs
        b = bvecs[ib]
        w_b = wb[ib]
        for n in 1:nw
            ρ[ik] += 2 * w_b * (one(T) - real(cis(b ⋅ c_vec[n]) * t_arr[n, ib, ik]))
        end
    end

    B_vec = zeros(Vec3{T}, nw)
    if obj.centering == :actual
        @inbounds for ik in 1:nk, ib in 1:nbvecs
            b = bvecs[ib]
            w_b = wb[ib]
            for n in 1:nw
                z = cis(b ⋅ c_vec[n]) * t_arr[n, ib, ik]
                B_vec[n] += (4 / T(nk)) * w_b * ρ[ik] * imag(z) * b
            end
        end
    end

    ρ_bar = zeros(T, nk)
    B_bar = zeros(Vec3{T}, nw)
    @inbounds for ik in 1:nk, ib in 1:nbvecs
        b = bvecs[ib]
        w_b = wb[ib]
        for n in 1:nw
            st = s_tilde[n, ib, ik]
            ρ_bar[ik] += 2 * real(-(2 * w_b / nk) * cis(b ⋅ c_vec[n]) * st)
            if obj.centering == :actual
                t = t_arr[n, ib, ik]
                B_bar[n] += (2 * real((im * w_b / (2 * nk * t)) * st)) * b
            end
        end
    end

    if obj.centering == :actual
        @inbounds for ik in 1:nk, ib in 1:nbvecs
            b = bvecs[ib]
            w_b = wb[ib]
            for n in 1:nw
                z = cis(b ⋅ c_vec[n]) * t_arr[n, ib, ik]
                ρ_bar[ik] += (4 / T(nk)) * w_b * imag(z) * (B_bar[n] ⋅ b)
            end
        end
    end

    c_bar = zeros(Vec3{T}, nw)
    if obj.centering == :actual
        D3 = Dual{_AdjointIFTTag, T, 3}
        @inbounds for n in 1:nw
            cn = c_vec[n]
            cn_d3 = Vec3{D3}(
                D3(cn[1], Partials((one(T), zero(T), zero(T)))),
                D3(cn[2], Partials((zero(T), one(T), zero(T)))),
                D3(cn[3], Partials((zero(T), zero(T), one(T)))),
            )
            acc_d3 = zero(D3)
            for ik in 1:nk, ib in 1:nbvecs
                b = bvecs[ib]
                w_b = wb[ib]
                t = t_arr[n, ib, ik]
                st = s_tilde[n, ib, ik]
                phase_pos = cis(b ⋅ cn_d3)
                z_d3 = phase_pos * Complex{D3}(t)
                K_c_conj = -(2 * w_b * ρ[ik] / nk) * phase_pos
                acc_d3 += 2 * real(K_c_conj * Complex{D3}(st))
                acc_d3 += ρ_bar[ik] * (-2 * w_b * real(z_d3))
                acc_d3 += (B_bar[n] ⋅ b) * ((4 / T(nk)) * w_b * ρ[ik] * imag(z_d3))
            end
            c_bar[n] = Vec3{T}(
                ForwardDiff.partials(acc_d3, 1),
                ForwardDiff.partials(acc_d3, 2),
                ForwardDiff.partials(acc_d3, 3),
            )
        end
    end

    M_bar = zeros(Complex{T}, size(M))
    D2 = Dual{_AdjointIFTTag, T, 2}
    @inbounds for ik in 1:nk, ib in 1:nbvecs
        ikpb = kpb_k[ib, ik]
        b = bvecs[ib]
        w_b = wb[ib]
        M_bar_kb = view(M_bar, :, :, ib, ik)
        for n in 1:nw
            t = t_arr[n, ib, ik]
            st = s_tilde[n, ib, ik]
            cn = c_vec[n]

            K_n = -(2 * w_b * ρ[ik] / nk) * cis(-(b ⋅ cn))
            if obj.centering == :actual
                K_n -= im * w_b * (b ⋅ B_vec[n]) / (2 * nk * conj(t))
            end
            s_bar = 2 * K_n

            t_d2 = Complex(
                D2(real(t), Partials((one(T), zero(T)))),
                D2(imag(t), Partials((zero(T), one(T)))),
            )
            z_d2 = cis(b ⋅ cn) * t_d2
            val_d2 = ρ_bar[ik] * (-2 * w_b * real(z_d2))
            if obj.centering == :actual
                K_t_conj = im * w_b * (b ⋅ B_vec[n]) / (2 * nk * t_d2)
                val_d2 += 2 * real(K_t_conj * Complex{D2}(st))
                val_d2 += (B_bar[n] ⋅ b) * ((4 / T(nk)) * w_b * ρ[ik] * imag(z_d2))
                imlog_d2 = imaglog_guided(t_d2, b ⋅ rg[n])
                val_d2 -= (w_b / nk) * (c_bar[n] ⋅ b) * imlog_d2
            end
            t_bar = Complex{T}(
                ForwardDiff.partials(val_d2, 1),
                ForwardDiff.partials(val_d2, 2),
            )

            uk = view(U_star, :, n, ik)
            ukpb = view(U_star, :, n, ikpb)
            lk = view(Lambda, :, n, ik)
            lkpb = view(Lambda, :, n, ikpb)
            for q_idx in 1:nb, p_idx in 1:nb
                M_bar_kb[p_idx, q_idx] +=
                    (s_bar * lk[p_idx] + t_bar * uk[p_idx]) * conj(ukpb[q_idx]) +
                    s_bar * uk[p_idx] * conj(lkpb[q_idx])
            end
        end
    end
    return M_bar
end

_lift_obj_tx(::Type{Tx}, obj::Objective) where {Tx <: Real} = obj
function _lift_obj_tx(::Type{Tx}, obj::ConstrainedCenters) where {Tx <: Real}
    return ConstrainedCenters(
        _lift_obj_tx(Tx, obj.objective), [Vec3{Tx}(t) for t in obj.targets], Tx(obj.λ)
    )
end
function _lift_obj_tx(::Type{Tx}, obj::InvariantSpread) where {Tx <: Real}
    m_x = obj.soft_frozen_max === nothing ? nothing : Tx(obj.soft_frozen_max)
    return InvariantSpread(m_x, Tx(obj.soft_frozen_width), Tx(obj.soft_frozen_weight))
end

function _eval_gu_psi(
        model::Model,
        obj_x::Objective,
        U_star::AbstractArray{<:Complex, 3},
        r_star_0,
        Lambda::AbstractArray{<:Complex, 3},
        ::Type{Tx};
        ks_x = KSpaceStencil{Tx}(model.kneighbors.kstencil),
    ) where {Tx <: Real}
    kn = model.kneighbors
    kn_x = KpointNeighbors{Tx}(ks_x, [Vec3{Tx}(k) for k in kn.kpoints], kn.kpb_k, kn.kpb_G)
    c_x = Crystal{Tx}(
        Mat3{Tx}(model.crystal.lattice),
        [Vec3{Tx}(p) for p in model.crystal.atom_positions],
        model.crystal.atom_numbers,
        model.crystal.atom_labels,
    )
    U_x = Array{Complex{Tx}, 3}(U_star)
    model_x = Model(
        c_x,
        kn_x,
        Array{Complex{Tx}, 4}(model.overlaps),
        U_x,
        Matrix{Tx}(model.eigenvalues),
        model.frozen_states,
        model.included_states,
    )
    ws_x = _build_workspace(model_x, obj_x, ULayout())
    ws_x.r .= Vec3{Tx}.(r_star_0)
    fg!(nothing, ws_x.GU, model_x, obj_x, U_x, ws_x)
    return sum((real(conj(Lambda[i]) * ws_x.GU[i]) for i in eachindex(Lambda)); init = zero(Tx))
end

function _stencil_vjp_localize(
        model::Model{T},
        obj::Objective,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    kn = model.kneighbors
    ks = kn.kstencil
    nbvecs = length(ks.bweights)
    x0 = Vector{T}(undef, 4 * nbvecs + 9)
    for ib in 1:nbvecs
        b = 4 * (ib - 1)
        x0[(b + 1):(b + 3)] .= ks.bvectors[ib]
        x0[b + 4] = ks.bweights[ib]
    end
    x0[(4 * nbvecs + 1):end] .= vec(ks.recip_lattice)
    ws0 = _build_workspace(model, obj, ULayout())
    fg!(nothing, ws0.GU, model, obj, U_star, ws0)
    r_star_0 = copy(ws0.r)
    gx = ForwardDiff.gradient(x0) do xv
        Tx = eltype(xv)
        recip_x = Mat3{Tx}(ntuple(j -> xv[4 * nbvecs + j], 9))
        bvecs_x = [
            Vec3{Tx}(xv[4 * (ib - 1) + 1], xv[4 * (ib - 1) + 2], xv[4 * (ib - 1) + 3])
                for ib in 1:nbvecs
        ]
        wb_x = [xv[4 * ib] for ib in 1:nbvecs]
        ks_x = KSpaceStencil{Tx}(recip_x, ks.kgrid, bvecs_x, wb_x)
        obj_x = _lift_obj_tx(Tx, obj)
        _eval_gu_psi(model, obj_x, U_star, r_star_0, Lambda, Tx; ks_x)
    end
    bvecs_bar = [
        Vec3{T}(gx[4 * (ib - 1) + 1], gx[4 * (ib - 1) + 2], gx[4 * (ib - 1) + 3])
            for ib in 1:nbvecs
    ]
    ks_tan = Tangent{typeof(ks)}(;
        recip_lattice = Mat3{T}(ntuple(j -> gx[4 * nbvecs + j], 9)),
        kgrid = NoTangent(),
        bvectors = bvecs_bar,
        bweights = [gx[4 * ib] for ib in 1:nbvecs],
    )
    return Tangent{typeof(kn)}(;
        kstencil = ks_tan,
        kpoints = NoTangent(),
        kpb_k = NoTangent(),
        kpb_G = NoTangent(),
    )
end

function _overlap_vjp_invariant_spread(
        model::Model{T},
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    M = model.overlaps
    wb = model.kneighbors.kstencil.bweights
    kpb_k = model.kneighbors.kpb_k
    nk = size(U_star, 3)
    M_bar = zeros(Complex{T}, size(M))
    @inbounds for ik in 1:nk, ib in eachindex(wb)
        ikpb = kpb_k[ib, ik]
        Uk = view(U_star, :, :, ik)
        Ukpb = view(U_star, :, :, ikpb)
        Lk = view(Lambda, :, :, ik)
        Lkpb = view(Lambda, :, :, ikpb)
        Mkb = view(M, :, :, ib, ik)
        Mt = Uk' * Mkb * Ukpb
        St = Lk' * Mkb * Ukpb + Uk' * Mkb * Lkpb
        M_bar[:, :, ib, ik] .= (-(2 * wb[ib] / nk)) .*
            ((Uk * St .+ Lk * Mt) * Ukpb' .+ (Uk * Mt) * Lkpb')
    end
    return M_bar
end

function _eigenvalues_vjp_localize(
        model::Model{T},
        obj::Objective,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    if !(obj isa InvariantSpread && obj.soft_frozen_max !== nothing && obj.soft_frozen_weight > 0)
        return ZeroTangent()
    end
    nb, nw, nk = size(U_star)
    e_max = T(obj.soft_frozen_max)
    w_f = T(obj.soft_frozen_width)
    λ_f = T(obj.soft_frozen_weight)
    out = Matrix{T}(undef, nb, nk)
    @inbounds for ik in 1:nk, b in 1:nb
        fw = Wannier._fermi_window(model.eigenvalues[b, ik], e_max, w_f)
        ul = zero(T)
        for n in 1:nw
            ul += real(conj(Lambda[b, n, ik]) * U_star[b, n, ik])
        end
        out[b, ik] = (2 * λ_f / (nk * w_f)) * fw * (one(T) - fw) * ul
    end
    return out
end

function _overlap_vjp_dispatch(
        model::Model{T},
        obj::Objective,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
        sc = nothing,
    ) where {T <: Real}
    obj isa Union{MarzariVanderbilt, ConstrainedCenters{<:MarzariVanderbilt}} &&
        return _overlap_vjp_mv_like(model, obj, U_star, Lambda)
    obj isa Union{StengelSpaldin, Frechet, ConstrainedCenters{<:StengelSpaldin}, ConstrainedCenters{<:Frechet}} &&
        return _overlap_vjp_chord(model, obj, U_star, Lambda, sc)
    obj isa Quartic && return _overlap_vjp_quartic(model, obj, U_star, Lambda)
    obj isa InvariantSpread && return _overlap_vjp_invariant_spread(model, U_star, Lambda)
    throw(ArgumentError("rrule(localize, ...) does not support objective $(typeof(obj))"))
end

function _lift_crystal_d1(crystal::Crystal{T}, dcryst) where {T <: Real}
    D1 = Dual{_ForwardIFTTag, T, 1}
    dlat = _field_tangent(dcryst, :lattice)
    dpos = _field_tangent(dcryst, :atom_positions)
    lat_d1 = isnothing(dlat) ? Mat3{D1}(crystal.lattice) :
        Mat3{D1}(ntuple(i -> D1(crystal.lattice[i], Partials((dlat[i],))), 9))
    pos_d1 = [
        Vec3{D1}(
            ntuple(
                α -> D1(crystal.atom_positions[ia][α], Partials((isnothing(dpos) ? zero(T) : dpos[ia][α],))),
                3,
            )
        ) for ia in eachindex(crystal.atom_positions)
    ]
    return Crystal{D1}(lat_d1, pos_d1, crystal.atom_numbers, crystal.atom_labels)
end

function _lift_model_d1(model::Model{T}, dm) where {T <: Real}
    D1 = Dual{_ForwardIFTTag, T, 1}
    cryst_d1 = _lift_crystal_d1(model.crystal, _field_tangent(dm, :crystal))
    kn_d1 = _lift_kneighbors_d1(model.kneighbors, _field_tangent(dm, :kneighbors))
    M_d1 = _lift_complex_array_d1(model.overlaps, _field_tangent(dm, :overlaps))
    U_d1 = Array{Complex{D1}, 3}(model.gauges)
    deig = _field_tangent(dm, :eigenvalues)
    eig_d1 = if isnothing(deig)
        Matrix{D1}(model.eigenvalues)
    else
        [
            D1(model.eigenvalues[i, j], Partials((deig[i, j],)))
                for i in axes(model.eigenvalues, 1), j in axes(model.eigenvalues, 2)
        ]
    end
    return Model(cryst_d1, kn_d1, M_d1, U_d1, eig_d1, model.frozen_states, model.included_states)
end

function _lift_symmetric_model_d1(sm::SymmetricModel{T}, dsm) where {T <: Real}
    D1 = Dual{_ForwardIFTTag, T, 1}
    sc = sm.constraint
    cryst_d1 = _lift_crystal_d1(sm.crystal, _field_tangent(dsm, :crystal))
    dns = _field_tangent(_field_tangent(dsm, :constraint), :neighbor_stars)
    kn_tmp = KpointNeighbors(sc.neighbor_stars.kstencil, sc.kpoint_stars.kpoints_fbz)
    ks_arg = isnothing(dns) ? nothing : (; kstencil = _field_tangent(dns, :kstencil))
    ks_d1 = _lift_kneighbors_d1(kn_tmp, ks_arg).kstencil
    sc_d1 = Wannier._convert_constraint(D1, sc, ks_d1)
    M_d1 = _lift_complex_array_d1(sm.overlaps, _field_tangent(dsm, :overlaps))
    deig = _field_tangent(dsm, :eigenvalues)
    eig_d1 = if isnothing(deig)
        Matrix{D1}(sm.eigenvalues)
    else
        [
            D1(sm.eigenvalues[i, j], Partials((deig[i, j],)))
                for i in axes(sm.eigenvalues, 1), j in axes(sm.eigenvalues, 2)
        ]
    end
    return SymmetricModel{D1}(
        cryst_d1,
        sc_d1,
        M_d1,
        Array{Complex{D1}, 3}(sm.gauges),
        eig_d1,
        sm.frozen_states,
        sm.included_states,
    )
end

"Objective with its differentiable parameters lifted to duals carrying the tangent `dobj`."
_lift_objective_d1(obj::Objective, dobj) = obj

function _lift_objective_d1(
        obj::ConstrainedCenters{O, T}, dobj
    ) where {O <: Objective, T <: Real}
    dt = _field_tangent(dobj, :targets)
    dλ = _field_tangent(dobj, :λ)
    isnothing(dt) && isnothing(dλ) && return obj
    D1 = Dual{_ForwardIFTTag, T, 1}
    targets = [
        Vec3{D1}(
            ntuple(
                α -> D1(obj.targets[n][α], Partials((isnothing(dt) ? zero(T) : T(_vec3_cotangent(T, dt[n])[α]),))),
                3,
            )
        ) for n in eachindex(obj.targets)
    ]
    return ConstrainedCenters(
        obj.objective,
        targets,
        D1(obj.λ, Partials((isnothing(dλ) ? zero(T) : T(dλ),))),
    )
end

function _lift_objective_d1(obj::InvariantSpread{M, T}, dobj) where {M, T <: Real}
    dm = _field_tangent(dobj, :soft_frozen_max)
    dw = _field_tangent(dobj, :soft_frozen_width)
    dλ = _field_tangent(dobj, :soft_frozen_weight)
    isnothing(dm) && isnothing(dw) && isnothing(dλ) && return obj
    D1 = Dual{_ForwardIFTTag, T, 1}
    m_d1 = obj.soft_frozen_max === nothing ? nothing :
        D1(obj.soft_frozen_max, Partials((isnothing(dm) ? zero(T) : T(dm),)))
    w_d1 = D1(obj.soft_frozen_width, Partials((isnothing(dw) ? zero(T) : T(dw),)))
    λ_d1 = D1(obj.soft_frozen_weight, Partials((isnothing(dλ) ? zero(T) : T(dλ),)))
    return InvariantSpread(m_d1, w_d1, λ_d1)
end

function ChainRulesCore.frule(
        (Δs, dm)::Tuple, ::typeof(localize), m::Union{Model{T}, SymmetricModel{T}}; kw...
    ) where {T <: Real}
    obj = default_objective(m)
    return frule((Δs, dm, NoTangent(), NoTangent()), localize, m, obj, default_layout(m, obj); kw...)
end

function ChainRulesCore.frule(
        (Δs, dm, dobj)::Tuple,
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective;
        kw...,
    ) where {T <: Real}
    return frule((Δs, dm, dobj, NoTangent()), localize, m, obj, default_layout(m, obj); kw...)
end

function ChainRulesCore.frule(
        (Δs, dm, _)::Tuple,
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    obj = default_objective(m)
    return frule(
        (Δs, dm, NoTangent(), NoTangent()), localize, m, obj, default_layout(m, obj);
        solver = s, kw...,
    )
end

function ChainRulesCore.frule(
        (Δs, dm, dobj, _)::Tuple,
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    return frule(
        (Δs, dm, dobj, NoTangent()), localize, m, obj, default_layout(m, obj); solver = s, kw...
    )
end

function ChainRulesCore.frule(
        (Δs, dm, dobj, dl, _)::Tuple,
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective,
        layout::Layout,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    return frule((Δs, dm, dobj, dl), localize, m, obj, layout; solver = s, kw...)
end

function ChainRulesCore.frule(
        (_, dm, dobj, _)::Tuple,
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective,
        layout::Layout;
        kwargs...,
    ) where {T <: Real}
    obj = Wannier._resolve_objective_guides(m, obj)
    m_d1 = m isa Model ? _lift_model_d1(m, unthunk(dm)) : _lift_symmetric_model_d1(m, unthunk(dm))
    U_d1 = localize(m_d1, _lift_objective_d1(obj, unthunk(dobj)), layout; kwargs...)
    U_val = map(z -> Complex{T}(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), U_d1)
    dU_val = map(
        z -> Complex{T}(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)),
        U_d1,
    )
    return U_val, dU_val
end

function ChainRulesCore.frule(
        (Δs, dm, dsc)::Tuple,
        ::typeof(localize),
        m::Model{T},
        sc::Wannier.SymmetryConstraint;
        kw...,
    ) where {T <: Real}
    return frule((Δs, dm, dsc, NoTangent()), localize, m, sc, default_objective(m); kw...)
end

function ChainRulesCore.frule(
        (Δs, dm, dsc, _)::Tuple,
        ::typeof(localize),
        m::Model{T},
        sc::Wannier.SymmetryConstraint,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    return frule(
        (Δs, dm, dsc, NoTangent()), localize, m, sc, default_objective(m); solver = s, kw...
    )
end

function ChainRulesCore.frule(
        (Δs, dm, dsc, dobj, _)::Tuple,
        ::typeof(localize),
        m::Model{T},
        sc::Wannier.SymmetryConstraint,
        obj::Objective,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    return frule((Δs, dm, dsc, dobj), localize, m, sc, obj; solver = s, kw...)
end

function ChainRulesCore.frule(
        (_, dm, _, dobj)::Tuple,
        ::typeof(localize),
        m::Model{T},
        sc::Wannier.SymmetryConstraint,
        obj::Objective;
        kwargs...,
    ) where {T <: Real}
    m_d1 = _lift_model_d1(m, unthunk(dm))
    U_d1 = localize(m_d1, sc, _lift_objective_d1(obj, unthunk(dobj)); kwargs...)
    U_val = map(z -> Complex{T}(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), U_d1)
    dU_val = map(
        z -> Complex{T}(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)),
        U_d1,
    )
    return U_val, dU_val
end

_objective_vjp_localize(model::Model, obj::Objective, U_star, Lambda) = NoTangent()

function _objective_vjp_localize(model::Model, obj::Quartic, U_star, Lambda)
    return isnothing(obj.references) ? NoTangent() :
        ChainRulesCore.@not_implemented("rrule(localize): cotangent of the Quartic references")
end

function _objective_vjp_localize(
        model::Model{T},
        obj::ConstrainedCenters,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    nw = length(obj.targets)
    x0 = Vector{T}(undef, 3 * nw + 1)
    for n in 1:nw
        x0[(3 * n - 2):(3 * n)] .= obj.targets[n]
    end
    x0[end] = obj.λ
    ws0 = _build_workspace(model, obj, ULayout())
    fg!(nothing, ws0.GU, model, obj, U_star, ws0)
    r_star_0 = copy(ws0.r)
    gx = ForwardDiff.gradient(x0) do xv
        Tx = eltype(xv)
        targets_x = [Vec3{Tx}(xv[3 * n - 2], xv[3 * n - 1], xv[3 * n]) for n in 1:nw]
        obj_x = ConstrainedCenters(_lift_obj_tx(Tx, obj.objective), targets_x, xv[end])
        _eval_gu_psi(model, obj_x, U_star, r_star_0, Lambda, Tx)
    end
    return Tangent{typeof(obj)}(;
        objective = NoTangent(),
        targets = [Vec3{T}(gx[3 * n - 2], gx[3 * n - 1], gx[3 * n]) for n in 1:nw],
        λ = gx[end],
    )
end

function _objective_vjp_localize(
        model::Model{T},
        obj::InvariantSpread,
        U_star::AbstractArray{Complex{T}, 3},
        Lambda::AbstractArray{Complex{T}, 3},
    ) where {T <: Real}
    obj.soft_frozen_max === nothing && return NoTangent()
    x0 = T[T(obj.soft_frozen_max), T(obj.soft_frozen_width), T(obj.soft_frozen_weight)]
    ws0 = _build_workspace(model, obj, ULayout())
    fg!(nothing, ws0.GU, model, obj, U_star, ws0)
    r_star_0 = copy(ws0.r)
    gx = ForwardDiff.gradient(x0) do xv
        Tx = eltype(xv)
        obj_x = InvariantSpread(xv[1], xv[2], xv[3])
        _eval_gu_psi(model, obj_x, U_star, r_star_0, Lambda, Tx)
    end
    return Tangent{typeof(obj)}(;
        soft_frozen_max = gx[1],
        soft_frozen_width = gx[2],
        soft_frozen_weight = gx[3],
    )
end

function _pullback_reconstruct_overlaps(
        M_fbz_bar::AbstractArray{Complex{T}, 4},
        sc::Wannier.SymmetryConstraint,
    ) where {T <: Real}
    (; fbz2ibz, trev) = sc.kpoint_stars
    (; ibi_of, ikpb_fbz, jh, phase) = sc.neighbor_stars
    nbvecs, nk_fbz = size(ibi_of)
    nb = size(M_fbz_bar, 1)
    M_ibz_bar = zeros(Complex{T}, nb, nb, nbvecs, Wannier.n_kpoints(sc))
    buf = Matrix{Complex{T}}(undef, nb, nb)
    @inbounds for ikf in 1:nk_fbz, ibf in 1:nbvecs
        iki = fbz2ibz[ikf][1]
        ibi = ibi_of[ibf, ikf]
        ikpb = ikpb_fbz[ibi, iki]
        d = Wannier._kconj(
            sc.bloch_symmetry.littlegroup_d[first(fbz2ibz[ikpb])][jh[ibf, ikf]],
            trev[ikpb],
        )
        ph_c = conj(phase[ibf, ikf])
        tr_f = trev[ikf]
        Yb = view(M_fbz_bar, :, :, ibf, ikf)
        for j in 1:nb, i in 1:nb
            z = ph_c * Yb[i, j]
            buf[i, j] = tr_f ? conj(z) : z
        end
        mul!(view(M_ibz_bar, :, :, ibi, iki), buf, d', one(Complex{T}), one(Complex{T}))
    end
    return M_ibz_bar
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.reconstruct_gauges),
        U_ibz::AbstractArray{Complex{T}, 3},
        sc::Wannier.SymmetryConstraint,
    ) where {T <: Real}
    U_fbz = Wannier.reconstruct_gauges(U_ibz, sc)
    function reconstruct_gauges_pullback(U_fbz_bar_thunk)
        ub = unthunk(U_fbz_bar_thunk)
        ub isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        return NoTangent(), Wannier.pullback_gauges!(similar(U_ibz), ub, sc), NoTangent()
    end
    return U_fbz, reconstruct_gauges_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.reconstruct_overlaps),
        M_ibz::AbstractArray{Complex{T}, 4},
        sc::Wannier.SymmetryConstraint,
    ) where {T <: Real}
    M_fbz = Wannier.reconstruct_overlaps(M_ibz, sc)
    function reconstruct_overlaps_pullback(M_fbz_bar_thunk)
        mb = unthunk(M_fbz_bar_thunk)
        mb isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        return NoTangent(), _pullback_reconstruct_overlaps(mb, sc), NoTangent()
    end
    return M_fbz, reconstruct_overlaps_pullback
end

function ChainRulesCore.frule(
        (_, dm, _)::Tuple,
        ::Type{SymmetricModel},
        model::Model{T},
        sc::Wannier.SymmetryConstraint;
        kw...,
    ) where {T <: Real}
    sm_d1 = SymmetricModel(_lift_model_d1(model, unthunk(dm)), sc; kw...)
    ks_d = sm_d1.constraint.neighbor_stars.kstencil
    ks0 = KSpaceStencil{T}(
        Mat3{T}(ForwardDiff.value.(ks_d.recip_lattice)),
        ks_d.kgrid,
        [Vec3{T}(ForwardDiff.value.(b)) for b in ks_d.bvectors],
        T.(ForwardDiff.value.(ks_d.bweights)),
    )
    sc_H0 = Wannier._convert_constraint(T, sm_d1.constraint, ks0)
    cryst0 = Crystal{T}(
        Mat3{T}(ForwardDiff.value.(sm_d1.crystal.lattice)),
        [Vec3{T}(ForwardDiff.value.(p)) for p in sm_d1.crystal.atom_positions],
        sm_d1.crystal.atom_numbers,
        sm_d1.crystal.atom_labels,
    )
    M0 = map(z -> Complex{T}(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), sm_d1.overlaps)
    U0 = map(z -> Complex{T}(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), sm_d1.gauges)
    sm0 = SymmetricModel{T}(
        cryst0, sc_H0, M0, U0, ForwardDiff.value.(sm_d1.eigenvalues),
        sm_d1.frozen_states, sm_d1.included_states,
    )
    ks_tan = Tangent{typeof(ks0)}(;
        recip_lattice = Mat3{T}(ForwardDiff.partials.(ks_d.recip_lattice, 1)),
        kgrid = NoTangent(),
        bvectors = [Vec3{T}(ForwardDiff.partials.(b, 1)) for b in ks_d.bvectors],
        bweights = ForwardDiff.partials.(ks_d.bweights, 1),
    )
    ns_tan = Tangent{typeof(sc_H0.neighbor_stars)}(;
        kstencil = ks_tan,
        ibi_of = NoTangent(),
        ikpb_fbz = NoTangent(),
        minus_b = NoTangent(),
        jh = NoTangent(),
        phase = NoTangent(),
        kpb_fbz = NoTangent(),
    )
    sc_tan = Tangent{typeof(sc_H0)}(;
        bloch_symmetry = NoTangent(),
        wannier_symmetry = NoTangent(),
        kpoint_stars = NoTangent(),
        neighbor_stars = ns_tan,
        projector = NoTangent(),
        kpoint_star_reps = NoTangent(),
        neighbor_star_reps = NoTangent(),
    )
    c_tan = Tangent{typeof(sm0.crystal)}(;
        lattice = Mat3{T}(ForwardDiff.partials.(sm_d1.crystal.lattice, 1)),
        atom_positions = [Vec3{T}(ForwardDiff.partials.(p, 1)) for p in sm_d1.crystal.atom_positions],
        atom_numbers = NoTangent(),
        atom_labels = NoTangent(),
    )
    sm_tan = Tangent{typeof(sm0)}(;
        crystal = c_tan,
        constraint = sc_tan,
        overlaps = map(
            z -> Complex{T}(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)),
            sm_d1.overlaps,
        ),
        gauges = map(
            z -> Complex{T}(ForwardDiff.partials(real(z), 1), ForwardDiff.partials(imag(z), 1)),
            sm_d1.gauges,
        ),
        eigenvalues = ForwardDiff.partials.(sm_d1.eigenvalues, 1),
        frozen_states = NoTangent(),
        included_states = NoTangent(),
    )
    return sm0, sm_tan
end

function ChainRulesCore.rrule(
        ::Type{SymmetricModel},
        model::Model{T},
        sc::Wannier.SymmetryConstraint;
        kw...,
    ) where {T <: Real}
    sm = SymmetricModel(model, sc; kw...)
    sc_H = sm.constraint
    auto_sub = get(kw, :auto_subgroup, :dual_only)
    igs = Wannier.invariant_subgroup_indices(model, sc; atol = get(kw, :atol, 1.0e-7))
    same_G = auto_sub !== true || length(igs) == Wannier.n_symmetry_operations(sc)
    V = same_G ? nothing : Wannier._subgroup_band_rotations(sc, sc_H, igs)
    function symmetric_model_pullback(sm_bar_thunk)
        sb = unthunk(sm_bar_thunk)
        sb isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        iks = sc_H.kpoint_stars.ibz2fbz
        M_ibz_bar = _field_tangent(sb, :overlaps)
        M_bar = zeros(Complex{T}, size(model.overlaps))
        if !isnothing(M_ibz_bar)
            if same_G
                for (jki, ikf) in enumerate(iks)
                    M_bar[:, :, :, ikf] .+= view(M_ibz_bar, :, :, :, jki)
                end
            else
                derived = Wannier._derived_links(sc_H)
                (; ikpb_fbz, minus_b) = sc_H.neighbor_stars
                Mf_bar = zeros(Complex{T}, size(model.overlaps))
                M_can = copy(M_ibz_bar)
                for jki in axes(M_can, 4), ibf in axes(M_can, 3)
                    derived[ibf, jki] || continue
                    Mf_bar[:, :, minus_b[ibf], ikpb_fbz[ibf, jki]] .+= view(M_can, :, :, ibf, jki)'
                    fill!(view(M_can, :, :, ibf, jki), zero(Complex{T}))
                end
                M_can .+= _pullback_reconstruct_overlaps(Mf_bar, sc_H)
                kpb_k = model.kneighbors.kpb_k
                for (jki, ikf) in enumerate(iks), ibf in axes(M_can, 3)
                    mul!(
                        view(M_bar, :, :, ibf, ikf),
                        view(M_can, :, :, ibf, jki),
                        V[kpb_k[ibf, ikf]]',
                        one(Complex{T}),
                        one(Complex{T}),
                    )
                end
            end
        end
        E_ibz_bar = _field_tangent(sb, :eigenvalues)
        E_bar = if isnothing(E_ibz_bar)
            ZeroTangent()
        else
            Eb = zeros(T, size(model.eigenvalues))
            for (jki, ikf) in enumerate(iks)
                Eb[:, ikf] .+= view(E_ibz_bar, :, jki)
            end
            Eb
        end
        dks = _field_tangent(_field_tangent(_field_tangent(sb, :constraint), :neighbor_stars), :kstencil)
        kn_tan = isnothing(dks) ? NoTangent() :
            Tangent{typeof(model.kneighbors)}(;
                kstencil = dks,
                kpoints = NoTangent(),
                kpb_k = NoTangent(),
                kpb_G = NoTangent(),
            )
        U_ibz_bar = _field_tangent(sb, :gauges)
        U_bar_out = if isnothing(U_ibz_bar)
            ZeroTangent()
        else
            Ub = zeros(Complex{T}, size(model.gauges))
            for (jki, ikf) in enumerate(iks)
                Ub[:, :, ikf] .+= view(U_ibz_bar, :, :, jki)
            end
            Ub
        end
        m_tan = Tangent{typeof(model)}(;
            crystal = something(_field_tangent(sb, :crystal), NoTangent()),
            kneighbors = kn_tan,
            overlaps = M_bar,
            gauges = U_bar_out,
            eigenvalues = E_bar,
            frozen_states = NoTangent(),
            included_states = NoTangent(),
        )
        return NoTangent(), m_tan, NoTangent()
    end
    return sm, symmetric_model_pullback
end

function ChainRulesCore.rrule(
        ::typeof(localize), model::Union{Model{T}, SymmetricModel{T}}; kwargs...
    ) where {T <: Real}
    obj = default_objective(model)
    U_star, pullback = rrule(localize, model, obj, default_layout(model, obj); kwargs...)
    return U_star, U_bar -> pullback(U_bar)[1:2]
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Union{Model{T}, SymmetricModel{T}},
        obj::Objective;
        kwargs...,
    ) where {T <: Real}
    U_star, pullback = rrule(localize, model, obj, default_layout(model, obj); kwargs...)
    return U_star, U_bar -> pullback(U_bar)[1:3]
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    obj = default_objective(m)
    U, pb = rrule(localize, m, obj, default_layout(m, obj); solver = s, kw...)
    return U, Ub -> (pb(Ub)[1:2]..., NoTangent())
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    U, pb = rrule(localize, m, obj, default_layout(m, obj); solver = s, kw...)
    return U, Ub -> (pb(Ub)[1:3]..., NoTangent())
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        m::Union{Model{T}, SymmetricModel{T}},
        obj::Objective,
        layout::Layout,
        s::Wannier.Solver;
        kw...,
    ) where {T <: Real}
    U, pb = rrule(localize, m, obj, layout; solver = s, kw...)
    return U, Ub -> (pb(Ub)..., NoTangent())
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        sm::SymmetricModel{T},
        obj::Objective,
        layout::Layout;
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
    ) where {T <: Real}
    layout isa Union{Wannier.SchurLayout, Wannier.SymmetricXYLayout} || throw(
        ArgumentError(
            "rrule(localize, ...) on SymmetricModel supports SchurLayout and " *
                "SymmetricXYLayout; got $(typeof(layout))"
        ),
    )
    obj = Wannier._resolve_objective_guides(sm, obj)
    sc = sm.constraint
    U_ibz_star, primal_failed = Wannier._localize_for_sensitivity(
        sm,
        obj,
        layout;
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        kwargs...,
    )
    gr = Wannier._is_grassmann(obj)
    ictx = Wannier._ibz_tangent_context(sm, U_ibz_star; grassmann = gr)
    hvp_ws = _build_hvp_workspace(sm, obj, U_ibz_star)
    min_failed = Wannier._check_symmetric_minimum_curvature(
        hvp_ws,
        sm,
        ictx,
        obj,
        U_ibz_star;
        check_minimum = ift_check_minimum,
        minimum_rtol = ift_minimum_rtol,
        minimum_iterations = ift_minimum_iterations,
        on_failure = ift_on_failure,
    )
    _warm_ibz_hvp_workspace!(hvp_ws, sm, obj, U_ibz_star)

    function localize_sym_pullback(U_ibz_bar_thunk)
        U_ibz_bar = unthunk(U_ibz_bar_thunk)
        U_ibz_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        ws_local = _fork_hvp_workspace(hvp_ws)
        Lambda_ibz = if ictx.dim_sym == 0
            L0 = zeros(Complex{T}, size(U_ibz_star))
            (primal_failed || min_failed) && fill!(L0, complex(T(NaN), T(NaN)))
            L0
        else
            rhs_t = similar(U_ibz_star)
            @inbounds for i in axes(rhs_t, 3)
                view(rhs_t, :, :, i) .= .-view(U_ibz_bar, :, :, i) .* ictx.inv_sqrt_w[i]
            end
            ictx.proj_tilde!(rhs_t)
            x_buf = similar(U_ibz_star)
            y_buf = similar(U_ibz_star)
            function hvp_t!(out, xt)
                @inbounds for i in axes(xt, 3)
                    view(x_buf, :, :, i) .= view(xt, :, :, i) .* ictx.inv_sqrt_w[i]
                end
                Wannier._riemannian_hvp_ibz!(y_buf, ws_local, sm, obj, U_ibz_star, x_buf)
                @inbounds for i in axes(out, 3)
                    view(out, :, :, i) .= view(y_buf, :, :, i) .* ictx.sqrt_w[i]
                end
                return out
            end
            α_p = 10 * abs(spread(sm, U_ibz_star).Ω) / max(n_wannier(sm), 1)
            P_sym = ift_precondition ?
                Wannier._IBZBlockPreconditioner(sm, U_ibz_star, α_p; tilde = true, grassmann = gr) :
                nothing
            res = solve_gauge_sensitivity(
                hvp_t!,
                rhs_t;
                project! = ictx.proj_tilde!,
                preconditioner = P_sym,
                rtol = ift_rtol,
                atol = ift_atol,
                max_iter = ift_max_iter,
                warn = false,
            )
            solve_failed = Wannier._check_sensitivity_solve(
                res,
                ift_on_failure;
                consistency_rtol = ift_consistency_rtol,
                mode = :adjoint,
                preconditioned = ift_precondition,
                isolated = isisolated(sm) && !gr,
            )
            Li = similar(U_ibz_star)
            @inbounds for i in axes(Li, 3)
                view(Li, :, :, i) .= view(res.solution, :, :, i) .* ictx.inv_sqrt_w[i]
            end
            (primal_failed || min_failed || solve_failed) && fill!(Li, complex(T(NaN), T(NaN)))
            Li
        end

        U_fbz = Wannier.reconstruct_gauges(U_ibz_star, sc)
        Lambda = Wannier.reconstruct_gauges(Lambda_ibz, sc)
        mb = Model(sm)
        inc_fbz = mb.included_states .& ictx.covariant_ibz[:, [first(p) for p in sc.kpoint_stars.fbz2ibz]]
        model_adm = Model(mb; gauges = U_fbz, included_states = inc_fbz)
        M_ibz_bar = _pullback_reconstruct_overlaps(
            _overlap_vjp_dispatch(model_adm, obj, U_fbz, Lambda, sc), sc
        )
        eig_fbz_bar = _eigenvalues_vjp_localize(model_adm, obj, U_fbz, Lambda)
        eig_ibz_bar = if eig_fbz_bar isa AbstractZero
            ZeroTangent()
        else
            E_ibz_b = zeros(T, size(sm.eigenvalues))
            for (iki, members) in enumerate(sc.kpoint_stars.members), ikf in members
                E_ibz_b[:, iki] .+= view(eig_fbz_bar, :, ikf)
            end
            E_ibz_b
        end
        kn_tan = _stencil_vjp_localize(model_adm, obj, U_fbz, Lambda)
        ns_tan = Tangent{typeof(sc.neighbor_stars)}(;
            kstencil = kn_tan.kstencil,
            ibi_of = NoTangent(),
            ikpb_fbz = NoTangent(),
            minus_b = NoTangent(),
            jh = NoTangent(),
            phase = NoTangent(),
            kpb_fbz = NoTangent(),
        )
        sc_tan = Tangent{typeof(sc)}(;
            bloch_symmetry = NoTangent(),
            wannier_symmetry = NoTangent(),
            kpoint_stars = NoTangent(),
            neighbor_stars = ns_tan,
            projector = NoTangent(),
            kpoint_star_reps = NoTangent(),
            neighbor_star_reps = NoTangent(),
        )
        sm_tan = Tangent{typeof(sm)}(;
            crystal = NoTangent(),
            constraint = sc_tan,
            overlaps = M_ibz_bar,
            gauges = ZeroTangent(),
            eigenvalues = eig_ibz_bar,
            frozen_states = NoTangent(),
            included_states = NoTangent(),
        )
        return NoTangent(), sm_tan, _objective_vjp_localize(model_adm, obj, U_fbz, Lambda), NoTangent()
    end
    return U_ibz_star, localize_sym_pullback
end

function _fullmesh_sensitivity_pullback(
        model::Model{T},
        obj::Objective,
        U_star::Array{Complex{T}, 3},
        hvp_ws,
        primal_failed::Bool,
        min_failed::Bool,
        U_bar;
        ift_rtol::Real,
        ift_atol::Real,
        ift_max_iter::Integer,
        ift_precondition::Bool,
        ift_on_failure::Symbol,
        ift_consistency_rtol::Real,
    ) where {T <: Real}
    ws_local = _fork_hvp_workspace(hvp_ws)
    nw, nk = size(U_star, 2), size(U_star, 3)
    gr = Wannier._is_grassmann(obj)
    dim = Wannier._horizontal_dimension(model, U_star, obj)

    Lambda = if dim == 0
        L0 = zeros(Complex{T}, size(U_star))
        (primal_failed || min_failed) && fill!(L0, complex(T(NaN), T(NaN)))
        L0
    elseif isisolated(model) && !gr
        W_bar = Array{Complex{T}, 3}(undef, nw, nw, nk)
        @inbounds for ik in 1:nk
            Uk = view(U_star, :, :, ik)
            Ubark = view(U_bar, :, :, ik)
            Wk = view(W_bar, :, :, ik)
            mul!(Wk, Uk', Ubark)
            Wk .= 0.5 .* (Wk .- Wk')
        end
        project_horizontal!(W_bar)

        P = ift_precondition ?
            LaplacianPreconditioner(
                model, max(10 * abs(spread(model, U_star).Ω) / max(n_wannier(model), 1), T(1.0e-6))
            ) :
            nothing
        hvp!(HW, W) = _riemannian_hvp_isolated!(HW, ws_local, obj, U_star, W)
        res = solve_gauge_sensitivity(
            hvp!,
            .-W_bar;
            project! = project_horizontal!,
            preconditioner = P,
            rtol = ift_rtol,
            atol = ift_atol,
            max_iter = ift_max_iter,
            warn = false,
        )
        solve_failed = Wannier._check_sensitivity_solve(
            res,
            ift_on_failure;
            consistency_rtol = ift_consistency_rtol,
            mode = :adjoint,
            preconditioned = ift_precondition,
            isolated = true,
        )
        Lambda_W = res.solution
        (primal_failed || min_failed || solve_failed) && fill!(Lambda_W, complex(T(NaN), T(NaN)))
        L_amb = similar(U_star)
        @inbounds for ik in 1:nk
            mul!(view(L_amb, :, :, ik), view(U_star, :, :, ik), view(Lambda_W, :, :, ik))
        end
        L_amb
    else
        proj_stiefel!(dU) = if gr
            project_grassmann_horizontal!(
                dU, U_star, model.frozen_states, model.included_states
            )
        else
            project_stiefel_horizontal!(
                dU, U_star, model.frozen_states, model.included_states
            )
        end
        rhs_st = proj_stiefel!(.-(Array{Complex{T}, 3}(U_bar)))
        α_p = 10 * abs(spread(model, U_star).Ω) / max(nw, 1)
        P_ent = ift_precondition ?
            Wannier._EntangledBlockPreconditioner(model, U_star, α_p) : nothing
        hvp_st!(HdU, dU) = _riemannian_hvp_stiefel!(HdU, ws_local, model, obj, U_star, dU)
        res = solve_gauge_sensitivity(
            hvp_st!,
            rhs_st;
            project! = proj_stiefel!,
            preconditioner = P_ent,
            rtol = ift_rtol,
            atol = ift_atol,
            max_iter = ift_max_iter,
            warn = false,
        )
        solve_failed = Wannier._check_sensitivity_solve(
            res,
            ift_on_failure;
            consistency_rtol = ift_consistency_rtol,
            mode = :adjoint,
            preconditioned = ift_precondition,
            isolated = false,
        )
        (primal_failed || min_failed || solve_failed) && fill!(res.solution, complex(T(NaN), T(NaN)))
        res.solution
    end

    M_bar = _overlap_vjp_dispatch(model, obj, U_star, Lambda)
    kn_tangent = _stencil_vjp_localize(model, obj, U_star, Lambda)
    model_tangent = Tangent{typeof(model)}(;
        crystal = NoTangent(),
        kneighbors = kn_tangent,
        overlaps = M_bar,
        gauges = ZeroTangent(),
        eigenvalues = _eigenvalues_vjp_localize(model, obj, U_star, Lambda),
        frozen_states = NoTangent(),
        included_states = NoTangent(),
    )
    obj_tangent = _objective_vjp_localize(model, obj, U_star, Lambda)
    return model_tangent, obj_tangent
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Model{T},
        obj::Objective,
        layout::Layout;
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
    ) where {T <: Real}
    layout isa Union{ULayout, XYLayout} || throw(
        ArgumentError(
            "rrule(localize, ...) supports ULayout and XYLayout; got $(typeof(layout))"
        ),
    )
    layout isa ULayout && !isisolated(model) && throw(
        ArgumentError("ULayout requires an isolated manifold (n_bands == n_wannier); use XYLayout")
    )
    obj = Wannier._resolve_objective_guides(model, obj)
    U_star, primal_failed = Wannier._localize_for_sensitivity(
        model,
        obj,
        layout;
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        kwargs...,
    )
    hvp_ws = _build_hvp_workspace(model, obj, U_star)
    min_failed = Wannier._check_minimum_curvature(
        hvp_ws,
        model,
        obj,
        U_star;
        check_minimum = ift_check_minimum,
        minimum_rtol = ift_minimum_rtol,
        minimum_iterations = ift_minimum_iterations,
        on_failure = ift_on_failure,
    )
    _warm_hvp_workspace!(hvp_ws, model, obj, U_star)

    function localize_pullback(U_bar_thunk)
        U_bar = unthunk(U_bar_thunk)
        U_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        model_tangent, obj_tangent = _fullmesh_sensitivity_pullback(
            model,
            obj,
            U_star,
            hvp_ws,
            primal_failed,
            min_failed,
            U_bar;
            ift_rtol,
            ift_atol,
            ift_max_iter,
            ift_precondition,
            ift_on_failure,
            ift_consistency_rtol,
        )
        return NoTangent(), model_tangent, obj_tangent, NoTangent()
    end

    return U_star, localize_pullback
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Model{T},
        sc::Wannier.SymmetryConstraint;
        kwargs...,
    ) where {T <: Real}
    U_star, pb = rrule(localize, model, sc, default_objective(model); kwargs...)
    return U_star, U_bar -> pb(U_bar)[1:3]
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Model{T},
        sc::Wannier.SymmetryConstraint,
        s::Wannier.Solver;
        kwargs...,
    ) where {T <: Real}
    U_star, pb = rrule(localize, model, sc, default_objective(model); solver = s, kwargs...)
    return U_star, U_bar -> (pb(U_bar)[1:3]..., NoTangent())
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Model{T},
        sc::Wannier.SymmetryConstraint,
        obj::Objective,
        s::Wannier.Solver;
        kwargs...,
    ) where {T <: Real}
    U_star, pb = rrule(localize, model, sc, obj; solver = s, kwargs...)
    return U_star, U_bar -> (pb(U_bar)..., NoTangent())
end

function ChainRulesCore.rrule(
        ::typeof(localize),
        model::Model{T},
        sc::Wannier.SymmetryConstraint,
        obj::Objective;
        auto_subgroup::Union{Bool, Symbol} = :dual_only,
        atol_symmetry::Real = 1.0e-7,
        atol_degeneracy::Real = 1.0e-4,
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
    ) where {T <: Real}
    if auto_subgroup === false
        sm, sm_pb = rrule(
            SymmetricModel, model, sc; auto_subgroup = false, atol = atol_symmetry, atol_degeneracy
        )
        U_ibz_star, loc_pb = rrule(
            localize,
            sm,
            obj;
            ift_rtol,
            ift_atol,
            ift_max_iter,
            ift_precondition,
            ift_on_failure,
            ift_stationarity_tol,
            ift_consistency_rtol,
            ift_check_minimum,
            ift_minimum_rtol,
            ift_minimum_iterations,
            kwargs...,
        )
        U_star, rg_pb = rrule(Wannier.reconstruct_gauges, U_ibz_star, sm.constraint)

        function localize_model_sc_fixedG_pullback(U_bar_thunk)
            U_bar = unthunk(U_bar_thunk)
            U_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
            _, U_ibz_bar, _ = rg_pb(U_bar)
            _, sm_bar, obj_tangent = loc_pb(U_ibz_bar)
            _, model_tangent, _ = sm_pb(sm_bar)
            return NoTangent(), model_tangent, NoTangent(), obj_tangent
        end
        return U_star, localize_model_sc_fixedG_pullback
    end

    # Full-mesh horizontal sensitivity across all symmetry-lowering sectors G → G_θ
    # with full-mesh stationarity (f_sb == 0) and Palais minimum-curvature guards.
    sm = SymmetricModel(model, sc; auto_subgroup, atol = atol_symmetry, atol_degeneracy)
    obj_res = Wannier._resolve_objective_guides(sm, obj)
    U_ibz_star, primal_failed = Wannier._localize_for_sensitivity(
        sm,
        obj_res,
        default_layout(sm, obj_res);
        on_failure = ift_on_failure,
        stationarity_tol = ift_stationarity_tol,
        minimum_rtol = ift_minimum_rtol,
        kwargs...,
    )
    U_star = Wannier.reconstruct_gauges(U_ibz_star, sm.constraint)

    covariant_ibz = reduce(hcat, sm.constraint.projector.covariant_bands)
    included_adm = model.included_states .& covariant_ibz[:, [first(p) for p in sm.constraint.kpoint_stars.fbz2ibz]]
    model_adm = Model(model; gauges = U_star, included_states = included_adm)
    gr = Wannier._is_grassmann(obj_res)
    ws_full = _build_workspace(model_adm, obj_res, ULayout())
    fg!(nothing, ws_full.GU, model_adm, obj_res, U_star, ws_full)
    g_full = if isisolated(model_adm) && !gr
        W_g = similar(U_star)
        riemannian_gradient!(W_g, model_adm, obj_res, U_star, ws_full)
        project_horizontal!(W_g)
    elseif gr
        project_grassmann_horizontal!(copy(ws_full.GU), U_star, model_adm.frozen_states, model_adm.included_states)
    else
        project_stiefel_horizontal!(copy(ws_full.GU), U_star, model_adm.frozen_states, model_adm.included_states)
    end
    fsb_norm = sqrt(real(dot(g_full, g_full)))
    if !(fsb_norm <= ift_stationarity_tol)
        primal_failed |= Wannier._ift_failure(
            ift_on_failure,
            :primal_not_stationary,
            "the G-symmetric stationary gauge U* is not stationary on the full mesh " *
                "(symmetry-breaking force ‖f_sb‖ = $(round(fsb_norm; sigdigits = 3)) > " *
                "`ift_stationarity_tol` = $(ift_stationarity_tol)), e.g. under a non-monomial " *
                "Wannier representation, so symmetry-lowering perturbations are not tangent " *
                "to a smooth branch through U*. Pass `auto_subgroup = false` to differentiate " *
                "strictly within M^G.",
        )
    end

    hvp_ws = _build_hvp_workspace(model_adm, obj_res, U_star)
    _warm_hvp_workspace!(hvp_ws, model_adm, obj_res, U_star)
    min_failed = Wannier._check_minimum_curvature(
        hvp_ws,
        model_adm,
        obj_res,
        U_star;
        check_minimum = ift_check_minimum,
        minimum_rtol = ift_minimum_rtol,
        minimum_iterations = ift_minimum_iterations,
        on_failure = ift_on_failure,
    )

    function localize_model_sc_pullback(U_bar_thunk)
        U_bar = unthunk(U_bar_thunk)
        U_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        model_tangent, obj_tangent = _fullmesh_sensitivity_pullback(
            model_adm,
            obj_res,
            U_star,
            hvp_ws,
            primal_failed,
            min_failed,
            U_bar;
            ift_rtol,
            ift_atol,
            ift_max_iter,
            ift_precondition,
            ift_on_failure,
            ift_consistency_rtol,
        )
        return NoTangent(), model_tangent, NoTangent(), obj_tangent
    end
    return U_star, localize_model_sc_pullback
end

# ---------------------------------------------------------------------------
# 4. ChainRulesCore.rrule for TightBindingModel, interpolate & coarse_bundle_tensors
# ---------------------------------------------------------------------------

function _apply_Rspace_selection_adjoint(
        selection::Wannier._WignerSeitzSelection,
        selected_bar::AbstractArray,
    )
    nd = ndims(selected_bar)
    q_bar = similar(selected_bar)
    for q_idx in eachindex(selection.quotient_vectors)
        selectdim(q_bar, nd, q_idx) .=
            selectdim(selected_bar, nd, q_idx) ./ selection.degeneracies[q_idx]
    end
    return q_bar
end

function _apply_Rspace_selection_adjoint(
        selection::Wannier._MinimumDistanceSelection,
        selected_bar::AbstractArray,
    )
    n_wann = size(selected_bar, 1)
    components = Tuple(size(selected_bar)[3:(end - 1)])
    n_comps = prod(components; init = 1)
    packed_sel_bar = reshape(
        selected_bar,
        n_wann,
        n_wann,
        n_comps,
        length(selection.representative_vectors),
    )
    packed_q_bar = zeros(
        eltype(selected_bar),
        n_wann,
        n_wann,
        n_comps,
        length(selection.quotient_vectors),
    )
    for (rep_idx, entries) in enumerate(selection.contributions)
        for entry in entries
            packed_q_bar[entry.row, entry.column, :, entry.quotient_index] .+=
                view(packed_sel_bar, entry.row, entry.column, :, rep_idx) ./ entry.denominator
        end
    end
    return reshape(
        packed_q_bar,
        n_wann,
        n_wann,
        components...,
        length(selection.quotient_vectors),
    )
end

function ChainRulesCore.rrule(
        ::Type{<:BlochOperator},
        values::AbstractArray;
        law = Wannier.Scalar(time_reversal = Wannier.Even()),
        hermitian::Bool = false,
    )
    op = BlochOperator(values; law, hermitian)
    function bloch_operator_pullback(op_bar_thunk)
        op_bar = unthunk(op_bar_thunk)
        op_bar isa AbstractZero && return NoTangent(), ZeroTangent()
        v_bar = _field_tangent(op_bar, :values)
        return NoTangent(), isnothing(v_bar) ? ZeroTangent() : v_bar
    end
    return op, bloch_operator_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.subspace_hamiltonian),
        tb::TightBindingModel{T},
        kgrid::AbstractVector{<:Integer};
        bands::AbstractUnitRange = 1:n_wannier(tb),
        reference_states::Union{Nothing, AbstractVector{<:AbstractMatrix}} = nothing,
    ) where {T <: Real}
    kpts = Wannier.uniform_kpoints(kgrid)
    n_kpts = length(kpts)
    n_orb = n_wannier(tb)
    checkbounds(Bool, 1:n_orb, bands) || throw(ArgumentError("bands $bands outside 1:$n_orb"))
    n_b = length(bands)
    n_Rvecs = length(tb.Rspace)

    phase = Matrix{Complex{T}}(undef, n_Rvecs, n_kpts)
    Wannier._fourier_phase_block!(phase, tb.Rspace, kpts)
    Hk_all = Array{Complex{T}, 3}(undef, n_orb, n_orb, n_kpts)
    Wannier._evaluate_wannier_operator!(Hk_all, tb.operators.hamiltonian, phase)

    eigvals_all = Matrix{T}(undef, n_orb, n_kpts)
    eigvecs_all = Array{Complex{T}, 3}(undef, n_orb, n_orb, n_kpts)
    C_all = Vector{Matrix{Complex{T}}}(undef, n_kpts)
    A_all = isnothing(reference_states) ? nothing : Vector{Matrix{Complex{T}}}(undef, n_kpts)
    H_sub = zeros(Complex{T}, n_b, n_b, n_kpts)

    for ik in 1:n_kpts
        Hk_sym = 0.5 .* (view(Hk_all, :, :, ik) .+ view(Hk_all, :, :, ik)')
        Fk = eigen(Hermitian(Hk_sym))
        below = first(bands) > 1 ? Fk.values[first(bands)] - Fk.values[first(bands) - 1] : T(Inf)
        above = last(bands) < n_orb ? Fk.values[last(bands) + 1] - Fk.values[last(bands)] : T(Inf)
        min(below, above) > 1.0e-8 ||
            error("bands $bands are not isolated at kpoint $ik (gap $(min(below, above)))")
        eigvals_all[:, ik] .= Fk.values
        eigvecs_all[:, :, ik] .= Fk.vectors
        C_eig = Fk.vectors[:, bands]
        if isnothing(reference_states)
            C_all[ik] = C_eig
        else
            Ak = C_eig * (C_eig' * reference_states[ik])
            A_all[ik] = Ak
            C_all[ik] = lowdin_orthonormalize(Ak)
        end
        Hs = C_all[ik]' * Hk_sym * C_all[ik]
        H_sub[:, :, ik] .= 0.5 .* (Hs .+ Hs')
    end

    op = BlochOperator(H_sub; law = Wannier.Scalar(time_reversal = Wannier.Even()), hermitian = true)
    comp_bands = setdiff(1:n_orb, bands)

    function subspace_hamiltonian_pullback(op_bar_thunk)
        op_bar = unthunk(op_bar_thunk)
        op_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent()
        H_sub_bar = _field_tangent(op_bar, :values)
        isnothing(H_sub_bar) && return NoTangent(), ZeroTangent(), NoTangent()

        H_R_bar = zeros(Complex{T}, size(tb.operators.hamiltonian.coefficients))
        Hk_bar = zeros(Complex{T}, n_orb, n_orb)

        for ik in 1:n_kpts
            Sk = 0.5 .* (view(H_sub_bar, :, :, ik) .+ view(H_sub_bar, :, :, ik)')
            Ck = C_all[ik]
            if isnothing(reference_states)
                fill!(Hk_bar, zero(Complex{T}))
                for j in 1:n_b
                    s_jj = real(Sk[j, j])
                    cj = view(Ck, :, j)
                    Hk_bar .+= s_jj .* (cj * cj')
                end
            else
                Hk_sym = 0.5 .* (view(Hk_all, :, :, ik) .+ view(Hk_all, :, :, ik)')
                Hk_bar .= Ck * Sk * Ck'
                C_bar = 2 .* (Hk_sym * (Ck * Sk))
                _, A_bar = lowdin_orthonormalize_vjp(A_all[ik], C_bar)
                Phi_k = reference_states[ik]
                P_bar = 0.5 .* (A_bar * Phi_k' .+ Phi_k * A_bar')
                if !isempty(comp_bands)
                    Vk = view(eigvecs_all, :, :, ik)
                    ek = view(eigvals_all, :, ik)
                    V_sub = view(Vk, :, bands)
                    V_comp = view(Vk, :, comp_bands)
                    M_sc = V_sub' * (P_bar * V_comp)
                    for (jc, u) in enumerate(comp_bands), (ja, a) in enumerate(bands)
                        M_sc[ja, jc] /= (ek[a] - ek[u])
                    end
                    K_part = V_sub * M_sc * V_comp'
                    Hk_bar .+= K_part .+ K_part'
                end
            end

            for iR in 1:n_Rvecs
                ph_conj = conj(phase[iR, ik])
                for j in 1:n_orb, i in 1:n_orb
                    H_R_bar[i, j, iR] += ph_conj * Hk_bar[i, j]
                end
            end
        end

        ham_op = tb.operators.hamiltonian
        ham_tan = Tangent{typeof(ham_op)}(;
            coefficients = H_R_bar,
            law = NoTangent(),
            hermitian = NoTangent(),
        )
        ops_nt = map(keys(tb.operators)) do k
            k === :hamiltonian ? ham_tan : NoTangent()
        end
        ops_tan = Tangent{typeof(tb.operators)}(; NamedTuple{keys(tb.operators)}(ops_nt)...)
        tb_tan = Tangent{typeof(tb)}(;
            crystal = NoTangent(),
            centers = NoTangent(),
            Rspace = NoTangent(),
            operators = ops_tan,
            symmetry = NoTangent(),
        )
        return NoTangent(), tb_tan, NoTangent()
    end

    return op, subspace_hamiltonian_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier._tightbinding_from_bloch),
        model::Model{T},
        gauge::AbstractArray{Complex{T}, 3},
        hamiltonian_bloch::Union{Nothing, BlochOperator};
        operators::NamedTuple = (;),
        Rspace_scheme::RSpaceScheme = MinimumDistance(),
        symmetry = nothing,
    ) where {T <: Real}
    if !isempty(operators) || !isnothing(symmetry)
        error("rrule(TightBindingModel, ...) currently supports Hamiltonian-only unsymmetrized models")
    end
    isnothing(hamiltonian_bloch) || hamiltonian_bloch.hermitian || throw(
        ArgumentError("rrule(TightBindingModel, ...) supports only a Hermitian `hamiltonian_bloch`")
    )
    model_gauged = Model(model; gauges = gauge)
    centers, center_pb = rrule(center, model.kneighbors, model.overlaps, gauge; fractional = true)
    selection = Wannier._Rspace_selection(
        real_lattice(model_gauged), Wannier.kgrid(model_gauged), centers, Rspace_scheme
    )
    hamiltonian = isnothing(hamiltonian_bloch) ?
        BlochOperator(model.eigenvalues; law = Wannier.Scalar(time_reversal = Wannier.Even()), hermitian = true) :
        hamiltonian_bloch
    transformed = Wannier._transform_bloch_operator(hamiltonian, gauge)
    phase = Wannier._quotient_fourier_phase(
        Wannier.kpoints(model_gauged), Wannier._quotient_vectors(selection), eltype(transformed)
    )
    rep_vecs = Wannier._representative_vectors(selection)
    q_coeffs = Wannier._quotient_fourier_coefficients(transformed, phase)
    selected = Wannier._apply_Rspace_selection(selection, q_coeffs)
    domain = RSpaceDomain(real_lattice(model_gauged), rep_vecs)
    order = Wannier._canonical_vector_order(domain, rep_vecs)
    sorted_coeffs = Wannier._reorder_vector_axis(selected, order)
    ham_op = WannierOperator(sorted_coeffs, hamiltonian.law, domain; hermitian = true)
    tb = TightBindingModel(model_gauged.crystal, centers, domain, (; hamiltonian = ham_op), nothing)

    function tb_from_bloch_pullback(tb_bar_thunk)
        tb_bar = unthunk(tb_bar_thunk)
        if tb_bar isa AbstractZero
            hb_z = isnothing(hamiltonian_bloch) ? NoTangent() : ZeroTangent()
            return NoTangent(), ZeroTangent(), ZeroTangent(), hb_z
        end
        ops_bar = _field_tangent(tb_bar, :operators)
        ham_bar = _field_tangent(ops_bar, :hamiltonian)
        coeffs_bar = _field_tangent(ham_bar, :coefficients)
        centers_bar = _field_tangent(tb_bar, :centers)

        nb, nw, nk = size(gauge)
        eig_bar = zeros(T, size(model.eigenvalues))
        gauge_bar = zeros(Complex{T}, size(gauge))
        hb_val_bar = if isnothing(hamiltonian_bloch)
            nothing
        elseif ndims(hamiltonian.values) == 2
            zeros(T, size(hamiltonian.values))
        else
            zeros(Complex{T}, size(hamiltonian.values))
        end

        if !isnothing(coeffs_bar)
            inv_order = invperm(order)
            selected_bar = Wannier._reorder_vector_axis(coeffs_bar, inv_order)
            q_coeffs_bar = _apply_Rspace_selection_adjoint(selection, selected_bar)
            packed_q_bar = reshape(q_coeffs_bar, :, size(phase, 2))
            packed_tr_bar = packed_q_bar * phase'
            tr_bar = reshape(packed_tr_bar, nw, nw, nk)

            for ik in 1:nk
                Uk = view(gauge, :, :, ik)
                Sk = 0.5 .* (view(tr_bar, :, :, ik) .+ view(tr_bar, :, :, ik)')
                USk = Uk * Sk
                if isnothing(hamiltonian_bloch)
                    ek = view(model.eigenvalues, :, ik)
                    for b in 1:nb
                        eig_bar[b, ik] = real(dot(view(Uk, b, :), view(USk, b, :)))
                    end
                    view(gauge_bar, :, :, ik) .+= 2 .* (Diagonal(ek) * USk)
                elseif ndims(hamiltonian.values) == 2
                    for b in 1:nb
                        hb_val_bar[b, ik] = real(dot(view(Uk, b, :), view(USk, b, :)))
                    end
                    view(gauge_bar, :, :, ik) .+= 2 .* (Diagonal(view(hamiltonian.values, :, ik)) * USk)
                else
                    mul!(view(hb_val_bar, :, :, ik), USk, Uk')
                    view(gauge_bar, :, :, ik) .+= 2 .* (view(hamiltonian.values, :, :, ik) * USk)
                end
            end
        end

        kn_bar = NoTangent()
        M_bar = ZeroTangent()
        if !isnothing(centers_bar)
            _, kn_bar_c, M_bar_c, U_bar_c = center_pb(centers_bar)
            kn_bar = kn_bar_c
            M_bar = M_bar_c
            gauge_bar .+= U_bar_c
        end

        crystal_bar = NoTangent()
        R_cart_bar = _field_tangent(_field_tangent(tb_bar, :Rspace), :vectors_cart)
        if !isnothing(R_cart_bar)
            lattice_bar = zeros(T, 3, 3)
            for (iR, R) in enumerate(domain.vectors)
                lattice_bar .+= _vec3_cotangent(T, R_cart_bar[iR]) * R'
            end
            crystal_bar = Tangent{typeof(model.crystal)}(; lattice = Mat3{T}(lattice_bar))
        end

        model_tangent = Tangent{typeof(model)}(;
            crystal = crystal_bar,
            kneighbors = kn_bar,
            overlaps = M_bar,
            gauges = ZeroTangent(),
            eigenvalues = isnothing(hamiltonian_bloch) ? eig_bar : ZeroTangent(),
            frozen_states = NoTangent(),
            included_states = NoTangent(),
        )
        hb_tangent = isnothing(hamiltonian_bloch) ? NoTangent() :
            Tangent{typeof(hamiltonian_bloch)}(;
                values = hb_val_bar,
                law = NoTangent(),
                hermitian = NoTangent(),
            )
        return NoTangent(), model_tangent, gauge_bar, hb_tangent
    end

    return tb, tb_from_bloch_pullback
end

function ChainRulesCore.rrule(
        ::Type{<:TightBindingModel},
        model::Model{T},
        gauge::AbstractArray{Complex{T}, 3},
        hamiltonian_bloch::Union{Nothing, BlochOperator};
        kwargs...,
    ) where {T <: Real}
    return rrule(Wannier._tightbinding_from_bloch, model, gauge, hamiltonian_bloch; kwargs...)
end

function ChainRulesCore.rrule(
        ::Type{<:TightBindingModel},
        model::Model{T},
        gauge::AbstractArray{Complex{T}, 3};
        operators::NamedTuple = (;),
        Rspace_scheme::RSpaceScheme = MinimumDistance(),
        symmetry = nothing,
        hamiltonian_bloch::Union{Nothing, BlochOperator} = nothing,
    ) where {T <: Real}
    !isnothing(hamiltonian_bloch) && throw(
        ArgumentError(
            "rrule(TightBindingModel, model, gauge; hamiltonian_bloch = ...) cannot propagate " *
                "cotangents through keyword arguments in ChainRulesCore. Pass `hamiltonian_bloch` " *
                "positionally as `TightBindingModel(model, gauge, hamiltonian_bloch; ...)`."
        ),
    )
    tb, pb = rrule(
        Wannier._tightbinding_from_bloch,
        model,
        gauge,
        nothing;
        operators,
        Rspace_scheme,
        symmetry,
    )
    return tb, tb_bar -> pb(tb_bar)[1:3]
end

function ChainRulesCore.rrule(
        ::Type{<:TightBindingModel},
        model::Model{T};
        kwargs...,
    ) where {T <: Real}
    tb, pb = rrule(TightBindingModel, model, model.gauges; kwargs...)
    function tb_model_only_pullback(tb_bar_thunk)
        _, model_tan, gauge_bar = pb(tb_bar_thunk)
        model_tan isa AbstractZero && return NoTangent(), ZeroTangent()
        bk = ChainRulesCore.backing(model_tan)
        merged_tan = Tangent{typeof(model)}(;
            crystal = bk.crystal,
            kneighbors = bk.kneighbors,
            overlaps = bk.overlaps,
            gauges = gauge_bar,
            eigenvalues = bk.eigenvalues,
            frozen_states = bk.frozen_states,
            included_states = bk.included_states,
        )
        return NoTangent(), merged_tan
    end
    return tb, tb_model_only_pullback
end

function ChainRulesCore.rrule(
        ::typeof(interpolate),
        tb::TightBindingModel{T},
        observable::Observable,
        kpoints::AbstractVector,
    ) where {T <: Real}
    return rrule(interpolate, tb, (observable,), kpoints)
end

function ChainRulesCore.rrule(
        ::typeof(interpolate),
        tb::TightBindingModel{T},
        observables::Tuple,
        kpoints::AbstractVector;
        deg_tol::Real = 1.0e-10,
    ) where {T <: Real}
    all(obs -> obs isa Union{BandEnergy, BandVelocity}, observables) || throw(
        ArgumentError("rrule(interpolate, ...) currently supports BandEnergy and BandVelocity"),
    )

    n_kpts = length(kpoints)
    n_wann = n_wannier(tb)
    n_Rvecs = length(tb.Rspace)
    H_R = tb.operators.hamiltonian.coefficients
    R_cart = tb.Rspace.vectors_cart

    need_vel = any(obs -> obs isa BandVelocity, observables)

    phase = Matrix{Complex{T}}(undef, n_Rvecs, n_kpts)
    Wannier._fourier_phase_block!(phase, tb.Rspace, kpoints)
    H_k = Array{Complex{T}, 3}(undef, n_wann, n_wann, n_kpts)
    Wannier._evaluate_wannier_operator!(H_k, tb.operators.hamiltonian, phase)

    eigvals_all = Matrix{T}(undef, n_wann, n_kpts)
    eigvecs_all = Array{Complex{T}, 3}(undef, n_wann, n_wann, n_kpts)
    for ik in 1:n_kpts
        Fk = eigen(Hermitian(0.5 .* (view(H_k, :, :, ik) .+ view(H_k, :, :, ik)')))
        eigvals_all[:, ik] .= Fk.values
        eigvecs_all[:, :, ik] .= Fk.vectors
    end

    dH_k = need_vel ? Array{Complex{T}, 4}(undef, n_wann, n_wann, 3, n_kpts) : nothing
    vel_all = need_vel ? Array{T, 3}(undef, 3, n_wann, n_kpts) : nothing
    if need_vel
        dphase = similar(phase)
        dvals = Matrix{Complex{T}}(undef, n_wann^2, n_kpts)
        Wannier._evaluate_hamiltonian_gradient!(
            dH_k, tb.operators.hamiltonian, tb.Rspace, phase, dphase, dvals
        )
        prod_buf = Matrix{Complex{T}}(undef, n_wann, n_wann)
        Wannier._band_velocity!(vel_all, dH_k, eigvecs_all, prod_buf)
    end

    res_arrays = map(observables) do obs
        obs isa BandEnergy ? copy(eigvals_all) : copy(vel_all)
    end
    result = NamedTuple{map(Wannier.result_name, observables)}(res_arrays)

    function interpolate_pullback(res_bar_thunk)
        res_bar = unthunk(res_bar_thunk)
        res_bar isa AbstractZero && return NoTangent(), ZeroTangent(), NoTangent(), NoTangent()
        E_bar = _field_tangent(res_bar, :band_energy)
        v_bar = _field_tangent(res_bar, :band_velocity)

        H_R_bar = zeros(Complex{T}, size(H_R))
        R_cart_bar = zeros(Vec3{T}, n_Rvecs)

        Hk_bar = zeros(Complex{T}, n_wann, n_wann)
        dHk_bar = zeros(Complex{T}, n_wann, n_wann, 3)
        G_eig = zeros(Complex{T}, n_wann, n_wann)

        for ik in 1:n_kpts
            Vk = view(eigvecs_all, :, :, ik)
            ek = view(eigvals_all, :, ik)
            fill!(Hk_bar, zero(Complex{T}))
            fill!(dHk_bar, zero(Complex{T}))

            if !isnothing(E_bar)
                Hk_bar .+= Vk * Diagonal(view(E_bar, :, ik)) * Vk'
            end

            if !isnothing(v_bar)
                fill!(G_eig, zero(Complex{T}))
                eff_deg_tol = deg_tol * max(maximum(abs, ek; init = zero(T)), eps(T))
                for α in 1:3
                    vb_α = view(v_bar, α, :, ik)
                    dHk_bar[:, :, α] .+= Vk * Diagonal(vb_α) * Vk'
                    W_α = Vk' * view(dH_k, :, :, α, ik) * Vk
                    for n in 1:n_wann, m in 1:n_wann
                        if m != n && abs(ek[n] - ek[m]) > eff_deg_tol
                            G_eig[m, n] += (vb_α[n] - vb_α[m]) * W_α[m, n] / (ek[n] - ek[m])
                        end
                    end
                end
                Hk_bar .+= Vk * G_eig * Vk'
            end

            for iR in 1:n_Rvecs
                ph_conj = conj(phase[iR, ik])
                ph = phase[iR, ik]
                Rc = R_cart[iR]
                for j in 1:n_wann, i in 1:n_wann
                    comb = Hk_bar[i, j]
                    if !isnothing(v_bar)
                        comb -= im * (
                            Rc[1] * dHk_bar[i, j, 1] +
                                Rc[2] * dHk_bar[i, j, 2] +
                                Rc[3] * dHk_bar[i, j, 3]
                        )
                    end
                    H_R_bar[i, j, iR] += ph_conj * comb
                end

                if !isnothing(v_bar)
                    HR_slice = view(H_R, :, :, iR)
                    f1 = zero(T)
                    f2 = zero(T)
                    f3 = zero(T)
                    for j in 1:n_wann, i in 1:n_wann
                        ih_ph = im * ph * HR_slice[i, j]
                        f1 += real(conj(dHk_bar[i, j, 1]) * ih_ph)
                        f2 += real(conj(dHk_bar[i, j, 2]) * ih_ph)
                        f3 += real(conj(dHk_bar[i, j, 3]) * ih_ph)
                    end
                    R_cart_bar[iR] += Vec3{T}(f1, f2, f3)
                end
            end
        end

        ham_op = tb.operators.hamiltonian
        ham_tan = Tangent{typeof(ham_op)}(;
            coefficients = H_R_bar,
            law = NoTangent(),
            hermitian = NoTangent(),
        )
        ops_nt = map(keys(tb.operators)) do k
            k === :hamiltonian ? ham_tan : NoTangent()
        end
        ops_tan = Tangent{typeof(tb.operators)}(; NamedTuple{keys(tb.operators)}(ops_nt)...)
        rspace_tan = !isnothing(v_bar) ?
            Tangent{typeof(tb.Rspace)}(;
                vectors = NoTangent(),
                vectors_cart = R_cart_bar,
                vector_index = NoTangent(),
            ) :
            NoTangent()

        tb_tan = Tangent{typeof(tb)}(;
            crystal = NoTangent(),
            centers = NoTangent(),
            Rspace = rspace_tan,
            operators = ops_tan,
            symmetry = NoTangent(),
        )
        kpoints_bar = ChainRulesCore.@not_implemented(
            "rrule(interpolate): the derivative with respect to the k-points is not implemented"
        )
        return NoTangent(), tb_tan, NoTangent(), kpoints_bar
    end

    return result, interpolate_pullback
end

function ChainRulesCore.rrule(
        ::typeof(Wannier.coarse_bundle_tensors),
        tb::TightBindingModel{T};
        kgrid = (4, 4, 4),
        frozen_max::Union{Nothing, Real} = nothing,
        frozen_width::Real = 0.25,
        energy_shift_offset::Real = 2.0,
        require_position::Bool = false,
        warn_missing_position::Bool = false,
    ) where {T <: Real}
    (length(kgrid) == 3 && all(>(0), kgrid)) ||
        throw(ArgumentError("kgrid must have 3 positive integers, got $kgrid"))
    haskey(tb.operators, :hamiltonian) ||
        throw(ArgumentError("tb requires a :hamiltonian operator"))
    frozen_max === nothing || frozen_width > 0 ||
        throw(ArgumentError("frozen_width must be positive"))

    hop_op = tb.operators.hamiltonian
    pos_key = haskey(tb.operators, :position) ? :position :
        (haskey(tb.operators, :berry_connection) ? :berry_connection : nothing)
    pos_op = isnothing(pos_key) ? nothing : getfield(tb.operators, pos_key)
    if pos_op === nothing
        require_position && throw(
            ArgumentError(
                "coarse_bundle_tensors with `require_position = true` requires `:position` " *
                    "or `:berry_connection` in `tb.operators`"
            ),
        )
        warn_missing_position && @warn(
            "tb.operators has no `:position` or `:berry_connection`; falling back to diagonal `tb.centers`.",
            maxlog = 1,
        )
    end

    kg = (Int(kgrid[1]), Int(kgrid[2]), Int(kgrid[3]))
    CT = Complex{T}
    nw = n_wannier(tb)
    nR = Wannier.n_Rvectors(tb)
    kpts = Wannier.uniform_kpoints(Vec3(kg))
    nk = length(kpts)
    k_xyz, xyz_k = Wannier.kpoint_mappings(kpts, collect(kg))
    steps = (
        Vec3(1, 0, 0), Vec3(-1, 0, 0),
        Vec3(0, 1, 0), Vec3(0, -1, 0),
        Vec3(0, 0, 1), Vec3(0, 0, -1),
    )
    bvectors_frac = [Vec3{Float64}(s ./ Vec3(kg)) for s in steps]
    recip = Wannier.reciprocal_lattice(Mat3{T}(tb.crystal.lattice))
    bvectors_cart = [Vec3{T}(recip * b) for b in bvectors_frac]
    kpb_k = [xyz_k[mod1.(k_xyz[ik] .+ steps[ib], Vec3(kg))...] for ib in 1:6, ik in 1:nk]
    phase = [cis(2π * dot(k, R)) for R in tb.Rspace.vectors, k in kpts]

    H_mat = reshape(hop_op.coefficients, nw * nw, nR)
    H_raw = reshape(Array{CT}(H_mat * phase), nw, nw, nk)
    H = stack(Wannier._herm(view(H_raw, :, :, ik)) for ik in 1:nk)

    A = if pos_op !== nothing
        A_raw = reshape(Array{CT}(reshape(pos_op.coefficients, nw * nw * 3, nR) * phase), nw, nw, 3, nk)
        [
            (A_raw[i, j, α, ik] + conj(A_raw[j, i, α, ik])) / 2
                for i in 1:nw, j in 1:nw, α in 1:3, ik in 1:nk
        ]
    else
        [
            i == j ? CT((tb.crystal.lattice * tb.centers[i])[α]) : zero(CT)
                for i in 1:nw, j in 1:nw, α in 1:3, _ in 1:nk
        ]
    end

    DH = Array{CT}(undef, nw, nw, 3, nk)
    for α in 1:3
        d_phase = [im * tb.Rspace.vectors_cart[iR][α] * phase[iR, ik] for iR in 1:nR, ik in 1:nk]
        dHα = reshape(H_mat * d_phase, nw, nw, nk)
        for ik in 1:nk
            Hk = view(H, :, :, ik)
            Ak = view(A, :, :, α, ik)
            DH[:, :, α, ik] .= Wannier._herm(view(dHα, :, :, ik) .+ im .* (Hk * Ak .- Ak * Hk))
        end
    end

    M = Array{CT}(undef, nw, nw, 6, nk)
    pb_M = Matrix{_HermitianFuncPullback{T}}(undef, 6, nk)
    cis_neg(x) = cis(-x)
    dcis_neg(x) = -im * cis(-x)
    for ik in 1:nk, ib in 1:6
        ikpb = kpb_k[ib, ik]
        bA = sum(
            bvectors_cart[ib][α] .* ((view(A, :, :, α, ik) .+ view(A, :, :, α, ikpb)) ./ 2)
                for α in 1:3
        )
        M_slice, pb_slice = rrule(Wannier._hermitian_func, cis_neg, dcis_neg, bA)
        M[:, :, ib, ik] .= M_slice
        pb_M[ib, ik] = pb_slice
    end

    minus_b = Wannier.SVector(2, 1, 4, 3, 6, 5)
    has_froz = frozen_max !== nothing
    ef = has_froz ? T(frozen_max) : zero(T)
    tw = T(frozen_width)
    eshift = has_froz ? (ef + T(energy_shift_offset)) : zero(T)

    F = Array{CT}(undef, nw, nw, nk)
    H_tilde = Array{CT}(undef, nw, nw, nk)
    DH_tilde = Array{CT}(undef, nw, nw, 3, nk)
    M_tilde = Array{CT}(undef, nw, nw, 6, nk)
    pb_F = Vector{_HermitianFuncPullback{T}}(undef, nk)

    if !has_froz
        for ik in 1:nk
            F[:, :, ik] .= Matrix{CT}(I, nw, nw)
        end
        H_tilde .= H
        DH_tilde .= DH
        M_tilde .= M
    else
        for ik in 1:nk
            Hk = view(H, :, :, ik)
            Fk_raw, pb_Fk = rrule(
                Wannier._hermitian_func, Wannier._f_win, Wannier._df_win, (Hk - ef * I) ./ tw
            )
            pb_F[ik] = pb_Fk
            Fk = Wannier._herm(Fk_raw)
            F[:, :, ik] .= Fk
            H_tilde[:, :, ik] .= Wannier._herm(Fk * (Hk - eshift * I) * Fk)
            for α in 1:3
                DH_tilde[:, :, α, ik] .= Wannier._herm(Fk * view(DH, :, :, α, ik) * Fk)
            end
        end
        for ik in 1:nk, ib in 1:6
            M_tilde[:, :, ib, ik] .= view(F, :, :, ik) * view(M, :, :, ib, ik) * view(F, :, :, kpb_k[ib, ik])
        end
    end

    bundle = Wannier.CoarseBundle{T}(
        kg, kpts, bvectors_frac, bvectors_cart, kpb_k, minus_b,
        H, A, DH, M, F, H_tilde, DH_tilde, M_tilde,
        has_froz ? ef : nothing, tw, eshift,
    )

    function coarse_bundle_pullback(cb_bar_thunk)
        cb_bar = unthunk(cb_bar_thunk)
        cb_bar isa AbstractZero && return NoTangent(), ZeroTangent()

        H_bar = zeros(CT, nw, nw, nk)
        A_bar = zeros(CT, nw, nw, 3, nk)
        DH_bar = zeros(CT, nw, nw, 3, nk)
        M_bar = zeros(CT, nw, nw, 6, nk)
        F_bar = zeros(CT, nw, nw, nk)
        bvecs_cart_bar = zeros(Vec3{T}, 6)

        bv_in = _field_tangent(cb_bar, :bvectors_cart)
        if !isnothing(bv_in)
            for ib in 1:6
                bvecs_cart_bar[ib] += _vec3_cotangent(T, bv_in[ib])
            end
        end
        H_in = _field_tangent(cb_bar, :H)
        !isnothing(H_in) && (H_bar .+= H_in)
        A_in = _field_tangent(cb_bar, :A)
        !isnothing(A_in) && (A_bar .+= A_in)
        DH_in = _field_tangent(cb_bar, :DH)
        !isnothing(DH_in) && (DH_bar .+= DH_in)
        M_in = _field_tangent(cb_bar, :M)
        !isnothing(M_in) && (M_bar .+= M_in)
        F_in = _field_tangent(cb_bar, :F)
        !isnothing(F_in) && (F_bar .+= F_in)

        Ht_in = _field_tangent(cb_bar, :H_tilde)
        DHt_in = _field_tangent(cb_bar, :DH_tilde)
        Mt_in = _field_tangent(cb_bar, :M_tilde)

        if !has_froz
            !isnothing(Ht_in) && (H_bar .+= Ht_in)
            !isnothing(DHt_in) && (DH_bar .+= DHt_in)
            !isnothing(Mt_in) && (M_bar .+= Mt_in)
        else
            if !isnothing(Mt_in)
                for ik in 1:nk, ib in 1:6
                    ikpb = kpb_k[ib, ik]
                    Fk = view(F, :, :, ik)
                    Fkpb = view(F, :, :, ikpb)
                    Mkb = view(M, :, :, ib, ik)
                    B = view(Mt_in, :, :, ib, ik)
                    M_bar[:, :, ib, ik] .+= Fk' * B * Fkpb'
                    F_bar[:, :, ik] .+= B * Fkpb' * Mkb'
                    F_bar[:, :, ikpb] .+= Mkb' * Fk' * B
                end
            end
            if !isnothing(DHt_in)
                for ik in 1:nk, α in 1:3
                    Fk = view(F, :, :, ik)
                    DHk = view(DH, :, :, α, ik)
                    S = Wannier._herm(view(DHt_in, :, :, α, ik))
                    DH_bar[:, :, α, ik] .+= Fk * S * Fk
                    F_bar[:, :, ik] .+= S * Fk * DHk .+ DHk * Fk * S
                end
            end
            if !isnothing(Ht_in)
                for ik in 1:nk
                    Fk = view(F, :, :, ik)
                    ΔHk = view(H, :, :, ik) - eshift * I
                    S = Wannier._herm(view(Ht_in, :, :, ik))
                    H_bar[:, :, ik] .+= Fk * S * Fk
                    F_bar[:, :, ik] .+= S * Fk * ΔHk .+ ΔHk * Fk * S
                end
            end
            for ik in 1:nk
                SF = Wannier._herm(view(F_bar, :, :, ik))
                _, _, _, X_bar = pb_F[ik](SF)
                H_bar[:, :, ik] .+= X_bar ./ tw
            end
        end

        for ik in 1:nk, ib in 1:6
            ikpb = kpb_k[ib, ik]
            _, _, _, bA_bar = pb_M[ib, ik](view(M_bar, :, :, ib, ik))
            df1, df2, df3 = zero(T), zero(T), zero(T)
            for α in 1:3
                A_avg = 0.5 .* (view(A, :, :, α, ik) .+ view(A, :, :, α, ikpb))
                val_α = real(dot(bA_bar, A_avg))
                α == 1 && (df1 = val_α)
                α == 2 && (df2 = val_α)
                α == 3 && (df3 = val_α)
                half_b = 0.5 * bvectors_cart[ib][α]
                A_bar[:, :, α, ik] .+= half_b .* bA_bar
                A_bar[:, :, α, ikpb] .+= half_b .* bA_bar
            end
            bvecs_cart_bar[ib] += Vec3{T}(df1, df2, df3)
        end

        H_R = hop_op.coefficients
        H_R_bar = zeros(CT, size(H_R))
        R_cart_bar = zeros(Vec3{T}, nR)

        for ik in 1:nk, α in 1:3
            S = Wannier._herm(view(DH_bar, :, :, α, ik))
            Hk = view(H, :, :, ik)
            Ak = view(A, :, :, α, ik)
            H_bar[:, :, ik] .+= im .* (Ak * S .- S * Ak)
            A_bar[:, :, α, ik] .+= im .* (S * Hk .- Hk * S)
            for iR in 1:nR
                ph = phase[iR, ik]
                ph_c = conj(ph)
                rc_α = tb.Rspace.vectors_cart[iR][α]
                acc_rc = zero(T)
                for j in 1:nw, i in 1:nw
                    H_R_bar[i, j, iR] += (-im * rc_α * ph_c) * S[i, j]
                    acc_rc += real(conj(S[i, j]) * (im * ph * H_R[i, j, iR]))
                end
                R_cart_bar[iR] += Vec3{T}(
                    α == 1 ? acc_rc : zero(T),
                    α == 2 ? acc_rc : zero(T),
                    α == 3 ? acc_rc : zero(T),
                )
            end
        end

        for ik in 1:nk
            H_raw_bar = Wannier._herm(view(H_bar, :, :, ik))
            for iR in 1:nR
                ph_c = conj(phase[iR, ik])
                for j in 1:nw, i in 1:nw
                    H_R_bar[i, j, iR] += ph_c * H_raw_bar[i, j]
                end
            end
        end

        lattice_bar = zeros(T, 3, 3)
        recip_bar = zeros(T, 3, 3)
        for ib in 1:6
            recip_bar .+= bvecs_cart_bar[ib] * Vec3{T}(bvectors_frac[ib])'
        end
        lattice_bar .-= Matrix(recip) * recip_bar' * Matrix(inv(tb.crystal.lattice))'

        pos_R_bar = nothing
        centers_bar = NoTangent()
        if pos_op !== nothing
            pos_R_bar = zeros(CT, size(pos_op.coefficients))
            for ik in 1:nk, α in 1:3
                A_raw_bar = Wannier._herm(view(A_bar, :, :, α, ik))
                for iR in 1:nR
                    ph_c = conj(phase[iR, ik])
                    for j in 1:nw, i in 1:nw
                        pos_R_bar[i, j, α, iR] += ph_c * A_raw_bar[i, j]
                    end
                end
            end
        else
            c_bar_vec = zeros(Vec3{T}, nw)
            for i in 1:nw
                c_cart = Vec3{T}(
                    sum(real(A_bar[i, i, 1, ik]) for ik in 1:nk),
                    sum(real(A_bar[i, i, 2, ik]) for ik in 1:nk),
                    sum(real(A_bar[i, i, 3, ik]) for ik in 1:nk),
                )
                lattice_bar .+= c_cart * tb.centers[i]'
                c_bar_vec[i] = tb.crystal.lattice' * c_cart
            end
            centers_bar = c_bar_vec
        end

        ham_tan = Tangent{typeof(hop_op)}(;
            coefficients = H_R_bar,
            law = NoTangent(),
            hermitian = NoTangent(),
        )
        pos_tan = pos_op === nothing ? NoTangent() :
            Tangent{typeof(pos_op)}(;
                coefficients = pos_R_bar,
                law = NoTangent(),
                hermitian = NoTangent(),
            )
        ops_nt = map(keys(tb.operators)) do k
            k === :hamiltonian && return ham_tan
            k === pos_key && return pos_tan
            return NoTangent()
        end
        ops_tan = Tangent{typeof(tb.operators)}(; NamedTuple{keys(tb.operators)}(ops_nt)...)
        cryst_tan = Tangent{typeof(tb.crystal)}(;
            lattice = Mat3{T}(lattice_bar),
            atom_positions = NoTangent(),
            atom_numbers = NoTangent(),
            atom_labels = NoTangent(),
        )
        rspace_tan = Tangent{typeof(tb.Rspace)}(;
            vectors = NoTangent(),
            vectors_cart = R_cart_bar,
            vector_index = NoTangent(),
        )
        tb_tan = Tangent{typeof(tb)}(;
            crystal = cryst_tan,
            centers = centers_bar,
            Rspace = rspace_tan,
            operators = ops_tan,
            symmetry = NoTangent(),
        )
        return NoTangent(), tb_tan
    end

    return bundle, coarse_bundle_pullback
end

end # module WannierChainRulesExt
