module WannierManoptExt

using Wannier
using Wannier: Problem, Objective, ULayout, XYLayout, ManoptLBFGS, ManoptTrustRegions, Model
using Wannier: LocalizationResult, LocalizationTraceEntry
using Wannier: n_bands, n_wannier, n_kpoints, isisolated, _optimizer_callback
using Manopt
using Manifolds
const MB = Manifolds.ManifoldsBase
using LinearAlgebra: I, dot, ldiv!, mul!, norm, opnorm, svd, svd!
using Printf: @printf
using Random

mutable struct _ManoptStop{F1, F2, A} <: StoppingCriterion
    g_tol::Float64
    max_iter::Int
    iter_offset::Int
    threshold::Float64
    last_U::A
    last_min_ov::Base.RefValue{Float64}
    ensure_grad!::F1
    eval_cost_at!::F2
    store_trace::Bool
    show_every::Int
    trace::Vector{LocalizationTraceEntry{Float64}}
    reason::Symbol
    smallest_ov::Float64
    at_iteration::Int
end

function (sc::_ManoptStop)(mp::AbstractManoptProblem, s::AbstractManoptSolverState, k::Int)
    M = get_manifold(mp)
    st = get_state(s)
    p = get_iterate(st)
    if k == 0
        sc.at_iteration = -1
        sc.reason = :unknown
    end
    # Check overlap threshold BEFORE gradient evaluation so exact M_nn == 0
    # terminates cleanly with :vanishing_overlap instead of DomainError in _omega_grad!.
    if sc.threshold > 0
        p == sc.last_U || sc.eval_cost_at!(p)
        if k > 0 && sc.last_min_ov[] < sc.threshold
            sc.smallest_ov = sc.last_min_ov[]
            sc.reason = :vanishing_overlap
            sc.at_iteration = k
            return true
        end
    end
    try
        sc.ensure_grad!(M, st.X, p)
    catch err
        if err isa DomainError && sc.threshold > 0
            sc.smallest_ov = min(sc.last_min_ov[], 0.0)
            sc.reason = :vanishing_overlap
            sc.at_iteration = k
            return true
        end
        rethrow()
    end
    g_norm = Float64(norm(M, p, st.X))
    tot_k = sc.iter_offset + k
    if (sc.store_trace || (sc.show_every > 0 && tot_k % sc.show_every == 0)) &&
            (isempty(sc.trace) || last(sc.trace).iteration < tot_k)
        f_val = sc.eval_cost_at!(p)
        sc.store_trace && push!(sc.trace, LocalizationTraceEntry(tot_k, f_val, g_norm))
        if sc.show_every > 0 && tot_k % sc.show_every == 0
            @printf("%5d | f = %.8f | |g| = %.3e\n", tot_k, f_val, g_norm)
        end
    end
    if k > 0 && st isa QuasiNewtonState && !isempty(st.direction_update.memory_s)
        sc.ensure_grad!(M, st)
    end
    if k > 0 && sc.threshold > 0 && p == sc.last_U && sc.last_min_ov[] < sc.threshold
        sc.smallest_ov = sc.last_min_ov[]
        sc.reason = :vanishing_overlap
        sc.at_iteration = k
        return true
    end
    if g_norm <= sc.g_tol
        sc.reason = :gradient_tolerance
        sc.at_iteration = k
        return true
    end
    if k >= sc.max_iter
        sc.reason = :iteration_limit
        sc.at_iteration = k
        return true
    end
    return false
end

struct _TRBranchGuard <: StoppingCriterion
    ov_rejects::Base.RefValue{Int}
    min_rej_ov::Base.RefValue{Float64}
    last_k::Base.RefValue{Int}
end

function (g::_TRBranchGuard)(::AbstractManoptProblem, s::AbstractManoptSolverState, k::Int)
    g.last_k[] = k
    st = get_state(s)
    rad_collapsed = hasproperty(st, :trust_region_radius) &&
        st.trust_region_radius < 1.0e-12 && g.ov_rejects[] > 0
    return k > 0 && (g.ov_rejects[] >= 12 || rad_collapsed)
end

@inline function _body_sandwich!(f!, Y, q, X, W_in, W_out)
    @inbounds for ik in axes(q, 3)
        mul!(view(W_in, :, :, ik), view(q, :, :, ik)', view(X, :, :, ik))
    end
    W = f!(W_in, W_out)
    @inbounds for ik in axes(q, 3)
        mul!(view(Y, :, :, ik), view(q, :, :, ik), view(W, :, :, ik))
    end
    return Y
end

function _check_hvp_available(model::Union{Model, Wannier.SymmetricModel}, obj::Objective)
    applicable(Wannier._build_hvp_workspace, model, obj, model.gauges) || throw(
        ArgumentError(
            "ManoptTrustRegions with $(nameof(typeof(obj))) requires `using ForwardDiff` " *
                "alongside `using Manopt, Manifolds` so exact Riemannian Hessian-vector products are available."
        ),
    )
    return nothing
end

_mesh_nk(::AbstractManifold, p) = size(p, 3)

function _resolve_precond_alpha(solver_alpha::Float64, Ω0::Float64, nw::Int)
    α = isnan(solver_alpha) ? (10.0 * abs(Ω0) / max(nw, 1)) : solver_alpha
    return max(α, 1.0e-6)
end

function _build_manopt_ctx(M, p, ws_ov, obj, eval_f!, eval_g!, project_quotient!, make_precond, solver)
    nw = size(p, 2)
    nk = _mesh_nk(M, p)
    G_buf = similar(p)
    Ω0 = Float64(eval_f!(p))
    last_U = copy(p)
    last_cost_U = copy(p)
    last_cost = Ref(Ω0)
    last_min_ov = Ref(Wannier._smallest_diagonal_overlap(ws_ov))
    threshold = (solver.min_overlap > 0 && Wannier._stops_on_vanishing_overlap(obj)) ?
        min(solver.min_overlap, last_min_ov[]) : -Inf
    has_precond, precond! = make_precond(_resolve_precond_alpha(solver.precondition_alpha, Ω0, nw))
    objective_calls = Ref(0)
    gradient_calls = Ref(0)
    last_grad_U = similar(p)
    last_grad_X = similar(p)
    has_grad_cache = Ref(false)

    function eval_cost_at!(q; count::Bool = false)
        if q == last_cost_U
            count && (objective_calls[] += 1)
            copyto!(last_U, q)
            return last_cost[]
        end
        count && (objective_calls[] += 1)
        val = Float64(eval_f!(q))
        copyto!(last_U, q)
        copyto!(last_cost_U, q)
        last_cost[] = val
        last_min_ov[] = Wannier._smallest_diagonal_overlap(ws_ov)
        return val
    end

    cost(::AbstractManifold, q) = eval_cost_at!(q; count = true)

    function grad!(::AbstractManifold, X, q)
        (has_grad_cache[] && q == last_grad_U) && return copyto!(X, last_grad_X)
        gradient_calls[] += 1
        try
            eval_g!(G_buf, q)
        catch err
            if err isa DomainError && threshold > 0
                copyto!(last_U, q)
                last_min_ov[] = 0.0
                return fill!(X, zero(eltype(X)))
            end
            rethrow()
        end
        copyto!(last_U, q)
        last_min_ov[] = Wannier._smallest_diagonal_overlap(ws_ov)
        project_quotient!(M, X, q, G_buf)
        copyto!(last_grad_U, q)
        copyto!(last_grad_X, X)
        has_grad_cache[] = true
        return X
    end

    qn_scale = Ref(1.0)
    py_tmp = similar(p)
    function grad!(M_in::AbstractManifold, st::QuasiNewtonState)
        has_precond || return nothing
        q = get_iterate(st)
        d = st.direction_update
        for i in length(d.memory_s):-1:1
            sy = real(MB.inner(M_in, q, d.memory_s[i], d.memory_y[i]))
            if sy > 0
                precond!(M_in, py_tmp, q, d.memory_y[i])
                yPy = real(MB.inner(M_in, q, d.memory_y[i], py_tmp))
                if yPy > 0 && isfinite(sy / yPy)
                    qn_scale[] = sy / yPy
                end
                break
            end
        end
        return nothing
    end

    function qn_precond!(M_in::AbstractManifold, Y, q, X)
        precond!(M_in, Y, q, X)
        Y .*= qn_scale[]
        return Y
    end

    return (;
        M, p, nw, nk, G_buf, has_precond, threshold, last_U, last_min_ov, has_grad_cache,
        objective_calls, gradient_calls, cost, grad!, eval_cost_at!, project_quotient!, precond!, qn_precond!,
    )
end

function _finalize_manopt_result(ctx, p, iters, reason, smallest_ov, g_tol, elapsed, trace, sol = p)
    ncost = ctx.objective_calls[]
    ngrad = ctx.gradient_calls[]
    f_min = ctx.eval_cost_at!(p)
    g_min = try
        ctx.grad!(ctx.M, ctx.G_buf, p)
        Float64(norm(ctx.M, p, ctx.G_buf))
    catch err
        err isa DomainError ? NaN : rethrow()
    end
    if reason === :unknown
        reason = g_min <= g_tol ? :gradient_tolerance : :iteration_limit
    end
    if reason === :vanishing_overlap
        Wannier._warn_vanishing_overlap(iters, smallest_ov, ctx.threshold)
    end
    return LocalizationResult{typeof(sol), Float64}(
        sol, f_min, g_min, iters, ncost, ngrad, reason === :gradient_tolerance, reason, elapsed, trace
    )
end

struct _ManoptFn{F} <: Function
    f::F
end
(w::_ManoptFn)(q)::Float64 = Float64(w.f(q))
(w::_ManoptFn)(M::AbstractManifold, q)::Float64 = Float64(w.f(M, q))
(w::_ManoptFn)(M::AbstractManifold, st::QuasiNewtonState) = (w.f(M, st); nothing)
(w::_ManoptFn)(M::AbstractManifold, Y, q) = (w.f(M, Y, q); Y)
(w::_ManoptFn)(M::AbstractManifold, Y, q, X) = (w.f(M, Y, q, X); Y)

function _zero_dim_result(ctx, solver, to_sol)
    ctx.grad!(ctx.M, ctx.G_buf, ctx.p)
    f0 = ctx.eval_cost_at!(ctx.p)
    g0 = Float64(norm(ctx.M, ctx.p, ctx.G_buf))
    tr = solver.store_trace ? [LocalizationTraceEntry(0, f0, g0)] : LocalizationTraceEntry{Float64}[]
    return _finalize_manopt_result(ctx, ctx.p, 0, :gradient_tolerance, Inf, solver.g_tol, 0.0, tr, to_sol(ctx.p))
end

function _run_manopt_lbfgs(ctx, solver, to_sol = identity)
    manifold_dimension(ctx.M) == 0 && return _zero_dim_result(ctx, solver, to_sol)
    trace = LocalizationTraceEntry{Float64}[]
    stop = _ManoptStop(
        solver.g_tol, solver.max_iter, 0, ctx.threshold, ctx.last_U, ctx.last_min_ov,
        _ManoptFn(ctx.grad!), _ManoptFn(ctx.eval_cost_at!),
        solver.store_trace, solver.show_every, trace, :unknown, Inf, -1,
    )
    t0 = time_ns()
    ls = WolfePowellLinesearch(
        ctx.M;
        retraction_method = PolarRetraction(),
        vector_transport_method = ProjectionTransport(),
        max_stepsize = π * sqrt(2.0 * ctx.nk),
        stop_when_stepsize_less = 1.0e-6,
    )
    state = quasi_Newton!(
        ctx.M, _ManoptFn(ctx.cost), _ManoptFn(ctx.grad!), ctx.p;
        evaluation = InplaceEvaluation(),
        retraction_method = PolarRetraction(),
        vector_transport_method = ProjectionTransport(),
        stepsize = ls,
        memory_size = solver.memory_size,
        (project!) = _ManoptFn(ctx.project_quotient!),
        preconditioner = ctx.has_precond ? _ManoptFn(ctx.qn_precond!) : nothing,
        stopping_criterion = stop,
        return_state = true,
    )
    res_p = get_solver_result(state)
    iters = max(get_count(get_state(state), :Iterations), max(0, stop.at_iteration))
    return _finalize_manopt_result(
        ctx, res_p, iters, stop.reason, stop.smallest_ov,
        solver.g_tol, (time_ns() - t0) / 1.0e9, trace, to_sol(res_p),
    )
end

function _run_manopt_tr(
        ctx, hvp_ws, r_src, apply_hess!, extremes_fn, solver;
        guard_ov::Bool = true, to_sol = identity,
    )
    M, p, nk = ctx.M, ctx.p, ctx.nk
    manifold_dimension(M) == 0 && return _zero_dim_result(ctx, solver, to_sol)
    D1 = eltype(eltype(hvp_ws.r_init))
    last_hvp_obj = Ref{Union{Nothing, typeof(p)}}(nothing)
    last_hvp_buf = zero(p)

    function sync_hvp!(q)
        if q !== last_hvp_obj[] || q != last_hvp_buf
            q == ctx.last_U || ctx.eval_cost_at!(q)
            rs = r_src()
            @inbounds for n in eachindex(hvp_ws.r_init)
                rn = rs[n]
                hvp_ws.r_init[n] = Wannier.Vec3{D1}(D1(rn[1]), D1(rn[2]), D1(rn[3]))
            end
            copyto!(last_hvp_buf, q)
            last_hvp_obj[] = q
        end
        return nothing
    end

    hess!(::AbstractManifold, Y, q, X) = (sync_hvp!(q); apply_hess!(Y, q, X))
    ov_rejects = Ref(0)
    min_rej_ov = Ref(Inf)
    last_k = Ref(0)

    function tr_cost(M_in::AbstractManifold, q)
        if q == p
            return ctx.cost(M_in, q)
        end
        val = ctx.cost(M_in, q)
        if !isfinite(val) || (guard_ov && ctx.threshold > 0 && ctx.last_min_ov[] == 0.0)
            ov_rejects[] += 1
            min_rej_ov[] = min(min_rej_ov[], ctx.last_min_ov[])
            return Inf
        end
        ov_rejects[] = 0
        return val
    end

    sub_max = min(solver.sub_max_iter, max(1, manifold_dimension(M)))
    trace = LocalizationTraceEntry{Float64}[]
    q_plus = similar(p)
    q_minus = similar(p)
    total_iters = 0
    n_escapes = 0
    reason = :unknown
    smallest_ov = Inf
    w_cost = _ManoptFn(tr_cost)
    w_grad = _ManoptFn(ctx.grad!)
    w_hess = _ManoptFn(hess!)
    w_pre = _ManoptFn(ctx.precond!)
    w_proj = _ManoptFn(ctx.project_quotient!)
    w_eval = _ManoptFn(ctx.eval_cost_at!)
    t0 = time_ns()

    while true
        ov_rejects[] = 0
        min_rej_ov[] = Inf
        last_k[] = 0
        stop = _ManoptStop(
            solver.g_tol, max(0, solver.max_iter - total_iters), total_iters, ctx.threshold,
            ctx.last_U, ctx.last_min_ov, w_grad, w_eval,
            solver.store_trace, solver.show_every, trace, :unknown, Inf, -1,
        )
        stop_crit = guard_ov ? (stop | _TRBranchGuard(ov_rejects, min_rej_ov, last_k)) : stop
        sub_stop = StopAfterIteration(sub_max) |
            StopWhenResidualIsReducedByFactorOrPower(; κ = 0.1, θ = 1.0) |
            StopWhenTrustRegionIsExceeded() |
            StopWhenCurvatureIsNegative() |
            StopWhenModelIncreased()
        state = trust_regions!(
            M, w_cost, w_grad, w_hess, p;
            evaluation = InplaceEvaluation(),
            retraction_method = PolarRetraction(),
            preconditioner = w_pre,
            (project!) = w_proj,
            randomize = false,
            stopping_criterion = stop_crit,
            sub_stopping_criterion = sub_stop,
            return_state = true,
        )
        copyto!(p, get_solver_result(state))
        total_iters += max(get_count(get_state(state), :Iterations), max(0, stop.at_iteration), last_k[])
        if guard_ov && stop.reason === :unknown && ov_rejects[] > 0
            reason = :vanishing_overlap
            smallest_ov = min_rej_ov[]
        else
            reason = stop.reason
            smallest_ov = stop.smallest_ov
        end
        (solver.check_saddle && reason === :gradient_tolerance) || break
        sync_hvp!(p)
        ext = extremes_fn(hvp_ws, p, n_escapes)
        (isfinite(ext.λ_min) && ext.λ_min < -solver.saddle_tol * max(1.0, abs(ext.λ_max))) || break
        if total_iters >= solver.max_iter
            reason = :iteration_limit
            break
        end
        f_curr = ctx.eval_cost_at!(p)
        η = min(0.5 * sqrt(Float64(nk)), 2.0)
        escaped = false
        for _ in 1:30
            retract!(M, q_plus, p, η .* ext.v_min, PolarRetraction())
            f_p = ctx.cost(M, q_plus)
            ov_p = ctx.last_min_ov[]
            retract!(M, q_minus, p, (-η) .* ext.v_min, PolarRetraction())
            f_m = ctx.cost(M, q_minus)
            ov_m = ctx.last_min_ov[]
            q_b, f_b, ov_b = (f_p <= f_m) ? (q_plus, f_p, ov_p) : (q_minus, f_m, ov_m)
            if (ctx.threshold <= 0 || ov_b >= ctx.threshold) &&
                    (f_b < f_curr - 1.0e-4 * η^2 * abs(ext.λ_min) || (η < 1.0e-4 && f_b < f_curr))
                copyto!(p, q_b)
                total_iters += 1
                n_escapes += 1
                ctx.has_grad_cache[] = false
                if solver.store_trace || (solver.show_every > 0 && total_iters % solver.show_every == 0)
                    ctx.grad!(M, ctx.G_buf, p)
                    gn = Float64(norm(M, p, ctx.G_buf))
                    solver.store_trace && push!(trace, LocalizationTraceEntry(total_iters, f_b, gn))
                    if solver.show_every > 0 && total_iters % solver.show_every == 0
                        @printf("%5d | f = %.8f | |g| = %.3e\n", total_iters, f_b, gn)
                    end
                end
                escaped = true
                break
            end
            η *= 0.5
        end
        if !escaped
            reason = :saddle_point
            break
        end
    end
    return _finalize_manopt_result(
        ctx, p, total_iters, reason, smallest_ov, solver.g_tol,
        (time_ns() - t0) / 1.0e9, trace, to_sol(p),
    )
end

# Isolated ULayout (quotient-projected manifold so ProjectionTransport has zero vertical drift)

@inline function _polar!(out::AbstractMatrix, A::AbstractMatrix)
    F = svd!(A)
    return mul!(out, F.U, F.Vt)
end

struct _IsolatedQuotientStiefel{T <: Real, MBase <: AbstractManifold} <: MB.AbstractManifold{ℂ}
    base::MBase
    nk::Int
    dim::Int
    grassmann::Bool
    W_in::Array{Complex{T}, 3}
    W_out::Array{Complex{T}, 3}
end

_mesh_nk(M::_IsolatedQuotientStiefel) = M.nk
_mesh_nk(M::_IsolatedQuotientStiefel, _) = M.nk
MB.representation_size(M::_IsolatedQuotientStiefel) = MB.representation_size(M.base)
MB.manifold_dimension(M::_IsolatedQuotientStiefel) = M.dim
MB.injectivity_radius(M::_IsolatedQuotientStiefel) = MB.injectivity_radius(M.base)
MB.injectivity_radius(M::_IsolatedQuotientStiefel, r::MB.AbstractRetractionMethod) = MB.injectivity_radius(M.base, r)
MB.injectivity_radius(M::_IsolatedQuotientStiefel, p) = MB.injectivity_radius(M.base, p)
MB.injectivity_radius(M::_IsolatedQuotientStiefel, p, r::MB.AbstractRetractionMethod) = MB.injectivity_radius(M.base, p, r)
MB.inner(M::_IsolatedQuotientStiefel, p, X, Y) = MB.inner(M.base, p, X, Y)
MB.norm(M::_IsolatedQuotientStiefel, p, X) = MB.norm(M.base, p, X)
MB.zero_vector(M::_IsolatedQuotientStiefel, p) = MB.zero_vector(M.base, p)
MB.zero_vector!(M::_IsolatedQuotientStiefel, X, p) = MB.zero_vector!(M.base, X, p)
MB.retract_polar!(M::_IsolatedQuotientStiefel, q, p, X) =
    MB.retract!(M.base, q, p, X, MB.PolarRetraction())
MB.retract_polar_fused!(M::_IsolatedQuotientStiefel, q, p, X, t::Number) =
    MB.retract_fused!(M.base, q, p, X, t, MB.PolarRetraction())

function MB.project!(M::_IsolatedQuotientStiefel, Y, q, X)
    if M.grassmann
        return fill!(Y, zero(eltype(Y)))
    end
    return _body_sandwich!((Wi, _) -> Wannier.project_horizontal!(Wi), Y, q, X, M.W_in, M.W_out)
end

function _setup_manopt_ulayout(prob::Problem{<:Model, <:Objective, <:ULayout}, solver)
    model = prob.model
    isisolated(model) ||
        throw(ArgumentError("ULayout requires an isolated manifold (n_bands == n_wannier); use XYLayout"))
    nb, nw, nk = n_bands(model), n_wannier(model), n_kpoints(model)
    CT = eltype(model.gauges)
    RT = real(CT)
    gr = prob.objective isa Wannier.InvariantSpread
    base = PowerManifold(Stiefel(nb, nw, ℂ), ArrayPowerRepresentation(), nk)
    dim = gr ? 0 : max(0, nk * nw * nw - nw)
    W_in = zeros(CT, nw, nw, nk)
    W_out = zeros(CT, nw, nw, nk)
    M = _IsolatedQuotientStiefel{RT, typeof(base)}(base, nk, dim, gr, W_in, W_out)
    fg_cb! = _optimizer_callback(prob)
    p = Wannier.initial_variables(model, prob.layout)
    if solver.perturbation > 0
        Wannier._perturb_start!(
            p,
            Wannier.manifold(model, prob.layout),
            solver.perturbation,
            something(solver.seed, 0x0000000000000001),
        )
    end
    proj_q!(::AbstractManifold, Y, q, X) = MB.project!(M, Y, q, X)
    function make_precond(α)
        solver.precondition === :laplacian || return (false, proj_q!)
        P = Wannier.LaplacianPreconditioner(model, α)
        apply_p!(::AbstractManifold, Y, q, X) = _body_sandwich!(
            (Wi, Wo) -> (Wannier.project_horizontal!(Wi); ldiv!(Wo, P, Wi); Wannier.project_horizontal!(Wo)),
            Y, q, X, W_in, W_out,
        )
        return (true, apply_p!)
    end
    ctx = _build_manopt_ctx(
        M, p, prob.workspace, prob.objective,
        q -> fg_cb!(true, nothing, q),
        (G, q) -> fg_cb!(nothing, G, q),
        proj_q!, make_precond, solver,
    )
    return ctx, W_in, W_out
end

function Wannier.solve(prob::Problem{<:Model{T}, <:Objective, <:ULayout}, solver::ManoptLBFGS) where {T <: Real}
    return _run_manopt_lbfgs(_setup_manopt_ulayout(prob, solver)[1], solver)::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

function Wannier.solve(prob::Problem{<:Model{T}, <:Objective, <:ULayout}, solver::ManoptTrustRegions) where {T <: Real}
    model = prob.model
    obj = prob.objective
    _check_hvp_available(model, obj)
    ctx, W_in, W_out = _setup_manopt_ulayout(prob, solver)
    hvp_ws = Wannier._build_hvp_workspace(model, obj, ctx.p)
    return _run_manopt_tr(
        ctx,
        hvp_ws,
        () -> prob.workspace.r,
        (Y, q, X) -> _body_sandwich!(
            (Wi, Wo) -> Wannier._riemannian_hvp_isolated!(Wo, hvp_ws, obj, q, Wi),
            Y, q, X, W_in, W_out,
        ),
        (hws, q, ne) -> Wannier._gauge_hessian_extremes(
            hws, model, obj, q;
            iterations = 80, rng = Random.Xoshiro(0x5eed + ne),
            eigenvector = true, early_exit_negative_rtol = solver.saddle_tol,
        ),
        solver;
        guard_ov = Wannier._stops_on_vanishing_overlap(obj),
    )::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

# Stateless Entangled ConstrainedStiefelMesh & CovariantStiefelMesh

abstract type _AbstractStiefelMesh{T <: Real} <: MB.AbstractManifold{ℂ} end
_mesh_nk(M::_AbstractStiefelMesh) = M.nk
_mesh_nk(M::_AbstractStiefelMesh, _) = _mesh_nk(M)
MB.representation_size(M::_AbstractStiefelMesh) = (M.nb, M.nw, M.nk)
MB.manifold_dimension(M::_AbstractStiefelMesh) = M.dim
MB.injectivity_radius(M::_AbstractStiefelMesh) = sqrt(2.0 * _mesh_nk(M))
MB.injectivity_radius(M::_AbstractStiefelMesh, ::MB.AbstractRetractionMethod) = sqrt(2.0 * _mesh_nk(M))
MB.injectivity_radius(M::_AbstractStiefelMesh, _) = sqrt(2.0 * _mesh_nk(M))
MB.injectivity_radius(M::_AbstractStiefelMesh, _, ::MB.AbstractRetractionMethod) = sqrt(2.0 * _mesh_nk(M))
Manopt.max_stepsize(M::_AbstractStiefelMesh) = π * sqrt(2.0 * _mesh_nk(M))
Manopt.max_stepsize(M::_AbstractStiefelMesh, _) = π * sqrt(2.0 * _mesh_nk(M))
MB.inner(::_AbstractStiefelMesh, _, X, Y) = real(dot(X, Y))
MB.norm(::_AbstractStiefelMesh, _, X) = sqrt(real(dot(X, X)))
MB.zero_vector(::_AbstractStiefelMesh, p) = zero(p)
MB.zero_vector!(::_AbstractStiefelMesh, X, _) = fill!(X, zero(eltype(X)))
MB.retract_polar!(M::_AbstractStiefelMesh, q, p, X) =
    MB.retract_polar_fused!(M, q, p, X, one(real(eltype(p))))

struct _RetractScratch{T <: Real}
    Vk::Matrix{Complex{T}}
    UtV::Matrix{Complex{T}}
    Ωk::Matrix{Complex{T}}
    Zk::Matrix{Complex{T}}
    ZΩ::Matrix{Complex{T}}
    Pf::Matrix{Complex{T}}
    tmp_bn::Matrix{Complex{T}}
    pol_bn::Matrix{Complex{T}}
    pol_ww::Matrix{Complex{T}}
end

function _RetractScratch(::Type{T}, nb::Int, nw::Int) where {T <: Real}
    CT = Complex{T}
    return _RetractScratch{T}(
        Matrix{CT}(undef, nb, nw),
        Matrix{CT}(undef, nw, nw),
        Matrix{CT}(undef, nw, nw),
        Matrix{CT}(undef, nb, nw),
        Matrix{CT}(undef, nb, nw),
        Matrix{CT}(undef, nw, nw),
        Matrix{CT}(undef, nb, nw),
        Matrix{CT}(undef, nb, nw),
        Matrix{CT}(undef, nw, nw),
    )
end

struct ConstrainedStiefelMesh{T <: Real} <: _AbstractStiefelMesh{T}
    nb::Int
    nw::Int
    nk::Int
    dim::Int
    grassmann::Bool
    frozen::Matrix{Bool}
    included::Matrix{Bool}
    scratch::_RetractScratch{T}
end

function ConstrainedStiefelMesh(model::Model{T}; grassmann::Bool = false) where {T <: Real}
    nb, nw, nk = n_bands(model), n_wannier(model), n_kpoints(model)
    ref_obj = grassmann ? Wannier.InvariantSpread() : Wannier.MarzariVanderbilt()
    dim = Wannier._horizontal_dimension(model, model.gauges, ref_obj)
    return ConstrainedStiefelMesh{T}(
        nb, nw, nk, dim, grassmann, Matrix(model.frozen_states), Matrix(model.included_states),
        _RetractScratch(T, nb, nw),
    )
end

function MB.project!(M::ConstrainedStiefelMesh, Y, p, X)
    Y === X || copyto!(Y, X)
    if M.grassmann
        return Wannier.project_grassmann_horizontal!(Y, p, M.frozen, M.included)
    end
    return Wannier.project_stiefel_horizontal!(Y, p, M.frozen, M.included)
end

function MB.retract_polar_fused!(M::ConstrainedStiefelMesh{T}, q, p, X, t::Number) where {T <: Real}
    CT = Complex{T}
    s = M.scratch
    (; Vk, UtV, Ωk, Zk, ZΩ, Pf, tmp_bn, pol_bn, pol_ww) = s
    nb, nw = M.nb, M.nw
    @inbounds for ik in 1:M.nk
        Uk = view(p, :, :, ik)
        for j in 1:nw, b in 1:nb
            Vk[b, j] = M.included[b, ik] ? CT(t * X[b, j, ik]) : zero(CT)
        end
        mul!(UtV, Uk', Vk)
        copyto!(Zk, Vk)
        mul!(Zk, Uk, UtV, -one(CT), one(CT))
        has_froz = false
        for b in 1:nb
            if M.frozen[b, ik]
                has_froz = true
                break
            end
        end
        if has_froz
            fill!(Pf, zero(CT))
            for b in 1:nb
                M.frozen[b, ik] || continue
                for j in 1:nw, i in 1:nw
                    Pf[i, j] += conj(Uk[b, i]) * Uk[b, j]
                end
            end
            mul!(tmp_bn, Zk, Pf)
            Zk .-= tmp_bn
        end
        if M.grassmann
            for j in 1:nw, b in 1:nb
                pol_bn[b, j] = Uk[b, j] + Zk[b, j]
            end
            _polar!(view(q, :, :, ik), pol_bn)
        else
            for j in 1:nw, i in 1:nw
                Ωk[i, j] = T(0.5) * (UtV[i, j] - conj(UtV[j, i]))
            end
            mul!(ZΩ, Zk, Ωk)
            if has_froz
                mul!(tmp_bn, ZΩ, Pf)
                ZΩ .-= tmp_bn
            end
            for j in 1:nw, b in 1:nb
                pol_bn[b, j] = Uk[b, j] + Zk[b, j] - ZΩ[b, j]
            end
            _polar!(tmp_bn, pol_bn)
            for j in 1:nw, i in 1:nw
                pol_ww[i, j] = (i == j ? one(CT) : zero(CT)) + Ωk[i, j]
            end
            _polar!(UtV, pol_ww)
            mul!(view(q, :, :, ik), tmp_bn, UtV)
        end
    end
    return q
end

function _is_admissible_xy(
        U::AbstractArray{<:Complex, 3},
        frozen::AbstractMatrix{Bool},
        included::AbstractMatrix{Bool},
    )
    @inbounds for ik in axes(U, 3)
        Uk = view(U, :, :, ik)
        opnorm(Uk' * Uk - I) <= 1.0e-11 || return false
        any(b -> !included[b, ik] && norm(view(Uk, b, :)) > 1.0e-11, axes(U, 1)) && return false
        f = findall(view(frozen, :, ik))
        (!isempty(f) && opnorm(Uk[f, :] * Uk[f, :]' - I) > 1.0e-11) && return false
    end
    return true
end

function _build_stiefel_ctx(
        M, p, model_adm, obj, ws_ov, eval_f!, eval_g!, solver;
        horizontal_precond::Bool = true,
    )
    proj_q!(::AbstractManifold, Y, q, X) = MB.project!(M, Y, q, X)
    function make_precond(α)
        solver.precondition === :laplacian || return (false, proj_q!)
        P = Wannier._EntangledBlockPreconditioner(model_adm, p, α; horizontal = horizontal_precond)
        apply_p!(::AbstractManifold, Y, q, X) = (
            Wannier._apply_entangled_precond!(Y, P, q, X);
            MB.project!(M, Y, q, Y)
        )
        return (true, apply_p!)
    end
    return _build_manopt_ctx(M, p, ws_ov, obj, eval_f!, eval_g!, proj_q!, make_precond, solver)
end

function _setup_manopt_xylayout(prob::Problem{<:Model, <:Objective, <:XYLayout}, solver)
    model, obj, ws = prob.model, prob.objective, prob.workspace
    M = ConstrainedStiefelMesh(model; grassmann = obj isa Wannier.InvariantSpread)
    p = _is_admissible_xy(model.gauges, M.frozen, M.included) ? copy(model.gauges) :
        Wannier._xy_retract(model.gauges, M.frozen, ws.xy)
    if solver.perturbation > 0
        ξ = randn(Random.Xoshiro(something(solver.seed, 0x0000000000000001)), eltype(p), size(p))
        MB.project!(M, ξ, p, ξ)
        MB.retract_polar_fused!(M, p, p, ξ, solver.perturbation)
    end
    if obj isa Union{Wannier.Frechet, Wannier.ConstrainedCenters{<:Wannier.Frechet}}
        f_obj = obj isa Wannier.ConstrainedCenters ? obj.objective : obj
        Wannier.compute_MU_Mt!(ws, model.kneighbors, model.overlaps, p)
        ws.r .= Wannier._frechet_start(f_obj, model.kneighbors.kstencil, Wannier._zone_average_overlaps(ws.Mt))
    end
    return _build_stiefel_ctx(
        M, p, model, obj, ws,
        q -> Wannier.fg!(true, nothing, model, obj, q, ws),
        (G, q) -> Wannier.fg!(nothing, G, model, obj, q, ws),
        solver,
    )
end

function Wannier.solve(prob::Problem{<:Model{T}, <:Objective, <:XYLayout}, solver::ManoptLBFGS) where {T <: Real}
    return _run_manopt_lbfgs(_setup_manopt_xylayout(prob, solver), solver)::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

function Wannier.solve(prob::Problem{<:Model{T}, <:Objective, <:XYLayout}, solver::ManoptTrustRegions) where {T <: Real}
    model, obj = prob.model, prob.objective
    _check_hvp_available(model, obj)
    ctx = _setup_manopt_xylayout(prob, solver)
    M = ctx.M
    X_hvp = similar(ctx.p)
    hvp_ws = Wannier._build_hvp_workspace(model, obj, ctx.p)
    return _run_manopt_tr(
        ctx,
        hvp_ws,
        () -> prob.workspace.r,
        (Y, q, X) -> (
            MB.project!(M, X_hvp, q, X);
            Wannier._riemannian_hvp_stiefel!(Y, hvp_ws, model, obj, q, X_hvp);
            MB.project!(M, Y, q, Y)
        ),
        (hws, q, ne) -> Wannier._gauge_hessian_extremes(
            hws, model, obj, q;
            iterations = 80, rng = Random.Xoshiro(0x5eed + ne),
            eigenvector = true, early_exit_negative_rtol = solver.saddle_tol,
        ),
        solver;
        guard_ov = Wannier._stops_on_vanishing_overlap(obj),
    )::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

struct CovariantStiefelMesh{T <: Real} <: _AbstractStiefelMesh{T}
    nb::Int
    nw::Int
    nk::Int
    nk_fbz::Int
    dim::Int
    grassmann::Bool
    ibz_mesh::ConstrainedStiefelMesh{T}
    sc::Wannier.SymmetryConstraint{T}
    included_ibz::BitMatrix
    weights::Vector{T}
    q_coeffs::Vector{Vector{T}}
    xy_ibz::Wannier._XYStructure
end

_mesh_nk(M::CovariantStiefelMesh) = M.nk_fbz
MB.inner(M::CovariantStiefelMesh{T}, _, X, Y) where {T} =
    sum((M.weights[i] * real(dot(view(X, :, :, i), view(Y, :, :, i))) for i in 1:M.nk); init = zero(T))
MB.norm(M::CovariantStiefelMesh, p, X) = sqrt(MB.inner(M, p, X, X))

function MB.project!(M::CovariantStiefelMesh, Y, q, X)
    if M.grassmann
        Y === X || copyto!(Y, X)
        Wannier.project_grassmann_horizontal!(Y, q, M.ibz_mesh.frozen, M.included_ibz)
        Wannier.project_covariant!(Y, M.sc)
        return Wannier.project_grassmann_horizontal!(Y, q, M.ibz_mesh.frozen, M.included_ibz)
    end
    Wannier.project_mfroz_rgrad!(Y, X, q, M.ibz_mesh.frozen, M.included_ibz)
    Wannier.project_covariant!(Y, M.sc)
    Wannier.project_mfroz_rgrad!(Y, Y, q, M.ibz_mesh.frozen, M.included_ibz)
    return Wannier._project_ibz_phases!(Y, q, M.weights, M.nk_fbz, M.q_coeffs)
end

function MB.retract_polar_fused!(M::CovariantStiefelMesh, q, p, X, t::Number)
    xi_buf = copy(X)
    Wannier.project_covariant!(xi_buf, M.sc)
    if M.grassmann
        Wannier.project_grassmann_horizontal!(xi_buf, p, M.ibz_mesh.frozen, M.included_ibz)
    else
        Wannier.project_mfroz_rgrad!(xi_buf, xi_buf, p, M.ibz_mesh.frozen, M.included_ibz)
    end
    return MB.retract_polar_fused!(M.ibz_mesh, q, p, xi_buf, t)
end

const _SymProblem = Problem{
    <:SymmetricModel,
    <:Objective,
    <:Union{Wannier.SchurLayout, Wannier.SymmetricXYLayout},
}

function _setup_manopt_symmetric(prob::_SymProblem, solver)
    sm, obj = prob.model, prob.objective
    sc = sm.constraint
    ws_sym = prob.workspace isa Wannier.SchurWorkspace ? prob.workspace.inner : prob.workspace
    T = real(eltype(sm.gauges))
    gr = Wannier._is_grassmann(obj)
    p = Wannier.finalize_result(sm, prob.layout, Wannier.initial_variables(sm, prob.layout))
    ictx = Wannier._ibz_tangent_context(sm, p; grassmann = gr)
    nb, nw, nki = n_bands(sm), n_wannier(sm), n_kpoints(sm)
    xy_ibz = Wannier._xy_structure(sm.frozen_states, nw, ictx.included_ibz)
    if !_is_admissible_xy(p, sm.frozen_states, ictx.included_ibz)
        p = Wannier._xy_retract(p, sm.frozen_states, xy_ibz)
    end
    ibz_mesh = ConstrainedStiefelMesh{T}(
        nb, nw, nki, 0, gr, Matrix(sm.frozen_states), Matrix(ictx.included_ibz),
        _RetractScratch(T, nb, nw),
    )
    M = CovariantStiefelMesh{T}(
        nb, nw, nki, ictx.nk_fbz, ictx.dim_sym, gr, ibz_mesh, sc,
        ictx.included_ibz, ictx.weights, ictx.q_coeffs, xy_ibz,
    )
    if solver.perturbation > 0
        ξ = randn(Random.Xoshiro(something(solver.seed, 0x0000000000000001)), eltype(p), size(p))
        MB.project!(M, ξ, p, ξ)
        MB.retract_polar_fused!(M, p, p, ξ, solver.perturbation)
    end
    r_buf = if ws_sym isa Wannier.SymmetricFullMeshWorkspace
        ws_sym.full.r
    elseif obj isa Union{Wannier.Frechet, Wannier.ConstrainedCenters{<:Wannier.Frechet}}
        ws_sym.frechet_centers
    else
        ws_sym.r
    end
    if obj isa Union{Wannier.Frechet, Wannier.ConstrainedCenters{<:Wannier.Frechet}}
        r_buf .= evaluate(sm, obj isa Wannier.ConstrainedCenters ? obj.objective : obj, p).r
    end
    eval_f!(q) = Wannier.fg!(true, nothing, sm, obj, q, ws_sym)
    function eval_g!(G, q)
        Wannier.fg!(nothing, ws_sym.G_ibz, sm, obj, q, ws_sym)
        @inbounds for i in 1:nki
            view(G, :, :, i) .= view(ws_sym.G_ibz, :, :, i) ./ M.weights[i]
        end
        return G
    end
    proj_q!(::AbstractManifold, Y, q, X) = MB.project!(M, Y, q, X)
    function make_precond(α)
        solver.precondition === :laplacian || return (false, proj_q!)
        P = Wannier._IBZBlockPreconditioner(sm, p, α; grassmann = gr)
        apply_p!(::AbstractManifold, Y, q, X) = (
            Wannier._apply_ibz_precond!(Y, P, q, X);
            MB.project!(M, Y, q, Y)
        )
        return (true, apply_p!)
    end
    ctx = _build_manopt_ctx(M, p, ws_sym, obj, eval_f!, eval_g!, proj_q!, make_precond, solver)
    return ctx, () -> r_buf
end

function Wannier.solve(prob::Problem{<:SymmetricModel{T}, <:Objective, <:Union{Wannier.SchurLayout, Wannier.SymmetricXYLayout}}, solver::ManoptLBFGS) where {T <: Real}
    return _run_manopt_lbfgs(_setup_manopt_symmetric(prob, solver)[1], solver)::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

function Wannier.solve(prob::Problem{<:SymmetricModel{T}, <:Objective, <:Union{Wannier.SchurLayout, Wannier.SymmetricXYLayout}}, solver::ManoptTrustRegions) where {T <: Real}
    sm, obj = prob.model, prob.objective
    _check_hvp_available(sm, obj)
    ctx, r_src = _setup_manopt_symmetric(prob, solver)
    M = ctx.M
    X_hvp = similar(ctx.p)
    gr = Wannier._is_grassmann(obj)
    hvp_ws = Wannier._build_hvp_workspace(sm, obj, ctx.p)
    return _run_manopt_tr(
        ctx,
        hvp_ws,
        r_src,
        (Y, q, X) -> (
            MB.project!(M, X_hvp, q, X);
            Wannier._riemannian_hvp_ibz!(Y, hvp_ws, sm, obj, q, X_hvp);
            MB.project!(M, Y, q, Y)
        ),
        (hws, q, ne) -> Wannier._ibz_sym_hessian_extremes(
            hws, sm, Wannier._ibz_tangent_context(sm, q; grassmann = gr), obj, q;
            iterations = 80, rng = Random.Xoshiro(0x5eed + ne),
            eigenvector = true, early_exit_negative_rtol = solver.saddle_tol,
            ibz_eigenvector = true,
        ),
        solver;
        guard_ov = Wannier._stops_on_vanishing_overlap(obj),
    )::LocalizationResult{Array{Complex{T}, 3}, Float64}
end

end # module
