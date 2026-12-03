# The differentiable `localize` must not return a derivative it cannot stand behind:
# a gauge that is not stationary, a saddle point, a Hessian solve that did not converge,
# or a perturbation along a zero mode of the Hessian. See `GaugeSensitivityError`.

@testitem "differentiable localize: failures are reported, not returned" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using ChainRulesCore
    using Wannier
    using Wannier: GaugeSensitivityError

    ref = coupled_reference()
    θ0 = COUPLED_THETA
    build(θ) = coupled_model(θ; reference = ref)
    quiet = (; show_every = 0)
    reason(f) = try
        f()
        :none
    catch err
        err isa GaugeSensitivityError ? err.reason : rethrow()
    end

    # a healthy run passes every check and returns the gauge of the plain localization
    U_ok = localize(build(dual1(θ0)); quiet...)
    U_plain = localize(build(θ0); quiet..., g_tol = 1.0e-13, spread_tol = 0.0)
    @test cvalue(U_ok) ≈ U_plain
    @test all(isfinite, cpart(U_ok))

    # the optimizer stopped before reaching a stationary point (about 25 iterations needed)
    @test reason(() -> localize(build(dual1(θ0)); quiet..., max_iter = 5)) === :primal_not_stationary
    # the Hessian solve stopped early (about 30 Lanczos vectors needed)
    @test reason(() -> localize(build(dual1(θ0)); quiet..., ift_max_iter = 5)) === :linear_solve_not_converged
    @test reason(() -> localize(build(dual1(θ0)); quiet..., ift_max_iter = 5, ift_precondition = true)) ===
        :linear_solve_not_converged
    # a saddle point of the spread: the (σ, π) pair in its symmetric gauge, whose position
    # moves with the perturbation, is caught by the default minimum check (`:saddle_point`)
    # and by the Krylov Rayleigh check (`:negative_curvature`) when `ift_check_minimum = false`
    @test reason(() -> localize(sigma_pi_model(dual1(0.0)), MarzariVanderbilt(); quiet...)) === :saddle_point
    @test reason(
        () -> localize(sigma_pi_model(dual1(0.0)), MarzariVanderbilt(); quiet..., ift_check_minimum = false)
    ) === :negative_curvature

    # `:nan` poisons the derivative and keeps the primal; `:warn` returns it as it is
    U_nan = @test_logs (:warn, r"linear_solve_not_converged") match_mode = :any localize(
        build(dual1(θ0)); quiet..., ift_max_iter = 5, ift_on_failure = :nan,
    )
    @test all(isnan, cpart(U_nan))
    @test cvalue(U_nan) ≈ U_plain
    U_warn = @test_logs (:warn, r"linear_solve_not_converged") match_mode = :any localize(
        build(dual1(θ0)); quiet..., ift_max_iter = 5, ift_on_failure = :warn,
    )
    @test all(isfinite, cpart(U_warn))
    @test relerr(cpart(U_warn), cpart(U_ok)) > 1.0e-3
    @test_throws ArgumentError localize(build(dual1(θ0)); quiet..., ift_on_failure = :ignore)

    # reverse mode: the same checks, at the primal run and inside the pullback
    m0 = build(θ0)
    @test reason(() -> rrule(localize, m0, MarzariVanderbilt(), ULayout(); quiet..., max_iter = 5)) ===
        :primal_not_stationary
    U_bar = randn(ComplexF64, size(U_plain))
    _, pb = rrule(localize, m0, MarzariVanderbilt(), ULayout(); quiet..., ift_max_iter = 5)
    @test reason(() -> pb(U_bar)) === :linear_solve_not_converged
    _, pb_nan = rrule(localize, m0, MarzariVanderbilt(), ULayout(); quiet..., ift_max_iter = 5, ift_on_failure = :nan)
    tangent = @test_logs (:warn, r"linear_solve_not_converged") match_mode = :any pb_nan(U_bar)
    @test all(isnan, tangent[2].overlaps)
    _, pb_ok = rrule(localize, m0, MarzariVanderbilt(), ULayout(); quiet...)
    @test all(isfinite, pb_ok(U_bar)[2].overlaps)
    # forward rule
    dm = Tangent{typeof(m0)}(; overlaps = randn(ComplexF64, size(m0.overlaps)))
    @test reason(() -> frule((NoTangent(), dm, NoTangent(), NoTangent()), localize, m0, MarzariVanderbilt(), ULayout(); quiet..., max_iter = 5)) ===
        :primal_not_stationary
end

@testitem "gauge sensitivity solver: status, null-space diagnostic, Hessian extremes" setup = [ADFixtures] begin
    using LinearAlgebra
    using Random
    using ForwardDiff
    using ChainRulesCore
    using Wannier
    using Wannier: GaugeSensitivityError, solve_gauge_sensitivity, project_horizontal!, uniform_kpoints
    using Wannier.AnalyticModels

    rng = MersenneTwister(7)
    b = project_horizontal!(randn(rng, ComplexF64, 2, 2, 6))

    # consistent positive-definite system: converged, residual at rounding level
    res = solve_gauge_sensitivity((out, x) -> (out .= 2 .* x), b)
    @test res.converged && res.status === :converged
    @test res.inconsistency < 1.0e-12
    @test res.solution ≈ b ./ 2

    # an operator with a null space (the band-mixing, off-diagonal components; it commutes
    # with the horizontal projection) and a right-hand side that has a component there:
    # the least-squares solution is returned, and the part of the right-hand side that
    # cannot be matched is reported
    function singular!(out, x)
        out .= 2 .* x
        out[1, 2, :] .= 0
        out[2, 1, :] .= 0
        return out
    end
    b_ker = zero(b)
    b_ker[1, 2, :] .= b[1, 2, :]
    b_ker[2, 1, :] .= b[2, 1, :]
    b_ran = b .- b_ker
    res_k = solve_gauge_sensitivity(singular!, b)
    @test res_k.converged
    @test res_k.inconsistency ≈ norm(b_ker) / norm(b) rtol = 1.0e-8
    @test res_k.solution ≈ b_ran ./ 2
    # both forward and reverse mode treat a non-zero null-space fraction above
    # `consistency_rtol` as `:rhs_not_in_range`
    @test_throws GaugeSensitivityError Wannier._check_sensitivity_solve(res_k, :error; consistency_rtol = 1.0e-6)
    @test_throws GaugeSensitivityError Wannier._check_sensitivity_solve(
        res_k, :error; consistency_rtol = 1.0e-6, mode = :adjoint
    )
    @test Wannier._check_sensitivity_solve(res_k, :error) === false
    @test Wannier._check_sensitivity_solve(res, :error; consistency_rtol = 1.0e-6) === false
    # right-hand side entirely in the null space
    @test solve_gauge_sensitivity(singular!, b_ker).inconsistency ≈ 1

    # statuses of the failures
    res_neg = solve_gauge_sensitivity((out, x) -> (out .= -2 .* x), b; warn = false)
    @test !res_neg.converged && res_neg.status === :negative_curvature
    @test_throws GaugeSensitivityError Wannier._check_sensitivity_solve(res_neg, :error)
    spectrum = range(0.5, 3.0; length = length(b))
    res_it = solve_gauge_sensitivity((out, x) -> (out .= reshape(spectrum, size(x)) .* x), b; max_iter = 3, warn = false)
    @test !res_it.converged && res_it.status === :iteration_limit

    # the coupled fixture is a strict minimum; the Kane–Mele model at its spin-diagonal
    # stationary point is not (a uniform mixing of the two spin sectors lowers the spread),
    # which the Krylov space of a spin-conserving perturbation cannot see
    ref = coupled_reference()
    m_c = coupled_model(COUPLED_THETA; reference = ref)
    U_c = localize(m_c; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    λ_min, λ_max = gauge_hessian_extremes(m_c, MarzariVanderbilt(), U_c)
    @test 0.1 < λ_min < λ_max

    kgrid = [4, 4, 1]
    km = TightBindingModel(KaneMele(; hopping = 1.0, spin_orbit = 0.06, sublattice_potential = 0.5))
    C0, _ = Wannier._tb_bloch_states(km, 1:2, uniform_kpoints(kgrid))
    m_km = Wannier.Model(km, kgrid; bands = 1:2, projections = 3:4, reference_states = C0)
    U_km = localize(m_km; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    @test gauge_hessian_extremes(m_km, MarzariVanderbilt(), U_km)[1] < -1.0e-3
    rot = [cos(π / 4) sin(π / 4); -sin(π / 4) cos(π / 4)]
    U_rot = similar(U_km)
    for ik in axes(U_km, 3)
        U_rot[:, :, ik] = U_km[:, :, ik] * rot
    end
    @test spread(m_km, U_rot).Ω < spread(m_km, U_km).Ω - 1.0e-3

    # 8. Atomic-limit (Ω == 0) with ift_precondition = true must not crash with BoundsError in ForwardDiff or ChainRules
    V3, M3 = Wannier.Vec3, Wannier.Mat3
    L_at = M3{Float64}(4.0 * I)
    cryst_at = Crystal(L_at, [V3(0.0, 0.0, 0.0)], [14], ["Si"])
    kg_at = [2, 2, 2]; kp_at = uniform_kpoints(kg_at)
    ks_at = Wannier.kspace_stencil(reciprocal_lattice(L_at), kg_at, kp_at)
    kn_at = KpointNeighbors{Float64}(ks_at, kp_at)
    M_at = stack(Matrix{ComplexF64}(I, 2, 2) for _ in 1:length(ks_at.bvectors), _ in 1:length(kp_at))
    U_at = stack(Matrix{ComplexF64}(I, 2, 2) for _ in 1:length(kp_at))
    m_at = Wannier.Model(cryst_at, kn_at, M_at, U_at, zeros(2, length(kp_at)), falses(2, length(kp_at)))
    @test isapprox(spread(m_at, U_at).Ω, 0.0; atol = 1.0e-14)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    dM_at = zeros(Complex{D1}, size(M_at))
    for ik in axes(M_at, 4), ib in axes(M_at, 3)
        dM_at[:, :, ib, ik] .= Complex{D1}.(M_at[:, :, ib, ik])
    end
    m_at_d = Wannier.Model(
        Crystal{D1}(M3{D1}(L_at), [V3{D1}(0.0, 0.0, 0.0)], [14], ["Si"]),
        KpointNeighbors{D1}(kn_at), dM_at, Complex{D1}.(U_at), zeros(D1, 2, length(kp_at)), falses(2, length(kp_at)),
    )
    U_at_d = localize(m_at_d; show_every = 0, g_tol = 1.0e-12, spread_tol = 0.0, ift_precondition = true, ift_on_failure = :warn)
    @test all(z -> isfinite(ForwardDiff.value(real(z))) && isfinite(ForwardDiff.partials(real(z), 1)), U_at_d)
    _, pb_at = ChainRulesCore.rrule(
        localize, m_at, MarzariVanderbilt();
        show_every = 0, g_tol = 1.0e-12, spread_tol = 0.0, ift_precondition = true, ift_on_failure = :warn,
    )
    _, m_bar_at, _ = pb_at(ones(ComplexF64, size(U_at)))
    @test !(m_bar_at isa Exception)

    # 9. Krylov/Lanczos edge guards: empty/mismatched Lanczos vectors, NaN operator, and non-finite curvature rejection
    @test all(isnan, Wannier._lanczos_ritz_extremes(Float64[], Float64[]))
    @test Wannier._lanczos_ritz_extremes([1.0, 2.0, 3.0], Float64[]) == (1.0, 1.0)
    @test all(isnan, Wannier._lanczos_ritz_extremes([1.0, NaN], [0.5]))
    res_nan = solve_gauge_sensitivity((out, x) -> fill!(out, ComplexF64(NaN)), b; warn = false)
    @test !res_nan.converged
    @test_throws GaugeSensitivityError Wannier._check_extremes_curvature(NaN, 1.0, 1.0e-8, :error)
    @test_throws GaugeSensitivityError Wannier._check_extremes_curvature(1.0, NaN, 1.0e-8, :error)
    # _subspace_hessian_extremes terminates cleanly and returns (NaN, NaN) when projector returns 0
    ext_zero = Wannier._subspace_hessian_extremes(
        (out, x) -> copyto!(out, x), x -> fill!(x, 0), 4, (2, 2, 2), Float64; iterations = 8,
    )
    @test all(isnan, ext_zero)
end
