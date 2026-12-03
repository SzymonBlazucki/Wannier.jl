# Implicit differentiation of the localized gauge on a composite manifold whose bands
# are genuinely coupled (fixture `ADFixtures`, `test/fixtures/ad_fixtures.jl`).
#
# Every accuracy check here has two parts:
#   * an independent reference: fourth-order finite differences of the whole pipeline;
#   * a sentinel: the same derivative taken at a frozen gauge (no implicit response) must
#     be off by more than 1e-3, i.e. the check would fail if the Hessian solve were wrong.

@testitem "coupled bands: every objective against finite differences" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier
    using Wannier: Vec3

    ref = coupled_reference()
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    θ0 = COUPLED_THETA
    build(θ) = coupled_model(θ; reference = ref)
    targets = [Vec3(0.05, -0.03, 0.02), Vec3(1.2, 0.5, 0.4)]
    objectives = (
        MarzariVanderbilt(),
        StengelSpaldin(),
        Frechet(),
        Quartic(; centering = :actual),
        ConstrainedCenters(MarzariVanderbilt(), targets, 0.5),
        ConstrainedCenters(StengelSpaldin(), targets, 0.5),
    )

    for obj in objectives
        md = build(dual1(θ0))
        Ud = localize(md, obj; tight...)
        U0, dU = cvalue(Ud), cpart(Ud)
        run(θ) = (m = build(θ); (m, localize(m, obj; tight...)))
        dU_fd = fd4(θ -> run(θ)[2], θ0)
        dc_fd = fd4(θ -> flat_centers(run(θ)...), θ0)
        dc_ad = ForwardDiff.partials.(flat_centers(md, Ud), 1)
        dc_frozen = ForwardDiff.partials.(flat_centers(md, U0), 1)

        # sentinel: the implicit response matters for this observable
        @test relerr(dc_frozen, dc_fd) > 1.0e-3
        # finite differences of repeated runs also drift along the per-band phase orbit,
        # which the implicit derivative excludes by construction: compare horizontal parts
        @test relerr(horizontal(U0, dU), horizontal(U0, dU_fd)) < 1.0e-8
        @test relerr(dc_ad, dc_fd) < 1.0e-7
    end
end

@testitem "coupled bands: preconditioned solve and N = 4 Jacobian with strain" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier

    ref = coupled_reference()
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    θ0 = COUPLED_THETA

    # preconditioned CG and range-Lanczos solve the same system
    U_lanczos = localize(coupled_model(dual1(θ0); reference = ref), MarzariVanderbilt(); tight...)
    U_pcg = localize(
        coupled_model(dual1(θ0); reference = ref), MarzariVanderbilt();
        tight..., ift_precondition = true,
    )
    @test norm(cpart(U_lanczos)) > 1.0e-2
    @test relerr(cpart(U_pcg), cpart(U_lanczos)) < 1.0e-9

    # parameters: on-site hybridisation, hopping scale, a generic symmetric strain of the
    # triclinic cell (12 b-vectors in 6 shells, all weights respond), an orbital shift
    S = [0.02 0.01 -0.005; 0.01 -0.015 0.02; -0.005 0.02 0.01]
    build(p) = coupled_model(
        p[1]; reference = ref, t = p[2], lattice = deformed_lattice(p[3], S),
        shift = (p[4], zero(p[4]), zero(p[4])),
    )
    # centres and individual spreads: neither is stationary with respect to the gauge
    observe(m, U) = vcat(flat_centers(m, U), spread(m.kneighbors, m.overlaps, U).ω)
    f(p) = (m = build(p); observe(m, localize(m, MarzariVanderbilt(); tight...)))
    p0 = [θ0, 0.14, 0.0, 0.0]

    J_ad = ForwardDiff.jacobian(f, p0)
    U0 = localize(build(p0), MarzariVanderbilt(); tight...)
    J_frozen = ForwardDiff.jacobian(p -> observe(build(p), U0), p0)
    for c in 1:4
        e = [j == c ? 1.0 : 0.0 for j in 1:4]
        col = fd4(δ -> f(p0 .+ δ .* e), 0.0, c == 3 ? 2.0e-3 : 1.0e-3)
        @test relerr(J_frozen[:, c], col) > 1.0e-3     # sentinel
        @test relerr(J_ad[:, c], col) < 1.0e-7
    end
end

@testitem "coupled bands: Hamiltonian in the frame fixed by reference states" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier
    using Wannier: Vec3

    ref = coupled_reference()
    ref12 = [C[:, 1:2] for C in ref]
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    θ0 = COUPLED_THETA
    q = [Vec3(0.13, 0.27, 0.41), Vec3(-0.21, 0.17, -0.33)]

    # away from the reference point the fixed frame is not the eigenbasis: this is said
    m_far = @test_logs (:warn, r"rotated the Bloch frame") match_mode = :any coupled_model(θ0 + 0.2; reference = ref)
    @test all(isfinite, m_far.eigenvalues)
    # at the reference point the frame is the eigenbasis in value, not in derivative, when
    # the perturbation couples the bands: the eigenvalue derivatives are poisoned
    m_dual = @test_logs (:warn, r"couples the selected bands") match_mode = :any coupled_model(dual1(θ0); reference = ref)
    @test all(isnan, rpart(m_dual.eigenvalues))
    @test ForwardDiff.value.(m_dual.eigenvalues) ≈ coupled_model(θ0; reference = ref).eigenvalues

    # with the Hamiltonian of that frame, interpolated band energies have the derivative
    # of the exact bands: on the Wannier mesh they are the eigenvalues of H(k)
    function energies(θ, points)
        tb = coupled_tb(θ)
        m = coupled_model(θ; reference = ref)
        U = localize(m; tight...)
        H = subspace_hamiltonian(tb, COUPLED_KGRID; bands = 1:2, reference_states = ref12)
        return vec(interpolate(TightBindingModel(m, U; hamiltonian_bloch = H), BandEnergy(), points).band_energy)
    end
    kpts = Wannier.uniform_kpoints(COUPLED_KGRID)
    exact(θ) = reduce(vcat, [eigvals(Hermitian(Wannier.bloch_hamiltonians(coupled_tb(θ), kpts)[:, :, ik]))[1:2] for ik in eachindex(kpts)])
    E_mesh = energies(dual1(θ0), kpts)
    @test sort(ForwardDiff.value.(E_mesh)) ≈ sort(exact(θ0))
    @test sum(rpart(E_mesh)) ≈ sum(fd4(exact, θ0)) rtol = 1.0e-7
    # off the mesh: against finite differences of the same pipeline
    E_q = energies(dual1(θ0), q)
    @test all(isfinite, rpart(E_q))
    @test rpart(E_q) ≈ fd4(θ -> energies(θ, q), θ0) rtol = 1.0e-7
end
