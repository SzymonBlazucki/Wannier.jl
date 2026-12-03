# Reverse-mode rules (WannierChainRulesExt) against finite differences of the whole
# pipeline, on the coupled fixture (`ADFixtures`). The loss is a weighted sum of Wannier
# centres, which depends on the localized gauge; the total derivative with respect to a
# model parameter θ is assembled from the pullbacks,
#   dL/dθ = ⟨M̄_explicit + M̄_implicit, dM/dθ⟩,
# with dM/dθ from forward mode on the model construction. Sentinel: the explicit part alone
# is off by more than 1e-3.

@testitem "reverse mode: localize pullback against finite differences, isolated and entangled" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using ChainRulesCore
    using Wannier

    ref = coupled_reference()
    masks = entangled_masks()
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0, max_iter = 20_000)
    θ0 = COUPLED_THETA
    inner(a, b) = real(dot(a, b))

    cases = (
        (θ -> coupled_model(θ; reference = ref), ULayout(), MarzariVanderbilt()),
        (θ -> coupled_model(θ; reference = ref), ULayout(), StengelSpaldin()),
        (θ -> entangled_model(θ; reference = ref, masks), XYLayout(), MarzariVanderbilt()),
    )
    for (build, layout, obj) in cases
        m0 = build(θ0)
        dM = cpart(build(dual1(θ0)).overlaps)
        weights = [Wannier.Vec3(0.7, -0.4, 0.9), Wannier.Vec3(-0.3, 1.1, 0.5)]
        loss(m, U) = sum(dot(w, c) for (w, c) in zip(weights, center(m.kneighbors, m.overlaps, U)))

        U0, localize_pb = rrule(localize, m0, obj, layout; tight...)
        _, center_pb = rrule(center, m0.kneighbors, m0.overlaps, U0)
        _, _, M_bar_explicit, U_bar = center_pb(weights)
        _, model_bar, _, _ = localize_pb(U_bar)

        d_explicit = inner(M_bar_explicit, dM)
        d_total = d_explicit + inner(model_bar.overlaps, dM)
        d_fd = fd4(θ -> (m = build(θ); loss(m, localize(m, obj, layout; tight...))), θ0)

        @test abs(d_explicit - d_fd) > 1.0e-3 * abs(d_fd)      # sentinel
        @test d_total ≈ d_fd rtol = 1.0e-7
    end

    # Cotangent of the k-space stencil. Under a homogeneous strain the overlaps of a
    # tight-binding model do not change (they depend on fractional quantities), so the
    # whole derivative of the loss goes through the b-vectors and their weights:
    #   dL/dε = ⟨b̄, db/dε⟩ + ⟨w̄, dw/dε⟩, explicit (centre formula) plus implicit (gauge).
    S = [0.02 0.01 -0.005; 0.01 -0.015 0.02; -0.005 0.02 0.01]
    strained(ε) = coupled_model(θ0; reference = ref, lattice = deformed_lattice(ε, S))
    m0 = strained(0.0)
    m_dual = strained(dual1(0.0))
    @test norm(cpart(m_dual.overlaps)) < 1.0e-12
    stencil = m_dual.kneighbors.kstencil
    db = [ForwardDiff.partials.(b, 1) for b in stencil.bvectors]
    dw = ForwardDiff.partials.(stencil.bweights, 1)
    drecip = ForwardDiff.partials.(stencil.recip_lattice, 1)
    function contract(kn_bar)
        ks = kn_bar.kstencil
        total = sum(dot(g, d) for (g, d) in zip(ks.bvectors, db)) + dot(ks.bweights, dw)
        ks.recip_lattice isa ChainRulesCore.AbstractZero || (total += sum(ks.recip_lattice .* drecip))
        return total
    end
    weights = [Wannier.Vec3(0.7, -0.4, 0.9), Wannier.Vec3(-0.3, 1.1, 0.5)]
    loss(m, U) = sum(dot(w, c) for (w, c) in zip(weights, center(m.kneighbors, m.overlaps, U)))
    U0, localize_pb = rrule(localize, m0, MarzariVanderbilt(), ULayout(); tight...)
    _, center_pb = rrule(center, m0.kneighbors, m0.overlaps, U0)
    _, kn_bar_explicit, _, U_bar = center_pb(weights)
    _, model_bar, _, _ = localize_pb(U_bar)
    d_explicit = contract(kn_bar_explicit)
    d_total = d_explicit + contract(model_bar.kneighbors)
    d_fd = fd4(ε -> (m = strained(ε); loss(m, localize(m, MarzariVanderbilt(), ULayout(); tight...))), 0.0, 2.0e-3)
    @test abs(d_explicit - d_fd) > 1.0e-3 * abs(d_fd)          # sentinel
    @test d_total ≈ d_fd rtol = 1.0e-7
end

@testitem "reverse mode: objective parameters, call forms, zero cotangents" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using ChainRulesCore
    using Wannier
    using Wannier: Vec3

    ref = coupled_reference()
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    m0 = coupled_model(COUPLED_THETA; reference = ref)
    weights = [Vec3(0.7, -0.4, 0.9), Vec3(-0.3, 1.1, 0.5)]
    loss(U) = sum(dot(w, c) for (w, c) in zip(weights, center(m0.kneighbors, m0.overlaps, U)))

    # --- targets and strength of ConstrainedCenters: they move the minimizer
    targets = [Vec3(0.05, -0.03, 0.02), Vec3(1.2, 0.5, 0.4)]
    δt = [Vec3(0.3, -0.2, 0.5), Vec3(-0.4, 0.1, 0.2)]
    obj(λ, s) = ConstrainedCenters(MarzariVanderbilt(), [t + s * d for (t, d) in zip(targets, δt)], λ)
    obj0 = obj(0.5, 0.0)
    U0, pb = rrule(localize, m0, obj0, ULayout(); tight...)
    _, center_pb = rrule(center, m0.kneighbors, m0.overlaps, U0)
    U_bar = center_pb(weights)[4]
    obj_bar = pb(U_bar)[3]
    dλ_fd = fd4(λ -> loss(localize(m0, obj(λ, 0.0), ULayout(); tight...)), 0.5)
    ds_fd = fd4(s -> loss(localize(m0, obj(0.5, s), ULayout(); tight...)), 0.0)
    @test abs(dλ_fd) > 1.0e-6 && abs(ds_fd) > 1.0e-6          # small but resolved (~5e-5)
    @test obj_bar.λ ≈ dλ_fd rtol = 1.0e-7
    @test sum(dot(g, d) for (g, d) in zip(obj_bar.targets, δt)) ≈ ds_fd rtol = 1.0e-7

    # forward rule with an objective tangent only
    dobj = Tangent{typeof(obj0)}(; λ = 1.0)
    U_f, dU_f = frule((NoTangent(), NoTangent(), dobj, NoTangent()), localize, m0, obj0, ULayout(); tight...)
    dU_fd = fd4(λ -> localize(m0, obj(λ, 0.0), ULayout(); tight...), 0.5)
    @test U_f ≈ U0
    @test relerr(horizontal(U0, dU_f), horizontal(U0, dU_fd)) < 1.0e-7
    # objectives without parameters have no cotangent
    @test rrule(localize, m0, MarzariVanderbilt(), ULayout(); tight...)[2](U_bar)[3] isa NoTangent

    # --- shorter call forms return one tangent per argument
    U1, pb1 = rrule(localize, m0; tight...)
    U2, pb2 = rrule(localize, m0, MarzariVanderbilt(); tight...)
    @test length(pb1(U_bar)) == 2 && length(pb2(U_bar)) == 3
    @test pb1(U_bar)[2].overlaps ≈ pb2(U_bar)[2].overlaps
    dm = Tangent{typeof(m0)}(; overlaps = cpart(coupled_model(dual1(COUPLED_THETA); reference = ref).overlaps))
    U_a, dU_a = frule((NoTangent(), dm), localize, m0; tight...)
    U_b, dU_b = frule((NoTangent(), dm, NoTangent(), NoTangent()), localize, m0, MarzariVanderbilt(), ULayout(); tight...)
    @test U_a ≈ U_b && dU_a ≈ dU_b
    @test norm(dU_a) > 1.0e-3

    # --- zero cotangents are accepted
    @test pb(ZeroTangent())[2] isa ZeroTangent
    @test center_pb(ZeroTangent())[3] isa ZeroTangent
    @test center_pb([ZeroTangent(), weights[2]])[3] ≈ center_pb([zero(Vec3{Float64}), weights[2]])[3]
    # --- a layout that does not fit the manifold is refused
    m_ent = entangled_model(COUPLED_THETA; reference = ref)
    @test_throws ArgumentError rrule(localize, m_ent, MarzariVanderbilt(), ULayout(); tight...)
    U_ent_noprec = localize(entangled_model(dual1(COUPLED_THETA); reference = ref), MarzariVanderbilt(), XYLayout(); tight..., ift_precondition = false)
    U_ent_prec = localize(entangled_model(dual1(COUPLED_THETA); reference = ref), MarzariVanderbilt(), XYLayout(); tight..., ift_precondition = true)
    @test isapprox(cpart(U_ent_prec), cpart(U_ent_noprec); rtol = 1.0e-9)
end

@testitem "reverse mode: TightBindingModel and interpolate rules" setup = [ADFixtures] begin
    using LinearAlgebra
    using Random
    using ForwardDiff
    using ChainRulesCore
    using Wannier
    using Wannier: Vec3, Mat3, Crystal, Model

    ref = coupled_reference()
    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0)
    m0 = coupled_model(COUPLED_THETA; reference = ref)
    U0 = localize(m0; tight...)
    rng = MersenneTwister(11)

    # the rule belongs to the TightBindingModel constructor only: it used to be defined on
    # `::UnionAll` and fired for every parametric constructor applied to a `Model`
    @test rrule(Model, m0) === nothing
    @test rrule(Array, m0, U0) === nothing
    @test rrule(Ref, m0) === nothing
    tb, tb_pb = rrule(TightBindingModel, m0, U0)
    @test tb isa TightBindingModel
    @test tb.operators.hamiltonian.coefficients ≈ TightBindingModel(m0, U0).operators.hamiltonian.coefficients

    # velocity cotangent: structurally valid tangents, and the lattice dependence
    # (R_cart = lattice * R) reaches the model's crystal
    q = [Vec3(0.13, 0.27, 0.41), Vec3(-0.21, 0.17, -0.33)]
    res, interp_pb = rrule(interpolate, tb, (BandVelocity(),), q)
    v_bar = randn(rng, size(res.band_velocity))
    _, tb_bar, _, q_bar = interp_pb((; band_velocity = v_bar))
    @test ChainRulesCore.canonicalize(tb_bar) isa Tangent
    @test ChainRulesCore.canonicalize(tb_bar.Rspace) isa Tangent
    @test q_bar isa ChainRulesCore.NotImplemented
    _, model_bar, gauge_bar = tb_pb(tb_bar)

    S = [0.02 0.01 -0.005; 0.01 -0.015 0.02; -0.005 0.02 0.01]
    function velocity_loss(ε)
        lattice = Mat3((I + ε * S) * Matrix(m0.crystal.lattice))
        crystal = Crystal(lattice, m0.crystal.atom_positions, m0.crystal.atom_numbers, m0.crystal.atom_labels)
        m = Model(crystal, m0.kneighbors, m0.overlaps, U0, m0.eigenvalues, m0.frozen_states, m0.included_states)
        v = interpolate(TightBindingModel(m, U0), (BandVelocity(),), q).band_velocity
        return dot(v_bar, v)
    end
    d_fd = fd4(velocity_loss, 0.0)
    @test abs(d_fd) > 1.0e-3
    @test sum(model_bar.crystal.lattice .* (S * Matrix(m0.crystal.lattice))) ≈ d_fd rtol = 1.0e-7

    # gauge cotangent of the same loss against finite differences along a unitary direction
    A = randn(rng, ComplexF64, 2, 2, size(U0, 3))
    for ik in axes(A, 3)
        A[:, :, ik] = (A[:, :, ik] - A[:, :, ik]') / 2
    end
    rotated(t) = cat([U0[:, :, ik] * exp(t * A[:, :, ik]) for ik in axes(U0, 3)]...; dims = 3)
    gauge_loss(t) = dot(v_bar, interpolate(TightBindingModel(m0, rotated(t)), (BandVelocity(),), q).band_velocity)
    dU = cat([U0[:, :, ik] * A[:, :, ik] for ik in axes(U0, 3)]...; dims = 3)
    @test real(dot(gauge_bar, dU)) ≈ fd4(gauge_loss, 0.0) rtol = 1.0e-7

    # an explicit Bloch Hamiltonian must be Hermitian for the rule
    H_non = Wannier.BlochOperator(
        randn(rng, ComplexF64, 2, 2, size(U0, 3)); law = Wannier.Scalar(time_reversal = Wannier.Even()), hermitian = false,
    )
    @test_throws ArgumentError rrule(TightBindingModel, m0, U0; hamiltonian_bloch = H_non)
end
