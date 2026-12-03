# Implicit differentiation on the entangled manifold with frozen and excluded states,
# under a physical perturbation of the Hamiltonian (fixture `ADFixtures`): the Bloch
# states, the overlaps and the optimal subspace all change, at fixed window masks.
#
# References are fourth-order finite differences of the whole pipeline. Besides the gauge
# and the centres, the derivative of the projector P(k) = U(k) U(k)† is compared: it is
# invariant under every gauge freedom, so it tests the subspace response on its own.
# Sentinel: the centre derivative at a frozen gauge is off by tens of percent.

@testitem "entangled + frozen window: physical perturbation against finite differences" setup = [ADFixtures] begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier

    ref = coupled_reference()
    masks = entangled_masks()
    frozen, included = masks
    # the masks exercise every case: no, one or two (= all) frozen states, and three or
    # four states inside the outer window
    @test sort(unique(vec(sum(frozen; dims = 1)))) == [0, 1, 2]
    @test sort(unique(vec(sum(included; dims = 1)))) == [3, 4]

    tight = (; show_every = 0, g_tol = 1.0e-13, spread_tol = 0.0, max_iter = 20_000)
    θ0 = COUPLED_THETA
    projector(U) = reduce(vcat, [vec(U[:, :, ik] * U[:, :, ik]') for ik in axes(U, 3)])

    function check(obj, masks)
        fz, inc = masks
        build(θ) = entangled_model(θ; reference = ref, masks)
        md = build(dual1(θ0))
        @test !Wannier.isisolated(md)
        Ud = localize(md, obj; tight...)
        U0, dU = cvalue(Ud), cpart(Ud)
        run(θ) = (m = build(θ); (m, localize(m, obj; tight...)))
        dU_fd = fd4(θ -> run(θ)[2], θ0)
        dP_fd = fd4(θ -> projector(run(θ)[2]), θ0)
        dc_fd = fd4(θ -> flat_centers(run(θ)...), θ0)

        dP_ad = reduce(
            vcat,
            [vec(dU[:, :, ik] * U0[:, :, ik]' + U0[:, :, ik] * dU[:, :, ik]') for ik in axes(U0, 3)],
        )
        dc_ad = ForwardDiff.partials.(flat_centers(md, Ud), 1)
        dc_frozen = ForwardDiff.partials.(flat_centers(md, U0), 1)
        hz(d) = Wannier.project_stiefel_horizontal!(copy(d), U0, fz, inc)

        @test norm(dP_fd) > 1.0e-2                       # the subspace really moves
        @test relerr(dc_frozen, dc_fd) > 1.0e-2          # sentinel
        @test relerr(hz(dU), hz(dU_fd)) < 1.0e-7
        @test relerr(dP_ad, dP_fd) < 1.0e-7
        @test relerr(dc_ad, dc_fd) < 1.0e-7
        # the tangent keeps the frozen states inside the subspace and stays in the window
        for ik in axes(U0, 3)
            f = fz[:, ik]
            any(f) && @test norm((dU[:, :, ik] * U0[:, :, ik]' + U0[:, :, ik] * dU[:, :, ik]')[:, f]) < 1.0e-9
            @test all(iszero, dU[.!inc[:, ik], :, ik])
        end
        return nothing
    end

    for obj in (MarzariVanderbilt(), StengelSpaldin(), Frechet(), Quartic(; centering = :actual))
        check(obj, masks)
    end
    # outer window only, no frozen states
    check(MarzariVanderbilt(), (falses(size(frozen)), included))
end
