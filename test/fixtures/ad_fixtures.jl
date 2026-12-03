# Shared fixtures for the tests of the differentiable localization.
#
# The model here is built so that an error in the implicit (gauge-response) part of a
# derivative cannot hide:
#   * four orbitals at generic positions in a triclinic cell, complex hoppings without any
#     symmetry, so the two lowest bands form a genuinely composite manifold: the optimal
#     gauge mixes them and depends on every parameter (25 L-BFGS iterations and ~30
#     Lanczos vectors at the reference point, against 2 and 3 for the Kane–Mele model);
#   * the triclinic mesh needs 12 b-vectors in 6 independent shells, so the strained
#     stencil is exercised in its general form;
#   * the Bloch gauge is fixed against reference states, so finite differences of the
#     whole pipeline are smooth.
# Each accuracy test built on it should check both an independent reference (finite
# differences or a closed form) and a sentinel: the derivative at a frozen gauge must
# differ from the total one by much more than the test tolerance.
@testmodule ADFixtures begin
    using LinearAlgebra
    using ForwardDiff
    using Wannier
    using Wannier: Mat3, Vec3, Crystal, Model, KSpaceStencil, KpointNeighbors, uniform_kpoints

    export fd4, D1, dual1, cpart, rpart, cvalue, horizontal, relerr,
        COUPLED_LATTICE, COUPLED_KGRID, COUPLED_THETA, coupled_tb, coupled_reference,
        coupled_model, entangled_masks, entangled_model, flat_centers, deformed_lattice,
        sigma_pi_model

    "Fourth-order central finite difference."
    fd4(f, x, h = 1.0e-3) = (-f(x + 2h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2h)) / (12h)

    const D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    dual1(x) = D1(x, ForwardDiff.Partials((1.0,)))
    "First partial of a complex Dual array."
    cpart(A, p = 1) = map(z -> Complex(ForwardDiff.partials(real(z), p), ForwardDiff.partials(imag(z), p)), A)
    "First partial of a real Dual array (or of an array of static vectors)."
    rpart(A, p = 1) = map(x -> ForwardDiff.partials.(x, p), A)
    cvalue(A) = map(z -> Complex(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z))), A)
    relerr(a, b) = norm(a - b) / norm(b)

    "Body-frame horizontal part of an isolated-manifold gauge tangent `dU` at `U`."
    function horizontal(U, dU)
        W = similar(dU)
        for ik in axes(U, 3)
            W[:, :, ik] = U[:, :, ik]' * dU[:, :, ik]
        end
        return Wannier.project_horizontal!(W)
    end

    const COUPLED_LATTICE = [3.1 0.4 0.3; 0.0 2.7 0.5; 0.0 0.0 3.4]   # columns: lattice vectors (Å)
    const COUPLED_KGRID = [3, 3, 2]
    const COUPLED_THETA = 0.3
    const _TAU = ((0.0, 0.0, 0.0), (0.37, 0.21, 0.13), (0.11, 0.58, 0.44), (0.63, 0.29, 0.71))
    const _ONSITE = (-2.0, -1.6, 1.8, 2.3)
    const _RHALF = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1))

    "Lattice deformed by the gradient `F = 1 + ε S` (every lattice vector `a ↦ F a`)."
    deformed_lattice(ε, S; lattice = COUPLED_LATTICE) = (I + ε * Matrix(S)) * lattice

    """
    Four-orbital triclinic tight-binding model. `θ` is the on-site hybridisation of the two
    low orbitals, `t` scales all inter-cell hoppings, `shift` moves orbital 2 (fractional).
    All of them, and `lattice`, may be `ForwardDiff.Dual`.
    """
    function coupled_tb(θ; t = 0.14, lattice = COUPLED_LATTICE, shift = (0.0, 0.0, 0.0))
        T = promote_type(typeof(float(θ)), typeof(float(t)), eltype(lattice), typeof.(float.(shift))...)
        CT = Complex{T}
        lat = Mat3{T}(lattice)
        cryst = Crystal{T}(lat, [Vec3{T}(0, 0, 0)], [1], ["H"])
        Rvecs = vcat([Vec3(0, 0, 0)], [Vec3(r...) for r in _RHALF], [Vec3((-).(r)...) for r in _RHALF])
        Rdom = Wannier.RSpaceDomain(lat, Rvecs)
        ridx(r) = findfirst(==(Vec3(r...)), Rdom.vectors)
        H = zeros(CT, 4, 4, length(Rdom))
        for a in 1:4
            H[a, a, ridx((0, 0, 0))] = _ONSITE[a]
        end
        H[1, 2, ridx((0, 0, 0))] = θ * (0.6 + 0.3im)
        H[2, 1, ridx((0, 0, 0))] = θ * (0.6 - 0.3im)
        for (i, r) in enumerate(_RHALF), a in 1:4, b in 1:4
            h = t * (1.0 + 0.6 * cos(1.7a + 2.9b + 0.6i)) * cis(1.1a - 0.7b + 1.9i)
            H[a, b, ridx(r)] = h
            H[b, a, ridx((-).(r))] = conj(h)
        end
        centers = [Vec3{T}(τ...) for τ in _TAU]
        centers[2] = centers[2] + Vec3{T}(shift...)
        ops = (; hamiltonian = Wannier.WannierOperator(H, Wannier.Scalar(), Rdom; hermitian = true))
        return TightBindingModel(cryst, centers, Rdom, ops, nothing)
    end

    "Reference Bloch states (all four bands) at the reference point, for gauge fixing."
    function coupled_reference(; kgrid = COUPLED_KGRID, θ = COUPLED_THETA)
        C, _ = Wannier._tb_bloch_states(coupled_tb(θ), 1:4, uniform_kpoints(kgrid))
        return C
    end

    "Isolated two-band model (bands 1:2, trial orbitals 1 and 2)."
    function coupled_model(θ; kgrid = COUPLED_KGRID, reference = coupled_reference(; kgrid), kwargs...)
        ref12 = [C[:, 1:2] for C in reference]
        return Model(coupled_tb(θ; kwargs...), kgrid; bands = 1:2, projections = [1, 2], reference_states = ref12)
    end

    """
    Window masks of the entangled problem at the reference point: band 1 is frozen
    everywhere, band 2 where it lies below `froz_max`, and band 4 is excluded where it
    lies above `win_max`. Returns `(frozen, included)`; they are kept fixed when the
    Hamiltonian is perturbed, as the implicit function theorem requires.
    """
    function entangled_masks(; kgrid = COUPLED_KGRID, θ = COUPLED_THETA, froz_max = -1.45, win_max = 2.55)
        _, E = Wannier._tb_bloch_states(coupled_tb(θ), 1:4, uniform_kpoints(kgrid))
        return Wannier.disentanglement_states(E; dis_froz_max = froz_max, dis_win_max = win_max)
    end

    """
    Entangled model: two Wannier functions from the four bands, in the energy eigenbasis
    (so that the window masks select eigenstates). The phase of every eigenvector is fixed
    against the reference state, which keeps the pipeline smooth in the parameters.
    """
    function entangled_model(
            θ; kgrid = COUPLED_KGRID, reference = coupled_reference(; kgrid),
            masks = entangled_masks(; kgrid), kwargs...,
        )
        tb = coupled_tb(θ; kwargs...)
        T = eltype(tb.crystal.lattice)
        kpts = uniform_kpoints(kgrid)
        lattice = tb.crystal.lattice
        kstencil = Wannier.kspace_stencil(Wannier.reciprocal_lattice(lattice), kgrid, kpts)
        kn = KpointNeighbors{T}(KSpaceStencil{T}(kstencil), kpts)
        Hk = Wannier.bloch_hamiltonians(tb, kpts)
        nk = length(kpts)
        C = Vector{Matrix{Complex{T}}}(undef, nk)
        E = zeros(T, 4, nk)
        for ik in 1:nk
            F = Wannier._hermitian_eigen(Hermitian(Hk[:, :, ik]))
            Ck = Matrix{Complex{T}}(F.vectors)
            for n in 1:4
                z = dot(reference[ik][:, n], Ck[:, n])
                Ck[:, n] .*= conj(z) / abs(z)
            end
            C[ik] = Ck
            E[:, ik] .= F.values
        end
        bvecs = Wannier.bvectors(kn; fractional = true)
        M = zeros(Complex{T}, 4, 4, length(bvecs), nk)
        for (ik, k) in enumerate(kpts), ib in eachindex(bvecs)
            ikpb = kn.kpb_k[ib, ik]
            M[:, :, ib, ik] .= C[ik]' * Wannier._tb_shift_matrix(tb, :centers, k, bvecs[ib]) * C[ikpb]
        end
        A = zeros(Complex{T}, 4, 2, nk)
        for ik in 1:nk
            A[:, :, ik] .= C[ik]' * Matrix{Complex{T}}(I, 4, 4)[:, 1:2]
        end
        frozen, included = masks
        return Model(tb.crystal, kn, M, Wannier.lowdin_orthonormalize(A), E, frozen, included)
    end

    """
    Two-orbital (σ, π) chain with overlaps `M_b(η) = d_b R(η)ᵀ exp(-i b ζ σ_x) R(η)` and the
    identity as initial gauge. With `U(θ) = R(θ)` the spread depends on `θ + η` only:
    `Ω = C - 2 (Σ_b w_b d_b² sin²(b ζ)) sin²(2(θ + η))`, so the identity is a saddle point
    at `η = 0` (it moves as `θ_s = -η`) and the minima sit at `θ = ±π/4 - η`.
    """
    function sigma_pi_model(η; Nk = 8, ζ = 0.35, screening = 0.1, a = 2π)
        T = typeof(float(η))
        CT = Complex{T}
        lat = Mat3{T}([a 0 0; 0 10.0 0; 0 0 10.0])
        cryst = Crystal(lat, [Vec3{T}(0, 0, 0)], ["X"])
        kgrid = [Nk, 1, 1]
        kpts = uniform_kpoints(kgrid)
        kn = KpointNeighbors{T}(Wannier.kspace_stencil(Wannier.reciprocal_lattice(lat), kgrid, kpts), kpts)
        R = CT[cos(η) sin(η); -sin(η) cos(η)]
        nb = length(kn.kstencil.bweights)
        M = zeros(CT, 2, 2, nb, Nk)
        for ik in 1:Nk, ib in 1:nb
            bx = kn.kstencil.bvectors[ib][1]
            E = CT[cos(bx * ζ) -im * sin(bx * ζ); -im * sin(bx * ζ) cos(bx * ζ)]
            M[:, :, ib, ik] .= exp(-screening * bx^2) .* (transpose(R) * E * R)
        end
        U0 = repeat(Matrix{CT}(I, 2, 2), 1, 1, Nk)
        return Model(cryst, kn, M, U0, zeros(T, 2, Nk), falses(2, Nk))
    end

    "Wannier centres of gauge `U` as one flat vector (Cartesian, Å)."
    flat_centers(model, U) = reduce(vcat, center(model.kneighbors, model.overlaps, U))
end
