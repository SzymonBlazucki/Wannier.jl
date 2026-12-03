@testitem "lowdin_orthonormalize Sylvester JVP, VJP, and multi-chunk Dual dispatch" begin
    using LinearAlgebra
    using Random
    using ForwardDiff
    using ChainRulesCore

    rng = MersenneTwister(42)
    nb, nw = 6, 3

    # Construct A with TWO EXACTLY DEGENERATE singular values (σ₁ = σ₂ = 1.7)
    U_left = Matrix(qr(randn(rng, ComplexF64, nb, nb)).Q)[:, 1:nw]
    V_right = Matrix(qr(randn(rng, ComplexF64, nw, nw)).Q)
    sigmas = [1.7, 1.7, 0.85]
    A = U_left * Diagonal(sigmas) * V_right'
    dA = randn(rng, ComplexF64, nb, nw)
    U_bar = randn(rng, ComplexF64, nb, nw)

    # 1. JVP vs 4th-order Richardson finite differences at exact singular-value degeneracy
    U, dU = lowdin_orthonormalize_jvp(A, dA)
    @test U' * U ≈ I(nw)
    h = 1.0e-4
    dU_fd = (
        -lowdin_orthonormalize(A + 2h * dA) +
        8 * lowdin_orthonormalize(A + h * dA) -
        8 * lowdin_orthonormalize(A - h * dA) +
        lowdin_orthonormalize(A - 2h * dA)
    ) / (12h)
    @test isapprox(dU, dU_fd; rtol = 1.0e-11)

    # 2. Exact VJP-JVP adjoint duality under real inner product Re(tr(X' * Y))
    _, A_bar = lowdin_orthonormalize_vjp(A, U_bar)
    lhs = real(tr(U_bar' * dU))
    rhs = real(tr(A_bar' * dA))
    @test isapprox(lhs, rhs; rtol = 1.0e-14)

    # 3. ForwardDiff.Dual dispatch (single-chunk N = 1 and multi-chunk N = 3, 2D and 3D)
    dA2 = randn(rng, ComplexF64, nb, nw)
    dA3 = randn(rng, ComplexF64, nb, nw)
    _, dU2 = lowdin_orthonormalize_jvp(A, dA2)
    _, dU3 = lowdin_orthonormalize_jvp(A, dA3)

    D3 = ForwardDiff.Dual{Nothing, Float64, 3}
    A_dual3 = [
        Complex(
            D3(real(A[i, j]), ForwardDiff.Partials((real(dA[i, j]), real(dA2[i, j]), real(dA3[i, j])))),
            D3(imag(A[i, j]), ForwardDiff.Partials((imag(dA[i, j]), imag(dA2[i, j]), imag(dA3[i, j])))),
        ) for i in 1:nb, j in 1:nw
    ]
    U_dual3 = lowdin_orthonormalize(A_dual3)
    for (p, ref_dU) in enumerate((dU, dU2, dU3))
        dU_p = [
            Complex(
                ForwardDiff.partials(real(U_dual3[i, j]), p),
                ForwardDiff.partials(imag(U_dual3[i, j]), p),
            ) for i in 1:nb, j in 1:nw
        ]
        @test isapprox(dU_p, ref_dU; rtol = 1.0e-14)
    end

    A3d = repeat(A_dual3, 1, 1, 2)
    U3d = lowdin_orthonormalize(A3d)
    @test U3d[:, :, 1] == U_dual3
    @test U3d[:, :, 2] == U_dual3

    # 4. ChainRulesCore frule and rrule (2D and 3D)
    U_f, dU_f = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dA), lowdin_orthonormalize, A)
    @test isapprox(dU_f, dU; rtol = 1.0e-14)
    U_r, pb = ChainRulesCore.rrule(lowdin_orthonormalize, A)
    _, A_bar_r = pb(U_bar)
    @test isapprox(A_bar_r, A_bar; rtol = 1.0e-14)

    A_3d_primal = repeat(A, 1, 1, 2)
    dA_3d_primal = repeat(dA, 1, 1, 2)
    U_bar_3d = repeat(U_bar, 1, 1, 2)
    _, dU_3d_f = ChainRulesCore.frule((ChainRulesCore.NoTangent(), dA_3d_primal), lowdin_orthonormalize, A_3d_primal)
    _, pb_3d = ChainRulesCore.rrule(lowdin_orthonormalize, A_3d_primal)
    _, A_bar_3d = pb_3d(U_bar_3d)
    @test isapprox(real(dot(U_bar_3d, dU_3d_f)), real(dot(A_bar_3d, dA_3d_primal)); rtol = 1.0e-14)

    # 19. _hermitian_eigen respects Hermitian(M, :L) (ignoring poisoned upper triangle)
    D1 = ForwardDiff.Dual{Nothing, Float64, 1}
    d1(x, dx) = D1(x, ForwardDiff.Partials((dx,)))
    M_dirty = Complex{D1}[
        Complex(d1(1.0, 0.2), zero(D1))       Complex(d1(9.0e6, 5.0e6), d1(3.0e6, 1.0e6));
        Complex(d1(0.3, 0.1), d1(0.4, -0.2))  Complex(d1(2.0, -0.3), zero(D1))
    ]
    M_clean = Complex{D1}[
        M_dirty[1, 1]       conj(M_dirty[2, 1]);
        M_dirty[2, 1]       M_dirty[2, 2]
    ]
    F_L = Wannier._hermitian_eigen(Hermitian(M_dirty, :L))
    F_U = Wannier._hermitian_eigen(Hermitian(M_clean, :U))
    @test isapprox(ForwardDiff.value.(F_L.values), ForwardDiff.value.(F_U.values); atol = 1.0e-14)
    @test isapprox(ForwardDiff.partials.(F_L.values, 1), ForwardDiff.partials.(F_U.values, 1); atol = 1.0e-13)

    # 20. 3-fold and 4-fold degenerate commuting multi-partial perturbations in _hermitian_eigen
    D2 = ForwardDiff.Dual{Nothing, Float64, 2}
    H3 = Hermitian(Complex{D2}[
        Complex(D2(1.0, ForwardDiff.Partials((1.0, 2.0))), zero(D2))  zero(Complex{D2})                                              zero(Complex{D2});
        zero(Complex{D2})                                              Complex(D2(1.0, ForwardDiff.Partials((1.0, -3.0))), zero(D2)) zero(Complex{D2});
        zero(Complex{D2})                                              zero(Complex{D2})                                              Complex(D2(1.0, ForwardDiff.Partials((-2.0, 5.0))), zero(D2))
    ])
    F3 = Wannier._hermitian_eigen(H3)
    @test sort(ForwardDiff.partials.(F3.values, 1)) ≈ [-2.0, 1.0, 1.0]
    @test sort(ForwardDiff.partials.(F3.values, 2)) ≈ [-3.0, 2.0, 5.0]

    D3_c = ForwardDiff.Dual{Nothing, Float64, 3}
    Q4 = Matrix(qr(randn(MersenneTwister(99), ComplexF64, 4, 4)).Q)
    d1_4 = [1.0, 1.0, -2.0, -2.0]
    d2_4 = [3.0, -1.0, 2.0, 2.0]
    d3_4 = [0.0, 0.0, 4.0, -5.0]
    H4_diag = Diagonal([Complex(D3_c(2.0, ForwardDiff.Partials((d1_4[i], d2_4[i], d3_4[i]))), zero(D3_c)) for i in 1:4])
    H4 = Hermitian(Complex{D3_c}.(Q4) * H4_diag * Complex{D3_c}.(Q4'))
    F4 = Wannier._hermitian_eigen(H4)
    @test sort(ForwardDiff.partials.(F4.values, 1)) ≈ sort(d1_4) atol = 1.0e-12
    @test sort(ForwardDiff.partials.(F4.values, 2)) ≈ sort(d2_4) atol = 1.0e-12
    @test sort(ForwardDiff.partials.(F4.values, 3)) ≈ sort(d3_4) atol = 1.0e-12

    # 21. frule((NoTangent(), ZeroTangent()), lowdin_orthonormalize, A) for 2D & 3D
    U_z2, dU_z2 = ChainRulesCore.frule((ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent()), lowdin_orthonormalize, A)
    @test U_z2 ≈ U && dU_z2 isa ChainRulesCore.ZeroTangent
    U_z3, dU_z3 = ChainRulesCore.frule((ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent()), lowdin_orthonormalize, A_3d_primal)
    @test U_z3 ≈ repeat(U, 1, 1, 2) && dU_z3 isa ChainRulesCore.ZeroTangent

    # 22. Singular / rank-deficient A throws DomainError instead of ~3e15 clamp blowup
    @test_throws DomainError lowdin_orthonormalize_jvp(zeros(ComplexF64, 2, 2), ones(ComplexF64, 2, 2))
    @test_throws DomainError lowdin_orthonormalize_vjp(zeros(ComplexF64, 2, 2), ones(ComplexF64, 2, 2))
    A_rd = ComplexF64[1 2; 2 4]
    @test_throws DomainError lowdin_orthonormalize_jvp(A_rd, ones(ComplexF64, 2, 2))
    @test_throws DomainError lowdin_orthonormalize_vjp(A_rd, ones(ComplexF64, 2, 2))

    # 23. Nested Dual{Dual} (ForwardDiff.hessian) throws clean ArgumentError instead of raw MethodError
    @test_throws ArgumentError ForwardDiff.hessian(v -> real(sum(lowdin_orthonormalize(Complex.(A) .+ v[1] .* ComplexF64[1 0 0; 0 1 0; 0 0 1; 0 0 0; 0 0 0; 0 0 0]))), [0.0])
    L_sc = Wannier.Mat3{Float64}(3.8 * I)
    @test_throws ArgumentError ForwardDiff.hessian(
        v -> sum(Wannier.kspace_stencil(Wannier.reciprocal_lattice((one(eltype(v)) + v[1]) .* Wannier.Mat3{eltype(v)}(L_sc)), [2, 2, 2], Wannier.uniform_kpoints([2, 2, 2])).bweights),
        [0.0],
    )
end
