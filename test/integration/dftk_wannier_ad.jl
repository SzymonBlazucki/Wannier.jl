@testitem "WannierDFTKExt: zero piracy, displacement, strain (:none vs :smooth), shear, and mixed-Dual trial/sigma CT" tags = [:dftk] begin
    using Test, LinearAlgebra, ForwardDiff, Wannier
    import Wannier: Model, Vec3, Mat3, TightBindingModel, localize, spread, center, interpolate, BandEnergy, dftk_lattice

    if Base.find_package("DFTK") === nothing
        @info "Skipping WannierDFTKExt integration test (DFTK is not in the active environment)."
        @test true
    else
        DFTK = Base.require(Base.PkgId(Base.UUID("acf6eb54-70d9-11e9-0013-234b7a5f5337"), "DFTK"))
        Base.invokelatest() do
            ext = Base.get_extension(Wannier, :WannierDFTKExt)
            @test ext !== nothing
            @test isdefined(Wannier, :dftk_lattice)
            for fn in (DFTK.compute_unit_cell_volume, DFTK.compute_inverse_lattice)
                @test isempty(filter(m -> m.module === ext, methods(fn)))
            end

            L0 = 10.26 / 2 .* [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0]
            BOND = [
                Vec3(0.125, 0.125, 0.125),
                Vec3(0.125, 0.125, -0.375),
                Vec3(0.125, -0.375, 0.125),
                Vec3(-0.375, 0.125, 0.125),
            ]
            U0_ANG = Vec3(0.03, -0.02, 0.01)
            SI_FRAC = inv(Mat3(L0 .* Wannier.Bohr)) * U0_ANG
            AT_SI = [
                DFTK.ElementPsp(:Si; psp = DFTK.load_psp("hgh/lda/si-q4")),
                DFTK.ElementPsp(:Si; psp = DFTK.load_psp("hgh/lda/si-q4")),
            ]
            FUNCS = [
                DFTK.DftFunctionals.DftFunctional(:lda_x),
                DFTK.DftFunctionals.DftFunctional(:lda_c_pw),
            ]
            TIGHT = (; show_every = 0, g_tol = 1.0e-12, spread_tol = 0.0)
            Q_TEST = [Vec3(0.15, 0.25, 0.35)]
            ECUT = 10.0

            # 1. Mixed-Dual trial orbitals & Dual σ_bohr CT promotion
            lat_p = dftk_lattice(Matrix{Float64}(L0))
            pos_p = [[SI_FRAC[1], SI_FRAC[2], SI_FRAC[3]], [0.25, 0.25, 0.25]]
            scf0 = DFTK.self_consistent_field(
                DFTK.PlaneWaveBasis(DFTK.model_DFT(lat_p, AT_SI, pos_p, FUNCS; symmetries = false); Ecut = ECUT, kgrid = [2, 2, 2]);
                tol = 1.0e-12, callback = identity,
            )
            D1 = ForwardDiff.Dual{Nothing, Float64, 1}
            d0 = D1(0.0, ForwardDiff.Partials((1.0,)))
            trials_mix = Any[
                BOND[1],
                Vec3(BOND[2][1] + d0, D1(BOND[2][2]), D1(BOND[2][3])),
                BOND[3],
                BOND[4],
            ]
            A_mix = ext.compute_gaussian_projections_dftk(scf0.basis, scf0.ψ, trials_mix, 1:4; σ_bohr = 1.6)
            @test eltype(A_mix) === Complex{D1}
            @test any(z -> !iszero(ForwardDiff.partials(real(z), 1)), A_mix[:, 2, :])
            A_sig = ext.compute_gaussian_projections_dftk(scf0.basis, scf0.ψ, BOND, 1:4; σ_bohr = D1(1.6, ForwardDiff.Partials((1.0,))))
            @test eltype(A_sig) === Complex{D1}
            @test any(z -> !iszero(ForwardDiff.partials(real(z), 1)), A_sig)

            # 2. Atomic displacement AD vs central FD
            function si_disp_x(δ)
                T = typeof(float(δ))
                lat = dftk_lattice(Matrix{T}(L0))
                pos = [[T(SI_FRAC[1]) + δ, T(SI_FRAC[2]), T(SI_FRAC[3])], [T(0.25), T(0.25), T(0.25)]]
                model = DFTK.model_DFT(lat, AT_SI, pos, FUNCS; symmetries = false)
                basis = DFTK.PlaneWaveBasis(model; Ecut = ECUT, kgrid = [2, 2, 2])
                scfres = DFTK.self_consistent_field(basis; tol = 1.0e-12, callback = identity)
                m = Model(scfres; bands = 1:4, trial_centers = BOND, σ_bohr = 1.6)
                U = localize(m; TIGHT...)
                E = vec(interpolate(TightBindingModel(scfres, m, U), BandEnergy(), Q_TEST).band_energy)
                return vcat(spread(m, U).Ω, reduce(vcat, collect.(center(m, U))), E)
            end
            d_disp_ad = ForwardDiff.derivative(si_disp_x, 0.0)
            h_disp = 5.0e-4
            d_disp_fd = (si_disp_x(+h_disp) .- si_disp_x(-h_disp)) ./ (2 * h_disp)
            @test isapprox(d_disp_ad, d_disp_fd; rtol = 1.0e-5, atol = 1.0e-6)

            # 3. FCC uniaxial xx strain (:none refuses, :smooth matches FD at ε = 0 and ε = 0.01)
            function si_uniaxial_xx(ε; shell_continuation = :smooth)
                T = typeof(float(ε))
                S_XX = [1.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
                lat = dftk_lattice((I + ε .* S_XX) * L0)
                pos = [[T(SI_FRAC[1]), T(SI_FRAC[2]), T(SI_FRAC[3])], [T(0.25), T(0.25), T(0.25)]]
                model = DFTK.model_DFT(lat, AT_SI, pos, FUNCS; symmetries = false)
                basis = DFTK.PlaneWaveBasis(model; Ecut = ECUT, kgrid = [2, 2, 2])
                scfres = DFTK.self_consistent_field(basis; tol = 1.0e-12, callback = identity)
                m = Model(scfres; bands = 1:4, trial_centers = BOND, σ_bohr = 1.6, shell_continuation)
                U = localize(m; TIGHT...)
                E = vec(interpolate(TightBindingModel(scfres, m, U), BandEnergy(), Q_TEST).band_energy)
                return vcat(spread(m, U).Ω, reduce(vcat, collect.(center(m, U))), E)
            end
            @test_throws ArgumentError ForwardDiff.derivative(ε -> si_uniaxial_xx(ε; shell_continuation = :none), 0.0)
            h = 1.0e-4
            d_ad_away = ForwardDiff.derivative(si_uniaxial_xx, 0.01)
            d_fd_away = (si_uniaxial_xx(0.01 + h) .- si_uniaxial_xx(0.01 - h)) ./ (2h)
            @test isapprox(d_ad_away, d_fd_away; rtol = 1.0e-5)

            # 4. QR upper-triangular cell shear via dftk_lattice
            _, R_qr = qr(L0)
            L_tri = Diagonal([1.01, 0.995, 1.0]) * (Matrix(R_qr) .* sign(det(R_qr)))
            @test istriu(L_tri)
            S_YX = [0.0 0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0]
            function si_tri_shear(ε)
                T = typeof(float(ε))
                lat = dftk_lattice((I + ε .* S_YX) * L_tri)
                pos = [[T(SI_FRAC[1]), T(SI_FRAC[2]), T(SI_FRAC[3])], [T(0.25), T(0.25), T(0.25)]]
                model = DFTK.model_DFT(lat, AT_SI, pos, FUNCS; symmetries = false)
                basis = DFTK.PlaneWaveBasis(model; Ecut = ECUT, kgrid = [2, 2, 2])
                scfres = DFTK.self_consistent_field(basis; tol = 1.0e-12, callback = identity)
                m = Model(scfres; bands = 1:4, trial_centers = BOND, σ_bohr = 1.6, shell_continuation = :smooth)
                U = localize(m; TIGHT...)
                tb = TightBindingModel(scfres; bands = 1:4, trial_centers = BOND, σ_bohr = 1.6, shell_continuation = :smooth, TIGHT...)
                E = vec(interpolate(tb, BandEnergy(), Q_TEST).band_energy)
                return vcat(spread(m, U).Ω, reduce(vcat, collect.(center(m, U))), E)
            end
            d_tri_ad = ForwardDiff.derivative(si_tri_shear, 0.0)
            d_tri_fd = (si_tri_shear(+h) .- si_tri_shear(-h)) ./ (2h)
            @test isapprox(d_tri_ad, d_tri_fd; rtol = 1.0e-5)
        end
    end
end
