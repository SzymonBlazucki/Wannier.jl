# Coarse bundle & differentiable extensions

[`coarse_bundle_tensors`](@ref) constructs the gauge-covariant coarse-mesh bundle
``(H, \mathbf{A}, D\mathbf{H}, M)`` and its smooth frozen-window projection
``(F, \tilde{H}, D\tilde{H}, \tilde{M})`` for differentiable tight-binding /
ML-Hamiltonian workflows.

Package extensions provide forward- and reverse-mode automatic differentiation
and plane-wave DFT interoperability:

- `using ForwardDiff` activates `WannierForwardDiffExt` (implicit differentiation
  through `localize`, strained `kspace_stencil`, `lowdin_orthonormalize`, and
  `TightBindingModel` / `interpolate`).
- `using ChainRulesCore, ForwardDiff` activates `WannierChainRulesExt`
  (`frule`/`rrule` for `localize`, `kspace_stencil`, `TightBindingModel`,
  `interpolate`, and `coarse_bundle_tensors`).
- `using DFTK, ForwardDiff` activates `WannierDFTKExt` (`dftk_lattice`,
  `compute_overlaps_dftk`, `compute_gaussian_projections_dftk`, and
  `Model(scfres, ...)`).

```@autodocs
Modules = [Wannier]
Pages   = ["tightbinding/coarse_bundle.jl", "extensions.jl"]
```
