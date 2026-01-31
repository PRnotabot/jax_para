# ParaBlade Development Roadmap

This document outlines the strategic direction for ParaBlade's development. Our goal is to modernize the architecture, enable efficient Algorithmic Differentiation (AD) via JAX, and establish a robust testing infrastructure.

## Milestone 1: JAX-Based Algorithmic Differentiation
**Goal**: Enable fast, exact gradient computation for all blade parametrization types to support high-fidelity design optimization (MPhys/OpenMDAO).

- [x] **Core Kernels**: Implement JAX-compatible B-Spline evaluation and Transfinite Interpolation (TFI).
- [x] **Camber-Thickness Parametrization**: Implement JAX generation logic for Camber-Thickness type blades.
- [ ] **NURBS Support**: Extend JAX kernels to support Rational B-Splines (NURBS).
- [ ] **Connecting-Arcs Parametrization**: Implement JAX generation logic for Connecting-Arcs type blades (requires NURBS).

## Milestone 2: Core Architecture Modernization
**Goal**: Decouple monolithic classes to improve maintainability, extendability, and separation of concerns.

- [ ] **I/O Decoupling**: 
  - separate configuration parsing from geometry logic.
  - Adopt standard configuration formats (TOML/YAML) alongside the legacy reader.
  - Introduce strong typing/validation for inputs.
- [ ] **Stateless Generators**: 
  - Refactor `Blade3D` to delegate geometry generation to stateless functional modules.
  - Ensure clear separation between the "Blueprint" (Design Variables) and the "Mesh" (Coordinates).

## Milestone 3: Testing & Reliability
**Goal**: Establish a safety net for refactoring and ensure geometric validity.

- [ ] **Unit Testing Suite**: Adopt `pytest` for testing individual kernels (`CAD_functions`).
- [ ] **Regression Testing**: Create a "Golden Master" test suite to ensure JAX and optimized NumPy kernels produce identical results to the legacy implementation (within tolerance).
- [ ] **CI Integration**: Automate tests on Pull Requests.

## Milestone 4: MPhys & Solver Integration
**Goal**: Enhance the interface with multiphysics solvers.

- [x] **JAX VJP Integration**: Use JAX `vjp` for efficient reverse-mode differentiation in OpenMDAO.
- [ ] **Flexible Mesh Topology**: Expose mesh resolution and distribution parameters as optimization inputs/options.
- [ ] **Mesh Warping Support**: Better support for mesh deformation workflows.

## Development Strategy
We will implement these changes incrementally using feature branches. Community contributions are welcome, particularly for **Milestone 3** (Testing).
