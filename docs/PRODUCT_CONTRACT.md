# MoonNum Product Contract

[README](../README.md) | [中文文档](../README_CN.md) | [API Contract](../API.md)

## Component Class and Maturity

- **Module**: `vectie/moonnum@0.1.0` (Apache-2.0)
- **Component class**: Shared numerical library module for MoonBit learning and physics packages (`MoonRobo` and `MoonPhys`)
- **Maturity**: Early independent extraction (`0.1.0`). Published as source at [vectie/moonnum](https://github.com/vectie/moonnum). A Mooncakes registry release is tracked separately.
- **Interface stability**: Checked-in `pkg.generated.mbti` files define the exact public surface for all five packages. The root package preserves the legacy `learning_numeric` Float64 API and checkpoint layout.

## Owned Responsibilities

`vectie/moonnum` owns five focused numerical packages:

1. **Root reverse AD and MLP training compatibility (`vectie/moonnum`)**
   - `Tape`, `Value`, `MLP`, `Adam`, `Normalization`, `Rng`, `finite`, and `fit_normalization`.
   - Flattened row-major `[output, input]` parameter layout followed by layer biases, all in `Double`.
   - Layer-level `Tape::linear` reverse kernel, `Tape::node_count`, direct Tape-free `MLP::predict`, and read-only `Adam::step(..., gradient_trace?=...)` observation callback.
   - Strict `Int32` step counter validation in `Adam::step` before tracing or mutating state.
2. **Canonical 3D geometry (`vectie/moonnum/geometry`)**
   - `Vec3`, `Basis3`, `Transform3`, constructors, methods, JSON serialization, and `normalized_axis` (with positive Z fallback for zero-length axes) extracted from MoonMoon.
3. **Explicit strided tensors (`vectie/moonnum/tensor`)**
   - `Tensor`, `DType` (`F32` and `F64`), and `TensorError`.
   - Copying constructors, strided views (`view`, `transpose`, `permute`, `slice`, `broadcast_to`), `reshape`, `contiguous`, `clone`, elementwise arithmetic with trailing-axis broadcasting, `sum`/`mean` reductions, and vector/matrix/batched `matmul`.
4. **Dense linear algebra (`vectie/moonnum/linalg`)**
   - `solve` via scaled partial-pivot LU for square systems with multiple right-hand sides.
   - `least_squares` via column-pivoted Householder QR returning `LeastSquares` (`solution`, `rank`, `residual_sum_squares`, `condition_estimate`, `pivots`).
   - Explicit `LinearAlgebraError::Invalid` and `LinearAlgebraError::Singular` reporting, including overflow detection on column norms and reflection intermediates.
5. **Explicit GEMM backends (`vectie/moonnum/blas`)**
   - `Backend::portable()` deterministic row-major `gemm` (`Double`) and `gemm_f32` (`Float`).
   - `Backend::load(path)` explicit dynamic loading of LP64 `cblas_dgemm` and `cblas_sgemm` on native targets, raising `BlasError::Unavailable` on failure with no silent fallback.

## Excluded Responsibilities

- **No silent BLAS or hardware dispatch**: Existing root `MLP` and `Tape` paths never select native BLAS automatically. `Tensor::matmul` uses portable kernels unless a `blas.Backend` is passed explicitly.
- **No NumPy parity or general tensor framework**: `tensor` omits inferred `-1` reshape dimensions, mixed-dtype implicit promotion, and autograd over arbitrary tensor graphs.
- **No minimum-norm pseudoinverse**: `linalg.least_squares` sets free pivoted coordinates to zero for rank-deficient systems. `condition_estimate` is a diagnostic ratio and not a certified condition number.
- **No automatic host library discovery**: `blas.Backend::load` opens only the exact library name or path supplied by the caller and does not verify LP64 vs ILP64 ABI at runtime.
- **No benchmark or cross-language parity guarantees**: Numerical tests verify functional correctness and edge cases, not throughput benchmarks or bitwise parity with external frameworks.

## Current Capability Matrix

| Package | Key Public Types and Functions | Precision | Backend / Target Notes |
| --- | --- | --- | --- |
| `vectie/moonnum` | `Tape`, `Value`, `MLP`, `Adam`, `Normalization`, `Rng`, `finite`, `fit_normalization` | `Double` (`Float64`) | Pure MoonBit across all MoonBit targets |
| `vectie/moonnum/geometry` | `Vec3`, `Basis3`, `Transform3`, `axis_angle_basis3`, `yaw_basis3`, `normalized_axis` | `Double` (`Float64`) | Pure MoonBit with JSON and Debug derives |
| `vectie/moonnum/tensor` | `Tensor`, `DType`, `TensorError`, strided views, reductions, `matmul` | `F32` (`Float`) and `F64` (`Double`) | Portable by default, optional `@blas.Backend` in `matmul` |
| `vectie/moonnum/linalg` | `solve`, `least_squares`, `LeastSquares`, `LinearAlgebraError` | `Double` (`Float64`) | Pure MoonBit, explicit rank and overflow checks |
| `vectie/moonnum/blas` | `Backend`, `BlasError`, `gemm`, `gemm_f32` | `Double` and `Float` | Portable everywhere, dynamic LP64 CBLAS on native only |

## Quick Start and Verification Commands

Run static checks, interface sync, formatting, and tests from the repository root:

```bash
moon check --target all
moon test
moon info && moon fmt
```

To verify the native CBLAS stub syntax locally (adjusting the MoonBit include path for your toolchain):

```bash
clang -std=c11 -Wall -Wextra -Werror -fsyntax-only -I "$HOME/.moon/include" blas/blas_stub.c
```

To exercise native CBLAS tests against macOS Accelerate or another LP64 CBLAS library:

```bash
MOONNUM_BLAS_LIBRARY=/System/Library/Frameworks/Accelerate.framework/Accelerate moon test --target native
```

## Boundaries and Limitations

- **F32 transcendental and `map` rounding**: `Tensor` F32 primitive binary operations, ordered sums, and portable `matmul` round in `Float32`. Generic `map` callbacks and transcendental helpers evaluate in `Double` before rounding to `Float`, so they do not promise bitwise identity with pure Float32 kernels.
- **Shared-storage mutation**: `transpose`, `permute`, `slice`, and `broadcast_to` share backing storage. Mutating a zero-stride broadcast updates the shared scalar. Call `clone()` when independent storage is required.
- **Reverse accumulation order**: Shared branches in `Tape` reverse passes may accumulate in a different order than earlier scalar-only graphs, producing floating-point roundoff differences.
- **Native CBLAS ABI and platform caveats**: Callers must supply an LP64 CBLAS provider. Passing an ILP64 library with matching symbol names is unsupported. Provider threading and fused multiply-add can alter floating-point rounding. Older Linux toolchains may require `-ldl`. The Windows loader path is included in source but has not been cross-compiled or executed in this repository's validation runs.
- **Compiler warnings**: Existing deprecation warnings from inherited derived traits and `Float` conversions remain in the codebase and do not block `moon check` or `moon test`.
