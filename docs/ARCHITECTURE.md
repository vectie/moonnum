# MoonNum Architecture

[Documentation Index](README.md) | [Product Contract](PRODUCT_CONTRACT.md) | [API Contract](../API.md)

`vectie/moonnum@0.1.0` organizes portable numerical code into five focused MoonBit packages. Upstream dependencies stay limited to `moonbitlang/core`, keeping robot products, simulator SDKs, checkpoint parsers, Python, and LibTorch outside the module.

## Package Structure and Dependencies

| Package | Source Files | Internal Dependencies | Responsibility |
| --- | --- | --- | --- |
| `vectie/moonnum` | `autodiff.mbt`, `network.mbt`, `adam.mbt`, `derived_methods.mbt` | None | Legacy-compatible Float64 reverse AD (`Tape`, `Value`), `MLP`, `Adam`, `Normalization`, `Rng` |
| `vectie/moonnum/geometry` | `vector.mbt`, `transform.mbt`, `derived_methods.mbt` | None | Canonical 3D geometry (`Vec3`, `Basis3`, `Transform3`, `normalized_axis`) |
| `vectie/moonnum/linalg` | `solve.mbt`, `qr.mbt`, `derived_methods.mbt` | None | Scaled partial-pivot LU `solve` and column-pivoted Householder QR `least_squares` |
| `vectie/moonnum/blas` | `backend.mbt`, `native.mbt`, `portable.mbt`, `blas_stub.c`, `derived_methods.mbt` | None | Deterministic portable GEMM and explicit dynamic LP64 CBLAS loading |
| `vectie/moonnum/tensor` | `tensor.mbt`, `operations.mbt`, `derived_methods.mbt` | `vectie/moonnum/blas` | Strided `F32`/`F64` tensors, views, reductions, broadcasting, and `matmul` |

Only `vectie/moonnum/tensor` imports another package in this repository (`vectie/moonnum/blas`). All remaining packages are leaf packages that compile independently against `moonbitlang/core`.

## Data and Control Flow

### Reverse AD and MLP Training (`vectie/moonnum`)

Parameters follow the flattened row-major `[output, input]` weight layout followed by layer biases in `Double`. `MLP::forward` builds a computation graph on `Tape` through `Tape::linear`, creating one output node per neuron plus a single layer-level reverse kernel that snapshots bound `Value` arrays. For inference, `MLP::predict` evaluates layers directly without allocating a `Tape`.

During optimization, `Adam::step` validates that the `Int32` step counter is non-negative and below `2147483647` before mutating state. When `gradient_trace` is supplied, `Adam::step` passes copied raw and clipped gradient arrays to the callback, then updates moments, step count, and weights.

### Strided Tensors and Explicit BLAS Dispatch (`tensor` and `blas`)

`Tensor` stores explicit `F32` (`Float`) or `F64` (`Double`) backing arrays alongside shape, offset, and stride metadata. Constructors copy input arrays, and `shape()`, `strides()`, and `to_array()` return copies. View operations (`transpose`, `permute`, `slice`, `broadcast_to`) share backing storage, while `reshape` materializes noncontiguous layouts and `clone()` allocates independent storage.

`Tensor::matmul` runs portable kernels by default. When a caller passes a `blas.Backend`, `matmul` explicitly packs strided batches into contiguous buffers and delegates to `Backend::gemm` or `Backend::gemm_f32`. Root `MLP` and `Tape` paths never dispatch to BLAS automatically.

### Dense Linear Algebra (`linalg`)

`solve` copies input matrices and factors square systems with scaled partial-pivot LU, supporting multiple right-hand sides and rejecting small relative pivots with `LinearAlgebraError::Singular`. `least_squares` runs column-pivoted Householder QR without forming normal equations, returning a rank-revealing basic solution with zeroed free coordinates. Both column norms and reflection intermediates are checked for nonfinite overflow, raising `LinearAlgebraError::Invalid` instead of treating overflow as rank deficiency.

### Target Split for Native CBLAS (`blas`)

`blas/moon.pkg` partitions platform code by MoonBit compilation target:

- `native` compiles `native.mbt` and links the C stub `blas_stub.c`, which opens the caller-specified shared library path and resolves LP64 `cblas_dgemm` and `cblas_sgemm`.
- `wasm`, `wasm-gc`, `js`, and `llvm` compile `portable.mbt`, where dynamic library loading raises `BlasError::Unavailable` explicitly while `Backend::portable()` remains available everywhere.

Loaded library handles are GC-managed and closed automatically. Missing libraries or symbols always raise `BlasError::Unavailable` with no silent fallback to portable loops.

## Public Interfaces and Boundaries

Checked-in `pkg.generated.mbti` files in every package directory form the formal public interface contract and are updated exclusively via `moon info`. Concrete types are owned by their defining package so downstream compatibility facades re-export them instead of duplicating definitions. Detailed precision, aliasing, and error contracts live in [PRODUCT_CONTRACT.md](PRODUCT_CONTRACT.md) and [API.md](../API.md).
