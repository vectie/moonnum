# MoonNum Engineering Handoff

[Documentation Index](../README.md) | [Product Contract](../PRODUCT_CONTRACT.md) | [Architecture](../ARCHITECTURE.md)

## Entry Points

- Module manifest: [moon.mod](../../moon.mod) (`vectie/moonnum@0.1.0`, Apache-2.0)
- Package manifests: [moon.pkg](../../moon.pkg), [blas/moon.pkg](../../blas/moon.pkg), [geometry/moon.pkg](../../geometry/moon.pkg), [linalg/moon.pkg](../../linalg/moon.pkg), and [tensor/moon.pkg](../../tensor/moon.pkg)
- Public interface snapshots: `pkg.generated.mbti` in the repository root and each subpackage
- Behavioral contracts and rules: [API.md](../../API.md), [PRODUCT_CONTRACT.md](../PRODUCT_CONTRACT.md), and [AGENTS.md](../../AGENTS.md)

## Build and Verification Commands

Run static checks, tests, interface sync, and formatting from the repository root:

```bash
moon check --target all
moon test
moon info && moon fmt
```

Validate the native CBLAS stub syntax locally (adjust the include path if your MoonBit toolchain lives elsewhere):

```bash
clang -std=c11 -Wall -Wextra -Werror -fsyntax-only -I "$HOME/.moon/include" blas/blas_stub.c
```

Exercise native dynamic CBLAS tests against macOS Accelerate or another LP64 CBLAS shared library:

```bash
MOONNUM_BLAS_LIBRARY=/System/Library/Frameworks/Accelerate.framework/Accelerate moon test --target native
```

## Operational and Development Notes

- **Generated interfaces**: Always regenerate `pkg.generated.mbti` files with `moon info` and inspect the diff before committing. Never edit `.mbti` files by hand.
- **Root compatibility invariants**: Keep the root `Tape`, `Value`, `MLP`, and `Adam` paths in `Double` with the flattened `[output, input]` weight and bias layout. Do not add silent BLAS dispatch to root training or inference paths.
- **Adam step counter bounds**: Restored or decoded `Adam` checkpoints keep the `Int32` counter layout. `Adam::step` rejects negative counters and `2147483647` before invoking `gradient_trace` or mutating state.
- **Native CBLAS ABI and platform limits**: `blas.Backend::load` opens only the exact path passed by the caller and assumes LP64 integer widths. Passing an ILP64 library with matching symbol names is unsupported and not detected at runtime. Older Linux toolchains may require `-ldl` in consumer native linker flags. Windows loader code in `blas/blas_stub.c` is present in source but has not been cross-compiled or executed in local validation.
- **Tensor storage aliasing**: `transpose`, `permute`, `slice`, and `broadcast_to` share backing storage. Mutating a zero-stride broadcast updates the shared scalar. Call `clone()` whenever isolated storage is needed.
- **Compiler warnings**: Inherited deprecation warnings from derived traits and `Float` conversions remain in the codebase and do not block `moon check` or `moon test`.
- **Verification scope**: Existing tests cover functional correctness and edge cases across all five packages. Throughput benchmarks and cross-language training parity remain outside current test coverage.
