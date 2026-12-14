# MoonNum Documentation Index

Navigation hub for `vectie/moonnum@0.1.0`, the shared numerical MoonBit module for MoonRobo and MoonPhys.

## Core Documents

| Document | Scope |
| --- | --- |
| [README](../README.md) | English module overview, package table, upstream provenance, and validation summary |
| [中文文档](../README_CN.md) | Chinese module overview, core capabilities, and validation summary |
| [Product Contract](PRODUCT_CONTRACT.md) | Component maturity, owned and excluded responsibilities, capability matrix, and limits |
| [Architecture](ARCHITECTURE.md) | Package layout, dependency graph, execution flow, target split, and module boundaries |
| [API Contract](../API.md) | Detailed numerical semantics, ownership rules, rounding behavior, and backend guarantees |
| [Engineering Handoff](project/HANDOFF.md) | Entry points, verification commands, and recurring maintenance notes |
| [Agent Guidelines](../AGENTS.md) | Repository conventions, dependency boundaries, and workflow rules |

## Package Interfaces

Generated `.mbti` files live beside each package and define the exact checked public surface:

- Root reverse AD and MLP training: [pkg.generated.mbti](../pkg.generated.mbti)
- 3D geometry primitives: [geometry/pkg.generated.mbti](../geometry/pkg.generated.mbti)
- Explicit strided tensors: [tensor/pkg.generated.mbti](../tensor/pkg.generated.mbti)
- Dense linear algebra: [linalg/pkg.generated.mbti](../linalg/pkg.generated.mbti)
- Portable and native BLAS backends: [blas/pkg.generated.mbti](../blas/pkg.generated.mbti)
