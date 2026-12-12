# MoonNum

[English](README.md) | [Product Contract](docs/PRODUCT_CONTRACT.md)

`vectie/moonnum@0.1.0` 是面向 MoonRobo 与 MoonPhys 的共享数值计算 MoonBit 模块。源码托管在 [vectie/moonnum](https://github.com/vectie/moonnum)，Mooncakes 注册表发布与源码仓相互独立。

## 包结构

| 包名 | 职责 |
| --- | --- |
| `vectie/moonnum` | 兼容的 Float64 `Tape`、`Value`、`MLP`、`Adam`、`Normalization`、`Rng`，附带全连接层反向核与直接 MLP 推理 |
| `vectie/moonnum/geometry` | 从 MoonMoon 提取的规范三维几何类型 `Vec3`、`Basis3`、`Transform3` |
| `vectie/moonnum/tensor` | 显式 F32/F64 存储、步长视图、广播运算、归约和批量矩阵乘法 |
| `vectie/moonnum/linalg` | 缩放主元 LU 线性求解与列主元 Householder 最小二乘求解 |
| `vectie/moonnum/blas` | 显式可移植 GEMM 与可选的原生动态 LP64 CBLAS 加载 |

详细的数值语义、所有权、形状规则、检查点格式和后端约定见 [API.md](API.md)，模块边界与验证清单见 [docs/PRODUCT_CONTRACT.md](docs/PRODUCT_CONTRACT.md)。各包目录内均检入了由工具生成的 `.mbti` 接口文件。

## 源码来源与许可

根包兼容层源自 MoonRobo 的 `src/learning_numeric/{autodiff,network,adam}.mbt`。几何包源自 MoonMoon 的 `src/moonphys/{vector,transform}.mbt`。两处上游仓库的原始文件均保持不动。两份上游模块均采用 Apache-2.0 协议，本仓库完整保留相应许可。

## 核心特性

- **反向自动微分与优化器**：`Tape::linear` 接受原有的扁平化 `[output, input]` 行主序权重和偏置布局，以单层反向核对输入与参数求导。`MLP::predict` 直接前向计算，不分配 `Tape`。`Adam::step` 支持只读 `gradient_trace` 观测回调，并在更新状态前校验负数或已达上限的 `Int32` 步数计数器。
- **三维几何**：`geometry` 包保留 `Vec3`、`Basis3`、`Transform3` 及其全部公开方法，并公开 `normalized_axis` 供提取出的物理代码复用，零向量回退仍指向正 Z 轴。
- **步长张量**：`tensor` 包区分 `F32` 与 `F64` 底层存储，支持 `view`、`reshape`、`transpose`、`permute`、`slice`、`broadcast_to`、`sum`/`mean` 归约和 `matmul`。视图操作共享存储，独立拷贝需显式调用 `clone()`。
- **线性代数**：`linalg.solve` 使用缩放部分主元 LU 分解处理方阵与多右端项求解。`linalg.least_squares` 采用列主元 Householder QR 分解返回显式秩揭示基本解，并在列范数或反射中间值溢出时直接报错 `LinearAlgebraError::Invalid`。
- **显式 BLAS 后端**：`blas.Backend::portable()` 使用确定性的行主序可移植累加，不扫描宿主环境。`Backend::load(path)` 按给定路径动态加载 LP64 `cblas_dgemm` 与 `cblas_sgemm`，加载失败抛出 `BlasError::Unavailable`，不会静默回退。

## 验证记录

已执行的静态检查包含 `moon check --target all`、`moon info`、`moon fmt` 以及 `clang -std=c11 -Wall -Wextra -Werror -fsyntax-only -I /Users/kq/.moon/include blas/blas_stub.c`。既有派生 trait 与 `Float` 转换遗留的弃用警告不影响类型检查。

初次提取阶段仅运行了类型检查。2026 年 11 月 19 日，全部 **25 项原生测试通过**，覆盖标量与块级反向自动微分、循环网络有限差分、Adam 追踪与计数器边界、归一化与随机数生成器、步长 F32/F64 张量、QR/LU 求解、三维几何以及双精度与单精度 GEMM。原生 CBLAS 通过环境变量 `MOONNUM_BLAS_LIBRARY` 显式指向 macOS Accelerate 验证。既有编译器弃用警告仍存在。这些数值测试旨在验证正确性，未涵盖性能基准或跨语言训练一致性。
