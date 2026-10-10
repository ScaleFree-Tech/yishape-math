# YiShape-Math 文档索引

[English](../en/README.md) | **简体中文**

本目录包含 [`yishape-math`](../../README.zh-CN.md) 库的概念说明、API 摘要与可运行示例（`examples/`）。
仓库根目录的 [`README.zh-CN.md`](../../README.zh-CN.md) 提供项目简介、功能列表与安装方式。

> **迁移说明**：主题文档正分批从 `docs/` 迁入 `docs/en/` 与 `docs/zh/`。
> 尚未迁移的文档，链接仍指向 `docs/` 下的中英混排原文件。

## 快速开始

1. 阅读根目录 [`README.zh-CN.md`](../../README.zh-CN.md) 的
   [快速开始](../../README.zh-CN.md#快速开始)（Java 25+、Maven 3.6+）。
2. 按下面的学习路径阅读文档。

## 建议学习路径（初学者）

1. **总览**：根目录 [`README.zh-CN.md`](../../README.zh-CN.md) 的
   [主要功能](../../README.zh-CN.md#主要功能)与
   [快速开始](../../README.zh-CN.md#快速开始)。
2. **向量 → 矩阵**：[Vector-Operations.md](Vector-Operations.md) +
   [向量示例](examples/Vector-Examples.md)，再读
   [Matrix-Operations.md](Matrix-Operations.md) +
   [矩阵示例](examples/Matrix-Examples.md)。线性代数以 `Linalg`、`IMatrix`、
   `IVector` 为主入口；广播与 `.npy` 速查见 `examples/Matrix-Examples.md` 文首。
3. **数学工具**：[Math-Utilities.md](Math-Utilities.md) +
   [示例](examples/Math-Utilities-Examples.md)（`RereMathUtil`）。
4. **按主题深入**（顺序可调整）：
   - 复数：[Complex-Operations.md](Complex-Operations.md)（`IComplexVector`）
   - 稀疏矩阵：[Sparse-Operations.md](Sparse-Operations.md)（`ISparseMatrix`）
   - 统计：[Statistics-Operations.md](Statistics-Operations.md) + [示例](examples/Statistics-Examples.md)（`Stats`）
   - 优化：[Optimization-Algorithms.md](Optimization-Algorithms.md) + [示例](examples/Optimization-Examples.md)
   - 自动微分：[Autodiff-Reference.md](Autodiff-Reference.md) + [示例](examples/Autodiff-Examples.md)（`AD`）
   - 多目标线性规划：[MCLP-Operations.md](MCLP-Operations.md) + [示例](examples/MCLP-Examples.md)（`Opts.mclp`）
   - 多目标二次规划：[MCQP-Operations.md](MCQP-Operations.md)（`Opts.mcqp`）
   - 机器学习：[Machine-Learning.md](Machine-Learning.md) + [示例](examples/Machine-Learning-Examples.md)（`ML`）
   - 距离度量学习：[DML-Operations.md](DML-Operations.md) + [示例](examples/DML-Examples.md)（`ML.dml`，含自主研发算法 DDML）
   - 数据框：[DataFrame-Operations.md](DataFrame-Operations.md) + [示例](examples/DataFrame-Examples.md)（`com.yishape.lab.math.data`）
   - 可视化：[Visualization-Plotting.md](Visualization-Plotting.md) + [示例](examples/Visualization-Plotting-Examples.md)（`Plots`）
   - 时间序列：[Time-Series-Analysis.md](Time-Series-Analysis.md) + [示例](examples/Time-Series-Examples.md)
   - 信号处理：[Signal-Processing.md](Signal-Processing.md) + [示例](examples/Signal-Processing-Examples.md)5. **查阅接口细节**：[API-Reference.md](API-Reference.md)（与源码对照使用）。

## 文档文件一览

| 文档 | 说明 |
|------|------|
| [API-Reference.md](API-Reference.md) | 公共 API 与模块索引 |
| [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) | API 设计哲学 |
| [Vector-Operations.md](Vector-Operations.md) | 向量接口；`dot(IMatrix)` ≡ `mmul(IMatrix)` |
| [Matrix-Operations.md](Matrix-Operations.md) | 矩阵接口；NumPy `np.dot` 对照 |
| [Math-Utilities.md](Math-Utilities.md) | 数学工具类 |
| [Complex-Operations.md](Complex-Operations.md) | 复数运算（向量/矩阵） |
| [Sparse-Operations.md](Sparse-Operations.md) | 稀疏矩阵运算 |
| [Statistics-Operations.md](Statistics-Operations.md) | 统计与分布 |
| [Machine-Learning.md](Machine-Learning.md) | 机器学习概述 |
| [DML-Operations.md](DML-Operations.md) | 距离度量学习（含 DDML） |
| [Optimization-Algorithms.md](Optimization-Algorithms.md) | 优化与线性规划 |
| [MCLP-Operations.md](MCLP-Operations.md) | 多目标线性规划 |
| [MCQP-Operations.md](MCQP-Operations.md) | 多目标二次规划 |
| [Autodiff-Reference.md](Autodiff-Reference.md) | 自动微分 API 参考 |
| [DataFrame-Operations.md](DataFrame-Operations.md) | DataFrame 数据框 |
| [Visualization-Plotting.md](Visualization-Plotting.md) | 绘图 |
| [plot-gallery.md](plot-gallery.md) | 绘图画廊（SVG 示例） |
| [Time-Series-Analysis.md](Time-Series-Analysis.md) | 时间序列 |
| [Signal-Processing.md](Signal-Processing.md) | 信号处理 || [HPC-Performance.md](HPC-Performance.md) | HPC / SIMD / SISD 后端选择指南 |
| [YSD-Model-Serialization.md](YSD-Model-Serialization.md) | YSD 模型序列化 |
| [op_schema.md](op_schema.md) | 自动微分算子协议（GPU/HPC 支持矩阵） |
| [examples/](examples/) | 各主题示例代码片段 |

## 使用示例代码时的注意

- 许多 `examples/*.md` 中的类为**完整可编译示例**（含 `main` 与 `import`）；
  部分小节为**节选**，需在同一文件靠前位置补齐 `import`，或参考首节完整示例。
- 依赖文件路径的示例（如 `readCsv("employees.csv")`）需在运行目录放置
  对应文件或改为实际路径。
- 向量与矩阵优先使用 `Linalg.vector` / `Linalg.matrix`，与文档示例保持一致。
