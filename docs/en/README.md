# YiShape-Math Documentation

**English** | [简体中文](../zh/README.md)

Conceptual guides, API summaries, and runnable example snippets for the
[`yishape-math`](../../README.md) library. The repository root
[`README.md`](../../README.md) covers the project overview, feature list,
and installation.

> **Migration note:** topic guides are moving from `docs/` into `docs/en/`
> and `docs/zh/` one batch at a time. Until a guide migrates, its link
> points to the legacy bilingual file in `docs/`.

## Quick Start

1. Read [Quick Start](../../README.md#quick-start) in the root
   [`README.md`](../../README.md) (Java 25+, Maven 3.6+).
2. Follow the learning path below.

## Suggested learning path

1. **Overview** — [Key Functions](../../README.md#key-functions) and
   [Quick Start](../../README.md#quick-start) in the root
   [`README.md`](../../README.md).
2. **Vectors → matrices** — [Vector-Operations.md](Vector-Operations.md) with
   [Vector examples](examples/Vector-Examples.md), then
   [Matrix-Operations.md](Matrix-Operations.md) with
   [Matrix examples](examples/Matrix-Examples.md). Use `Linalg`, `IMatrix`,
   and `IVector` as the main linear algebra entry points; broadcasting and
   `.npy` quick references are at the top of `examples/Matrix-Examples.md`.
3. **Math utilities** — [Math-Utilities.md](Math-Utilities.md) with
   [examples](examples/Math-Utilities-Examples.md) (`RereMathUtil`).
4. **Topic deep dives** (any order):
   - Complex: [Complex-Operations.md](Complex-Operations.md) (`IComplexVector`)
   - Sparse: [Sparse-Operations.md](Sparse-Operations.md) (`ISparseMatrix`)
   - Statistics: [Statistics-Operations.md](Statistics-Operations.md) with [examples](examples/Statistics-Examples.md) (`Stats`)
   - Optimization: [Optimization-Algorithms.md](Optimization-Algorithms.md) with [examples](examples/Optimization-Examples.md)
   - Autodiff: [Autodiff-Reference.md](Autodiff-Reference.md) with [examples](examples/Autodiff-Examples.md) (`AD`)
   - Multi-criteria LP: [MCLP-Operations.md](MCLP-Operations.md) with [examples](examples/MCLP-Examples.md) (`Opts.mclp`)
   - Multi-criteria QP: [MCQP-Operations.md](MCQP-Operations.md) (`Opts.mcqp`)
   - Machine learning: [Machine-Learning.md](Machine-Learning.md) with [examples](examples/Machine-Learning-Examples.md) (`ML`)
   - Distance metric learning: [DML-Operations.md](DML-Operations.md) with [examples](examples/DML-Examples.md) (`ML.dml`, includes the proprietary DDML algorithm)
   - DataFrame: [DataFrame-Operations.md](DataFrame-Operations.md) with [examples](examples/DataFrame-Examples.md) (`com.yishape.lab.math.data`)
   - Visualization: [Visualization-Plotting.md](Visualization-Plotting.md) with [examples](examples/Visualization-Plotting-Examples.md) (`Plots`)
   - Time series: [Time-Series-Analysis.md](Time-Series-Analysis.md) with [examples](examples/Time-Series-Examples.md)
   - Signal processing: [Signal-Processing.md](Signal-Processing.md) with [examples](examples/Signal-Processing-Examples.md)5. **API details** — [API-Reference.md](API-Reference.md) alongside the source code.

## Files

| Document | Description |
|----------|-------------|
| [API-Reference.md](API-Reference.md) | Public API and module index |
| [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) | API design philosophy |
| [Vector-Operations.md](Vector-Operations.md) | Vector API; `dot(IMatrix)` ≡ `mmul(IMatrix)` |
| [Matrix-Operations.md](Matrix-Operations.md) | Matrix API; NumPy `np.dot` mapping |
| [Math-Utilities.md](Math-Utilities.md) | Math utilities |
| [Complex-Operations.md](Complex-Operations.md) | Complex number operations (vector/matrix) |
| [Sparse-Operations.md](Sparse-Operations.md) | Sparse matrix operations |
| [Statistics-Operations.md](Statistics-Operations.md) | Statistics and distributions |
| [Machine-Learning.md](Machine-Learning.md) | Machine learning overview |
| [DML-Operations.md](DML-Operations.md) | Distance metric learning (incl. DDML) |
| [Optimization-Algorithms.md](Optimization-Algorithms.md) | Optimization and linear programming |
| [MCLP-Operations.md](MCLP-Operations.md) | Multi-criteria linear programming |
| [MCQP-Operations.md](MCQP-Operations.md) | Multi-criteria quadratic programming |
| [Autodiff-Reference.md](Autodiff-Reference.md) | Automatic differentiation reference |
| [DataFrame-Operations.md](DataFrame-Operations.md) | DataFrame |
| [Visualization-Plotting.md](Visualization-Plotting.md) | Plotting |
| [plot-gallery.md](plot-gallery.md) | Plot gallery (SVG examples) |
| [Time-Series-Analysis.md](Time-Series-Analysis.md) | Time series |
| [Signal-Processing.md](Signal-Processing.md) | Signal processing |
| [HPC-Performance.md](HPC-Performance.md) | HPC / SIMD / SISD backends and selection guide |
| [YSD-Model-Serialization.md](YSD-Model-Serialization.md) | YSD model serialization |
| [op_schema.md](op_schema.md) | Autodiff op schema (HPC backend support matrix) |
| [examples/](examples/) | Topic example snippets |

## Notes on example code

- Many classes in `examples/*.md` are **full compilable examples** (`main` +
  imports); some sections are **excerpts** — add imports from earlier in the
  same file or follow the first complete example.
- File-path examples (e.g. `readCsv("employees.csv")`) need the file in the
  working directory or an updated path.
- Prefer `Linalg.vector` / `Linalg.matrix` for vectors and matrices, matching
  the examples.
