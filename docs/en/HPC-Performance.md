# HPC High Performance Computing Mode

**English** | [简体中文](../zh/HPC-Performance.md)

One API (`IMatrix` / `IVector`), three execution backends — SISD, SIMD, and Rust-native HPC — covering linear algebra, linear programming, vector search, and optimization.

## Table of Contents

- [Quick Start](#quick-start)
- [Overview](#overview)
- [Scalar Baseline](#scalar-baseline)
- [Vector API Acceleration](#vector-api-acceleration)
- [Rust Native Acceleration](#rust-native-acceleration)
- [Performance Benchmarks](#performance-benchmarks)
- [Backend Selection Guide](#backend-selection-guide)
- [Correctness Validation](#correctness-validation)
- [Benchmark Methodology](#benchmark-methodology)
- [See Also](#see-also)

## Quick Start

Enable the HPC toggle, build a small matrix with the `Linalg` facade, run `svd()`, and print the reconstruction residual:

```java
import com.yishape.lab.math.compute.hpc.HpcSwitch;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.util.Tuple3;

public class HpcQuickStart {
    public static void main(String[] args) {
        // Runtime toggle for HPC attempts (no JVM restart required).
        // HpcSwitch controls WHETHER to try the native path;
        // HpcConfig thresholds control WHEN (size gates).
        HpcSwitch.enable();
        System.out.println("HPC switch enabled: " + HpcSwitch.isEnabled());

        IMatrix<Double> a = Linalg.matrix(new double[][]{
                {4.0, 2.0, 1.0},
                {2.0, 5.0, 3.0},
                {1.0, 3.0, 6.0}
        });

        // High-level API: svd() dispatches through available backends
        // (HPC -> SIMD -> SISD for linear algebra).
        // If the native library is absent the Java path still returns
        // a correct decomposition; only the speed differs.
        Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> svd = a.svd();
        IMatrix<Double> u = svd.getFirst();
        IVector<Double> s = svd.getSecond();
        IMatrix<Double> vt = svd.getThird();

        // Residual ||A - U S Vt||_F / ||A||_F
        IMatrix<Double> sMat = Linalg.diag(s);
        IMatrix<Double> approx = u.mmul(sMat).mmul(vt);
        double residual = a.sub(approx).norm() / a.norm();
        System.out.println("singular values = " + java.util.Arrays.toString(s.toDoubleArray()));
        System.out.println("relative residual = " + residual);
    }
}
```

Measured output on this machine (HPC native library not loaded — the Java path produced the result):

```
HPC switch enabled: true
singular values = [9.348493934350055, 3.730159123688257, 1.9213469419616898]
relative residual = 4.864753555590495E-16
```

The residual is ≈ 5e-16 (machine precision). `HpcSwitch.enable()` only allows HPC *attempts*; when the native library is missing, or a size threshold is not met, the call falls through to the Java path and still returns a correct answer.

## Overview

YiShape-Math provides three execution backends that cover the range from zero-dependency pure Java to native SIMD acceleration:

| Backend | Description | Dependency | Typical use |
|---------|-------------|------------|-------------|
| **SISD** | Pure Java scalar implementation | none | zero-dependency deploy, compatibility first |
| **SIMD** | Java Vector API vectorization | JDK 25+ `--add-modules jdk.incubator.vector` | general speedup, GEMM / FFT / reductions |
| **HPC** | Rust native library via FFM | `yishape-math-hpc` native lib | large-scale peak performance |

All three backends share the same `IMatrix` / `IVector` API — switching backends never requires business-code changes.

HPC mode is built from four Rust native components:

| Component | Function | Rust crate | Speedup domain |
|-----------|----------|------------|----------------|
| **faer** | Linear algebra (SVD / QR / Cholesky / LU / Eigen / GEMM) | [faer](https://docs.rs/faer) | large decompositions 3-12× |
| **highs** | Linear programming solver | [HiGHS](https://ergo-code.github.io/HiGHS/) | LP solve 1.5-3× |
| **hnsw_rs** | Approximate nearest-neighbour vector search | [hnsw_rs](https://docs.rs/hnsw_rs) | vector retrieval ANN |
| **lbfgs** | L-BFGS optimization | gosh-lbfgs | high-dimensional optimization 2-30× |

---

## Scalar Baseline

The default backend, with zero external dependencies. Every matrix decomposition (SVD, QR, LU, Cholesky, Eigen) is a pure Java implementation, including:

- **BLAS-2 Golub-Kahan bidiagonalization** for SVD
- **Householder reflections** for QR / Hessenberg
- **Right-looking in-place Cholesky** (BLAS-3 level, pure Java)
- **Francis QR double-step implicit shift** for eigendecomposition

To force the scalar baseline (it is already the default):

```bash
-Dyishape.math.use.simd=false
```

---

## Vector API Acceleration

Built on the JDK Panama Vector API (`jdk.incubator.vector`). SIMD engages automatically for:

- **GEMM**: 8×8 register blocking + FMA
- **Elementwise functions**: sin / cos / exp / log / abs and other universal functions
- **Reductions**: sum / mean / dot / norm
- **FFT / DCT**: vectorized butterfly kernels

### How to Enable

JVM flags:

```
--add-modules jdk.incubator.vector
-Dyishape.math.use.simd=true   # default, may be omitted
```

To force the scalar path:

```bash
-Dyishape.math.use.simd=false
```

### SIMD Speedup

> SISD vs SIMD measured speedups (Pure Java mode). Values > 1.0 mean SIMD is faster.

| Operation | 100×100 | 200×200 | 500×500 | 1000×1000 | 1500×1500 |
|-----------|---------|---------|---------|-----------|-----------|
| GEMM | 0.8x | 1.3x | 1.1x | 1.1x | — |
| SVD | 1.2x | 1.7x | 1.1x | 0.9x | — |
| QR | 1.2x | 0.9x | 0.7x | 0.7x | — |
| Cholesky | 0.4x | 8.9x | 1.0x | 0.8x | 1.0x |
| LU | 1.7x | 1.1x | 0.5x | 0.7x | 0.9x |
| Eigen Sym | 1.1x | 0.8x | 0.9x | — | — |
| Eigen Gen | 1.2x | 1.0x | 1.2x | — | — |

**Patterns**:

- GEMM, FFT, and vector operations benefit steadily (1.1-1.3x)
- Contiguous memory-access patterns (e.g. Cholesky rank-1 updates) gain the most (up to 8.9x)
- Cross-row stride-n access (e.g. Givens rotations in SVD BD-SQR) can regress because of permute overhead

---

## Rust Native Acceleration

HPC mode calls Rust numeric kernels through FFM, sitting on Faer (the most mature linear algebra library in the Rust ecosystem) and optimized SIMD kernels.

### Architecture

```mermaid
block-beta
    columns 1
    block:APP["Java Application — IMatrix / Linalg / Opts / VecIdx API"]
        columns 2
        A["HPC API mode\nmatrix.svd()\n(auto-route)"] B["HPC Direct mode\nHpcLapackDecomps\n(direct call)"]
    end
    BRIDGE["JNI Bridge (FFM / JNI)"]
    block:RUST["Rust Native Libraries (SIMD)"]
        columns 4
        F["faer\nSVD·QR·LU\nCholesky\nEigen·GEMM"] H["HiGHS\nLP Solver"] N["hnsw_rs\nANN Search"] L["gosh-lbfgs\nL-BFGS"]
    end
    APP --> BRIDGE
    BRIDGE --> RUST

    style APP fill:#e8f4fd,stroke:#4e79a7
    style BRIDGE fill:#fff3cd,stroke:#f28e2b
    style RUST fill:#e8f5e9,stroke:#59a14f
```

### Two Invocation Modes

**HPC API** — the upper layer routes to a backend automatically (recommended):

```java
HpcSwitch.enable();
var svd = matrix.svd();  // auto-detects HPC; falls back HPC -> SIMD -> SISD
```

**HPC Direct** — call `HpcLapackDecomps` / `HpcGemm` static methods directly (bypassing the upper-layer router):

```java
Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> result =
        HpcLapackDecomps.trySvd(matrix);
```

> **Caution** — the legacy documentation wrote `double[][] result = HpcLapackDecomps.trySvd(matrixData);`.
> That call does not compile: `trySvd` takes an `IMatrix<Double>` (not `double[][]`) and returns a `Tuple3`, not `double[][]`.
> Measured probe output:
> ```
> ProbeD.java:9: error: incompatible types: double[][] cannot be converted to IMatrix<Double>
>         double[][] result = HpcLapackDecomps.trySvd(data);
> ```
> Real signature (verified in `HpcLapackDecomps.java`):
> `Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> trySvd(IMatrix<Double> matrix)`.
> **Contract:** when HPC is unavailable (or a size threshold is not met) the `try*` methods return `null` and the caller must fall back to the Java path. Measured on this machine:
> ```
> trySvd returned: null
> ```
> Working alternative (actually compiled and run):
> ```java
> IMatrix<Double> m = Linalg.matrix(new double[][]{{4, 2, 1}, {2, 5, 3}, {1, 3, 6}});
> Tuple3<IMatrix<Double>, IVector<Double>, IMatrix<Double>> r = HpcLapackDecomps.trySvd(m);
> // r == null when HPC is unavailable; use m.svd() for the always-available path
> ```
> Prefer `matrix.svd()` in application code — it handles the fallback for you.

### How to Enable

`yishape-math-hpc` is a **required dependency** of `yishape-math` — Maven pulls it in automatically with the core library (declare the Maven repository that hosts it; see the installation section of the README). Declare it yourself only to pin or override the version:

```xml
<dependency>
    <groupId>com.yishape.lab</groupId>
    <artifactId>yishape-math-hpc</artifactId>
    <version>0.6.0</version>
</dependency>
```

JVM flag required for the FFM native bridge:

```
--enable-native-access=ALL-UNNAMED
```

Control at runtime with the API toggle or with system properties:

```java
// Option 1: API-level runtime toggle (AND with -Dyishape.hpc: both must allow).
// disable() vetoes even if yishape.hpc=true; enable() cannot override yishape.hpc=false
HpcSwitch.enable();

// Option 2: system property (read by HpcConfig)
System.setProperty("yishape.hpc", "true");

// Optional: per-operation HPC size thresholds
System.setProperty("yishape.hpc.svd.minTotalElements", "10000");
System.setProperty("yishape.hpc.gemm.minFlops", "0");
```

> **Caution** — the legacy documentation listed `yishape.math.hpc.enable`, `yishape.math.hpc.svd.minTotalElements`, and `yishape.math.hpc.gemm.minFlops`.
> None of those keys are read by the library (measured by reflection on `HpcConfig`):
> ```
> PROP_ENABLE = yishape.hpc
> PROP_SVD_MIN_TOTAL_ELEMENTS = yishape.hpc.svd.minTotalElements
> PROP_GEMM_MIN_FLOPS = yishape.hpc.gemm.minFlops
> ```
> Also, `HpcSwitch.enable()` is a runtime boolean toggle — it does **not** read a system property (measured: setting `yishape.math.hpc.enable` leaves `HpcSwitch.isEnabled()` at its current value; only `HpcSwitch.disable()` / `HpcSwitch.enable()` change it).
> The correct keys are byte-identical in both trees: `yishape.hpc`, `yishape.hpc.svd.minTotalElements`, `yishape.hpc.gemm.minFlops`.

---

## Performance Benchmarks

> **Provenance.** All timings on this page were measured on the stated machine and JDK
> (Java 25.0.3, NumPy 1.26.4 + SciPy, Windows 11, Intel Core i7 for the decomposition tables;
> Intel Core i9-13900H for the vector-index tables). Warm-up ×2, median of 5 runs.
> Absolute numbers vary by CPU, JVM build, and native-library availability — treat them as
> reference points, not guarantees.

### SVD Decomposition

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 50×50 | 15.9 | 17.5 | 0.67 | 2.9 | 3.0 |
| 100×100 | 11.7 | 13.5 | 4.2 | 128 | 17.8 |
| 200×200 | 54.7 | 91.9 | 15.6 | 87.4 | 90.8 |
| 500×500 | 775 | 876 | 131 | 1818 | 555 |
| 1000×1000 | 7131 | 6146 | 597 | 23551 | 1978 |

**HPC vs Pure Java**: at n=1000 HPC Direct is **12×** faster (597ms vs 7131ms)
**HPC vs NumPy**: at n=1000 HPC is **3.3×** faster (597ms vs 1978ms)

### GEMM Matrix Multiply

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 100×100 | 1.3 | 0.98 | 1.9 | 0.75 | 0.90 |
| 500×500 | 16.1 | 20.2 | 6.8 | 176 | 3.1 |
| 1000×1000 | 136 | 146 | 39.5 | 1975 | 28.8 |
| 1500×1500 | 539 | 581 | 111 | 23879 | 101 |

**HPC vs Pure Java**: at n=1000 HPC Direct is **3.5×** faster (39.5ms vs 136ms)
**HPC vs NumPy**: at n=1500 HPC matches NumPy (111ms vs 101ms)

### QR Decomposition

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 50×50 | 0.69 | 0.74 | 14.8 | 0.77 | 0.17 |
| 200×200 | 8.0 | 7.5 | 106 | 4.4 | 23.1 |
| 500×500 | 85.5 | 63.2 | 359 | 111 | 109 |
| 1000×1000 | 666 | 486 | 1205 | 802 | 345 |

**Note**: QR has high HPC overhead (JNI + FFM bridge); on small matrices HPC is *slower* than Pure Java.
At n=500 and above, Pure SIMD is already close to NumPy.

### Cholesky Decomposition

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 100×100 | 1.4 | 0.56 | 2.5 | 0.91 | 2.0 |
| 200×200 | 0.46 | 4.1 | 4.9 | 1.5 | 4.0 |
| 500×500 | 5.0 | 5.2 | 34.1 | 13.7 | 11.3 |
| 1000×1000 | 78.1 | 63.3 | 56.0 | 106 | 33.8 |
| 1500×1500 | 231 | 231 | 103 | 425 | 73.6 |

**Highlight**: SISD Cholesky at n=200 is only 0.46ms (right-looking in-place BLAS-3 factorization), **3.3×** faster than CM4 (1.5ms)

### LU Decomposition

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 100×100 | 1.0 | 1.7 | 6.0 | 1.3 | 0.26 |
| 500×500 | 85.3 | 41.4 | 58.5 | 49.2 | 92.8 |
| 1000×1000 | 334 | 239 | 150 | 507 | 146 |
| 1500×1500 | 1072 | 1004 | 281 | 2752 | 214 |

**HPC vs CM4**: at n=1000 HPC is **3.4×** faster (150ms vs 507ms)

### Symmetric Eigendecomposition

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 100×100 | 7.0 | 7.9 | 1.9 | 7.3 | 5.4 |
| 200×200 | 48.9 | 38.0 | 12.0 | 36.0 | 17.6 |
| 500×500 | 842 | 781 | 80.5 | 469 | 214 |

**HPC vs Pure**: at n=500 HPC is **10×** faster (80.5ms vs 842ms)

### Linear Solve Ax=b

| Size | SISD (ms) | SIMD (ms) | HPC Direct (ms) | CM4 (ms) | NumPy (ms) |
|------|-----------|-----------|-----------------|----------|------------|
| 100 | 1.7 | 0.94 | 2.8 | 0.73 | 9.8 |
| 500 | 9.8 | 8.9 | 42.6 | 44.2 | 121 |
| 1000 | 83.9 | 97.0 | 101 | 574 | 154 |
| 1500 | 283 | 270 | 189 | 2919 | 165 |

**Highlight**: Pure Java Solve is substantially faster than both CM4 and NumPy at every size

### LP Linear Programming (HiGHS vs RereSimplex)

HiGHS is a high-performance Rust LP solver, invoked through HPC Direct. RereSimplex is the pure Java simplex implementation.

| Size (n×m) | HiGHS HPC (ms) | RereSimplex Java (ms) | NumPy HiGHS (ms) |
|------------|----------------|----------------------|------------------|
| 250×250 | 5.1 | 29.1 | 4.9 |
| 500×500 | 12.6 | 27.9 | 8.5 |
| 1000×1000 | 44.1 | 167 | 20.3 |
| 2000×2000 | 223 | 783 | 62.8 |
| 3500×3500 | 706 | 2721 | 185 |
| 2000×4000 | 3577 | 41999 | 3673 |
| 3500×7000 | 11796 | timeout | 10528 |

**HiGHS vs RereSimplex**: at n=1000 HiGHS is **3.8×** faster (44ms vs 167ms); the gap widens at larger sizes
**HiGHS vs NumPy HiGHS**: roughly on par (different bindings of the same Rust library)

### L-BFGS Optimization

L-BFGS routes to Rust `gosh-lbfgs` through HPC. RereLBFGS is the pure Java implementation.

Rosenbrock 2D:

| Implementation | Time (ms) | f(x) optimum |
|----------------|----------|--------------|
| RereLBFGS (Java) | 0.37 | 2.77e-29 |
| HPC RustLBFGS (API) | 0.68 | 5.93e-30 |
| HPC Direct L-BFGS | 0.39 | 5.93e-30 |
| NumPy SciPy L-BFGS-B | 4.8 | — |

Extended Rosenbrock (multi-dimensional):

| Dimension | RereLBFGS Java (ms) | HPC RustLBFGS (ms) | NumPy L-BFGS-B (ms) |
|-----------|--------------------|--------------------|---------------------|
| d=10 | 0.20 | 0.80 | 18.2 |
| d=100 | 0.35 | 1.2 | 64.9 |
| d=500 | 3.1 | 2.2 | 69.3 |

**Highlight**: pure Java L-BFGS is already extremely fast at low dimension (d=100 is 0.35ms); at d=500 HPC starts to lead (2.2ms vs 3.1ms). Every Java implementation is far faster than NumPy SciPy (~7-13× on the 2D suite, up to ~185× on the extended suite).

### Vector Index & ANN Search

YiShape-Math ships several vector-index implementations covering exact search, approximate search, and hybrid quantization. The seven compared below are listed with their real class names. `VI.build(..., IdxType.HNSW)` prefers the pure-Java HNSW (`RereHnswFloatVecIdx`); a Rust-backed HNSW (`RustHnswFloatVecIdx`, FFM bridge to `hnsw_rs`) is also available. The remaining indexes are pure Java.

| Index | Type | Implementation | Best for |
|-------|------|----------------|----------|
| `BruteForceFloatVecIdx` | exact | pure Java brute-force scan | small datasets, accuracy first |
| `KdTreeFloatVecIdx` | exact | pure Java KD-Tree | low-dim exact search (dim < 20) |
| `RustHnswFloatVecIdx` | approximate | Rust `hnsw_rs` via FFM | large-scale high-recall |
| `RereHnswFloatVecIdx` | approximate | pure Java HNSW | zero-dependency deploy, query-first |
| `LshFloatVecIdx` | approximate | pure Java LSH + Multi-Probe | fast build, high recall |
| `PqFloatVecIdx` | approximate | pure Java Product Quantization | memory-constrained |
| `PqHnswFloatVecIdx` | approximate | HNSW graph + Java PQ ADC | high recall + low memory |

```java
// Build with explicit HNSW parameters (M, efConstruction, efSearch).
// VI.build AUTO-routes BruteForce / KD-Tree / LSH / HNSW / IVF by data size.
var opts = VecSearchOption.hnsw(16, 200, 200);
IMutableFloatVecIdx index = VI.build(vectors, ids, EuclideanMetric.FLOAT, opts);
List<SearchHit> results = index.search(query, topK);

// RereHnswFloatVecIdx (Java HNSW) also supports runtime efSearch tuning
((RereHnswFloatVecIdx) index).setEfSearch(100);  // accuracy / speed tradeoff
```

#### Benchmark: seven indexes compared

**Test environment**: Intel Core i9-13900H (14C/20T), 32GB DDR4, JDK 25, dim=128, N=100,000, K=10, M=16, efConstruction=200, efSearch=200

**Build-speed ranking** (fast → slow):

| Rank | Index | Build time | Type |
|------|-------|------------|------|
| 1 | BruteForce | 0.02 s | exact |
| 2 | KD-Tree | 1.53 s | exact |
| 3 | **LSH** | **1.61 s** | approximate |
| 4 | Rust HNSW | 26.82 s | approximate |
| 5 | JavaHNSW | 33.67 s | approximate |
| 6 | PQ+HNSW | 36.78 s | approximate |
| 7 | PQ | 52.87 s | approximate |

**Query-latency ranking** (fast → slow):

| Rank | Index | Query latency | Type |
|------|-------|---------------|------|
| 1 | **JavaHNSW** | **1.60 ms/q** | approximate |
| 2 | Rust HNSW | 3.67 ms/q | approximate |
| 3 | PQ | 3.84 ms/q | approximate |
| 4 | PQ+HNSW | 11.31 ms/q | approximate |
| 5 | BruteForce | 14.43 ms/q | exact |
| 6 | LSH | 18.80 ms/q | approximate |
| 7 | KD-Tree | 29.03 ms/q | exact |

**Recall ranking** (high → low):

| Rank | Index | Recall@10 | Type |
|------|-------|-----------|------|
| 1 | BruteForce / KD-Tree / LSH | 1.0000 | exact / approximate* |
| 2 | PQ+HNSW | 0.8650 | approximate |
| 3 | PQ | 0.7150 | approximate |
| 4 | JavaHNSW | 0.7000 | approximate |
| 5 | Rust HNSW | 0.6900 | approximate |

\* LSH Recall=1.000 comes from conservative parameters (equivalent to a full scan); lowering `numProbes` brings it back to 0.85-0.90 and greatly improves query speed.

#### Key finding: JavaHNSW vs Rust HNSW

| Metric | Rust `hnsw_rs` | JavaHNSW (optimized) | Analysis |
|--------|---------------|----------------------|----------|
| Build time | 26.82 s | 33.67 s | Rust Rayon full-set parallelism + parking_lot user-space locks are faster |
| **Query latency** | 3.67 ms/q | **1.60 ms/q** | No FFI overhead in Java + ThreadLocal O(1) visited + JIT SIMD |
| Recall@10 | 0.690 | 0.700 | roughly on par |

**Why JavaHNSW queries faster**:

- No JNI data-copy overhead (Rust passes `float[]`/`long[]` across FFI on every query)
- ThreadLocal int-stamp visited marks are O(1); Rust uses hash lookups internally
- JIT compiles hot loops to SIMD instructions; Rust `SafeDistL2` is scalar
- Lock-free read path (RCU); Rust still takes `RwLock::read()` atomics

#### JavaHNSW optimization techniques

| Optimization | Effect |
|--------------|--------|
| Parallel bulk build (serial seed + parallel remainder) | build −36% (50s → 32s) |
| RCU (Read-Copy-Update) lock-free reads | removes search-path read/write contention |
| ConcurrentHashMap + volatile replacing HashMap + locks | zero lock overhead on search |
| ThreadLocal int[] + stamp visited marks | O(1) membership test |
| Runtime efSearch tuning | adjust accuracy/speed without rebuilding |

#### LSH parallel optimization

LSH reaches a **≈5.2× build speedup** through three-stage parallelization (powerIteration / estimateBucketWidths / bucket-key precompute):

| Metric | Before (serial) | After (parallel) | Gain |
|--------|-----------------|------------------|------|
| Total build time | 8.31 s | **1.61 s** | **−81% (≈5.2×)** |
| powerIteration | ~5.0 s | ~0.9 s | −82% (5.6×) |
| estimateBucketWidths | ~0.8 s | ~0.08 s | −90% (10×) |
| Bucket insert | ~2.5 s | ~0.54 s | −78% (4.6×) |

After the optimization LSH build time is 3rd at 1.61s (just behind KD-Tree at 1.53s), while still reaching Recall 1.0.

#### Index selection guide

| Scenario | Recommended index | Why |
|----------|-------------------|-----|
| Accuracy first, small dataset | BruteForce | 100% recall, simple |
| Low-dim exact search (dim < 20) | KD-Tree | O(log N) query |
| **Query latency first** | **JavaHNSW** | **1.60 ms/q, fastest of all** |
| Fast build + high recall | LSH | build 1.61s + Recall 1.0 |
| Large-scale high recall | PQ+HNSW | Recall 0.87, memory-efficient |
| Zero-dependency pure Java deploy | JavaHNSW | no native lib, fastest query |
| Bulk build + frequent queries | Rust HNSW | slightly faster build (26s vs 34s) |

---

## Backend Selection Guide

```mermaid
flowchart TD
    A{"Need maximum performance?"} -->|"No"| B{"Native lib available?"}
    A -->|"Yes"| C{"Small matrix n < 200?"}
    C -->|"Yes"| D["SISD\nHPC bridge overhead not worth it"]
    C -->|"No"| E{"SVD / Eigen / Cholesky?"}
    E -->|"Yes"| F["HPC Direct\n10-12× speedup"]
    E -->|"No"| G["HPC API\nauto-route"]
    B -->|"Yes"| G
    B -->|"No"| H["SIMD\n1.1-1.3× general speedup"]

    style D fill:#e8f4fd,stroke:#4e79a7
    style H fill:#fff3cd,stroke:#f28e2b
    style G fill:#e8f5e9,stroke:#59a14f
    style F fill:#d4edda,stroke:#28a745
```

| Scenario | Recommended backend | Why |
|----------|---------------------|-----|
| Zero-dependency deploy | SISD | no external dependencies |
| General speedup (mid-size matrices) | SIMD | auto-vectorized, no native lib |
| Large SVD / Eigen | HPC Direct | Rust Faer, 10-12× speedup |
| Large GEMM | HPC Direct | 3-4× speedup |
| Small matrices (n < 200) | SISD | HPC bridge overhead > compute benefit |
| Production (stable fallback) | HPC API | auto-detects HPC; falls back through SIMD → SISD |

---

## Correctness Validation

Numerical results of every backend (SISD / SIMD / HPC API / HPC Direct) have been cross-checked by checksum:

- **GEMM, SVD, Cholesky, LU, inverse, solve**: checksums identical across all backends
- **QR factorization**: residual ||A - QR|| / ||A|| < 1e-15 (QR is not unique; Q-column signs may differ)
- **Non-symmetric eigenvalues**: sum-of-eigenvalues deviation < 2e-13 (machine precision)
- **Cross-checked against NumPy / CM4**: Java backends match NumPy checksums; CM4 uses an independent algorithm but produces equivalent results

---

## Benchmark Methodology

The tables on this page came from a one-off comparison harness (warm-up ×2, median of 5 runs) against NumPy/SciPy and Commons-Math 4 baselines.

The raw CSV dumps and the report generator are **not shipped** in this repository — there is no `benchmarks/` directory at HEAD. Treat the tables as reference measurements produced on the machine and JDK stated above, not as a reproducible suite that can be re-run from a checkout.

---

## See Also

- [API-Reference.md](API-Reference.md) — public class and method reference for the facade surface
- [API-DESIGN-PHILOSOPHY.md](API-DESIGN-PHILOSOPHY.md) — design rules behind the facade / interface split
- [YSD-Model-Serialization.md](YSD-Model-Serialization.md) — model save/load format used by `ML.clf.saveClassifier`
- [Matrix-Operations.md](Matrix-Operations.md) — the `IMatrix` API behind `svd()`, `qr()`, `lu()`, `cholesky()`, `eigen()`
- [Optimization-Algorithms.md](Optimization-Algorithms.md) — L-BFGS and the other `Opts` solvers
- [Vector-Operations.md](Vector-Operations.md) — the `IVector` side of the shared core types
