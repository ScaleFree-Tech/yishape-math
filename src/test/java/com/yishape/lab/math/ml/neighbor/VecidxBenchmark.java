package com.yishape.lab.math.ml.neighbor;

import com.yishape.lab.math.vecidx.*;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.impl.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Supplier;

/**
 * Vecidx 各实现性能对比基准测试。
 *
 * <p>对比以下实现：</p>
 * <ul>
 *   <li>BruteForce — 暴力扫描（精确基准）</li>
 *   <li>FlatHnswIndex — 新的平坦数组 HNSW（优化内存 + 持久化）</li>
 *   <li>RereHnswFloatVecIdx — 旧的纯 Java HNSW（Node+ArrayList）</li>
 *   <li>RustHnswFloatVecIdx — Rust FFI HNSW（如果可用）</li>
 *   <li>IvfFlatFloatVecIdx — IVF 倒排文件索引</li>
 *   <li>PQ — 乘积量化</li>
 *   <li>PQ+HNSW — PQ + HNSW 组合</li>
 *   <li>LSH — 局部敏感哈希</li>
 * </ul>
 */
public class VecidxBenchmark {

    static final int DIM = 64;
    static final int N = 10_000;
    static final int Q = 50;
    static final int K = 10;

    public static void main(String[] args) throws IOException {
        System.out.printf("=== Vecidx Benchmark: dim=%d, N=%,d, queries=%d, k=%d ===%n%n", DIM, N, Q, K);

        // --- Generate data ---
        Random rand = new Random(42);
        float[][] data = new float[N][DIM];
        for (int i = 0; i < N; i++)
            for (int j = 0; j < DIM; j++) data[i][j] = rand.nextFloat() * 2 - 1;

        String[] ids = new String[N];
        for (int i = 0; i < N; i++) ids[i] = String.valueOf(i);

        float[][] queries = new float[Q][DIM];
        for (int i = 0; i < Q; i++)
            for (int j = 0; j < DIM; j++) queries[i][j] = rand.nextFloat() * 2 - 1;

        VecSearchOption exactOpts = VecSearchOption.EXACT;
        VecSearchOption hnswOpts = VecSearchOption.hnsw(16, 200, 200);
        VecSearchOption ivfOpts = VecSearchOption.ivf(1024, 100);

        // --- Ground truth ---
        System.out.println("--- Computing ground truth (BruteForce) ---");
        List<List<SearchHit>> groundTruth;
        {
            long t0 = System.nanoTime();
            BruteForceFloatVecIdx bf = new BruteForceFloatVecIdx(data, ids, EuclideanMetric.FLOAT);
            groundTruth = new ArrayList<>(Q);
            for (int i = 0; i < Q; i++) groundTruth.add(bf.search(queries[i], K));
            bf.close();
            long t1 = System.nanoTime();
            System.out.printf("  Done in %.2f s%n%n", (t1 - t0) / 1e9);
        }

        // --- Benchmark each implementation ---
        run("BruteForce (exact)", () -> new BruteForceFloatVecIdx(data, ids, EuclideanMetric.FLOAT),
                queries, groundTruth);

        run("FlatHNSW   (new, optimized)", () -> FlatHnswIndex.build(data, ids, EuclideanMetric.FLOAT,
                hnswOpts, false, MetricType.EUCLIDEAN), queries, groundTruth);

        run("RereHNSW   (old, Node+ArrayList)", () -> new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, hnswOpts), queries, groundTruth);

        run("RustHNSW   (Rust FFI)", () -> new RustHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, hnswOpts), queries, groundTruth);

        run("IVF-Flat   (K=1024, nprobe=256)", () -> new IvfFlatFloatVecIdx(data, ids,
                1024, 256, EuclideanMetric.FLOAT), queries, groundTruth);

        run("PQ         (approx)", () -> new PqFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, hnswOpts), queries, groundTruth);

        run("PQ+HNSW    (approx)", () -> new PqHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, hnswOpts), queries, groundTruth);

        run("LSH        (approx)", () -> new LshFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, hnswOpts), queries, groundTruth);

        // --- Persistence benchmark ---
        System.out.println("\n=== Persistence Benchmark ===");
        persistenceBenchmark(data, ids, queries, groundTruth);

        System.out.println("\nDone.");
    }

    static final long BUILD_TIMEOUT_S = 60;   // 构建超时 60 秒
    static final long QUERY_TIMEOUT_S = 30;   // 查询超时 30 秒

    static void run(String label, Supplier<IMutableFloatVecIdx> builder, float[][] queries,
                    List<List<SearchHit>> groundTruth) {
        System.out.printf("-- %s --%n", label);

        // 1. Build（带超时）
        System.gc();
        long memBefore = usedMem();
        IMutableFloatVecIdx idx = null;
        double buildS;
        try {
            long tB0 = System.nanoTime();
            idx = withTimeout(builder::get, BUILD_TIMEOUT_S, TimeUnit.SECONDS);
            long tB1 = System.nanoTime();
            buildS = (tB1 - tB0) / 1e9;
            long memAfter = usedMem();
            long memMB = (memAfter - memBefore) / (1024 * 1024);
            System.out.printf("  Build:     %8.2f s  (size=%,d, mem ~%d MB)%n", buildS, idx.size(), Math.max(0, memMB));
        } catch (java.util.concurrent.TimeoutException e) {
            System.out.printf("  Build:     TIMEOUT (>%d s)%n", BUILD_TIMEOUT_S);
            System.out.println();
            return;
        } catch (Exception e) {
            System.out.printf("  Build:     FAILED (%s)%n", e.getMessage());
            System.out.println();
            return;
        }

        // 2. Warmup + query benchmark（带超时）
        try {
            for (int i = 0; i < 5; i++) idx.search(queries[0], K);
            System.gc();
            final IMutableFloatVecIdx queryIdx = idx;
            double queryMs = withTimeout(() -> {
                long t0 = System.nanoTime();
                for (float[] q : queries) queryIdx.search(q, K);
                return (System.nanoTime() - t0) / 1e6;
            }, QUERY_TIMEOUT_S, TimeUnit.SECONDS);
            System.out.printf("  Query %dx%d: %8.2f ms  (%.2f ms/q)%n", Q, K, queryMs, queryMs / Q);
        } catch (java.util.concurrent.TimeoutException e) {
            System.out.printf("  Query:     TIMEOUT (>%d s)%n", QUERY_TIMEOUT_S);
        } catch (Exception e) {
            System.out.printf("  Query:     FAILED (%s)%n", e.getMessage());
        }

        // 3. Recall
        try {
            double sumOverlap = 0;
            for (int i = 0; i < queries.length; i++) {
                List<SearchHit> res = idx.search(queries[i], K);
                Set<String> gtSet = new HashSet<>(groundTruth.get(i).stream().map(SearchHit::id).toList());
                long matches = res.stream().map(SearchHit::id).filter(gtSet::contains).count();
                sumOverlap += (double) matches / K;
            }
            double recall = sumOverlap / queries.length;
            System.out.printf("  Recall@%d: %8.4f%n", K, recall);
        } catch (Exception e) {
            System.out.printf("  Recall:    FAILED (%s)%n", e.getMessage());
        }

        // 4. Close
        try { if (idx != null) idx.close(); } catch (Exception ignored) {}
        System.out.println();
    }

    /** 在独立线程中执行，超时则取消。 */
    static <T> T withTimeout(Callable<T> callable, long timeout, TimeUnit unit) throws Exception {
        ExecutorService executor = Executors.newSingleThreadExecutor();
        try {
            Future<T> future = executor.submit(callable);
            return future.get(timeout, unit);
        } catch (java.util.concurrent.TimeoutException e) {
            throw new java.util.concurrent.TimeoutException();
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof Exception) throw (Exception) cause;
            throw new RuntimeException(cause);
        } finally {
            executor.shutdownNow();
        }
    }

    static void persistenceBenchmark(float[][] data, String[] ids, float[][] queries,
                                      List<List<SearchHit>> groundTruth) throws IOException {
        Path dir = Files.createTempDirectory("vecidx_bench_");

        // Build + save using RereHnsw (the fast one)
        RereHnswFloatVecIdx idx = new RereHnswFloatVecIdx(data, ids,
                EuclideanMetric.FLOAT, VecSearchOption.hnsw(16, 200, 200));

        long t0 = System.nanoTime();
        idx.save(dir);
        long t1 = System.nanoTime();
        System.out.printf("  RereHNSW save:   %.2f s%n", (t1 - t0) / 1e9);
        idx.close();

        // Load as mmap
        t0 = System.nanoTime();
        IMutableFloatVecIdx mmap = VI.load(dir, EuclideanMetric.FLOAT);
        t1 = System.nanoTime();
        System.out.printf("  mmap load:       %.2f ms%n", (t1 - t0) / 1e6);

        // Load as in-memory
        t0 = System.nanoTime();
        IMutableFloatVecIdx inMem = VI.loadInMemory(dir, EuclideanMetric.FLOAT);
        t1 = System.nanoTime();
        System.out.printf("  inMemory load:   %.2f ms%n", (t1 - t0) / 1e6);

        // Load as hybrid
        t0 = System.nanoTime();
        IMutableFloatVecIdx hybrid = VI.loadHybrid(dir, EuclideanMetric.FLOAT, 10000);
        t1 = System.nanoTime();
        System.out.printf("  hybrid load:     %.2f ms%n", (t1 - t0) / 1e6);

        // Query comparison
        for (int w = 0; w < 5; w++) { mmap.search(queries[0], K); inMem.search(queries[0], K); hybrid.search(queries[0], K); }

        System.gc();
        long tMmap0 = System.nanoTime();
        for (float[] q : queries) mmap.search(q, K);
        long tMmap1 = System.nanoTime();

        System.gc();
        long tMem0 = System.nanoTime();
        for (float[] q : queries) inMem.search(q, K);
        long tMem1 = System.nanoTime();

        System.gc();
        long tHyb0 = System.nanoTime();
        for (float[] q : queries) hybrid.search(q, K);
        long tHyb1 = System.nanoTime();

        System.out.printf("  mmap query:      %.2f ms (%.2f ms/q)%n", (tMmap1 - tMmap0) / 1e6, (tMmap1 - tMmap0) / 1e6 / Q);
        System.out.printf("  inMemory query:  %.2f ms (%.2f ms/q)%n", (tMem1 - tMem0) / 1e6, (tMem1 - tMem0) / 1e6 / Q);
        System.out.printf("  hybrid query:    %.2f ms (%.2f ms/q)%n", (tHyb1 - tHyb0) / 1e6, (tHyb1 - tHyb0) / 1e6 / Q);

        mmap.close();
        inMem.close();
        hybrid.close();

        // Cleanup
        try {
            for (String f : new String[]{"index.vec.meta", "index.vec.vectors", "index.vec.graph"})
                Files.deleteIfExists(dir.resolve(f));
            Files.deleteIfExists(dir);
        } catch (Exception ignored) {}
    }

    static long usedMem() {
        System.gc();
        try { Thread.sleep(50); } catch (InterruptedException ignored) {}
        return Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();
    }
}