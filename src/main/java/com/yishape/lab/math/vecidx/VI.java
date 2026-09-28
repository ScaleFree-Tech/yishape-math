package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.vecidx.distance.CosineMetric;
import com.yishape.lab.math.vecidx.distance.EuclideanMetric;
import com.yishape.lab.math.vecidx.distance.SquaredEuclideanMetric;
import com.yishape.lab.math.vecidx.impl.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * 向量索引的静态工厂入口。
 *
 * <p>设计哲学：一个入口、自动路由、接口返回。</p>
 * <pre>{@code
 * // 构建（AUTO 路由）
 * IVecIdx<Float> idx = VI.build(data, ids, metric, VecSearchOption.DEFAULT);
 *
 * // 构建（指定类型）
 * IVecIdx<Float> idx = VI.build(data, ids, metric, VecSearchOption.ivf(1024, 100));
 *
 * // 持久化
 * idx.save(dir);
 *
 * // 加载
 * IVecIdx<Float> idx = VI.load(dir, metric);
 * IVecIdx<Float> idx = VI.loadInMemory(dir, metric);
 *
 * // 可变索引
 * IMutableFloatVecIdx idx = VI.newMutable(dim, metric, VecSearchOption.DEFAULT);
 * }</pre>
 */
public final class VI {

    private VI() {}

    // ==================== 构建 ====================

    /**
     * 构建 float 向量索引（AUTO 路由）。
     *
     * <p>根据 {@link VecSearchOption#indexType()} 选择索引类型。
     * {@code AUTO} 时根据数据规模自动选择：</p>
     * <ul>
     *   <li>N &lt; 1,000 → BruteForce</li>
     *   <li>dim ≤ 20 → KD-Tree</li>
     *   <li>N ≥ 1,000,000 → IVF</li>
     *   <li>N ≥ 50,000 → HNSW</li>
     *   <li>N ≥ 5,000 → LSH</li>
     * </ul>
     */
    public static IMutableFloatVecIdx build(float[][] data, String[] ids,
                                      IDisMetric<Float> metric, VecSearchOption options) {
        Objects.requireNonNull(data, "data");
        Objects.requireNonNull(ids, "ids");
        Objects.requireNonNull(metric, "metric");
        Objects.requireNonNull(options, "options");
        if (ids.length == 0) throw new IllegalArgumentException("ids must not be empty");
        int dim = data.length > 0 && data[0] != null ? data[0].length : 0;
        IdxType t = effectiveType(options, ids.length, dim, metric);
        return buildFloatImpl(data, ids, metric, options, t);
    }

    /**
     * 构建 double 向量索引（默认 Euclidean 度量）。
     */
    public static IMutableDoubleVecIdx build(double[][] data, String[] ids, VecSearchOption options) {
        return build(data, ids, EuclideanMetric.DOUBLE, options);
    }

    /**
     * 构建 float 向量索引（默认 Euclidean 度量）。
     */
    public static IMutableFloatVecIdx build(float[][] data, String[] ids, VecSearchOption options) {
        return build(data, ids, EuclideanMetric.FLOAT, options);
    }

    /**
     * 构建 double 向量索引（AUTO 路由）。
     */
    public static IMutableDoubleVecIdx build(double[][] data, String[] ids,
                                       IDisMetric<Double> metric, VecSearchOption options) {
        Objects.requireNonNull(data, "data");
        Objects.requireNonNull(ids, "ids");
        Objects.requireNonNull(metric, "metric");
        Objects.requireNonNull(options, "options");
        if (ids.length == 0) throw new IllegalArgumentException("ids must not be empty");
        int dim = data.length > 0 && data[0] != null ? data[0].length : 0;
        IdxType t = effectiveType(options, ids.length, dim, metric);
        return buildDoubleImpl(data, ids, metric, options, t);
    }

    /**
     * 从 IMatrix 构建索引。
     */
    @SuppressWarnings("unchecked")
    public static <T extends Number> IVecIdx<T> build(IMatrix<T> data, String[] ids,
                                                       IDisMetric<T> metric, VecSearchOption options) {
        Objects.requireNonNull(data, "data");
        if (ids == null || ids.length == 0) throw new IllegalArgumentException("ids must not be empty");
        double[][] d = data.toDoubleArray();
        return (IVecIdx<T>) build(d, ids, (IDisMetric<Double>) metric, options);
    }

    /**
     * 从完整矩阵的子集构建 double 索引（ID 为行号字符串）。
     */
    public static IMutableDoubleVecIdx buildDoubleSubset(double[][] fullMatrix, String[] subsetIds,
                                                         VecSearchOption options) {
        return buildDoubleSubset(fullMatrix, subsetIds, EuclideanMetric.DOUBLE, options);
    }

    /**
     * 从完整矩阵的子集构建 double 索引。
     */
    public static IMutableDoubleVecIdx buildDoubleSubset(double[][] fullMatrix, String[] subsetIds,
                                                         IDisMetric<Double> metric, VecSearchOption options) {
        Objects.requireNonNull(fullMatrix, "fullMatrix");
        Objects.requireNonNull(subsetIds, "subsetIds");
        Objects.requireNonNull(metric, "metric");
        Objects.requireNonNull(options, "options");
        if (subsetIds.length == 0) throw new IllegalArgumentException("ids must not be empty");
        int dim = fullMatrix.length > 0 && fullMatrix[0] != null ? fullMatrix[0].length : 0;
        double[][] subsetData = new double[subsetIds.length][dim];
        for (int i = 0; i < subsetIds.length; i++) {
            int rowIdx = Integer.parseInt(subsetIds[i]);
            if (rowIdx < 0 || rowIdx >= fullMatrix.length) {
                throw new IllegalArgumentException("Subset index " + rowIdx + " out of range [0, " + fullMatrix.length + ")");
            }
            subsetData[i] = fullMatrix[rowIdx].clone();
        }
        return build(subsetData, subsetIds, metric, options);
    }

    /**
     * 从完整矩阵的子集构建 float 索引。
     */
    public static IMutableFloatVecIdx buildFloatSubset(float[][] fullMatrix, String[] subsetIds,
                                                       IDisMetric<Float> metric, VecSearchOption options) {
        Objects.requireNonNull(fullMatrix, "fullMatrix");
        Objects.requireNonNull(subsetIds, "subsetIds");
        Objects.requireNonNull(metric, "metric");
        Objects.requireNonNull(options, "options");
        if (subsetIds.length == 0) throw new IllegalArgumentException("ids must not be empty");
        int dim = fullMatrix.length > 0 && fullMatrix[0] != null ? fullMatrix[0].length : 0;
        float[][] subsetData = new float[subsetIds.length][dim];
        for (int i = 0; i < subsetIds.length; i++) {
            int rowIdx = Integer.parseInt(subsetIds[i]);
            if (rowIdx < 0 || rowIdx >= fullMatrix.length) {
                throw new IllegalArgumentException("Subset index " + rowIdx + " out of range [0, " + fullMatrix.length + ")");
            }
            subsetData[i] = fullMatrix[rowIdx].clone();
        }
        return build(subsetData, subsetIds, metric, options);
    }

    // ==================== 持久化加载 ====================

    /**
     * 从磁盘加载索引（mmap + 增量 delta，支持增删改查）。
     *
     * <p>底层使用 mmap 只读索引作为 base，新写入的数据存入内存 delta。
     * 返回的索引同时实现 IMutableFloatVecIdx 和 IMutableVecIdx，可直接调用 add/remove。</p>
     */
    public static IMutableFloatVecIdx load(Path directory, IDisMetric<Float> metric) throws IOException {
        Objects.requireNonNull(directory, "directory");
        IDisMetric<Float> m = resolveMetric(directory, metric);
        HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
        MmapHnswIndex base = new MmapHnswIndex(directory, m);
        FlatHnswIndex delta = FlatHnswIndex.newEmpty(meta.dim, m, VecSearchOption.DEFAULT,
                meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType));
        return new MutableIndexWrapper(base, meta.idTable, delta,
                meta.dim, m, meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType), VecSearchOption.DEFAULT);
    }

    /**
     * 从磁盘加载索引（mmap 只读，double 接口，支持增删改查）。
     */
    public static IMutableDoubleVecIdx loadDouble(Path directory, IDisMetric<Double> metric) throws IOException {
        Objects.requireNonNull(directory, "directory");
        IDisMetric<Double> dm = metric != null ? metric : EuclideanMetric.DOUBLE;
        HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
        IDisMetric<Float> fm = AbstractDoubleVecIdx.floatMetric(dm);
        MmapHnswIndex base = new MmapHnswIndex(directory, fm);
        FlatHnswIndex delta = FlatHnswIndex.newEmpty(meta.dim, fm, VecSearchOption.DEFAULT,
                meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType));
        MutableIndexWrapper inner = new MutableIndexWrapper(base, meta.idTable, delta,
                meta.dim, fm, meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType), VecSearchOption.DEFAULT);
        return new MutableDoubleWrapper(inner, dm, meta.dim);
    }

    /**
     * 从磁盘加载索引到堆内存（RereHnsw Node 图重建，支持增量增删）。
     */
    public static IMutableFloatVecIdx loadInMemory(Path directory, IDisMetric<Float> metric) throws IOException {
        Objects.requireNonNull(directory, "directory");
        return RereHnswFloatVecIdx.loadFromDisk(directory, resolveMetric(directory, metric));
    }

    /**
     * 从磁盘加载索引到堆内存（double 接口，支持增量增删）。
     */
    public static IMutableDoubleVecIdx loadDoubleInMemory(Path directory, IDisMetric<Double> metric) throws IOException {
        Objects.requireNonNull(directory, "directory");
        IDisMetric<Double> dm = metric != null ? metric : EuclideanMetric.DOUBLE;
        return RereHnswDoubleVecIdx.loadFromDisk(directory, dm);
    }

    /**
     * 从磁盘加载索引（混合模式 + 增量 delta，支持增删改查）。
     */
    public static IMutableFloatVecIdx loadHybrid(Path directory, IDisMetric<Float> metric, int cacheSize) throws IOException {
        Objects.requireNonNull(directory, "directory");
        IDisMetric<Float> m = resolveMetric(directory, metric);
        HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
        HybridHnswIndex base = new HybridHnswIndex(directory, m, cacheSize);
        FlatHnswIndex delta = FlatHnswIndex.newEmpty(meta.dim, m, VecSearchOption.DEFAULT,
                meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType));
        return new MutableIndexWrapper(base, meta.idTable, delta,
                meta.dim, m, meta.normalize, HnswBinaryFormat.byteToMetric(meta.metricType), VecSearchOption.DEFAULT);
    }

    /**
     * 从磁盘加载索引（混合模式，默认缓存 10000，支持增删改查）。
     */
    public static IMutableFloatVecIdx loadHybrid(Path directory, IDisMetric<Float> metric) throws IOException {
        return loadHybrid(directory, metric, 10000);
    }

    // ==================== 可变索引 ====================

    /**
     * 创建空的可变 float 索引。
     */
    public static IMutableFloatVecIdx newMutable(int dimensions, IDisMetric<Float> metric,
                                                  VecSearchOption options) {
        Objects.requireNonNull(metric, "metric");
        boolean norm = metric.type() == MetricType.COSINE;
        return FlatHnswIndex.newEmpty(dimensions, metric, options != null ? options : VecSearchOption.DEFAULT,
                norm, metric.type());
    }

    /**
     * 创建空的可变 float 索引（默认 Euclidean 度量）。
     */
    public static IMutableFloatVecIdx newMutableFloat(int dimensions, VecSearchOption options) {
        return newMutable(dimensions, EuclideanMetric.FLOAT, options);
    }

    // ==================== RereHnsw 专用方法 ====================

    /**
     * 直接构建 RereHnsw 索引（纯 Java，性能最优的 HNSW 实现）。
     */
    public static IMutableFloatVecIdx buildRereHnsw(float[][] data, String[] ids,
                                              IDisMetric<Float> metric, VecSearchOption options) {
        return new RereHnswFloatVecIdx(data, ids, metric, options);
    }

    /**
     * 从 RereHnsw 保存的文件加载索引（mmap 只读模式）。
     */
    public static IMutableFloatVecIdx loadRereHnsw(Path directory, IDisMetric<Float> metric) throws IOException {
        return load(directory, metric);
    }

    /**
     * 从 RereHnsw 保存的文件加载索引（全内存模式）。
     */
    public static IMutableFloatVecIdx loadRereHnswInMemory(Path directory, IDisMetric<Float> metric) throws IOException {
        return loadInMemory(directory, metric);
    }

    /**
     * 创建空的可变 double 索引（内部使用 float，自动转换）。
     */
    public static IMutableDoubleVecIdx newMutableDouble(int dimensions, IDisMetric<Double> metric,
                                                           VecSearchOption options) {
        Objects.requireNonNull(metric, "metric");
        IDisMetric<Float> fm = AbstractDoubleVecIdx.floatMetric(metric);
        IMutableFloatVecIdx inner = newMutable(dimensions, fm, options);
        return new MutableDoubleWrapper(inner, metric, dimensions);
    }

    // ==================== 一步到位构建（build + save + load） ====================

    /** 直接构建 Mmap 索引（build + save + mmap load）。 */
    public static IMutableFloatVecIdx buildMmap(Path directory, float[][] data, String[] ids,
                                          IDisMetric<Float> metric, VecSearchOption options) throws IOException {
        Objects.requireNonNull(directory, "directory");
        // 构建 FlatHnswIndex（直接，不走 Rust 路径以确保持久化支持）
        boolean norm = metric.type() == MetricType.COSINE;
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, metric, options, norm, metric.type());
        try { idx.save(directory); } finally { idx.close(); }
        return load(directory, metric);
    }

    /** 直接构建 Mmap 索引（默认 Euclidean）。 */
    public static IMutableFloatVecIdx buildMmap(Path directory, float[][] data, String[] ids,
                                          VecSearchOption options) throws IOException {
        return buildMmap(directory, data, ids, EuclideanMetric.FLOAT, options);
    }

    /** 直接构建 Hybrid 索引（build + save + hybrid load）。 */
    public static IMutableFloatVecIdx buildHybrid(Path directory, float[][] data, String[] ids,
                                            IDisMetric<Float> metric, VecSearchOption options,
                                            int cacheSize) throws IOException {
        Objects.requireNonNull(directory, "directory");
        boolean norm = metric.type() == MetricType.COSINE;
        FlatHnswIndex idx = FlatHnswIndex.build(data, ids, metric, options, norm, metric.type());
        try { idx.save(directory); } finally { idx.close(); }
        return loadHybrid(directory, metric, cacheSize);
    }

    /** 直接构建 Hybrid 索引（默认缓存 10000）。 */
    public static IMutableFloatVecIdx buildHybrid(Path directory, float[][] data, String[] ids,
                                            IDisMetric<Float> metric, VecSearchOption options) throws IOException {
        return buildHybrid(directory, data, ids, metric, options, 10000);
    }

    // ==================== 特定类型构建（有额外参数） ====================

    /** Learning LSH（带相似对训练数据）。 */
    public static IMutableFloatVecIdx buildLearningLsh(float[][] data, String[] ids,
                                                 IDisMetric<Float> metric, VecSearchOption options,
                                                 List<LearningLshFloatVecIdx.SimilarPair> similarPairs) {
        return new LearningLshFloatVecIdx(data, ids, metric, options, similarPairs);
    }

    /** Learning LSH（double 接口）。 */
    public static IMutableDoubleVecIdx buildLearningLsh(double[][] data, String[] ids,
                                                  IDisMetric<Double> metric, VecSearchOption options,
                                                  List<LearningLshDoubleVecIdx.SimilarPair> similarPairs) {
        return new LearningLshDoubleVecIdx(data, ids, metric, options, similarPairs);
    }

    // ==================== 内部路由 ====================

    private static IdxType resolveAuto(int n, int dim, IDisMetric<?> metric) {
        if (!isSupportedBuiltIn(metric)) return IdxType.BRUTE_FORCE;
        if (n < 1_000) return IdxType.BRUTE_FORCE;
        if (dim <= 20) return IdxType.KDTree;
        if (n >= 1_000_000) return IdxType.IVF;
        if (n >= 50_000) return IdxType.HNSW;
        if (n >= 5_000) return IdxType.LSH;
        return IdxType.BRUTE_FORCE;
    }

    private static boolean isSupportedBuiltIn(IDisMetric<?> metric) {
        MetricType mt = metric.type();
        return mt == MetricType.EUCLIDEAN || mt == MetricType.SQUARED_EUCLIDEAN || mt == MetricType.COSINE;
    }

    private static IdxType effectiveType(VecSearchOption options, int n, int dim, IDisMetric<?> metric) {
        IdxType t = options.indexType();
        return t == IdxType.AUTO ? resolveAuto(n, dim, metric) : t;
    }

    /** 从 meta 文件读取度量类型，与传入 metric 取更精确的那个 */
    private static IDisMetric<Float> resolveMetric(Path directory, IDisMetric<Float> fallback) {
        try {
            HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
            MetricType mt = HnswBinaryFormat.byteToMetric(meta.metricType);
            if (mt == MetricType.COSINE) return CosineMetric.FLOAT;
            if (mt == MetricType.SQUARED_EUCLIDEAN) return SquaredEuclideanMetric.FLOAT;
            return EuclideanMetric.FLOAT;
        } catch (IOException e) {
            return fallback != null ? fallback : EuclideanMetric.FLOAT;
        }
    }

    // ==================== float 路由 ====================

    private static IMutableFloatVecIdx buildFloatImpl(float[][] data, String[] ids,
                                                IDisMetric<Float> metric, VecSearchOption options, IdxType t) {
        return switch (t) {
            case HNSW -> {
                // 优先使用 RereHnsw（性能更优），回退 FlatHnswIndex
                try { yield new RereHnswFloatVecIdx(data, ids, metric, options); }
                catch (Exception e) {
                    try { yield FlatHnswIndex.build(data, ids, metric, options,
                            metric.type() == MetricType.COSINE, metric.type()); }
                    catch (Exception e2) { yield new BruteForceFloatVecIdx(data, ids, metric); }
                }
            }
            case IVF -> {
                int K = options.effectiveIvfK(ids.length);
                int nprobe = options.effectiveIvfNprobe(K);
                yield new IvfFlatFloatVecIdx(data, ids, K, nprobe, metric);
            }
            case PQ -> new PqFloatVecIdx(data, ids, metric, options, options.pqOpq());
            case PQ_HNSW -> new PqHnswFloatVecIdx(data, ids, metric, options, options.pqOpq());
            case KDTree -> new KdTreeFloatVecIdx(data, ids, metric, options);
            case LSH -> new LshFloatVecIdx(data, ids, metric, options);
            case AUTO, BRUTE_FORCE -> new BruteForceFloatVecIdx(data, ids, metric);
        };
    }

    // ==================== double 路由 ====================

    private static IMutableDoubleVecIdx buildDoubleImpl(double[][] data, String[] ids,
                                                  IDisMetric<Double> metric, VecSearchOption options, IdxType t) {
        return switch (t) {
            case HNSW -> {
                try {
                    float[][] fdata = AbstractDoubleVecIdx.toFloat(data);
                    IDisMetric<Float> fm = AbstractDoubleVecIdx.floatMetric(metric);
                    boolean norm = metric.type() == MetricType.COSINE;
                    FlatHnswIndex flat = FlatHnswIndex.build(fdata, ids, fm, options, norm, metric.type());
                    yield new HnswDoubleWrapper(flat, metric);
                }
                catch (Exception e) { yield new BruteForceDoubleVecIdx(data, ids, metric); }
            }
            case IVF -> {
                float[][] fdata = AbstractDoubleVecIdx.toFloat(data);
                IDisMetric<Float> fm = AbstractDoubleVecIdx.floatMetric(metric);
                int K = options.effectiveIvfK(ids.length);
                int nprobe = options.effectiveIvfNprobe(K);
                yield new HnswDoubleWrapper(new IvfFlatFloatVecIdx(fdata, ids, K, nprobe, fm), metric);
            }
            case PQ -> new PqDoubleVecIdx(data, ids, metric, options, options.pqOpq());
            case PQ_HNSW -> new PqHnswDoubleVecIdx(data, ids, metric, options, options.pqOpq());
            case KDTree -> new KdTreeDoubleVecIdx(data, ids, metric, options);
            case LSH -> new LshDoubleVecIdx(data, ids, metric, options);
            case AUTO, BRUTE_FORCE -> new BruteForceDoubleVecIdx(data, ids, metric);
        };
    }
}