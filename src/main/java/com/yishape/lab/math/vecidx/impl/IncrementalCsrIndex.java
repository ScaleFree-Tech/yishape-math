package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Predicate;

/**
 * 增量 CSR 索引：冻结主索引 + 增量 delta map。
 *
 * <p>解决 FlatHnswIndex.thaw() 全量重建的问题：</p>
 * <ul>
 *   <li>主索引（FlatHnswIndex）保持 CSR 冻结态，不可变，cache 友好</li>
 *   <li>新节点存入 ConcurrentHashMap delta，不触发 thaw</li>
 *   <li>搜索时合并主索引 + delta 结果</li>
 *   <li>save() 时将 delta 合并到主索引（compact）</li>
 * </ul>
 *
 * <p>适用场景：大索引（百万级）的增量写入，避免 thaw 遍历所有节点。</p>
 */
public class IncrementalCsrIndex implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    // ==================== 主索引（冻结 CSR）====================
    private FlatHnswIndex mainIndex;

    // ==================== 增量 delta ====================
    private final Map<String, DeltaEntry> delta = new ConcurrentHashMap<>();
    private final List<String> deltaInsertOrder = new CopyOnWriteArrayList<>();

    // ==================== 配置 ====================
    private final int dim;
    private final IDisMetric<Float> metric;
    private final boolean normalize;
    private final MetricType metricType;
    private final VecSearchOption options;
    private final int mergeThreshold;  // delta 大小超过此值时触发 merge

    // ==================== 异步 merge ====================
    private final ScheduledExecutorService mergeScheduler;
    private volatile boolean mergeInProgress = false;

    // ==================== 并发 ====================
    private final StampedLock lock = new StampedLock();

    // ==================== Delta 条目 ====================
    static final class DeltaEntry {
        final String id;
        final float[] vector;
        final Set<String> neighborIds; // 与主索引中节点的连接（简化：记录邻居 ID）

        DeltaEntry(String id, float[] vector) {
            this.id = id;
            this.vector = vector;
            this.neighborIds = ConcurrentHashMap.newKeySet();
        }
    }

    // ==================== 构造 ====================

    public IncrementalCsrIndex(FlatHnswIndex mainIndex, VecSearchOption options,
                                int mergeThreshold, boolean enableAsyncMerge) {
        this.mainIndex = mainIndex;
        this.dim = mainIndex.dimensions();
        this.metric = mainIndex.metric();
        this.normalize = mainIndex.metricType() == MetricType.COSINE;
        this.metricType = mainIndex.metricType();
        this.options = options != null ? options : VecSearchOption.DEFAULT;
        this.mergeThreshold = mergeThreshold;

        if (enableAsyncMerge) {
            this.mergeScheduler = Executors.newSingleThreadScheduledExecutor(r -> {
                Thread t = new Thread(r, "hnsw-merge");
                t.setDaemon(true);
                return t;
            });
            // 每 30 秒检查一次是否需要 merge
            mergeScheduler.scheduleWithFixedDelay(this::checkAndMerge, 30, 30, TimeUnit.SECONDS);
        } else {
            this.mergeScheduler = null;
        }
    }

    /** 暴露 metricType 供内部使用 */
    private MetricType metricType() { return metricType; }

    // ==================== IVecIdx ====================

    @Override
    public int dimensions() { return dim; }

    @Override
    public int size() {
        long stamp = lock.readLock();
        try { return mainIndex.size() + delta.size(); }
        finally { lock.unlockRead(stamp); }
    }

    @Override
    public IDisMetric<Float> metric() { return metric; }

    @Override
    public boolean isApproximate() { return true; }

    @Override
    public List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        if (k <= 0) return List.of();

        long stamp = lock.readLock();
        try {
            Set<String> ex = excludeIds instanceof Set<String> s ? s
                    : new HashSet<>(excludeIds != null ? excludeIds : List.of());

            // 1. 搜索主索引
            int fetch = k + delta.size() + 16;
            List<SearchHit> mainHits = mainIndex.search(query, fetch, ex, filter);

            // 2. 搜索 delta（线性扫描）
            float[] q = normalize ? normalize(query) : query;
            List<SearchHit> deltaHits = new ArrayList<>();
            for (DeltaEntry entry : delta.values()) {
                if (ex.contains(entry.id) || (filter != null && !filter.test(entry.id))) continue;
                float dist = squaredDistance(q, entry.vector);
                deltaHits.add(new SearchHit(entry.id, externalDistance(dist)));
            }

            // 3. 合并（delta 覆盖 main 同 ID）
            Map<String, SearchHit> bestById = new LinkedHashMap<>();
            for (SearchHit h : mainHits) bestById.put(h.id(), h);
            for (SearchHit h : deltaHits) bestById.put(h.id(), h);

            List<SearchHit> merged = new ArrayList<>(bestById.values());
            merged.sort(Comparator.comparingDouble(SearchHit::distance));
            return merged.subList(0, Math.min(k, merged.size()));
        } finally {
            lock.unlockRead(stamp);
        }
    }

    @Override
    public List<SearchHit> search(IVector<Float> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        return search(query.toFloatArray(), k, excludeIds, filter);
    }

    @Override
    public IVector<Float> getVector(String id) {
        DeltaEntry entry = delta.get(id);
        if (entry != null) return IVector.of(entry.vector.clone());
        return mainIndex.getVector(id);
    }

    // ==================== IMutableVecIdx ====================

    @Override
    public boolean isConcurrent() { return true; }

    @Override
    public void add(String id, IVector<Float> vector) {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(vector, "vector");
        if (vector.length() != dim) throw new IllegalArgumentException("dimension must be " + dim);

        float[] vec = normalize ? normalize(vector.toFloatArray()) : vector.toFloatArray();
        long stamp = lock.writeLock();
        try {
            // 检查是否在主索引或 delta 中已存在
            if (mainIndex.contains(id) || delta.containsKey(id)) {
                throw new IllegalArgumentException("duplicate ID: " + id);
            }
            delta.put(id, new DeltaEntry(id, vec));
            deltaInsertOrder.add(id);

            // 异步 merge 检查（在调度线程中获取写锁后合并）
            if (delta.size() >= mergeThreshold && mergeScheduler != null) {
                mergeScheduler.execute(this::checkAndMerge);
            }
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public void addAll(Map<String, ? extends IVector<Float>> vectors) {
        Objects.requireNonNull(vectors, "vectors");
        if (vectors.isEmpty()) return;
        long stamp = lock.writeLock();
        try {
            for (var entry : vectors.entrySet()) {
                String id = entry.getKey();
                IVector<Float> vec = entry.getValue();
                Objects.requireNonNull(id, "id");
                Objects.requireNonNull(vec, "vector");
                if (vec.length() != dim) throw new IllegalArgumentException("dimension must be " + dim);
                if (mainIndex.contains(id) || delta.containsKey(id)) {
                    throw new IllegalArgumentException("duplicate ID: " + id);
                }
                float[] v = normalize ? normalize(vec.toFloatArray()) : vec.toFloatArray();
                delta.put(id, new DeltaEntry(id, v));
                deltaInsertOrder.add(id);
            }

            if (delta.size() >= mergeThreshold && mergeScheduler != null) {
                mergeScheduler.execute(this::checkAndMerge);
            }
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean remove(String id) {
        long stamp = lock.writeLock();
        try {
            if (delta.remove(id) != null) {
                deltaInsertOrder.remove(id);
                return true;
            }
            // 标记主索引中的节点为已删除（通过 mainIndex.remove）
            return mainIndex.remove(id);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public void removeAll(Collection<String> ids) {
        long stamp = lock.writeLock();
        try {
            List<String> mainIds = new ArrayList<>();
            for (String id : ids) {
                if (delta.remove(id) != null) {
                    deltaInsertOrder.remove(id);
                } else {
                    mainIds.add(id);
                }
            }
            if (!mainIds.isEmpty()) mainIndex.removeAll(mainIds);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean contains(String id) {
        return delta.containsKey(id) || mainIndex.contains(id);
    }

    @Override
    public void clear() {
        long stamp = lock.writeLock();
        try {
            delta.clear();
            deltaInsertOrder.clear();
            mainIndex.clear();
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    // ==================== IPersistentVecIdx ====================

    @Override
    public void save(Path directory) throws IOException {
        long stamp = lock.writeLock();
        try {
            mergeDeltaUnderWriteLock();
            mainIndex.save(directory);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    // ==================== 异步 merge ====================

    private void checkAndMerge() {
        if (delta.isEmpty()) return;
        long stamp = lock.writeLock();
        try {
            mergeDeltaUnderWriteLock();
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    /**
     * Merge delta into main index under write lock.
     * Caller must hold write lock.
     */
    private void mergeDeltaUnderWriteLock() {
        if (delta.isEmpty()) return;

        List<String> ids = new ArrayList<>(deltaInsertOrder);
        for (String id : ids) {
            DeltaEntry entry = delta.get(id);
            if (entry != null) {
                mainIndex.add(id, IVector.of(entry.vector));
            }
        }
        delta.clear();
        deltaInsertOrder.clear();
    }

    // ==================== Distance ====================

    private float squaredDistance(float[] a, float[] b) {
        float sum = 0;
        for (int i = 0; i < a.length; i++) { float d = a[i] - b[i]; sum += d * d; }
        return sum;
    }

    private double externalDistance(float squaredDist) {
        if (normalize) return squaredDist * 0.5;
        if (metricType == MetricType.SQUARED_EUCLIDEAN) return squaredDist;
        return Math.sqrt(squaredDist);
    }

    private float[] normalize(float[] v) {
        float ns = 0;
        for (float f : v) ns += f * f;
        if (ns < 1e-12f) return v.clone();
        float inv = 1.0f / (float) Math.sqrt(ns);
        float[] out = new float[v.length];
        for (int i = 0; i < v.length; i++) out[i] = v[i] * inv;
        return out;
    }

    @Override
    public void close() {
        if (mergeScheduler != null) {
            mergeScheduler.shutdownNow();
            try { mergeScheduler.awaitTermination(5, TimeUnit.SECONDS); } catch (InterruptedException ignored) {}
        }
        clear();
    }
}
