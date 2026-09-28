package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Predicate;

/**
 * 可变索引包装器：只读 base（mmap/hybrid）+ 可变 delta（FlatHnswIndex 增量模式）。
 *
 * <p>add() 写入 delta，search() 合并 base + delta 结果。
 * save() 将 base + delta 合并重建为新的持久化索引。</p>
 *
 * <p>线程安全由 delta (FlatHnswIndex) 内部的 StampedLock 保证。
 * 本类不持有自己的锁，避免 StampedLock 不可重入导致死锁。</p>
 */
public class MutableIndexWrapper implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    private IMutableFloatVecIdx base;           // 只读 base
    private FlatHnswIndex delta;         // 可变 delta（内部有 StampedLock）
    private final String[] baseIds;      // base 的所有 ID（构造时传入）
    private final int dim;
    private final IDisMetric<Float> metric;
    private final boolean normalize;
    private final MetricType metricType;
    private final VecSearchOption options;
    private final Set<String> removedIds = ConcurrentHashMap.newKeySet();
    private final Set<String> baseIdSet;   // BUG5: O(1) 查找替代 O(n) 线性扫描
    private final Object saveLock = new Object(); // BUG4: save 原子性

    public MutableIndexWrapper(IMutableFloatVecIdx base, String[] baseIds,
                                FlatHnswIndex delta,
                                int dim, IDisMetric<Float> metric,
                                boolean normalize, MetricType metricType,
                                VecSearchOption options) {
        this.base = base;
        this.baseIds = baseIds;
        this.delta = delta;
        this.dim = dim;
        this.metric = metric;
        this.normalize = normalize;
        this.metricType = metricType;
        this.options = options;
        this.baseIdSet = new HashSet<>(Arrays.asList(baseIds));
    }

    @Override
    public int dimensions() { return dim; }

    @Override
    public int size() { return baseIds.length + delta.size() - removedIds.size(); }

    @Override
    public IDisMetric<Float> metric() { return metric; }

    @Override
    public boolean isApproximate() { return true; }

    @Override
    public boolean isConcurrent() { return true; }

    @Override
    public void add(String id, IVector<Float> vector) {
        // BUG3 修复：先添加到 delta，成功后再标记 base 为已删除
        delta.add(id, vector);
        if (baseIdSet.contains(id)) {
            removedIds.add(id);
        }
    }

    @Override
    public boolean remove(String id) {
        boolean inDelta = delta.remove(id);
        if (baseIdSet.contains(id)) {
            removedIds.add(id);
            return true;
        }
        return inDelta;
    }

    @Override
    public void addAll(Map<String, ? extends IVector<Float>> vectors) {
        Objects.requireNonNull(vectors, "vectors");
        if (vectors.isEmpty()) return;
        // BUG3: 先添加到 delta，成功后再标记 base
        delta.addAll(vectors);
        for (String id : vectors.keySet()) {
            if (baseIdSet.contains(id)) removedIds.add(id);
        }
    }

    @Override
    public void removeAll(Collection<String> ids) {
        Objects.requireNonNull(ids, "ids");
        if (ids.isEmpty()) return;
        delta.removeAll(ids);
        for (String id : ids) {
            if (baseIdSet.contains(id)) removedIds.add(id);
        }
    }

    @Override
    public boolean contains(String id) {
        if (delta.contains(id)) return true;
        if (removedIds.contains(id)) return false;
        return baseIdSet.contains(id);
    }

    @Override
    public void clear() {
        delta.clear();
        removedIds.clear();
    }

    @Override
    public List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        // BUG1 修复：removedIds 只传给 base.search，不传给 delta.search
        Set<String> baseEx = new HashSet<>(removedIds);
        if (excludeIds != null) baseEx.addAll(excludeIds);
        Set<String> deltaEx = (excludeIds != null) ? new HashSet<>(excludeIds) : Set.of();

        int fetch = k + delta.size() + 16;
        List<SearchHit> baseHits = base.search(query, fetch, baseEx, filter);
        List<SearchHit> deltaHits = delta.search(query, fetch, deltaEx, filter);

        // 合并去重，取 top-k（delta 优先，覆盖 base 同 ID）
        Map<String, SearchHit> bestById = new LinkedHashMap<>();
        for (SearchHit h : baseHits) bestById.put(h.id(), h);
        for (SearchHit h : deltaHits) bestById.put(h.id(), h); // delta 覆盖 base

        List<SearchHit> merged = new ArrayList<>(bestById.values());
        merged.sort(Comparator.comparingDouble(SearchHit::distance));
        return merged.subList(0, Math.min(k, merged.size()));
    }

    @Override
    public List<SearchHit> search(IVector<Float> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        return search(query.toFloatArray(), k, excludeIds, filter);
    }

    @Override
    public IVector<Float> getVector(String id) {
        // BUG2 修复：先检查 delta（替换版本），再检查 removedIds
        IVector<Float> v = delta.getVector(id);
        if (v != null) return v;
        if (removedIds.contains(id)) return null;
        return base.getVector(id);
    }

    @Override
    public void save(Path directory) throws IOException {
        synchronized (saveLock) {
            // 收集 base 向量（排除已删除的）
            List<float[]> allVectors = new ArrayList<>();
            List<String> allIds = new ArrayList<>();

            for (String baseId : baseIds) {
                if (removedIds.contains(baseId)) continue;
                IVector<Float> vec = base.getVector(baseId);
                if (vec != null) {
                    allVectors.add(vec.toFloatArray());
                    allIds.add(baseId);
                }
            }

            // 收集 delta 向量（在 saveLock 下保证一致性）
            float[][] deltaVectors = delta.getAllVectors();
            String[] deltaIds = delta.getAllIds();
            for (int i = 0; i < deltaIds.length; i++) {
                if (deltaIds[i] != null) {
                    allVectors.add(deltaVectors[i]);
                    allIds.add(deltaIds[i]);
                }
            }

            // 合并重建
            float[][] dataArray = allVectors.toArray(new float[0][]);
            String[] idsArray = allIds.toArray(new String[0]);

            FlatHnswIndex merged = FlatHnswIndex.build(dataArray, idsArray,
                    metric, options, normalize, metricType);
            merged.save(directory);
            merged.close();
        }
    }

    @Override
    public void close() {
        delta.close();
        base.close();
    }
}