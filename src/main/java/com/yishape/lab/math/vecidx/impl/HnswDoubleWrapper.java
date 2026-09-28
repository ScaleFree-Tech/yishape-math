package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;

/**
 * 可变 double 索引包装器，内部委托给 {@link IMutableFloatVecIdx}。
 *
 * <p>搜索时将 double query 转为 float，结果保持 double 精度。
 * add/remove/contains/clear/save 全部委托给内部 float 索引。</p>
 */
public final class HnswDoubleWrapper implements IMutableDoubleVecIdx {

    private static final long serialVersionUID = 1L;

    private final IMutableFloatVecIdx inner;
    private final IDisMetric<Double> metric;
    private final int dimensions;

    public HnswDoubleWrapper(IMutableFloatVecIdx inner, IDisMetric<Double> metric) {
        this.inner = Objects.requireNonNull(inner, "inner");
        this.metric = Objects.requireNonNull(metric, "metric");
        this.dimensions = inner.dimensions();
    }

    @Override public int dimensions() { return dimensions; }
    @Override public int size() { return inner.size(); }
    @Override public IDisMetric<Double> metric() { return metric; }
    @Override public boolean isApproximate() { return inner.isApproximate(); }
    @Override public boolean isConcurrent() { return inner.isConcurrent(); }

    // ==================== 搜索 ====================

    @Override
    public List<SearchHit> search(double[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        float[] q = new float[dimensions];
        for (int i = 0; i < dimensions; i++) q[i] = (float) query[i];
        return inner.search(q, k, excludeIds, filter);
    }

    @Override
    public List<SearchHit> search(IVector<Double> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        return search(query.toDoubleArray(), k, excludeIds, filter);
    }

    @Override
    public IVector<Double> getVector(String id) {
        IVector<Float> fv = inner.getVector(id);
        if (fv == null) return null;
        double[] d = new double[dimensions];
        for (int i = 0; i < dimensions; i++) d[i] = fv.get(i);
        return IVector.of(d);
    }

    // ==================== IMutableVecIdx<Double> ====================

    @Override
    public void add(String id, IVector<Double> vector) {
        double[] d = vector.toDoubleArray();
        float[] f = new float[dimensions];
        for (int i = 0; i < dimensions; i++) f[i] = (float) d[i];
        inner.add(id, IVector.of(f));
    }

    @Override
    public boolean remove(String id) { return inner.remove(id); }

    @Override
    public boolean contains(String id) { return inner.contains(id); }

    @Override
    public void clear() { inner.clear(); }

    // ==================== 持久化 ====================

    @Override
    public void save(Path directory) throws IOException { inner.save(directory); }

    @Override
    public void close() { inner.close(); }
}