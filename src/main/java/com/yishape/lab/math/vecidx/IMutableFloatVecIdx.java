package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;

/**
 * 统一的可变 float 向量索引接口。
 *
 * <p>本接口是所有 float 向量索引的唯一接口，同时定义了搜索和增删能力。
 * VI 门面返回的所有 float 索引均实现此接口。</p>
 *
 * <p>使用示例：</p>
 * <pre>{@code
 * // 构建
 * IMutableFloatVecIdx idx = VI.build(data, ids, metric, opts);
 * idx.save(dir);
 *
 * // 加载后增删
 * IMutableFloatVecIdx idx = VI.loadInMemory(dir, metric);
 * idx.add("new", vec);
 * idx.save(dir);
 * }</pre>
 */
public interface IMutableFloatVecIdx extends IVecIdx<Float> {

    // ==================== float[] 高性能搜索路径 ====================

    /**
     * 使用 float[] 查询向量的 k 近邻搜索。
     * 子类必须覆盖此方法；{@link IVector} 查询会通过 toFloatArray() 委托至此。
     */
    List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter);

    @Override
    default List<SearchHit> search(IVector<Float> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        Objects.requireNonNull(query);
        if (query.length() != dimensions()) {
            throw new IllegalArgumentException("query dimension must be " + dimensions());
        }
        return search(query.toFloatArray(), k, excludeIds, filter);
    }

    default List<SearchHit> search(float[] query, int k) {
        return search(query, k, Set.of(), null);
    }

    default List<SearchHit> search(float[] query, int k, Collection<String> excludeIds) {
        return search(query, k, excludeIds, null);
    }

    default List<List<SearchHit>> batchSearch(float[][] queries, int k, Collection<String> excludeIds, Predicate<String> filter) {
        List<List<SearchHit>> results = new ArrayList<>(queries.length);
        for (float[] q : queries) results.add(search(q, k, excludeIds, filter));
        return results;
    }

    default List<SearchHit> rangeSearch(float[] query, double radius, Collection<String> excludeIds, Predicate<String> filter) {
        if (radius < 0) return List.of();
        List<SearchHit> all = search(query, size(), excludeIds, filter);
        boolean sim = metric().isSimilarity();
        return all.stream()
                .filter(h -> sim ? h.distance() >= radius : h.distance() <= radius)
                .toList();
    }

    // ==================== 可变操作 ====================

    /** 是否支持并发查询与更新。 */
    boolean isConcurrent();

    /**
     * 向索引中添加一条向量。
     *
     * <p>ID 必须唯一：若 {@code id} 已存在，抛出 {@link IllegalArgumentException}
     * （拒绝而非替换）。该契约由所有实现统一遵守（FlatHnsw、BruteForce、LSH、
     * PQ、PQ+HNSW、KD-Tree、IVF、RereHnsw 等均检查重复）。需要更新向量时先
     * {@link #remove(String)} 再 {@code add}。</p>
     *
     * @param id     非空唯一标识
     * @param vector 非空，维度须等于 {@link #dimensions()}
     * @throws IllegalArgumentException 维度不匹配，或 {@code id} 已存在
     */
    void add(String id, IVector<Float> vector);

    /** 原子批量添加。默认实现逐条调用 add()。 */
    default void addAll(Map<String, ? extends IVector<Float>> vectors) {
        for (var e : vectors.entrySet()) add(e.getKey(), e.getValue());
    }

    /** 从索引中移除指定 ID。 */
    boolean remove(String id);

    /** 原子批量删除。默认实现逐条调用 remove()。 */
    default void removeAll(Collection<String> ids) {
        for (String id : ids) remove(id);
    }

    /** 是否包含指定 ID。 */
    boolean contains(String id);

    /** 清空索引中所有向量。 */
    void clear();

    // ==================== 持久化 ====================

    /**
     * 将索引持久化到指定目录。默认抛出 UnsupportedOperationException。
     */
    default void save(Path directory) throws IOException {
        throw new UnsupportedOperationException(getClass().getSimpleName() + " does not support persistence");
    }
}
