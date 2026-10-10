package com.yishape.lab.math.vecidx;

import com.yishape.lab.math.linalg.IVector;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;
import java.util.function.Predicate;

/**
 * 统一的可变 double 向量索引接口。
 *
 * <p>本接口是所有 double 向量索引的唯一接口，同时定义了搜索和增删能力。
 * VI 门面返回的所有 double 索引均实现此接口。</p>
 */
public interface IMutableDoubleVecIdx extends IVecIdx<Double> {

    // ==================== double[] 高性能搜索路径 ====================

    List<SearchHit> search(double[] query, int k, Collection<String> excludeIds, Predicate<String> filter);

    @Override
    default List<SearchHit> search(IVector<Double> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        Objects.requireNonNull(query);
        if (query.length() != dimensions()) {
            throw new IllegalArgumentException("query dimension must be " + dimensions());
        }
        return search(query.toDoubleArray(), k, excludeIds, filter);
    }

    default List<SearchHit> search(double[] query, int k) {
        return search(query, k, Set.of(), null);
    }

    default List<SearchHit> search(double[] query, int k, Collection<String> excludeIds) {
        return search(query, k, excludeIds, null);
    }

    default List<SearchHit> rangeSearch(double[] query, double radius, Collection<String> excludeIds, Predicate<String> filter) {
        if (radius < 0) return List.of();
        List<SearchHit> all = search(query, size(), excludeIds, filter);
        boolean sim = metric().isSimilarity();
        return all.stream()
                .filter(h -> sim ? h.distance() >= radius : h.distance() <= radius)
                .toList();
    }

    default List<SearchHit> rangeSearch(double[] query, double radius) {
        return rangeSearch(query, radius, Set.of(), null);
    }

    default List<SearchHit> rangeSearch(double[] query, double radius, Collection<String> excludeIds) {
        return rangeSearch(query, radius, excludeIds, null);
    }

    default List<SearchHit> searchExact(double[] query, int k, int factor,
            Collection<String> excludeIds, Predicate<String> filter) {
        return IVecIdx.super.searchExact(IVector.of(query), k, factor, excludeIds, filter);
    }

    default List<SearchHit> searchExact(double[] query, int k, int factor) {
        return searchExact(query, k, factor, Set.of(), null);
    }

    default List<SearchHit> searchExact(double[] query, int k, int factor, Collection<String> excludeIds) {
        return searchExact(query, k, factor, excludeIds, null);
    }

    default List<List<SearchHit>> batchSearch(double[][] queries, int k) {
        return batchSearch(queries, k, Set.of(), null);
    }

    default List<List<SearchHit>> batchSearch(double[][] queries, int k, Collection<String> globalExcludeIds, Predicate<String> filter) {
        List<List<SearchHit>> results = new ArrayList<>(queries.length);
        for (double[] q : queries) results.add(search(q, k, globalExcludeIds, filter));
        return results;
    }

    // ==================== 可变操作 ====================

    boolean isConcurrent();

    /**
     * 向索引中添加一条向量。
     *
     * <p>ID 必须唯一：若 {@code id} 已存在，抛出 {@link IllegalArgumentException}
     * （拒绝而非替换）。该契约由所有实现统一遵守。需要更新向量时先
     * {@link #remove(String)} 再 {@code add}。</p>
     *
     * @param id     非空唯一标识
     * @param vector 非空，维度须等于 {@link #dimensions()}
     * @throws IllegalArgumentException 维度不匹配，或 {@code id} 已存在
     */
    void add(String id, IVector<Double> vector);

    default void addAll(Map<String, ? extends IVector<Double>> vectors) {
        for (var e : vectors.entrySet()) add(e.getKey(), e.getValue());
    }

    boolean remove(String id);

    default void removeAll(Collection<String> ids) {
        for (String id : ids) remove(id);
    }

    boolean contains(String id);
    void clear();

    // ==================== 持久化 ====================

    default void save(Path directory) throws IOException {
        throw new UnsupportedOperationException(getClass().getSimpleName() + " does not support persistence");
    }
}
