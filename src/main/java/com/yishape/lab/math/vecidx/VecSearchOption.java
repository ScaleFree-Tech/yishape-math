package com.yishape.lab.math.vecidx;

import java.io.Serializable;

/**
 * 向量索引的构建选项。
 *
 * <p>通过静态工厂方法创建：</p>
 * <pre>{@code
 * // 默认（AUTO 路由）
 * var opts = VecSearchOption.DEFAULT;
 *
 * // HNSW 自定义
 * var opts = VecSearchOption.hnsw(32, 400, 400);
 *
 * // IVF 自定义
 * var opts = VecSearchOption.ivf(1024, 100);
 *
 * // PQ 自定义
 * var opts = VecSearchOption.pq(8, 256, true);
 * }</pre>
 *
 * @param indexType          索引类型；{@code null} 等价于 {@link IdxType#AUTO}
 * @param hnswM              HNSW 每节点最大双向连接数（默认 16）
 * @param hnswEfConstruction HNSW 建树时贪心列表长度（默认 200）
 * @param hnswEfSearch       HNSW 查询时贪心列表长度（默认 200）
 * @param queryParallelism   批量查询并行度；{@code <= 0} 表示顺序执行
 * @param ivfK               IVF 聚类数（默认 0 = 自动 sqrt(N)）
 * @param ivfNprobe          IVF 搜索时探测的聚类数（默认 0 = 自动 K/10）
 * @param pqNumSubspaces     PQ 子空间数（默认 0 = 自动）
 * @param pqCodebookSize     PQ 码本大小（默认 256）
 * @param pqOpq              PQ 是否启用 OPQ 旋转优化（默认 false）
 */
public record VecSearchOption(
        IdxType indexType,
        int hnswM,
        int hnswEfConstruction,
        int hnswEfSearch,
        int queryParallelism,
        int ivfK,
        int ivfNprobe,
        int pqNumSubspaces,
        int pqCodebookSize,
        boolean pqOpq
) implements Serializable {

    private static final long serialVersionUID = 2L;

    /** AUTO：根据数据规模自动选择最优索引类型。 */
    public static final VecSearchOption DEFAULT = new VecSearchOption(IdxType.AUTO, 16, 200, 200, 0, 0, 0, 0, 256, false);

    /** 强制精确检索（BruteForce）。 */
    public static final VecSearchOption EXACT = new VecSearchOption(IdxType.BRUTE_FORCE, 16, 200, 200, 0, 0, 0, 0, 256, false);

    /** 合法性校验。 */
    public VecSearchOption {
        if (indexType == null) indexType = IdxType.AUTO;
        if (hnswM <= 0) hnswM = 16;
        if (hnswEfConstruction <= 0) hnswEfConstruction = 200;
        if (hnswEfSearch <= 0) hnswEfSearch = 200;
        if (pqCodebookSize <= 0) pqCodebookSize = 256;
    }

    // ==================== 静态工厂方法 ====================

    /** 创建 HNSW 自定义选项。 */
    public static VecSearchOption hnsw(int M, int efConstruction, int efSearch) {
        return new VecSearchOption(IdxType.HNSW, M, efConstruction, efSearch, 0, 0, 0, 0, 256, false);
    }

    /** 创建 IVF 自定义选项。 */
    public static VecSearchOption ivf(int K, int nprobe) {
        return new VecSearchOption(IdxType.IVF, 16, 200, 200, 0, K, nprobe, 0, 256, false);
    }

    /** 创建 PQ 自定义选项。 */
    public static VecSearchOption pq(int numSubspaces, int codebookSize, boolean opq) {
        return new VecSearchOption(IdxType.PQ, 16, 200, 200, 0, 0, 0, numSubspaces, codebookSize, opq);
    }

    /** 创建 PQ+HNSW 自定义选项。 */
    public static VecSearchOption pqHnsw(int M, int efConstruction, int numSubspaces, boolean opq) {
        return new VecSearchOption(IdxType.PQ_HNSW, M, efConstruction, 200, 0, 0, 0, numSubspaces, 256, opq);
    }

    // ==================== 便捷方法 ====================

    public VecSearchOption withQueryParallelism(int queryParallelism) {
        return new VecSearchOption(indexType, hnswM, hnswEfConstruction, hnswEfSearch, queryParallelism,
                ivfK, ivfNprobe, pqNumSubspaces, pqCodebookSize, pqOpq);
    }

    /** IVF 的有效 K（0 时返回默认值）。 */
    public int effectiveIvfK(int dataSize) {
        return ivfK > 0 ? ivfK : Math.max(1, (int) Math.sqrt(dataSize));
    }

    /** IVF 的有效 nprobe（0 时返回默认值 K/4，平衡召回率和速度）。 */
    public int effectiveIvfNprobe(int K) {
        return ivfNprobe > 0 ? ivfNprobe : Math.max(1, K / 4);
    }
}