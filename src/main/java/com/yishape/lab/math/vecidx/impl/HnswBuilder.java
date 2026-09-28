package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.vecidx.MetricType;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * 平坦数组版 HNSW 构建器。
 *
 * <p>算法与 {@link RereHnswFloatVecIdx} 完全一致（Malkov &amp; Yashunin 2018），
 * 但使用平坦数组代替 Node/ArrayList 对象，消除 GC 压力和 cache miss。</p>
 *
 * <p>使用流程：</p>
 * <pre>{@code
 * HnswBuilder builder = new HnswBuilder(dim, M, efConstruction, metricType, normalize);
 * for (int i = 0; i < N; i++) builder.insert(vectors[i]);
 * // 或并行：builder.parallelInsert(allVectors);
 * HnswBuilder.BuildResult result = builder.build();
 * }</pre>
 */
final class HnswBuilder {

    // ==================== 配置 ====================
    final int dim;
    final int M;
    final int M0; // 2 * M
    final int efConstruction;
    final boolean normalize;
    final boolean distanceIsSquared;
    final double mL;
    final Random random = new Random(42);

    // ==================== 构建期数据（平坦数组） ====================
    float[] vectors;          // [capacity * dim] 行主序
    float[] normSq;           // [capacity]
    byte[] maxLevelArr;       // [capacity] 每节点最高层

    // 连接列表：connections[nodeId][level] = IntArrayList
    // 构建期用 ArrayList<int[][]>，每节点预分配固定容量
    int nodeCount;
    int capacity;

    // 每节点每层的连接：connections[nodeId] = int[maxLevel+1][]
    // 其中每层的数组长度 = maxConn for that level，实际数量在 connCount
    ArrayList<int[][]> connections;
    ArrayList<byte[]> connCount;  // connCount[nodeId][level] = 实际邻居数

    // 全局状态
    volatile int entryPoint = -1;
    volatile int maxLevel = -1;

    // ==================== 构造 ====================

    HnswBuilder(int dim, int M, int efConstruction,
                MetricType metricType, boolean normalize) {
        this.dim = dim;
        // M0 = 2*M must fit in a byte (connCounts/levelCounts use byte storage).
        // M0 ≤ 127 → M ≤ 63.
        this.M = Math.max(2, Math.min(M, 63));
        this.M0 = 2 * this.M;
        this.efConstruction = Math.max(1, efConstruction);
        this.normalize = normalize;
        this.distanceIsSquared = metricType == MetricType.SQUARED_EUCLIDEAN;
        this.mL = 1.0 / Math.log(this.M);

        this.capacity = 1024;
        this.vectors = new float[capacity * dim];
        this.normSq = new float[capacity];
        this.maxLevelArr = new byte[capacity];
        this.connections = new ArrayList<>();
        this.connCount = new ArrayList<>();
        this.nodeCount = 0;
    }

    // ==================== 插入（串行） ====================

    void insert(float[] vector) {
        float[] v = normalize ? normalize(vector) : vector.clone();
        int nodeId = allocateNode(v);
        insertInternal(nodeId, false);
    }

    /**
     * 批量插入所有向量（自动选择串行/并行）。
     * normalize 在此统一处理，避免外部循环。
     */
    void insertAll(float[][] allVectors) {
        if (allVectors.length < 1000) {
            for (float[] v : allVectors) insert(v);
        } else {
            parallelInsert(allVectors);
        }
    }

    // ==================== 批量并行插入 ====================

    void parallelInsert(float[][] allVectors) {
        int n = allVectors.length;
        if (n == 0) return;

        // Step 1: 预分配所有节点
        ensureCapacity(n);
        int[] nodeIds = new int[n];
        int[] levels = new int[n];
        for (int i = 0; i < n; i++) {
            float[] v = normalize ? normalize(allVectors[i]) : allVectors[i].clone();
            int nodeId = allocateNodeNoInsert(v);
            nodeIds[i] = nodeId;
            levels[i] = maxLevelArr[nodeId];
        }

        // Step 2: 按层数降序排序
        Integer[] sortedIdx = new Integer[n];
        for (int i = 0; i < n; i++) sortedIdx[i] = i;
        Arrays.sort(sortedIdx, (a, b) -> Integer.compare(levels[b], levels[a]));

        // Step 3: 串行插入种子集
        int seedSize = Math.min(n, Math.max(100, (int) Math.sqrt(n) * 2));
        for (int si = 0; si < seedSize; si++) {
            int idx = sortedIdx[si];
            insertInternal(nodeIds[idx], false);
        }

        // Step 4: 并行插入剩余节点
        int remaining = n - seedSize;
        if (remaining <= 0) return;

        int parallelism = Math.min(Runtime.getRuntime().availableProcessors(), 16);
        ExecutorService pool = Executors.newWorkStealingPool(parallelism);
        try {
            CountDownLatch latch = new CountDownLatch(parallelism);
            int batchSize = Math.max(1, remaining / parallelism);

            for (int t = 0; t < parallelism; t++) {
                final int start = seedSize + t * batchSize;
                final int end = (t == parallelism - 1) ? n : Math.min(start + batchSize, n);
                if (start >= n) { latch.countDown(); continue; }
                pool.execute(() -> {
                    try {
                        for (int i = start; i < end; i++) {
                            insertInternal(nodeIds[sortedIdx[i]], true);
                        }
                    } finally {
                        latch.countDown();
                    }
                });
            }

            if (!latch.await(10, TimeUnit.MINUTES)) {
                throw new RuntimeException("Parallel HNSW build timed out");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Parallel HNSW build interrupted", e);
        } finally {
            pool.shutdown();
        }
    }

    // ==================== 构建结果 ====================

    BuildResult build() {
        int N = nodeCount;

        // 计算 CSR 偏移
        int[] neighborOffsets = new int[N + 1];
        int totalSlots = 0;
        for (int i = 0; i < N; i++) {
            neighborOffsets[i] = totalSlots;
            int lc = maxLevelArr[i] & 0xFF;
            totalSlots += (lc == 0 ? M0 : M0 + lc * M);
        }
        neighborOffsets[N] = totalSlots;

        // 填充邻居 ID 数组
        int[] neighborIds = new int[totalSlots];
        Arrays.fill(neighborIds, -1);

        for (int nodeId = 0; nodeId < N; nodeId++) {
            int offset = neighborOffsets[nodeId];
            int[][] nodeConns = connections.get(nodeId);
            byte[] nodeCounts = connCount.get(nodeId);

            // Layer 0
            int count0 = nodeCounts[0] & 0xFF;
            System.arraycopy(nodeConns[0], 0, neighborIds, offset, count0);

            // Higher layers
            int lc = maxLevelArr[nodeId] & 0xFF;
            for (int level = 1; level <= lc; level++) {
                int levelOffset = offset + M0 + (level - 1) * M;
                int count = nodeCounts[level] & 0xFF;
                System.arraycopy(nodeConns[level], 0, neighborIds, levelOffset, count);
            }
        }

        // 截断向量数组
        float[] finalVectors = Arrays.copyOf(vectors, N * dim);
        float[] finalNormSq = Arrays.copyOf(normSq, N);
        byte[] finalLevelCounts = Arrays.copyOf(maxLevelArr, N);

        HnswBinaryFormat.GraphData graph = new HnswBinaryFormat.GraphData();
        graph.maxConnPerLevel = M;
        graph.maxConnLevel0 = M0;
        graph.totalNeighborSlots = totalSlots;
        graph.levelCounts = finalLevelCounts;
        graph.neighborOffsets = neighborOffsets;
        graph.neighborIds = neighborIds;

        return new BuildResult(finalVectors, finalNormSq, graph, entryPoint, maxLevel);
    }

    record BuildResult(float[] vectors, float[] normSq,
                       HnswBinaryFormat.GraphData graph,
                       int entryPoint, int maxLevel) {}

    // ==================== 内部：节点分配 ====================

    private int allocateNode(float[] vector) {
        int nodeId = allocateNodeNoInsert(vector);
        return nodeId;
    }

    private int allocateNodeNoInsert(float[] vector) {
        int nodeId = nodeCount++;
        ensureCapacity(nodeId + 1);

        System.arraycopy(vector, 0, vectors, nodeId * dim, dim);
        normSq[nodeId] = HnswDistanceUtil.computeNormSq(vector, dim);

        int level = randomLevel();
        maxLevelArr[nodeId] = (byte) level;

        // 预分配连接数组
        int[][] nodeConns = new int[level + 1][];
        nodeConns[0] = new int[M0];
        for (int l = 1; l <= level; l++) {
            nodeConns[l] = new int[M];
        }
        connections.add(nodeConns);

        byte[] nodeCounts = new byte[level + 1];
        connCount.add(nodeCounts);

        return nodeId;
    }

    private void ensureCapacity(int needed) {
        if (needed <= capacity) return;
        int newCap = Math.max(needed, capacity * 2);
        vectors = Arrays.copyOf(vectors, newCap * dim);
        normSq = Arrays.copyOf(normSq, newCap);
        maxLevelArr = Arrays.copyOf(maxLevelArr, newCap);
        capacity = newCap;
    }

    // ==================== 内部：插入逻辑 ====================

    private void insertInternal(int nodeId, boolean parallel) {
        int nodeLevel = maxLevelArr[nodeId] & 0xFF;

        if (entryPoint == -1) {
            entryPoint = nodeId;
            maxLevel = nodeLevel;
            return;
        }

        int currEntry = entryPoint;
        int currLevel = maxLevel;

        // 节点向量在 flat 数组中，distToNode 直接读取
        float[] nodeVec = Arrays.copyOfRange(vectors, nodeId * dim, (nodeId + 1) * dim);

        // 贪心搜索从顶层到 nodeLevel+1
        for (int level = currLevel; level > nodeLevel; level--) {
            int nearest = greedySearch(nodeVec, nodeId, currEntry, level, parallel);
            currEntry = nearest;
        }

        // Beam search 从 min(nodeLevel, currLevel) 到 0
        for (int level = Math.min(nodeLevel, currLevel); level >= 0; level--) {
            int ef = level == 0 ? Math.max(efConstruction, M0) : efConstruction;
            int mConn = level == 0 ? M0 : M;

            List<Candidate> candidates = searchLayer(nodeVec, nodeId, currEntry, ef, level, parallel);
            List<Integer> neighbors = selectNeighbors(candidates, mConn, nodeVec, nodeId);

            for (int neighborId : neighbors) {
                addBidirectional(nodeId, level, neighborId, mConn, parallel);
            }

            if (!candidates.isEmpty()) {
                currEntry = candidates.get(0).nodeId;
            }
        }

        // 更新全局 entryPoint
        if (nodeLevel > maxLevel) {
            synchronized (this) {
                if (nodeLevel > maxLevel) {
                    maxLevel = nodeLevel;
                    entryPoint = nodeId;
                }
            }
        }
    }

    // ==================== 内部：搜索一层 ====================

    private List<Candidate> searchLayer(float[] query, int queryId, int entryId,
                                         int ef, int level, boolean parallel) {
        float d0 = distToNode(query, entryId);

        List<Candidate> candidates = new ArrayList<>(ef);
        List<Candidate> found = new ArrayList<>(ef);
        candidates.add(new Candidate(entryId, d0));
        found.add(new Candidate(entryId, d0));

        VisitedSet visited = acquireVisited();
        visited.mark(entryId);

        while (!candidates.isEmpty()) {
            // 找 candidates 中距离最小的
            int bestIdx = 0;
            for (int i = 1; i < candidates.size(); i++) {
                if (candidates.get(i).dist < candidates.get(bestIdx).dist) bestIdx = i;
            }
            Candidate curr = candidates.remove(bestIdx);

            // 刷新 found 中最远距离
            float farthestDist = found.get(0).dist;
            for (int i = 1; i < found.size(); i++) {
                if (found.get(i).dist > farthestDist) farthestDist = found.get(i).dist;
            }

            if (curr.dist > farthestDist && found.size() >= ef) break;

            // 遍历邻居
            int[] neighbors = getNeighborsAtLevel(curr.nodeId, level);
            int nn = getNeighborCount(curr.nodeId, level);
            for (int ni = 0; ni < nn; ni++) {
                int neighborId = neighbors[ni];
                if (neighborId < 0) continue;
                if (visited.isMarked(neighborId)) continue;
                visited.mark(neighborId);

                float nd = distToNode(query, neighborId);

                // 每次邻居迭代刷新 farthestDist（与参考实现一致）
                farthestDist = found.get(0).dist;
                for (int i = 1; i < found.size(); i++) {
                    if (found.get(i).dist > farthestDist) farthestDist = found.get(i).dist;
                }
                if (found.size() < ef || nd < farthestDist) {
                    candidates.add(new Candidate(neighborId, nd));
                    found.add(new Candidate(neighborId, nd));
                    if (found.size() > ef) {
                        int removeIdx = 0;
                        float maxDist = found.get(0).dist;
                        for (int i = 1; i < found.size(); i++) {
                            if (found.get(i).dist > maxDist) {
                                maxDist = found.get(i).dist;
                                removeIdx = i;
                            }
                        }
                        found.remove(removeIdx);
                    }
                }
            }
        }

        // 按距离排序
        found.sort((a, b) -> Float.compare(a.dist, b.dist));
        return found;
    }

    // ==================== 内部：贪心搜索 ====================

    private int greedySearch(float[] query, int queryId, int entryId, int level, boolean parallel) {
        int curr = entryId;
        float currDist = distToNode(query, curr);
        boolean improved;
        do {
            improved = false;
            int[] neighbors = getNeighborsAtLevel(curr, level);
            int nn = getNeighborCount(curr, level);
            for (int ni = 0; ni < nn; ni++) {
                int neighborId = neighbors[ni];
                if (neighborId < 0) continue;
                float nd = distToNode(query, neighborId);
                if (nd < currDist) {
                    curr = neighborId;
                    currDist = nd;
                    improved = true;
                }
            }
        } while (improved);
        return curr;
    }

    // ==================== 内部：启发式邻居选择 ====================

    private List<Integer> selectNeighbors(List<Candidate> candidates, int m,
                                           float[] queryVec, int queryNodeId) {
        List<Integer> result = new ArrayList<>(m);

        for (Candidate c : candidates) {
            if (result.size() >= m) break;
            boolean dominated = false;
            for (int ri = 0; ri < result.size(); ri++) {
                float dcr = distanceById(c.nodeId, result.get(ri));
                if (dcr < c.dist) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                result.add(c.nodeId);
            }
        }

        // 补充不足
        if (result.size() < m) {
            for (Candidate c : candidates) {
                if (result.size() >= m) break;
                if (!result.contains(c.nodeId)) {
                    result.add(c.nodeId);
                }
            }
        }

        return result;
    }

    // ==================== 内部：连接管理 ====================

    /**
     * 添加双向连接（A↔B），并行模式下用 this 锁保护，避免死锁。
     * 连接添加是 O(M) 操作，锁持有时间短，不会成为瓶颈。
     */
    private void addBidirectional(int nodeId, int level, int neighborId, int mConn, boolean parallel) {
        if (parallel) {
            synchronized (this) {
                addConnectionUnsafe(nodeId, level, neighborId, mConn);
                addConnectionUnsafe(neighborId, level, nodeId, mConn);
            }
        } else {
            addConnectionUnsafe(nodeId, level, neighborId, mConn);
            addConnectionUnsafe(neighborId, level, nodeId, mConn);
        }
    }

    private void addConnectionUnsafe(int nodeId, int level, int neighborId, int mConn) {
        int[][] nodeConns = connections.get(nodeId);
        byte[] nodeCounts = connCount.get(nodeId);

        if (level >= nodeConns.length) {
            // 扩展层数（不应发生，除非并发竞争）
            int[][] newConns = new int[level + 1][];
            System.arraycopy(nodeConns, 0, newConns, 0, nodeConns.length);
            for (int l = nodeConns.length; l <= level; l++) {
                newConns[l] = new int[l == 0 ? M0 : M];
            }
            connections.set(nodeId, newConns);
            nodeConns = newConns;

            byte[] newCounts = new byte[level + 1];
            System.arraycopy(nodeCounts, 0, newCounts, 0, nodeCounts.length);
            connCount.set(nodeId, newCounts);
            nodeCounts = newCounts;
        }

        int count = nodeCounts[level] & 0xFF;
        int[] conns = nodeConns[level];

        // 检查是否已存在
        for (int i = 0; i < count; i++) {
            if (conns[i] == neighborId) return;
        }

        if (count < conns.length) {
            conns[count] = neighborId;
            nodeCounts[level] = (byte) (count + 1);
        } else {
            // 需要裁剪：启发式选择
            pruneConnections(nodeId, level, mConn, neighborId);
        }
    }

    private void pruneConnections(int nodeId, int level, int mConn, int newNeighbor) {
        int[][] nodeConns = connections.get(nodeId);
        byte[] nodeCounts = connCount.get(nodeId);
        int[] conns = nodeConns[level];
        int count = nodeCounts[level] & 0xFF;

        // 构建候选列表（含新邻居）
        List<Candidate> candidates = new ArrayList<>(count + 1);
        for (int i = 0; i < count; i++) {
            float d = distanceById(nodeId, conns[i]);
            candidates.add(new Candidate(conns[i], d));
        }
        float newDist = distanceById(nodeId, newNeighbor);
        candidates.add(new Candidate(newNeighbor, newDist));
        candidates.sort((a, b) -> Float.compare(a.dist, b.dist));

        // 启发式选择
        List<Integer> selected = selectNeighbors(candidates, mConn, null, nodeId);

        // 写回
        for (int i = 0; i < selected.size() && i < conns.length; i++) {
            conns[i] = selected.get(i);
        }
        nodeCounts[level] = (byte) Math.min(selected.size(), conns.length);
    }

    // ==================== 内部：距离计算（SIMD 加速） ====================

    private float distToNode(float[] query, int nodeId) {
        return HnswDistanceUtil.distToFlat(query, vectors, nodeId, dim);
    }

    private float distanceById(int a, int b) {
        return HnswDistanceUtil.distById(vectors, normSq, a, b, dim);
    }

    // ==================== 内部：辅助 ====================

    private int[] getNeighborsAtLevel(int nodeId, int level) {
        int[][] nodeConns = connections.get(nodeId);
        if (level >= nodeConns.length) return HnswDistanceUtil.EMPTY_NEIGHBORS;
        return nodeConns[level];
    }

    private int getNeighborCount(int nodeId, int level) {
        byte[] nodeCounts = connCount.get(nodeId);
        if (level >= nodeCounts.length) return 0;
        return nodeCounts[level] & 0xFF;
    }

    private int randomLevel() {
        double r = random.nextDouble();
        if (r <= 0.0) r = Double.MIN_VALUE; // guard: -log(0)=Infinity → int overflow
        int level = (int) Math.floor(-Math.log(r) * mL);
        return Math.min(Math.max(0, level), 32);
    }

    private float[] normalize(float[] v) {
        return HnswDistanceUtil.normalize(v, dim);
    }

    /** 返回用于 synchronized 的锁对象（避免 autoboxing Integer） */
    private static final int MAX_LOCKS = 1024;
    private static final Object[] LOCKS = new Object[MAX_LOCKS];
    static { for (int i = 0; i < MAX_LOCKS; i++) LOCKS[i] = new Object(); }
    private static Object nodeId(int id) { return LOCKS[id & (MAX_LOCKS - 1)]; }

    // ==================== 内部：数据结构 ====================

    static final class Candidate {
        final int nodeId;
        final float dist;
        Candidate(int nodeId, float dist) {
            this.nodeId = nodeId;
            this.dist = dist;
        }
    }

    /** Per-thread stamp-based visited set */
    static final class VisitedSet {
        int[] stamp;
        int currentStamp;
        VisitedSet() {
            this.stamp = new int[256];
            this.currentStamp = 0;
        }
        void mark(int id) { stamp[id] = currentStamp; }
        boolean isMarked(int id) { return stamp[id] == currentStamp; }
        void reset() {
            currentStamp++;
            if (currentStamp == Integer.MAX_VALUE) {
                Arrays.fill(stamp, 0);
                currentStamp = 1;
            }
        }
        void ensureCapacity(int size) {
            if (stamp.length < size) {
                stamp = new int[Math.max(size, stamp.length * 2)];
                currentStamp = 0;
            }
        }
    }

    private final ThreadLocal<VisitedSet> visitedTL = ThreadLocal.withInitial(VisitedSet::new);

    private VisitedSet acquireVisited() {
        VisitedSet vs = visitedTL.get();
        vs.ensureCapacity(nodeCount);
        vs.reset();
        return vs;
    }
}