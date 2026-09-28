package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Predicate;

/**
 * 优化的纯内存 HNSW 向量索引，支持增量增删和持久化。
 *
 * <p>双模式设计：</p>
 * <ul>
 *   <li><b>增量模式</b>（frozen=false）：支持 add/remove，图用 ArrayList per node</li>
 *   <li><b>冻结模式</b>（frozen=true）：只读，图用 CSR 平坦数组，搜索最快</li>
 * </ul>
 *
 * <p>build() 直接进入冻结模式。newEmpty() 创建增量模式空索引。
 * save() 自动冻结。add()/remove() 自动解冻。</p>
 */
public class FlatHnswIndex implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    // ==================== 向量存储（可扩容）====================
    private float[] vectors;          // [capacity * dim]
    private float[] normSq;           // [capacity]
    private int nextNodeId;           // 节点 ID 分配器（单调递增，含已删除）
    private int capacity;             // 向量数组容量

    // ==================== 图存储 — 冻结模式（CSR）====================
    private byte[] csrLevelCounts;      // [nextNodeId]
    private int[] csrNeighborOffsets;   // [nextNodeId+1]
    private int[] csrNeighborIds;       // [totalSlots]

    // ==================== 图存储 — 增量模式（per-node arrays）====================
    private ArrayList<byte[]> connCounts;      // connCounts[nodeId][level]
    private ArrayList<int[][]> connNeighbors;  // connNeighbors[nodeId][level] = int[]

    // ==================== 模式标志 ====================
    private boolean frozen;

    // ==================== 逻辑删除 ====================
    private boolean[] deleted;

    // ==================== ID 映射 ====================
    private String[] idTable;
    private Map<String, Integer> idMap;

    // ==================== 配置 ====================
    private final int dim, M, M0, efConstruction;
    // volatile: read by parallel worker threads outside synchronized blocks in insertNodeToGraphParallel
    private volatile int entryPoint, maxLevel;
    private final boolean normalize;
    private final MetricType metricType;
    private final IDisMetric<Float> metric;

    // ==================== 并发 ====================
    private final StampedLock lock = new StampedLock();

    // ==================== 搜索用 ====================
    private final ThreadLocal<int[]> visitedTL = ThreadLocal.withInitial(() -> new int[256]);
    private final ThreadLocal<int[]> visitedStampTL = ThreadLocal.withInitial(() -> new int[]{0});

    // ==================== 构造（冻结模式，从 build/load） ====================

    private FlatHnswIndex(int dim, int M, int efConstruction, boolean normalize,
                           MetricType metricType, IDisMetric<Float> metric) {
        this.dim = dim;
        // M0 = 2*M must fit in a byte (connCounts stores per-level counts as byte).
        // M0 ≤ 127 → M ≤ 63. Higher M would cause silent byte overflow in flattenToCSR().
        this.M = Math.max(2, Math.min(M, 63));
        this.M0 = 2 * this.M;
        this.efConstruction = Math.max(1, efConstruction);
        this.normalize = normalize;
        this.metricType = metricType;
        this.metric = metric;
    }

    // ==================== 工厂方法 ====================

    /**
     * 从原始数据批量构建（直接进入冻结模式）。
     */
    public static FlatHnswIndex build(float[][] data, String[] ids,
                               IDisMetric<Float> metric, VecSearchOption options,
                               boolean normalize, MetricType metricType) {
        int dim = data.length > 0 ? data[0].length : 0;
        int M = Math.max(2, options.hnswM());
        int efConstruction = Math.max(1, options.hnswEfConstruction());

        FlatHnswIndex idx = new FlatHnswIndex(dim, M, efConstruction, normalize, metricType, metric);
        if (ids.length == 0) {
            idx.nextNodeId = 0;
            idx.capacity = 0;
            idx.frozen = true;
            idx.entryPoint = -1;
            idx.maxLevel = -1;
            idx.vectors = new float[0];
            idx.normSq = new float[0];
            idx.csrLevelCounts = new byte[0];
            idx.csrNeighborOffsets = new int[]{0};
            idx.csrNeighborIds = new int[0];
            idx.idTable = new String[0];
            idx.idMap = Map.of();
            idx.deleted = new boolean[0];
            return idx;
        }

        HnswBuilder builder = new HnswBuilder(dim, M, efConstruction, metricType, normalize);
        builder.insertAll(data);
        HnswBuilder.BuildResult result = builder.build();

        idx.nextNodeId = ids.length;
        idx.capacity = ids.length;
        idx.vectors = result.vectors();
        idx.normSq = result.normSq();
        idx.csrLevelCounts = result.graph().levelCounts;
        idx.csrNeighborOffsets = result.graph().neighborOffsets;
        idx.csrNeighborIds = result.graph().neighborIds;
        idx.entryPoint = result.entryPoint();
        idx.maxLevel = result.maxLevel();
        idx.idTable = ids.clone();
        Map<String, Integer> idMap = new HashMap<>(ids.length);
        for (int i = 0; i < ids.length; i++) idMap.put(ids[i], i);
        idx.idMap = Collections.unmodifiableMap(idMap);
        idx.deleted = new boolean[ids.length];
        idx.frozen = true;
        return idx;
    }

    /**
     * 创建空的增量模式索引。
     */
    public static FlatHnswIndex newEmpty(int dim, IDisMetric<Float> metric,
                                          VecSearchOption options, boolean normalize,
                                          MetricType metricType) {
        int M = Math.max(2, options.hnswM());
        int efConstruction = Math.max(1, options.hnswEfConstruction());
        FlatHnswIndex idx = new FlatHnswIndex(dim, M, efConstruction, normalize, metricType, metric);
        idx.nextNodeId = 0;
        idx.capacity = 16;
        idx.vectors = new float[16 * dim];
        idx.normSq = new float[16];
        idx.entryPoint = -1;
        idx.maxLevel = -1;
        idx.idTable = new String[16];
        idx.idMap = new HashMap<>();
        idx.deleted = new boolean[16];
        idx.connCounts = new ArrayList<>();
        idx.connNeighbors = new ArrayList<>();
        idx.frozen = false;
        return idx;
    }

    /**
     * 从磁盘加载（冻结模式）。
     */
    public static FlatHnswIndex loadFromDisk(Path directory, IDisMetric<Float> metric) throws IOException {
        HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
        HnswBinaryFormat.GraphData graph = HnswBinaryFormat.readGraph(directory);
        float[] vecs = HnswBinaryFormat.readVectors(directory, meta.N, meta.dim);
        float[] ns = new float[meta.N];
        HnswDistanceUtil.computeAllNormSq(vecs, ns, meta.N, meta.dim);
        MetricType mt = HnswBinaryFormat.byteToMetric(meta.metricType);

        // Clamp M to 63 (same as constructor) — old indices saved with M>63 would
        // cause byte overflow in connCounts/csrLevelCounts. Since byte overflow
        // would have corrupted those indices at build time, clamping on load is safe.
        int loadedM = Math.min(meta.M, 63);
        FlatHnswIndex idx = new FlatHnswIndex(meta.dim, loadedM, 200, meta.normalize, mt, metric);
        idx.nextNodeId = meta.N;
        idx.capacity = meta.N;
        idx.vectors = vecs;
        idx.normSq = ns;
        idx.csrLevelCounts = graph.levelCounts;
        idx.csrNeighborOffsets = graph.neighborOffsets;
        idx.csrNeighborIds = graph.neighborIds;
        idx.entryPoint = meta.entryPoint;
        idx.maxLevel = meta.maxLevel;
        idx.idTable = meta.idTable;
        Map<String, Integer> idMap = new HashMap<>(meta.N);
        for (int i = 0; i < meta.N; i++) idMap.put(meta.idTable[i], i);
        idx.idMap = Collections.unmodifiableMap(idMap);
        idx.deleted = new boolean[meta.N];
        idx.frozen = true;
        return idx;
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
            if (idMap.containsKey(id)) throw new IllegalArgumentException("duplicate ID: " + id);
            if (frozen) thaw();
            int nodeId = allocateNode(id, vec);
            insertNodeToGraph(nodeId);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean remove(String id) {
        long stamp = lock.writeLock();
        try {
            Integer nodeId = idMap.get(id);
            if (nodeId == null) return false;
            if (frozen) thaw();
            deleted[nodeId] = true;
            idMap.remove(id);
            idTable[nodeId] = null;
            if (nodeId == entryPoint) updateEntryPoint();
            return true;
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
            if (frozen) thaw();
            // Phase 1: 批量分配节点（串行，必须顺序分配 ID）
            int[] nodeIds = new int[vectors.size()];
            int idx = 0;
            for (var entry : vectors.entrySet()) {
                String id = entry.getKey();
                IVector<Float> vec = entry.getValue();
                Objects.requireNonNull(id, "id");
                Objects.requireNonNull(vec, "vector");
                if (vec.length() != dim) throw new IllegalArgumentException("dimension must be " + dim);
                float[] v = normalize ? normalize(vec.toFloatArray()) : vec.toFloatArray();
                if (idMap.containsKey(id)) throw new IllegalArgumentException("duplicate ID: " + id);
                nodeIds[idx++] = allocateNode(id, v);
            }
            // Phase 2: 并行插入图
            parallelInsertNodes(nodeIds);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    /**
     * 并行批量插入图节点。
     * 串行种子建立初始拓扑，剩余节点并行插入。
     * 连接修改使用 synchronized(this) 保护。
     */
    private void parallelInsertNodes(int[] nodeIds) {
        int n = nodeIds.length;
        if (n < 100) {
            for (int nid : nodeIds) insertNodeToGraph(nid);
            return;
        }

        // 串行种子
        int seedSize = Math.min(n, Math.max(50, (int) Math.sqrt(n)));
        for (int i = 0; i < seedSize; i++) insertNodeToGraph(nodeIds[i]);

        // 并行剩余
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
                            insertNodeToGraphParallel(nodeIds[i]);
                        }
                    } finally {
                        latch.countDown();
                    }
                });
            }

            if (!latch.await(10, TimeUnit.MINUTES)) {
                throw new RuntimeException("Parallel addAll timed out");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Parallel addAll interrupted", e);
        } finally {
            pool.shutdown();
        }
    }

    /**
     * 并行版 insertNodeToGraph — 连接修改使用 synchronized(this) 保护。
     */
    private void insertNodeToGraphParallel(int nodeId) {
        int nodeLevel = connNeighbors.get(nodeId).length - 1;

        if (entryPoint < 0) {
            synchronized (this) {
                if (entryPoint < 0) {
                    entryPoint = nodeId;
                    maxLevel = nodeLevel;
                    return;
                }
            }
        }

        float[] nodeVec = getNodeVector(nodeId);
        int currEntry = entryPoint;
        int currLevel = maxLevel;

        for (int level = currLevel; level > nodeLevel; level--) {
            currEntry = greedySearchMutable(nodeVec, currEntry, level);
        }

        for (int level = Math.min(nodeLevel, currLevel); level >= 0; level--) {
            int ef = level == 0 ? Math.max(efConstruction, M0) : efConstruction;
            int mConn = level == 0 ? M0 : M;

            List<Candidate> candidates = searchLayerMutable(nodeVec, currEntry, ef, level);
            candidates.removeIf(c -> deleted[c.nodeId]);
            List<Integer> neighbors = selectNeighbors(candidates, mConn, nodeId);

            // 连接修改需要同步
            synchronized (this) {
                for (int nid : neighbors) {
                    if (deleted[nid]) continue;
                    addConnectionUnsafe(nodeId, level, nid, mConn);
                    addConnectionUnsafe(nid, level, nodeId, mConn);
                }
            }

            if (!candidates.isEmpty()) currEntry = candidates.get(0).nodeId;
        }

        if (nodeLevel > maxLevel) {
            synchronized (this) {
                if (nodeLevel > maxLevel) {
                    maxLevel = nodeLevel;
                    entryPoint = nodeId;
                }
            }
        }
    }

    @Override
    public void removeAll(Collection<String> ids) {
        Objects.requireNonNull(ids, "ids");
        if (ids.isEmpty()) return;
        long stamp = lock.writeLock();
        try {
            if (frozen) thaw();
            boolean entryPointDeleted = false;
            for (String id : ids) {
                Integer nodeId = idMap.get(id);
                if (nodeId == null) continue;
                deleted[nodeId] = true;
                idMap.remove(id);
                idTable[nodeId] = null;
                if (nodeId == entryPoint) entryPointDeleted = true;
            }
            if (entryPointDeleted) updateEntryPoint();
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean contains(String id) {
        long stamp = lock.readLock();
        try {
            Integer nodeId = idMap.get(id);
            return nodeId != null && !deleted[nodeId];
        } finally {
            lock.unlockRead(stamp);
        }
    }

    @Override
    public void clear() {
        long stamp = lock.writeLock();
        try {
            nextNodeId = 0;
            entryPoint = -1;
            maxLevel = -1;
            idMap = new HashMap<>();
            idTable = new String[capacity];
            deleted = new boolean[capacity];
            if (frozen) {
                // BUG2 修复：清空 CSR 数组，防止后续 save 写入残留数据
                csrLevelCounts = new byte[0];
                csrNeighborOffsets = new int[]{0};
                csrNeighborIds = new int[0];
            } else {
                connCounts.clear();
                connNeighbors.clear();
            }
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    // ==================== IVecIdx ====================

    @Override
    public int dimensions() { return dim; }

    @Override
    public int size() {
        long stamp = lock.readLock();
        try { return idMap.size(); } finally { lock.unlockRead(stamp); }
    }

    @Override
    public IDisMetric<Float> metric() { return metric; }

    /** 包级访问：度量类型（供 IncrementalCsrIndex 使用） */
    MetricType metricType() { return metricType; }

    @Override
    public boolean isApproximate() { return true; }

    @Override
    public List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        if (k <= 0) return List.of();

        long stamp = lock.readLock();
        try {
            if (idMap.isEmpty() || entryPoint < 0) return List.of();

            float[] q = normalize ? normalize(query) : query.clone();
            Set<String> ex = excludeIds instanceof Set<String> s ? s
                    : new HashSet<>(excludeIds != null ? excludeIds : List.of());

            int curr = entryPoint;
            for (int level = maxLevel; level > 0; level--) {
                curr = greedySearch(q, curr, level);
            }

            int fetch = Math.max(k + ex.size() + 16, 200);
            fetch = Math.min(fetch, idMap.size());
            List<Candidate> candidates = searchLayer(q, curr, fetch, 0);

            List<SearchHit> buf = new ArrayList<>(Math.min(k, candidates.size()));
            for (Candidate c : candidates) {
                if (buf.size() >= k) break;
                if (deleted[c.nodeId]) continue;
                String id = idTable[c.nodeId];
                if (id == null || ex.contains(id) || (filter != null && !filter.test(id))) continue;
                buf.add(new SearchHit(id, externalDistance(c.dist)));
            }
            return buf;
        } finally {
            lock.unlockRead(stamp);
        }
    }

    @Override
    public List<SearchHit> search(IVector<Float> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        Objects.requireNonNull(query);
        if (query.length() != dim) throw new IllegalArgumentException("query dimension must be " + dim);
        return search(query.toFloatArray(), k, excludeIds, filter);
    }

    @Override
    public IVector<Float> getVector(String id) {
        long stamp = lock.readLock();
        try {
            Integer nodeId = idMap.get(id);
            if (nodeId == null || deleted[nodeId]) return null;
            float[] vec = new float[dim];
            System.arraycopy(vectors, nodeId * dim, vec, 0, dim);
            return IVector.of(vec);
        } finally {
            lock.unlockRead(stamp);
        }
    }

    @Override
    public void close() { clear(); }

    // ==================== IPersistentVecIdx ====================

    @Override
    public void save(Path directory) throws IOException {
        long stamp = lock.writeLock();
        try {
            // BUG4 修复：如果有已删除节点，先压缩（重建干净索引）
            boolean hasDeleted = false;
            for (int i = 0; i < nextNodeId; i++) { if (deleted[i]) { hasDeleted = true; break; } }
            if (hasDeleted) {
                compact();
            }

            if (!frozen) flattenToCSR();

            Files.createDirectories(directory);

            HnswBinaryFormat.MetaData meta = new HnswBinaryFormat.MetaData();
            meta.N = nextNodeId;
            meta.dim = dim;
            meta.M = M;
            meta.M0 = M0;
            meta.entryPoint = entryPoint;
            meta.maxLevel = maxLevel;
            meta.metricType = HnswBinaryFormat.metricToByte(metricType);
            meta.normalize = normalize;
            meta.idTable = Arrays.copyOf(idTable, nextNodeId);

            HnswBinaryFormat.writeMeta(directory, meta);
            HnswBinaryFormat.writeVectors(directory, vectors, nextNodeId, dim);

            HnswBinaryFormat.GraphData graph = new HnswBinaryFormat.GraphData();
            graph.maxConnPerLevel = M;
            graph.maxConnLevel0 = M0;
            graph.totalNeighborSlots = csrNeighborIds.length;
            graph.levelCounts = csrLevelCounts;
            graph.neighborOffsets = csrNeighborOffsets;
            graph.neighborIds = csrNeighborIds;
            HnswBinaryFormat.writeGraph(directory, graph);
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    /** 压缩索引：移除已删除节点，重建图。调用前需持写锁。 */
    /** 找到存活的最高层节点作为 entryPoint。调用前需持写锁。 */
    private void updateEntryPoint() {
        int newEp = -1;
        int newMaxLv = -1;
        for (int i = 0; i < nextNodeId; i++) {
            if (!deleted[i]) {
                int lv = fznLv(i);
                if (lv > newMaxLv) { newMaxLv = lv; newEp = i; }
            }
        }
        entryPoint = newEp;
        maxLevel = newMaxLv;
    }

    /** 获取节点层数（兼容增量/冻结模式） */
    private int fznLv(int nodeId) {
        if (connNeighbors != null && nodeId < connNeighbors.size()) {
            return connNeighbors.get(nodeId).length - 1;
        }
        if (csrLevelCounts != null && nodeId < csrLevelCounts.length) {
            return csrLevelCounts[nodeId] & 0xFF;
        }
        return 0;
    }

    private void compact() {
        // 收集存活向量
        List<float[]> liveVectors = new ArrayList<>();
        List<String> liveIds = new ArrayList<>();
        for (int i = 0; i < nextNodeId; i++) {
            if (!deleted[i] && idTable[i] != null) {
                float[] vec = new float[dim];
                System.arraycopy(vectors, i * dim, vec, 0, dim);
                liveVectors.add(vec);
                liveIds.add(idTable[i]);
            }
        }

        if (liveVectors.isEmpty()) {
            nextNodeId = 0;
            entryPoint = -1;
            maxLevel = -1;
            idMap = new HashMap<>();
            idTable = new String[0];
            deleted = new boolean[0];
            vectors = new float[0];
            normSq = new float[0];
            if (frozen) {
                csrLevelCounts = new byte[0];
                csrNeighborOffsets = new int[]{0};
                csrNeighborIds = new int[0];
            }
            return;
        }

        // 用 HnswBuilder 重建图
        float[][] dataArray = liveVectors.toArray(new float[0][]);
        HnswBuilder builder = new HnswBuilder(dim, M, efConstruction, metricType, normalize);
        builder.insertAll(dataArray);
        HnswBuilder.BuildResult result = builder.build();

        // 更新所有字段
        nextNodeId = liveIds.size();
        capacity = nextNodeId;
        vectors = result.vectors();
        normSq = result.normSq();
        csrLevelCounts = result.graph().levelCounts;
        csrNeighborOffsets = result.graph().neighborOffsets;
        csrNeighborIds = result.graph().neighborIds;
        entryPoint = result.entryPoint();
        maxLevel = result.maxLevel();
        idTable = liveIds.toArray(new String[0]);
        Map<String, Integer> newIdMap = new HashMap<>(nextNodeId);
        for (int i = 0; i < nextNodeId; i++) newIdMap.put(idTable[i], i);
        idMap = newIdMap;
        deleted = new boolean[nextNodeId];
        frozen = true;
        connCounts = null;
        connNeighbors = null;
    }

    // ==================== 内部：增量模式节点分配 ====================

    private int allocateNode(String id, float[] vec) {
        int nodeId = nextNodeId++;
        ensureCapacity(nextNodeId);

        System.arraycopy(vec, 0, vectors, nodeId * dim, dim);
        normSq[nodeId] = HnswDistanceUtil.computeNormSq(vec, dim);

        idTable[nodeId] = id;
        ((Map<String, Integer>) idMap).put(id, nodeId);
        deleted[nodeId] = false;

        // 预分配连接数组
        int level = randomLevel();
        byte[] counts = new byte[level + 1];
        int[][] neighbors = new int[level + 1][];
        neighbors[0] = new int[M0];
        for (int l = 1; l <= level; l++) neighbors[l] = new int[M];
        connCounts.add(counts);
        connNeighbors.add(neighbors);

        return nodeId;
    }

    private void ensureCapacity(int needed) {
        if (needed <= capacity) return;
        int newCap = Math.max(needed, capacity * 2);
        vectors = Arrays.copyOf(vectors, newCap * dim);
        normSq = Arrays.copyOf(normSq, newCap);
        idTable = Arrays.copyOf(idTable, newCap);
        deleted = Arrays.copyOf(deleted, newCap);
        capacity = newCap;
    }

    // ==================== 内部：增量模式图插入 ====================

    private void insertNodeToGraph(int nodeId) {
        int nodeLevel = connNeighbors.get(nodeId).length - 1;

        if (entryPoint < 0) {
            entryPoint = nodeId;
            maxLevel = nodeLevel;
            return;
        }

        float[] nodeVec = getNodeVector(nodeId);
        int currEntry = entryPoint;
        int currLevel = maxLevel;

        for (int level = currLevel; level > nodeLevel; level--) {
            currEntry = greedySearchMutable(nodeVec, currEntry, level);
        }

        for (int level = Math.min(nodeLevel, currLevel); level >= 0; level--) {
            int ef = level == 0 ? Math.max(efConstruction, M0) : efConstruction;
            int mConn = level == 0 ? M0 : M;

            List<Candidate> candidates = searchLayerMutable(nodeVec, currEntry, ef, level);
            // BUG7 修复：过滤已删除节点
            candidates.removeIf(c -> deleted[c.nodeId]);
            List<Integer> neighbors = selectNeighbors(candidates, mConn, nodeId);

            for (int nid : neighbors) {
                if (deleted[nid]) continue; // 双重保险
                addConnectionUnsafe(nodeId, level, nid, mConn);
                addConnectionUnsafe(nid, level, nodeId, mConn);
            }

            if (!candidates.isEmpty()) currEntry = candidates.get(0).nodeId;
        }

        if (nodeLevel > maxLevel) {
            maxLevel = nodeLevel;
            entryPoint = nodeId;
        }
    }

    private void addConnectionUnsafe(int nodeId, int level, int neighborId, int mConn) {
        int[][] nodeConns = connNeighbors.get(nodeId);
        byte[] nodeCounts = connCounts.get(nodeId);

        if (level >= nodeConns.length) {
            int[][] newConns = new int[level + 1][];
            System.arraycopy(nodeConns, 0, newConns, 0, nodeConns.length);
            for (int l = nodeConns.length; l <= level; l++) newConns[l] = new int[l == 0 ? M0 : M];
            connNeighbors.set(nodeId, newConns);
            nodeConns = newConns;

            byte[] newCounts = new byte[level + 1];
            System.arraycopy(nodeCounts, 0, newCounts, 0, nodeCounts.length);
            connCounts.set(nodeId, newCounts);
            nodeCounts = newCounts;
        }

        int count = nodeCounts[level] & 0xFF;
        int[] conns = nodeConns[level];

        // 快速路径：检查末尾元素（最常见的重复场景）
        if (count > 0 && conns[count - 1] == neighborId) return;
        // 完整检查
        for (int i = 0; i < count - 1; i++) {
            if (conns[i] == neighborId) return;
        }

        if (count < conns.length) {
            conns[count] = neighborId;
            nodeCounts[level] = (byte) (count + 1);
        } else {
            pruneAndAdd(nodeId, level, mConn, neighborId);
        }
    }

    private void pruneAndAdd(int nodeId, int level, int mConn, int newNeighbor) {
        int[][] nodeConns = connNeighbors.get(nodeId);
        byte[] nodeCounts = connCounts.get(nodeId);
        int[] conns = nodeConns[level];
        int count = nodeCounts[level] & 0xFF;

        List<Candidate> candidates = new ArrayList<>(count + 1);
        for (int i = 0; i < count; i++) {
            candidates.add(new Candidate(conns[i], distanceById(nodeId, conns[i])));
        }
        candidates.add(new Candidate(newNeighbor, distanceById(nodeId, newNeighbor)));
        candidates.sort((a, b) -> Float.compare(a.dist, b.dist));

        List<Integer> selected = selectNeighbors(candidates, mConn, nodeId);
        for (int i = 0; i < selected.size() && i < conns.length; i++) {
            conns[i] = selected.get(i);
        }
        nodeCounts[level] = (byte) Math.min(selected.size(), conns.length);
    }

    private List<Integer> selectNeighbors(List<Candidate> candidates, int m, int queryNodeId) {
        List<Integer> result = new ArrayList<>(m);
        for (Candidate c : candidates) {
            if (result.size() >= m) break;
            boolean dominated = false;
            for (int ri : result) {
                if (distanceById(c.nodeId, ri) < c.dist) { dominated = true; break; }
            }
            if (!dominated) result.add(c.nodeId);
        }
        if (result.size() < m) {
            for (Candidate c : candidates) {
                if (result.size() >= m) break;
                if (!result.contains(c.nodeId)) result.add(c.nodeId);
            }
        }
        return result;
    }

    // ==================== 内部：增量模式搜索 ====================

    private List<Candidate> searchLayerMutable(float[] query, int entryId, int ef, int level) {
        float d0 = distToNode(query, entryId);
        PriorityQueue<Candidate> candidates = new PriorityQueue<>(ef,
                (a, b) -> Float.compare(a.dist, b.dist));
        PriorityQueue<Candidate> found = new PriorityQueue<>(ef,
                (a, b) -> Float.compare(b.dist, a.dist));

        candidates.add(new Candidate(entryId, d0));
        found.add(new Candidate(entryId, d0));

        int[] visited = acquireVisited();
        visited[entryId] = currentStamp();

        while (!candidates.isEmpty()) {
            Candidate curr = candidates.poll();
            if (curr.dist > found.peek().dist && found.size() >= ef) break;

            int[] neighbors = getMutableNeighbors(curr.nodeId, level);
            int nn = getMutableNeighborCount(curr.nodeId, level);
            for (int ni = 0; ni < nn; ni++) {
                int nid = neighbors[ni];
                if (nid < 0 || deleted[nid]) continue;
                if (visited[nid] == currentStamp()) continue;
                visited[nid] = currentStamp();

                float nd = distToNode(query, nid);
                if (found.size() < ef || nd < found.peek().dist) {
                    candidates.add(new Candidate(nid, nd));
                    found.add(new Candidate(nid, nd));
                    if (found.size() > ef) found.poll();
                }
            }
        }

        List<Candidate> result = new ArrayList<>(found);
        result.sort((a, b) -> Float.compare(a.dist, b.dist));
        return result;
    }


    private int greedySearchMutable(float[] query, int entryId, int level) {
        int curr = entryId;
        float currDist = distToNode(query, curr);
        boolean improved;
        do {
            improved = false;
            int[] neighbors = getMutableNeighbors(curr, level);
            int nn = getMutableNeighborCount(curr, level);
            for (int ni = 0; ni < nn; ni++) {
                int nid = neighbors[ni];
                if (nid < 0 || deleted[nid]) continue;
                float nd = distToNode(query, nid);
                if (nd < currDist) { curr = nid; currDist = nd; improved = true; }
            }
        } while (improved);
        return curr;
    }

    private int[] getMutableNeighbors(int nodeId, int level) {
        int[][] nodeConns = connNeighbors.get(nodeId);
        if (level >= nodeConns.length) return HnswDistanceUtil.EMPTY_NEIGHBORS;
        return nodeConns[level];
    }

    private int getMutableNeighborCount(int nodeId, int level) {
        byte[] counts = connCounts.get(nodeId);
        if (level >= counts.length) return 0;
        return counts[level] & 0xFF;
    }
    private List<Candidate> searchLayerCsr(float[] query, int entryId, int ef, int level) {
        float d0 = distToNode(query, entryId);
        PriorityQueue<Candidate> candidates = new PriorityQueue<>(ef,
                (a, b) -> Float.compare(a.dist, b.dist));
        PriorityQueue<Candidate> found = new PriorityQueue<>(ef,
                (a, b) -> Float.compare(b.dist, a.dist));

        candidates.add(new Candidate(entryId, d0));
        found.add(new Candidate(entryId, d0));

        int[] visited = acquireVisited();
        visited[entryId] = currentStamp();

        while (!candidates.isEmpty()) {
            Candidate curr = candidates.poll();
            if (curr.dist > found.peek().dist && found.size() >= ef) break;

            int offset = csrNeighborOffsets[curr.nodeId];
            int slots = csrSlotCount(curr.nodeId, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;

            for (int i = 0; i < slots; i++) {
                int nid = csrNeighborIds[offset + levelBase + i];
                if (nid < 0 || deleted[nid]) continue;
                if (visited[nid] == currentStamp()) continue;
                visited[nid] = currentStamp();

                float nd = distToNode(query, nid);
                if (found.size() < ef || nd < found.peek().dist) {
                    candidates.add(new Candidate(nid, nd));
                    found.add(new Candidate(nid, nd));
                    if (found.size() > ef) found.poll();
                }
            }
        }

        List<Candidate> result = new ArrayList<>(found);
        result.sort((a, b) -> Float.compare(a.dist, b.dist));
        return result;
    }


    private int greedySearchCsr(float[] query, int entryId, int level) {
        int curr = entryId;
        float currDist = distToNode(query, curr);
        boolean improved;
        do {
            improved = false;
            int offset = csrNeighborOffsets[curr];
            int slots = csrSlotCount(curr, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;
            for (int i = 0; i < slots; i++) {
                int nid = csrNeighborIds[offset + levelBase + i];
                if (nid < 0 || deleted[nid]) continue;
                float nd = distToNode(query, nid);
                if (nd < currDist) { curr = nid; currDist = nd; improved = true; }
            }
        } while (improved);
        return curr;
    }

    private int csrSlotCount(int nodeId, int level) {
        byte lc = csrLevelCounts[nodeId];
        if (lc == 0) return level == 0 ? M0 : 0;
        if (level == 0) return M0;
        return level <= (lc & 0xFF) ? M : 0;
    }

    // ==================== 内部：统一搜索入口 ====================

    private int greedySearch(float[] query, int entryId, int level) {
        return frozen ? greedySearchCsr(query, entryId, level) : greedySearchMutable(query, entryId, level);
    }

    private List<Candidate> searchLayer(float[] query, int entryId, int ef, int level) {
        return frozen ? searchLayerCsr(query, entryId, ef, level) : searchLayerMutable(query, entryId, ef, level);
    }

    // ==================== 内部：冻结/解冻 ====================

    /** 增量模式 → CSR 冻结 */
    private void flattenToCSR() {
        int n = nextNodeId;
        int[] offsets = new int[n + 1];
        int totalSlots = 0;
        for (int i = 0; i < n; i++) {
            offsets[i] = totalSlots;
            byte[] counts = connCounts.get(i);
            int lc = counts.length > 0 ? counts.length - 1 : 0;
            totalSlots += (lc == 0 ? M0 : M0 + lc * M);
        }
        offsets[n] = totalSlots;

        byte[] lcArr = new byte[n];
        int[] ids = new int[totalSlots];
        Arrays.fill(ids, -1);

        for (int nodeId = 0; nodeId < n; nodeId++) {
            int offset = offsets[nodeId];
            byte[] counts = connCounts.get(nodeId);
            int[][] neighbors = connNeighbors.get(nodeId);
            int lc = counts.length > 0 ? counts.length - 1 : 0;
            lcArr[nodeId] = (byte) lc;

            // Layer 0
            int count0 = counts.length > 0 ? counts[0] & 0xFF : 0;
            if (neighbors.length > 0) {
                System.arraycopy(neighbors[0], 0, ids, offset, Math.min(count0, M0));
            }
            // Higher layers
            for (int level = 1; level <= lc; level++) {
                int levelOffset = offset + M0 + (level - 1) * M;
                int count = counts[level] & 0xFF;
                if (level < neighbors.length) {
                    System.arraycopy(neighbors[level], 0, ids, levelOffset, Math.min(count, M));
                }
            }
        }

        csrLevelCounts = lcArr;
        csrNeighborOffsets = offsets;
        csrNeighborIds = ids;
        connCounts = null;
        connNeighbors = null;
        frozen = true;
    }

    /** 冻结 → 增量模式（用于 add/remove） */
    private void thaw() {
        // BUG1 修复：idMap 可能是 unmodifiable，需要转为可变 HashMap
        if (!(idMap instanceof HashMap)) {
            idMap = new HashMap<>(idMap);
        }
        int n = nextNodeId;
        connCounts = new ArrayList<>(n);
        connNeighbors = new ArrayList<>(n);

        for (int nodeId = 0; nodeId < n; nodeId++) {
            byte lc = n > 0 ? csrLevelCounts[nodeId] : 0;
            int levels = (lc & 0xFF) + 1;
            byte[] counts = new byte[levels];
            int[][] neighbors = new int[levels][];

            int offset = csrNeighborOffsets[nodeId];
            // Layer 0
            neighbors[0] = new int[M0];
            int count0 = 0;
            for (int i = 0; i < M0; i++) {
                int nid = csrNeighborIds[offset + i];
                if (nid >= 0) { neighbors[0][count0++] = nid; }
            }
            counts[0] = (byte) count0;

            // Higher layers
            for (int level = 1; level < levels; level++) {
                neighbors[level] = new int[M];
                int levelOffset = offset + M0 + (level - 1) * M;
                int count = 0;
                for (int i = 0; i < M; i++) {
                    int nid = csrNeighborIds[levelOffset + i];
                    if (nid >= 0) { neighbors[level][count++] = nid; }
                }
                counts[level] = (byte) count;
            }

            connCounts.add(counts);
            connNeighbors.add(neighbors);
        }

        csrLevelCounts = null;
        csrNeighborOffsets = null;
        csrNeighborIds = null;
        frozen = false;
    }

    /** 获取所有有效（未删除）节点的向量 */
    float[][] getAllVectors() {
        List<float[]> list = new ArrayList<>();
        for (int i = 0; i < nextNodeId; i++) {
            if (!deleted[i]) list.add(Arrays.copyOfRange(vectors, i * dim, (i + 1) * dim));
        }
        return list.toArray(new float[0][]);
    }

    /** 获取所有有效（未删除）节点的 ID */
    String[] getAllIds() {
        List<String> list = new ArrayList<>();
        for (int i = 0; i < nextNodeId; i++) {
            if (!deleted[i] && idTable[i] != null) list.add(idTable[i]);
        }
        return list.toArray(new String[0]);
    }

    // ==================== 内部：距离计算（SIMD 加速） ====================

    private float distToNode(float[] query, int nodeId) {
        return HnswDistanceUtil.distToFlat(query, vectors, nodeId, dim);
    }

    private float distanceById(int a, int b) {
        return HnswDistanceUtil.distById(vectors, normSq, a, b, dim);
    }

    private float[] getNodeVector(int nodeId) {
        return Arrays.copyOfRange(vectors, nodeId * dim, (nodeId + 1) * dim);
    }

    private double externalDistance(float squaredDist) {
        if (normalize) return squaredDist * 0.5;
        if (metricType == MetricType.SQUARED_EUCLIDEAN) return squaredDist;
        return Math.sqrt(squaredDist);
    }

    // ==================== 内部：辅助 ====================

    private int randomLevel() {
        double r = ThreadLocalRandom.current().nextDouble();
        if (r <= 0.0) r = Double.MIN_VALUE; // guard: -log(0)=Infinity → int overflow
        int level = (int) Math.floor(-Math.log(r) / Math.log(M));
        // cap at 32: probability of level>32 is < M^{-32} ≈ 0 for any M≥2,
        // and CSR byte storage + array allocation cannot handle unbounded levels
        return Math.min(Math.max(0, level), 32);
    }

    private float[] normalize(float[] v) {
        return HnswDistanceUtil.normalize(v, dim);
    }

    private int[] acquireVisited() {
        int[] v = visitedTL.get();
        int cap = frozen ? nextNodeId : capacity;
        if (v.length < cap) {
            v = new int[Math.max(cap, v.length * 2)];
            visitedTL.set(v);
            visitedStampTL.set(new int[]{0});
        }
        int[] s = visitedStampTL.get();
        s[0]++;
        if (s[0] == Integer.MAX_VALUE) {
            Arrays.fill(v, 0);
            s[0] = 1;
        }
        return v;
    }

    private int currentStamp() { return visitedStampTL.get()[0]; }

    static final class Candidate {
        final int nodeId;
        final float dist;
        Candidate(int nodeId, float dist) { this.nodeId = nodeId; this.dist = dist; }
    }
}