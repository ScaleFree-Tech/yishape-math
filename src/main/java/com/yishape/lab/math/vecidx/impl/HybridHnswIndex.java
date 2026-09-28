package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Predicate;

/**
 * 混合模式 HNSW 向量索引：图结构在堆内存 + 向量文件 mmap + LRU 热点缓存。
 *
 * <p>设计理念：</p>
 * <ul>
 *   <li><b>图结构（CSR 邻接表）</b>加载到堆内存 — 图遍历是随机访问，延迟敏感</li>
 *   <li><b>向量文件</b>mmap 映射 — 向量是大头（占 90%+ 内存），由 OS 页面缓存管理</li>
 *   <li><b>LRU 缓存</b>热点向量 — 高频访问的节点向量常驻内存，避免 mmap page fault</li>
 * </ul>
 *
 * <p>典型场景：百万级向量 × 高维度（768+），纯内存 ~3.2GB，混合模式 ~300MB 堆 + mmap。</p>
 *
 * <p>通过 {@link VI#loadHybrid(Path)} 创建实例。</p>
 */
public class HybridHnswIndex implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    // ==================== 图结构（堆内存） ====================
    private final byte[] levelCounts;
    private final int[] neighborOffsets;
    private final int[] neighborIds;

    // ==================== 向量（mmap） ====================
    private final ByteBuffer vectorsBuf;  // mmap vectors 文件

    // ==================== LRU 向量缓存 ====================
    private final LruVectorCache vectorCache;

    // ==================== ID 映射 ====================
    private final String[] idTable;
    private final Map<String, Integer> idMap;

    // ==================== 配置 ====================
    private final int N, dim, M, M0;
    private final int entryPoint, maxLevel;
    private final boolean normalize;
    private final MetricType metricType;
    private final IDisMetric<Float> metric;

    // ==================== 搜索用 ====================
    private final ThreadLocal<int[]> visitedTL = ThreadLocal.withInitial(() -> new int[256]);
    private final ThreadLocal<int[]> visitedStampTL = ThreadLocal.withInitial(() -> new int[]{0});

    // ==================== 构造 ====================

    /**
     * @param directory   索引文件目录
     * @param metric      距离度量
     * @param cacheSize   LRU 缓存容量（节点数），0 = 不缓存
     */
    public HybridHnswIndex(Path directory, IDisMetric<Float> metric, int cacheSize) throws IOException {
        HnswBinaryFormat.MetaData meta = HnswBinaryFormat.readMeta(directory);
        HnswBinaryFormat.GraphData graph = HnswBinaryFormat.readGraph(directory);

        this.N = meta.N;
        this.dim = meta.dim;
        this.M = meta.M;
        this.M0 = meta.M0;
        this.entryPoint = meta.entryPoint;
        this.maxLevel = meta.maxLevel;
        this.normalize = meta.normalize;
        this.metricType = HnswBinaryFormat.byteToMetric(meta.metricType);
        this.metric = metric;
        this.idTable = meta.idTable;
        this.idMap = buildIdMap(meta.idTable);

        // 图结构加载到堆内存
        this.levelCounts = graph.levelCounts;
        this.neighborOffsets = graph.neighborOffsets;
        this.neighborIds = graph.neighborIds;

        // 向量 mmap
        Path vecFile = java.nio.file.Files.exists(directory.resolve("index.vec.vectors"))
                ? directory.resolve("index.vec.vectors") : directory.resolve("index.hnsw.vectors");
        java.io.RandomAccessFile raf = new java.io.RandomAccessFile(vecFile.toFile(), "r");
        try {
            this.vectorsBuf = raf.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, raf.length());
            this.vectorsBuf.order(ByteOrder.LITTLE_ENDIAN);
        } finally {
            raf.close();
        }

        // LRU 缓存
        this.vectorCache = new LruVectorCache(Math.max(0, cacheSize), dim);
    }

    /**
     * 使用默认缓存大小（min(N, 10000)）。
     */
    public HybridHnswIndex(Path directory, IDisMetric<Float> metric) throws IOException {
        this(directory, metric, 10000);
    }

    private static Map<String, Integer> buildIdMap(String[] idTable) {
        Map<String, Integer> map = new HashMap<>(idTable.length);
        for (int i = 0; i < idTable.length; i++) map.put(idTable[i], i);
        return map;
    }

    // ==================== IVecIdx ====================

    @Override
    public int dimensions() { return dim; }

    @Override
    public int size() { return N; }

    @Override
    public IDisMetric<Float> metric() { return metric; }

    @Override
    public boolean isApproximate() { return true; }

    @Override
    public List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        if (k <= 0 || N == 0) return List.of();

        float[] q = normalize ? normalize(query) : query.clone();
        Set<String> ex = excludeIds instanceof Set<String> s ? s
                : new HashSet<>(excludeIds != null ? excludeIds : List.of());

        // 1. 贪心搜索从顶层到 layer 1
        int curr = entryPoint;
        for (int level = maxLevel; level > 0; level--) {
            curr = greedySearch(q, curr, level);
        }

        // 2. Beam search on layer 0
        int fetch = Math.max(k + ex.size() + 16, 200);
        fetch = Math.min(fetch, N);
        List<Candidate> candidates = searchLayer(q, curr, fetch, 0);

        // 3. 过滤 + 输出
        List<SearchHit> buf = new ArrayList<>(Math.min(k, candidates.size()));
        for (Candidate c : candidates) {
            if (buf.size() >= k) break;
            String id = idTable[c.nodeId];
            if (ex.contains(id) || (filter != null && !filter.test(id))) continue;
            buf.add(new SearchHit(id, externalDistance(c.dist)));
        }
        return buf;
    }

    @Override
    public List<SearchHit> search(IVector<Float> query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        Objects.requireNonNull(query);
        if (query.length() != dim) throw new IllegalArgumentException("query dimension must be " + dim);
        return search(query.toFloatArray(), k, excludeIds, filter);
    }

    @Override
    public IVector<Float> getVector(String id) {
        Integer nodeId = idMap.get(id);
        if (nodeId == null) return null;
        float[] vec = readVector(nodeId);
        return IVector.of(vec);
    }

    // ==================== 只读索引，增删操作不支持 ====================

    @Override
    public boolean isConcurrent() { return true; }

    @Override
    public void add(String id, IVector<Float> vector) {
        throw new UnsupportedOperationException("HybridHnswIndex is read-only");
    }

    @Override
    public boolean remove(String id) {
        throw new UnsupportedOperationException("HybridHnswIndex is read-only");
    }

    @Override
    public boolean contains(String id) {
        return idMap.containsKey(id);
    }

    @Override
    public void clear() {
        throw new UnsupportedOperationException("HybridHnswIndex is read-only");
    }

    @Override
    public void close() {
        cleanBuffer(vectorsBuf);
    }

    // ==================== 搜索核心 ====================

    private List<Candidate> searchLayer(float[] query, int entryId, int ef, int level) {
        float d0 = distToNode(query, entryId);
        List<Candidate> candidates = new ArrayList<>(ef);
        List<Candidate> found = new ArrayList<>(ef);
        candidates.add(new Candidate(entryId, d0));
        found.add(new Candidate(entryId, d0));

        int[] visited = acquireVisited();
        visited[entryId] = currentStamp();

        while (!candidates.isEmpty()) {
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

            // 遍历邻居（从堆内存读取）
            int offset = neighborOffsets[curr.nodeId];
            int slots = slotCount(curr.nodeId, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;

            for (int i = 0; i < slots; i++) {
                int nid = neighborIds[offset + levelBase + i];
                if (nid < 0) continue;
                if (visited[nid] == currentStamp()) continue;
                visited[nid] = currentStamp();

                float nd = distToNode(query, nid);
                // 每次邻居迭代刷新 farthestDist
                farthestDist = found.get(0).dist;
                for (int j = 1; j < found.size(); j++) {
                    if (found.get(j).dist > farthestDist) farthestDist = found.get(j).dist;
                }
                if (found.size() < ef || nd < farthestDist) {
                    candidates.add(new Candidate(nid, nd));
                    found.add(new Candidate(nid, nd));
                    if (found.size() > ef) {
                        int removeIdx = 0;
                        float maxD = found.get(0).dist;
                        for (int j = 1; j < found.size(); j++) {
                            if (found.get(j).dist > maxD) { maxD = found.get(j).dist; removeIdx = j; }
                        }
                        found.remove(removeIdx);
                    }
                }
            }
        }

        found.sort((a, b) -> Float.compare(a.dist, b.dist));
        return found;
    }

    private int greedySearch(float[] query, int entryId, int level) {
        int curr = entryId;
        float currDist = distToNode(query, curr);
        boolean improved;
        do {
            improved = false;
            int offset = neighborOffsets[curr];
            int slots = slotCount(curr, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;
            for (int i = 0; i < slots; i++) {
                int nid = neighborIds[offset + levelBase + i];
                if (nid < 0) continue;
                float nd = distToNode(query, nid);
                if (nd < currDist) { curr = nid; currDist = nd; improved = true; }
            }
        } while (improved);
        return curr;
    }

    // ==================== 距离计算（mmap + LRU 缓存 + SIMD） ====================

    private float distToNode(float[] query, int nodeId) {
        float[] vec = getCachedVector(nodeId);
        return HnswDistanceUtil.distArrays(query, vec, dim);
    }

    /** 从 LRU 缓存或 mmap 读取向量 */
    private float[] getCachedVector(int nodeId) {
        float[] cached = vectorCache.get(nodeId);
        if (cached != null) return cached;
        float[] vec = readVectorFromMmap(nodeId);
        vectorCache.put(nodeId, vec);
        return vec;
    }

    /** 从 mmap 读取向量到新数组 */
    private float[] readVectorFromMmap(int nodeId) {
        float[] vec = new float[dim];
        int base = nodeId * dim * 4;
        for (int j = 0; j < dim; j++) {
            vec[j] = vectorsBuf.getFloat(base + j * 4);
        }
        return vec;
    }

    /** 读取向量（用于 getVector，不经过缓存） */
    private float[] readVector(int nodeId) {
        return readVectorFromMmap(nodeId);
    }

    private double externalDistance(float squaredDist) {
        if (normalize) return squaredDist * 0.5;
        if (metricType == MetricType.SQUARED_EUCLIDEAN) return squaredDist;
        return Math.sqrt(squaredDist);
    }

    // ==================== 辅助 ====================

    private int slotCount(int nodeId, int level) {
        byte lc = levelCounts[nodeId];
        if (lc == 0) return level == 0 ? M0 : 0;
        if (level == 0) return M0;
        return level <= (lc & 0xFF) ? M : 0;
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

    private int[] acquireVisited() {
        int[] v = visitedTL.get();
        if (v.length < N) { v = new int[Math.max(N, v.length * 2)]; visitedTL.set(v); visitedStampTL.set(new int[]{0}); }
        int[] s = visitedStampTL.get();
        s[0]++;
        if (s[0] == Integer.MAX_VALUE) { Arrays.fill(v, 0); s[0] = 1; }
        return v;
    }

    private int currentStamp() { return visitedStampTL.get()[0]; }

    private static void cleanBuffer(ByteBuffer buf) {
        if (buf == null || !buf.isDirect()) return;
        try {
            Class<?> unsafeClass = Class.forName("sun.misc.Unsafe");
            java.lang.reflect.Field f = unsafeClass.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            Object unsafe = f.get(null);
            java.lang.reflect.Method invokeCleaner = unsafeClass.getMethod("invokeCleaner", ByteBuffer.class);
            invokeCleaner.invoke(unsafe, buf);
        } catch (Exception ignored) {}
    }

    static final class Candidate {
        final int nodeId;
        final float dist;
        Candidate(int nodeId, float dist) { this.nodeId = nodeId; this.dist = dist; }
    }

    // ==================== LRU 向量缓存 ====================

    /**
     * 线程安全的 LRU 向量缓存。
     * 使用 LinkedHashMap 按访问顺序排列，超出容量自动淘汰最久未访问的向量。
     */
    static final class LruVectorCache {
        private final int capacity;
        private final int dim;
        private final LinkedHashMap<Integer, float[]> map;

        LruVectorCache(int capacity, int dim) {
            this.capacity = capacity;
            this.dim = dim;
            // accessOrder=true 表示按访问顺序排列（LRU）
            this.map = capacity > 0
                    ? new LinkedHashMap<>(Math.min(capacity, 1024), 0.75f, true) {
                        @Override
                        protected boolean removeEldestEntry(Map.Entry<Integer, float[]> eldest) {
                            return size() > LruVectorCache.this.capacity;
                        }
                    }
                    : null;
        }

        float[] get(int nodeId) {
            if (map == null) return null;
            synchronized (map) { return map.get(nodeId); }
        }

        void put(int nodeId, float[] vec) {
            if (map == null) return;
            // 存储副本，避免外部修改
            float[] copy = new float[dim];
            System.arraycopy(vec, 0, copy, 0, dim);
            synchronized (map) { map.put(nodeId, copy); }
        }
    }
}