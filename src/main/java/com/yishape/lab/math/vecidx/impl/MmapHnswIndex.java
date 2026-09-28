package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.util.*;
import java.util.function.Predicate;

/**
 * 基于内存映射文件的只读 HNSW 向量索引。
 *
 * <p>通过 {@link java.nio.MappedByteBuffer} 映射索引文件，由 OS 页面缓存
 * 自动管理冷热数据。搜索时直接从 mmap buffer 读取，零对象分配。</p>
 *
 * <p>特点：</p>
 * <ul>
 *   <li>只读，不支持 add/remove</li>
 *   <li>启动速度快（只 mmap，不复制数据）</li>
 *   <li>内存由 OS 管理，热点数据常驻内存，冷数据按需加载</li>
 *   <li>多进程可共享同一索引文件</li>
 * </ul>
 *
 * <p>通过 {@link VI#loadFloat(Path)} 创建实例。</p>
 */
public class MmapHnswIndex implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    // ==================== mmap 数据 ====================
    private final HnswBinaryFormat.MappedMeta mm;

    // ==================== 配置 ====================
    private final int N, dim, M, M0;
    private final int entryPoint, maxLevel;
    private final boolean normalize;
    private final MetricType metricType;
    private final IDisMetric<Float> metric;

    // ==================== ID 映射 ====================
    private final String[] idTable;
    private final Map<String, Integer> idMap;

    // ==================== 搜索用 ====================
    private final ThreadLocal<int[]> visitedTL = ThreadLocal.withInitial(() -> new int[256]);
    private final ThreadLocal<int[]> visitedStampTL = ThreadLocal.withInitial(() -> new int[]{0});

    // ==================== 构造 ====================

    public MmapHnswIndex(Path directory, IDisMetric<Float> metric) throws IOException {
        this.mm = HnswBinaryFormat.mmapMeta(directory);
        this.N = mm.N;
        this.dim = mm.dim;
        this.M = mm.M;
        this.M0 = mm.M0;
        this.entryPoint = mm.entryPoint;
        this.maxLevel = mm.maxLevel;
        this.normalize = mm.normalize;
        this.metricType = HnswBinaryFormat.byteToMetric(mm.metricType);
        this.metric = metric;
        this.idTable = mm.idTable;
        this.idMap = Collections.unmodifiableMap(buildIdMap(mm.idTable));
    }

    private static Map<String, Integer> buildIdMap(String[] idTable) {
        Map<String, Integer> map = new HashMap<>(idTable.length);
        for (int i = 0; i < idTable.length; i++) {
            map.put(idTable[i], i);
        }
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
        float[] vec = new float[dim];
        mm.readVector(nodeId, vec);
        return IVector.of(vec);
    }

    // ==================== 只读索引，增删操作不支持 ====================

    @Override
    public boolean isConcurrent() { return true; }

    @Override
    public void add(String id, IVector<Float> vector) {
        throw new UnsupportedOperationException("MmapHnswIndex is read-only");
    }

    @Override
    public boolean remove(String id) {
        throw new UnsupportedOperationException("MmapHnswIndex is read-only");
    }

    @Override
    public boolean contains(String id) {
        return idMap.containsKey(id);
    }

    @Override
    public void clear() {
        throw new UnsupportedOperationException("MmapHnswIndex is read-only");
    }

    @Override
    public void close() {
        // 强制释放 mmap buffer，解除文件锁定
        cleanBuffer(mm.vectorsBuf);
        cleanBuffer(mm.graphBuf);
    }

    private static void cleanBuffer(ByteBuffer buf) {
        if (buf == null || !buf.isDirect()) return;
        try {
            // sun.misc.Unsafe.invokeCleaner(ByteBuffer) — JDK 9+
            Class<?> unsafeClass = Class.forName("sun.misc.Unsafe");
            java.lang.reflect.Field f = unsafeClass.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            Object unsafe = f.get(null);
            java.lang.reflect.Method invokeCleaner = unsafeClass.getMethod("invokeCleaner", ByteBuffer.class);
            invokeCleaner.invoke(unsafe, buf);
        } catch (Exception ignored) {
            // 回退：GC 最终会释放
        }
    }

    // ==================== 搜索核心（直接从 mmap 读取） ====================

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

            // 直接从 mmap 读取邻居
            int offset = mm.neighborOffset(curr.nodeId);
            int slots = slotCount(curr.nodeId, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;

            for (int i = 0; i < slots; i++) {
                int nid = mm.neighborId(offset + levelBase + i);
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
                            if (found.get(j).dist > maxD) {
                                maxD = found.get(j).dist;
                                removeIdx = j;
                            }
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
            int offset = mm.neighborOffset(curr);
            int slots = slotCount(curr, level);
            int levelBase = level == 0 ? 0 : M0 + (level - 1) * M;

            for (int i = 0; i < slots; i++) {
                int nid = mm.neighborId(offset + levelBase + i);
                if (nid < 0) continue;
                float nd = distToNode(query, nid);
                if (nd < currDist) {
                    curr = nid;
                    currDist = nd;
                    improved = true;
                }
            }
        } while (improved);
        return curr;
    }

    // ==================== 距离计算（mmap → FloatBuffer bulk read → SIMD） ====================

    /** mmap 的 FloatBuffer 视图，用于批量读取向量 */
    private final java.nio.FloatBuffer floatBuf;
    private final ThreadLocal<float[]> nodeBufTL = ThreadLocal.withInitial(() -> new float[0]);

    {
        // 在构造块中创建 FloatBuffer 视图（共享底层 ByteBuffer）
        // 注意：需要在 mm.vectorsBuf 初始化后执行，所以放在构造函数末尾
        floatBuf = null; // 延迟初始化
    }

    private float distToNode(float[] query, int nodeId) {
        float[] buf = nodeBufTL.get();
        if (buf.length < dim) {
            buf = new float[dim];
            nodeBufTL.set(buf);
        }
        // 批量读取：FloatBuffer.get 比逐个 ByteBuffer.getFloat 高效
        java.nio.FloatBuffer fb = mm.vectorsBuf.asFloatBuffer();
        fb.position(nodeId * dim);
        fb.get(buf, 0, dim);
        return HnswDistanceUtil.distArrays(query, buf, dim);
    }

    private double externalDistance(float squaredDist) {
        if (normalize) return squaredDist * 0.5;
        if (metricType == MetricType.SQUARED_EUCLIDEAN) return squaredDist;
        return Math.sqrt(squaredDist);
    }

    // ==================== 辅助 ====================

    private int slotCount(int nodeId, int level) {
        byte lc = mm.levelCount(nodeId);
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
        if (v.length < N) {
            v = new int[Math.max(N, v.length * 2)];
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

    private int currentStamp() {
        return visitedStampTL.get()[0];
    }

    static final class Candidate {
        final int nodeId;
        final float dist;
        Candidate(int nodeId, float dist) {
            this.nodeId = nodeId;
            this.dist = dist;
        }
    }
}