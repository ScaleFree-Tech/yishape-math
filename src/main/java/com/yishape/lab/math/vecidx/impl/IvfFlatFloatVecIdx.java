package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.ml.clu.KMeansPlusPlus;
import com.yishape.lab.math.vecidx.*;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.locks.StampedLock;
import java.util.function.Predicate;

/**
 * IVF（Inverted File Index）单精度向量索引。
 *
 * <p>核心思想：用 KMeans++ 将向量空间划分为 K 个 Voronoi 单元，
 * 每个单元维护一个倒排列表。搜索时先找 query 最近的 nprobe 个中心，
 * 再扫描对应桶中的向量取 top-k。</p>
 *
 * <p>适用场景：N ≥ 100万的大规模数据集，内存占用比 HNSW 低，
 * 搜索速度比暴力扫描快 nprobe/K 倍。</p>
 *
 * <p>线程安全：StampedLock 实现多读单写。</p>
 */
public class IvfFlatFloatVecIdx implements IMutableFloatVecIdx {

    private static final long serialVersionUID = 1L;

    // ==================== 配置 ====================
    private final int dimensions;
    private final int K;           // 聚类数
    private int nprobe;            // 搜索时探测的聚类数
    private final IDisMetric<Float> metric;
    private final boolean normalize;
    private final MetricType metricType;

    // ==================== 聚类中心 ====================
    private float[][] centroids;   // [K][dim]

    // ==================== 倒排列表 ====================
    // invertedLists[k] = 该聚类中的所有向量
    private final List<List<Entry>> invertedLists;

    // ==================== ID 映射 ====================
    private final Map<String, Integer> idToCluster;  // id -> clusterId
    private int totalSize;

    // ==================== 并发 ====================
    private final StampedLock lock = new StampedLock();

    // ==================== 内部条目 ====================
    static final class Entry {
        final String id;
        final float[] vector;
        Entry(String id, float[] vector) { this.id = id; this.vector = vector; }
    }

    // ==================== 构造 ====================

    /**
     * 从数据构建 IVF 索引。
     *
     * @param data      向量数据
     * @param ids       标识
     * @param K         聚类数
     * @param nprobe    搜索时探测的聚类数
     * @param metric    距离度量
     */
    public IvfFlatFloatVecIdx(float[][] data, String[] ids,
                               int K, int nprobe, IDisMetric<Float> metric) {
        Objects.requireNonNull(data, "data");
        Objects.requireNonNull(ids, "ids");
        if (data.length != ids.length) throw new IllegalArgumentException("data length must equal ids length");

        MetricType mt = metric.type();
        if (mt != MetricType.EUCLIDEAN && mt != MetricType.SQUARED_EUCLIDEAN && mt != MetricType.COSINE) {
            throw new IllegalArgumentException(
                    "IVF only supports euclidean, squared_euclidean, cosine metrics; got: " + metric.name());
        }

        this.dimensions = data.length > 0 ? data[0].length : 0;
        this.K = data.length == 0 ? 1 : Math.max(1, Math.min(K, ids.length));
        this.nprobe = Math.max(1, Math.min(nprobe, this.K));
        this.metric = Objects.requireNonNull(metric, "metric");
        this.metricType = mt;
        this.normalize = mt == MetricType.COSINE;

        // 1. 训练聚类中心
        this.centroids = data.length == 0 ? new float[0][0] : trainCentroids(data, this.K);

        // BUG2 修复：cosine 模式下归一化质心
        if (normalize) {
            for (int i = 0; i < this.K; i++) centroids[i] = normalize(centroids[i]);
        }

        // 2. 构建倒排列表
        this.invertedLists = new ArrayList<>(this.K);
        for (int i = 0; i < this.K; i++) invertedLists.add(new ArrayList<>());
        this.idToCluster = new HashMap<>(Math.max(1, ids.length));

        for (int i = 0; i < ids.length; i++) {
            float[] vec = normalize ? normalize(data[i]) : data[i].clone();
            int cluster = findNearestCentroid(vec);
            invertedLists.get(cluster).add(new Entry(ids[i], vec));
            idToCluster.put(ids[i], cluster);
        }
        this.totalSize = ids.length;
    }

    /** 内部构造器（供 loadFromDisk 使用） */
    private IvfFlatFloatVecIdx(int dimensions, int K, int nprobe,
                                IDisMetric<Float> metric, float[][] centroids) {
        this.dimensions = dimensions;
        this.K = K;
        this.nprobe = nprobe;
        this.metric = metric;
        this.metricType = metric.type();
        this.normalize = metricType == MetricType.COSINE;
        this.centroids = centroids;
        this.invertedLists = new ArrayList<>(K);
        for (int i = 0; i < K; i++) invertedLists.add(new ArrayList<>());
        this.idToCluster = new HashMap<>();
        this.totalSize = 0;
    }

    // ==================== IVecIdx ====================

    @Override
    public int dimensions() { return dimensions; }

    @Override
    public int size() { return totalSize; }

    @Override
    public IDisMetric<Float> metric() { return metric; }

    @Override
    public boolean isApproximate() { return true; }

    @Override
    public List<SearchHit> search(float[] query, int k, Collection<String> excludeIds, Predicate<String> filter) {
        if (k <= 0) return List.of();

        long stamp = lock.readLock();
        try {
            if (totalSize == 0) return List.of();

            float[] q = normalize ? normalize(query) : query.clone();
            Set<String> ex = excludeIds instanceof Set<String> s ? s
                    : new HashSet<>(excludeIds != null ? excludeIds : List.of());

            // 1. 找最近的 nprobe 个聚类中心
            int[] nearestClusters = findNearestCentroids(q, nprobe);

            // 2. 扫描这些聚类的倒排列表
            PriorityQueue<SearchHit> topK = new PriorityQueue<>(k + 1,
                    (a, b) -> Double.compare(b.distance(), a.distance()));

            for (int clusterId : nearestClusters) {
                List<Entry> list = invertedLists.get(clusterId);
                for (Entry entry : list) {
                    if (ex.contains(entry.id) || (filter != null && !filter.test(entry.id))) continue;
                    float dist = squaredDistance(q, entry.vector);
                    double extDist = externalDistance(dist);
                    topK.offer(new SearchHit(entry.id, extDist));
                    if (topK.size() > k) topK.poll();
                }
            }

            List<SearchHit> result = new ArrayList<>(topK);
            result.sort(Comparator.comparingDouble(SearchHit::distance));
            return result;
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
        long stamp = lock.readLock();
        try {
            Integer cluster = idToCluster.get(id);
            if (cluster == null) return null;
            for (Entry e : invertedLists.get(cluster)) {
                if (e.id.equals(id)) return IVector.of(e.vector.clone());
            }
            return null;
        } finally {
            lock.unlockRead(stamp);
        }
    }

    // ==================== IMutableVecIdx ====================

    @Override
    public boolean isConcurrent() { return true; }

    @Override
    public void add(String id, IVector<Float> vector) {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(vector, "vector");
        if (vector.length() != dimensions) throw new IllegalArgumentException("dimension must be " + dimensions);

        long stamp = lock.writeLock();
        try {
            if (idToCluster.containsKey(id)) throw new IllegalArgumentException("duplicate ID: " + id);
            float[] vec = normalize ? normalize(vector.toFloatArray()) : vector.toFloatArray();
            int cluster = findNearestCentroid(vec);
            invertedLists.get(cluster).add(new Entry(id, vec));
            idToCluster.put(id, cluster);
            totalSize++;
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean remove(String id) {
        long stamp = lock.writeLock();
        try {
            Integer cluster = idToCluster.remove(id);
            if (cluster == null) return false;
            List<Entry> list = invertedLists.get(cluster);
            for (int i = 0; i < list.size(); i++) {
                if (list.get(i).id.equals(id)) {
                    list.remove(i);
                    totalSize--;
                    return true;
                }
            }
            return false;
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    @Override
    public boolean contains(String id) {
        long stamp = lock.readLock();
        try { return idToCluster.containsKey(id); }
        finally { lock.unlockRead(stamp); }
    }

    @Override
    public void clear() {
        long stamp = lock.writeLock();
        try {
            for (List<Entry> list : invertedLists) list.clear();
            idToCluster.clear();
            totalSize = 0;
        } finally {
            lock.unlockWrite(stamp);
        }
    }

    // ==================== IPersistentVecIdx ====================

    @Override
    public void save(Path directory) throws IOException {
        long stamp = lock.readLock();
        try {
            Files.createDirectories(directory);

            // 1. meta
            ByteBuffer meta = ByteBuffer.allocate(64);
            meta.order(ByteOrder.LITTLE_ENDIAN);
            meta.putInt(dimensions);
            meta.putInt(K);
            meta.putInt(nprobe);
            meta.putInt(totalSize);
            meta.put(HnswBinaryFormat.metricToByte(metricType));
            meta.put(normalize ? (byte) 1 : (byte) 0);
            meta.put(new byte[64 - meta.position()]);
            Files.write(directory.resolve("index.ivf.meta"), meta.array());

            // 2. centroids
            ByteBuffer cbuf = ByteBuffer.allocate(K * dimensions * 4);
            cbuf.order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < K; i++) {
                for (int j = 0; j < dimensions; j++) cbuf.putFloat(centroids[i][j]);
            }
            Files.write(directory.resolve("index.ivf.centroids"), cbuf.array());

            // 3. inverted lists (紧凑格式)
            int totalEntries = totalSize;
            int codesSize = totalEntries * dimensions * 4; // vectors
            int idsSize = 0;
            List<byte[]> allIdBytes = new ArrayList<>(totalEntries);
            for (List<Entry> list : invertedLists) {
                for (Entry e : list) {
                    byte[] b = e.id.getBytes(StandardCharsets.UTF_8);
                    allIdBytes.add(b);
                    idsSize += 4 + b.length; // int length + bytes
                }
            }
            // header: K ints (每桶大小)
            int headerSize = K * 4;
            ByteBuffer dbuf = ByteBuffer.allocate(headerSize + codesSize + idsSize);
            dbuf.order(ByteOrder.LITTLE_ENDIAN);

            // 每桶大小
            for (List<Entry> list : invertedLists) dbuf.putInt(list.size());

            // 向量数据
            for (List<Entry> list : invertedLists) {
                for (Entry e : list) {
                    for (int j = 0; j < dimensions; j++) dbuf.putFloat(e.vector[j]);
                }
            }

            // ID 数据
            int idIdx = 0;
            for (List<Entry> list : invertedLists) {
                for (Entry e : list) {
                    byte[] b = allIdBytes.get(idIdx++);
                    dbuf.putInt(b.length);
                    dbuf.put(b);
                }
            }

            Files.write(directory.resolve("index.ivf.data"), dbuf.array());
        } finally {
            lock.unlockRead(stamp);
        }
    }

    /**
     * 从磁盘加载 IVF 索引。
     */
    public static IvfFlatFloatVecIdx loadFromDisk(Path directory, IDisMetric<Float> metric) throws IOException {
        // 1. meta
        byte[] metaBytes = Files.readAllBytes(directory.resolve("index.ivf.meta"));
        ByteBuffer meta = ByteBuffer.wrap(metaBytes).order(ByteOrder.LITTLE_ENDIAN);
        int dim = meta.getInt();
        int K = meta.getInt();
        int nprobe = meta.getInt();
        int total = meta.getInt();
        byte mtByte = meta.get();
        boolean norm = meta.get() != 0;

        // 2. centroids
        byte[] cBytes = Files.readAllBytes(directory.resolve("index.ivf.centroids"));
        ByteBuffer cbuf = ByteBuffer.wrap(cBytes).order(ByteOrder.LITTLE_ENDIAN);
        float[][] cents = new float[K][dim];
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < dim; j++) cents[i][j] = cbuf.getFloat();
        }

        // 3. 构造索引
        IvfFlatFloatVecIdx idx = new IvfFlatFloatVecIdx(dim, K, nprobe, metric, cents);

        // 4. 读倒排列表
        byte[] dBytes = Files.readAllBytes(directory.resolve("index.ivf.data"));
        ByteBuffer dbuf = ByteBuffer.wrap(dBytes).order(ByteOrder.LITTLE_ENDIAN);

        int[] bucketSizes = new int[K];
        for (int i = 0; i < K; i++) bucketSizes[i] = dbuf.getInt();

        // 读向量
        float[][] allVectors = new float[total][];
        int globalIdx = 0;
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < bucketSizes[i]; j++) {
                float[] vec = new float[dim];
                for (int d = 0; d < dim; d++) vec[d] = dbuf.getFloat();
                allVectors[globalIdx++] = vec;
            }
        }

        // 读 ID
        globalIdx = 0;
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < bucketSizes[i]; j++) {
                int len = dbuf.getInt();
                byte[] strBytes = new byte[len];
                dbuf.get(strBytes);
                String id = new String(strBytes, StandardCharsets.UTF_8);
                idx.invertedLists.get(i).add(new Entry(id, allVectors[globalIdx]));
                idx.idToCluster.put(id, i);
                globalIdx++;
            }
        }
        idx.totalSize = total;

        return idx;
    }

    // ==================== nprobe 设置 ====================

    public void setNprobe(int nprobe) {
        if (nprobe <= 0 || nprobe > K) throw new IllegalArgumentException("nprobe must be in [1, K]");
        this.nprobe = nprobe;
    }

    public int getNprobe() { return nprobe; }

    // ==================== 距离计算 ====================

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

    private int findNearestCentroid(float[] vec) {
        int best = 0;
        float bestDist = squaredDistance(vec, centroids[0]);
        for (int i = 1; i < K; i++) {
            float d = squaredDistance(vec, centroids[i]);
            if (d < bestDist) { bestDist = d; best = i; }
        }
        return best;
    }

    private int[] findNearestCentroids(float[] vec, int n) {
        // 用最大堆找最近的 n 个中心
        float[] dists = new float[K];
        for (int i = 0; i < K; i++) dists[i] = squaredDistance(vec, centroids[i]);

        // 部分排序找前 n 个
        int[] indices = new int[K];
        for (int i = 0; i < K; i++) indices[i] = i;

        // 简单选择排序找前 n 个最小值
        int resultSize = Math.min(n, K);
        for (int i = 0; i < resultSize; i++) {
            int minIdx = i;
            for (int j = i + 1; j < K; j++) {
                if (dists[indices[j]] < dists[indices[minIdx]]) minIdx = j;
            }
            int tmp = indices[i];
            indices[i] = indices[minIdx];
            indices[minIdx] = tmp;
        }

        return Arrays.copyOf(indices, resultSize);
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

    // ==================== KMeans 训练 ====================

    private static float[][] trainCentroids(float[][] data, int K) {
        int n = data.length;
        if (n == 0) return new float[0][0];
        int dim = data[0].length;

        // KMeans++ 初始化
        float[][] centroids = new float[K][dim];
        Random rand = new Random(42);

        // 第一个中心随机选
        int first = rand.nextInt(n);
        System.arraycopy(data[first], 0, centroids[0], 0, dim);

        // 后续中心按距离概率选择
        double[] minDists = new double[n];
        Arrays.fill(minDists, Double.MAX_VALUE);

        for (int c = 1; c < K; c++) {
            double totalDist = 0;
            for (int i = 0; i < n; i++) {
                float d = squaredDistanceF(data[i], centroids[c - 1]);
                if (d < minDists[i]) minDists[i] = d;
                totalDist += minDists[i];
            }
            if (totalDist < 1e-12) {
                // 所有点都重合，随机选
                System.arraycopy(data[rand.nextInt(n)], 0, centroids[c], 0, dim);
                continue;
            }
            double target = rand.nextDouble() * totalDist;
            double cumulative = 0;
            boolean picked = false;
            for (int i = 0; i < n; i++) {
                cumulative += minDists[i];
                if (cumulative >= target) {
                    System.arraycopy(data[i], 0, centroids[c], 0, dim);
                    picked = true;
                    break;
                }
            }
            if (!picked) System.arraycopy(data[n - 1], 0, centroids[c], 0, dim);
        }

        // Lloyd 迭代
        int[] assignments = new int[n];
        for (int iter = 0; iter < 25; iter++) {
            boolean changed = false;
            for (int i = 0; i < n; i++) {
                int best = 0;
                float bestDist = squaredDistanceF(data[i], centroids[0]);
                for (int c = 1; c < K; c++) {
                    float d = squaredDistanceF(data[i], centroids[c]);
                    if (d < bestDist) { bestDist = d; best = c; }
                }
                if (assignments[i] != best) { assignments[i] = best; changed = true; }
            }
            if (!changed) break;

            float[][] newCentroids = new float[K][dim];
            int[] counts = new int[K];
            for (int i = 0; i < n; i++) {
                int c = assignments[i];
                for (int d = 0; d < dim; d++) newCentroids[c][d] += data[i][d];
                counts[c]++;
            }
            for (int c = 0; c < K; c++) {
                if (counts[c] > 0) {
                    for (int d = 0; d < dim; d++) newCentroids[c][d] /= counts[c];
                } else {
                    System.arraycopy(data[rand.nextInt(n)], 0, newCentroids[c], 0, dim);
                }
            }
            centroids = newCentroids;
        }

        return centroids;
    }

    private static float squaredDistanceF(float[] a, float[] b) {
        float sum = 0;
        for (int i = 0; i < a.length; i++) { float d = a[i] - b[i]; sum += d * d; }
        return sum;
    }
}