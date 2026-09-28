package com.yishape.lab.math.vecidx.impl;

import com.yishape.lab.math.vecidx.MetricType;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * 向量索引三文件二进制格式读写工具。
 *
 * <p>格式文件：</p>
 * <ul>
 *   <li>{@code index.vec.meta} — 元数据头 + ID 表</li>
 *   <li>{@code index.vec.vectors} — float[N * dim] 行主序连续向量</li>
 *   <li>{@code index.vec.graph} — CSR 平坦化邻接表（HNSW/IVF 图结构）</li>
 * </ul>
 *
 * <p>版本兼容策略：</p>
 * <ul>
 *   <li>version 1：原始 HNSW 格式（40 字节 header）</li>
 *   <li>version 2：扩展格式（48 字节 header，新增 indexType + flags）</li>
 *   <li>读取时自动识别版本，version 1 自动升级为 version 2 结构</li>
 *   <li>写入时统一使用 version 2</li>
 * </ul>
 *
 * <p>所有多字节字段使用小端序（Little-Endian）。</p>
 */
public final class HnswBinaryFormat {

    static final byte[] MAGIC = {'V', 'E', 'C', 'I'};  // VecIdx Index
    static final byte[] MAGIC_V1 = {'H', 'S', 'N', 'W'};  // 旧版本兼容
    static final int VERSION = 2;
    static final int META_HEADER_SIZE = 48;

    private HnswBinaryFormat() {}

    // ==================== 数据结构 ====================

    /** 索引类型常量 */
    public static final int INDEX_TYPE_HNSW = 0;
    public static final int INDEX_TYPE_IVF = 1;
    public static final int INDEX_TYPE_PQ = 2;
    public static final int INDEX_TYPE_PQ_HNSW = 3;

    public static final class MetaData {
        public int version;
        public int N, dim, M, M0;
        public int entryPoint, maxLevel;
        public byte metricType; // 0=euclidean, 1=squared_euclidean, 2=cosine
        public boolean normalize;
        public int indexType;   // 0=HNSW, 1=IVF, 2=PQ, 3=PQ_HNSW
        public int flags;       // 保留标志位
        public String[] idTable;
    }

    public static final class GraphData {
        public int maxConnPerLevel, maxConnLevel0;
        public int totalNeighborSlots;
        public byte[] levelCounts;
        public int[] neighborOffsets;
        public int[] neighborIds;
    }

    // ==================== 写入 ====================

    public static void writeMeta(Path dir, MetaData meta) throws IOException {
        // 计算 ID 表大小
        byte[][] idBytes = new byte[meta.N][];
        int idTableSize = 0;
        for (int i = 0; i < meta.N; i++) {
            idBytes[i] = meta.idTable[i].getBytes(StandardCharsets.UTF_8);
            if (idBytes[i].length > Short.MAX_VALUE) {
                throw new IllegalArgumentException("ID too long: " + meta.idTable[i]);
            }
            idTableSize += 2 + idBytes[i].length; // short length + bytes
        }

        ByteBuffer buf = ByteBuffer.allocate(META_HEADER_SIZE + idTableSize);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        // Header (version 2, 48 bytes)
        buf.put(MAGIC);                    // 4 bytes
        buf.putInt(VERSION);               // 4 bytes
        buf.putInt(meta.N);                // 4 bytes
        buf.putInt(meta.dim);              // 4 bytes
        buf.putInt(meta.M);                // 4 bytes
        buf.putInt(meta.M0);               // 4 bytes
        buf.putInt(meta.entryPoint);       // 4 bytes
        buf.putInt(meta.maxLevel);         // 4 bytes
        buf.put(meta.metricType);          // 1 byte
        buf.put(meta.normalize ? (byte) 1 : (byte) 0);  // 1 byte
        buf.putShort((short) meta.indexType);  // 2 bytes
        buf.putInt(meta.flags);            // 4 bytes
        buf.put(new byte[8]);              // 8 bytes reserved (total header = 48)

        // ID Table
        for (int i = 0; i < meta.N; i++) {
            buf.putShort((short) idBytes[i].length);
            buf.put(idBytes[i]);
        }

        buf.flip();
        Files.write(dir.resolve("index.vec.meta"), buf.array());
    }

    public static void writeVectors(Path dir, float[] vectors, int N, int dim) throws IOException {
        ByteBuffer buf = ByteBuffer.allocate(N * dim * 4);
        buf.order(ByteOrder.LITTLE_ENDIAN);
        buf.asFloatBuffer().put(vectors, 0, N * dim);
        Files.write(dir.resolve("index.vec.vectors"), buf.array());
    }

    public static void writeGraph(Path dir, GraphData graph) throws IOException {
        int size = 16 // header
                + graph.levelCounts.length
                + (graph.neighborOffsets.length * 4)
                + (graph.neighborIds.length * 4);
        ByteBuffer buf = ByteBuffer.allocate(size);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        // Header
        buf.putInt(graph.maxConnPerLevel);
        buf.putInt(graph.maxConnLevel0);
        buf.putInt(graph.totalNeighborSlots);
        buf.putInt(0); // reserved

        // Level counts
        buf.put(graph.levelCounts);

        // Offsets
        for (int off : graph.neighborOffsets) {
            buf.putInt(off);
        }

        // Neighbor IDs
        for (int id : graph.neighborIds) {
            buf.putInt(id);
        }

        buf.flip();
        Files.write(dir.resolve("index.vec.graph"), buf.array());
    }

    // ==================== 读取（全内存） ====================

    public static MetaData readMeta(Path dir) throws IOException {
        // 尝试新格式，回退旧格式
        Path newFile = dir.resolve("index.vec.meta");
        Path oldFile = dir.resolve("index.hnsw.meta");
        Path file = Files.exists(newFile) ? newFile : oldFile;

        byte[] bytes = Files.readAllBytes(file);
        ByteBuffer buf = ByteBuffer.wrap(bytes);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        MetaData meta = new MetaData();

        // 读取 magic
        byte[] magic = new byte[4];
        buf.get(magic);

        if (magic[0] == 'V' && magic[1] == 'E' && magic[2] == 'C' && magic[3] == 'I') {
            // Version 2 格式
            meta.version = buf.getInt();
            if (meta.version != 2) {
                throw new IOException("Unsupported vec index version: " + meta.version);
            }
            meta.N = buf.getInt();
            meta.dim = buf.getInt();
            meta.M = buf.getInt();
            meta.M0 = buf.getInt();
            meta.entryPoint = buf.getInt();
            meta.maxLevel = buf.getInt();
            meta.metricType = buf.get();
            meta.normalize = buf.get() != 0;
            meta.indexType = buf.getShort() & 0xFFFF;
            meta.flags = buf.getInt();
            buf.position(buf.position() + 8); // skip reserved
        } else if (magic[0] == 'H' && magic[1] == 'S' && magic[2] == 'N' && magic[3] == 'W') {
            // Version 1 旧格式兼容
            meta.version = 1;
            int version = buf.getInt();
            if (version != 1) throw new IOException("Unsupported HNSW version: " + version);
            meta.N = buf.getInt();
            meta.dim = buf.getInt();
            meta.M = buf.getInt();
            meta.M0 = buf.getInt();
            meta.entryPoint = buf.getInt();
            meta.maxLevel = buf.getInt();
            meta.metricType = buf.get();
            meta.normalize = buf.get() != 0;
            buf.position(buf.position() + 6); // skip reserved
            meta.indexType = INDEX_TYPE_HNSW;
            meta.flags = 0;
        } else {
            throw new IOException("Invalid index meta file: bad magic");
        }

        // ID Table
        meta.idTable = new String[meta.N];
        for (int i = 0; i < meta.N; i++) {
            short len = buf.getShort();
            byte[] strBytes = new byte[len];
            buf.get(strBytes);
            meta.idTable[i] = new String(strBytes, StandardCharsets.UTF_8);
        }

        return meta;
    }

    public static float[] readVectors(Path dir, int N, int dim) throws IOException {
        Path newFile = dir.resolve("index.vec.vectors");
        Path oldFile = dir.resolve("index.hnsw.vectors");
        byte[] bytes = Files.readAllBytes(Files.exists(newFile) ? newFile : oldFile);
        if (bytes.length != N * dim * 4) {
            throw new IOException("Vectors file size mismatch: expected " + (N * dim * 4) + ", got " + bytes.length);
        }
        ByteBuffer buf = ByteBuffer.wrap(bytes);
        buf.order(ByteOrder.LITTLE_ENDIAN);
        float[] vectors = new float[N * dim];
        buf.asFloatBuffer().get(vectors);
        return vectors;
    }

    public static GraphData readGraph(Path dir) throws IOException {
        Path newFile = dir.resolve("index.vec.graph");
        Path oldFile = dir.resolve("index.hnsw.graph");
        byte[] bytes = Files.readAllBytes(Files.exists(newFile) ? newFile : oldFile);
        ByteBuffer buf = ByteBuffer.wrap(bytes);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        GraphData graph = new GraphData();

        // Header
        graph.maxConnPerLevel = buf.getInt();
        graph.maxConnLevel0 = buf.getInt();
        graph.totalNeighborSlots = buf.getInt();
        buf.getInt(); // reserved

        // Level counts
        // N is derived from the rest of the file:
        // remaining = N (levelCounts) + (N+1)*4 (offsets) + totalNeighborSlots*4 (neighborIds)
        // remaining = N + 4N + 4 + totalNeighborSlots * 4
        // remaining = 5N + 4 + totalNeighborSlots * 4
        // N = (remaining - 4 - totalNeighborSlots * 4) / 5
        int remaining = bytes.length - 16;
        int N = (remaining - 4 - graph.totalNeighborSlots * 4) / 5;
        if (N < 0) {
            throw new IOException("Corrupt graph file: cannot determine N");
        }

        graph.levelCounts = new byte[N];
        buf.get(graph.levelCounts);

        graph.neighborOffsets = new int[N + 1];
        for (int i = 0; i <= N; i++) {
            graph.neighborOffsets[i] = buf.getInt();
        }

        graph.neighborIds = new int[graph.totalNeighborSlots];
        for (int i = 0; i < graph.totalNeighborSlots; i++) {
            graph.neighborIds[i] = buf.getInt();
        }

        return graph;
    }

    // ==================== mmap 读取 ====================

    static MappedMeta mmapMeta(Path dir) throws IOException {
        // 尝试新格式，回退旧格式
        Path metaFile = Files.exists(dir.resolve("index.vec.meta")) ? dir.resolve("index.vec.meta") : dir.resolve("index.hnsw.meta");
        Path vecFile = Files.exists(dir.resolve("index.vec.vectors")) ? dir.resolve("index.vec.vectors") : dir.resolve("index.hnsw.vectors");
        Path graphFile = Files.exists(dir.resolve("index.vec.graph")) ? dir.resolve("index.vec.graph") : dir.resolve("index.hnsw.graph");

        byte[] bytes = Files.readAllBytes(metaFile);
        ByteBuffer buf = ByteBuffer.wrap(bytes);
        buf.order(ByteOrder.LITTLE_ENDIAN);

        MappedMeta mm = new MappedMeta();

        byte[] magic = new byte[4];
        buf.get(magic);

        if (magic[0] == 'V' && magic[1] == 'E' && magic[2] == 'C' && magic[3] == 'I') {
            // Version 2
            buf.getInt(); // version
            mm.N = buf.getInt();
            mm.dim = buf.getInt();
            mm.M = buf.getInt();
            mm.M0 = buf.getInt();
            mm.entryPoint = buf.getInt();
            mm.maxLevel = buf.getInt();
            mm.metricType = buf.get();
            mm.normalize = buf.get() != 0;
            mm.indexType = buf.getShort() & 0xFFFF;
            mm.flags = buf.getInt();
            buf.position(buf.position() + 8); // skip reserved
        } else if (magic[0] == 'H' && magic[1] == 'S' && magic[2] == 'N' && magic[3] == 'W') {
            // Version 1 兼容
            buf.getInt(); // version
            mm.N = buf.getInt();
            mm.dim = buf.getInt();
            mm.M = buf.getInt();
            mm.M0 = buf.getInt();
            mm.entryPoint = buf.getInt();
            mm.maxLevel = buf.getInt();
            mm.metricType = buf.get();
            mm.normalize = buf.get() != 0;
            buf.position(buf.position() + 6);
            mm.indexType = INDEX_TYPE_HNSW;
            mm.flags = 0;
        } else {
            throw new IOException("Invalid index meta file: bad magic");
        }

        mm.idTable = new String[mm.N];
        for (int i = 0; i < mm.N; i++) {
            short len = buf.getShort();
            byte[] strBytes = new byte[len];
            buf.get(strBytes);
            mm.idTable[i] = new String(strBytes, StandardCharsets.UTF_8);
        }

        // mmap vectors and graph
        try (RandomAccessFile vectorsRaf = new RandomAccessFile(vecFile.toFile(), "r");
             RandomAccessFile graphRaf = new RandomAccessFile(graphFile.toFile(), "r")) {
            mm.vectorsBuf = vectorsRaf.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, vectorsRaf.length());
            mm.vectorsBuf.order(ByteOrder.LITTLE_ENDIAN);
            mm.graphBuf = graphRaf.getChannel().map(FileChannel.MapMode.READ_ONLY, 0, graphRaf.length());
            mm.graphBuf.order(ByteOrder.LITTLE_ENDIAN);
        }

        // Parse graph header for quick access
        mm.maxConnPerLevel = mm.graphBuf.getInt(0);
        mm.maxConnLevel0 = mm.graphBuf.getInt(4);
        mm.totalNeighborSlots = mm.graphBuf.getInt(8);

        return mm;
    }

    static final class MappedMeta {
        int N, dim, M, M0;
        int entryPoint, maxLevel;
        byte metricType;
        boolean normalize;
        int indexType;
        int flags;
        String[] idTable;
        ByteBuffer vectorsBuf;
        ByteBuffer graphBuf;
        int maxConnPerLevel, maxConnLevel0;
        int totalNeighborSlots;

        /** 从 mmap graph buffer 读取 node 的层数 */
        byte levelCount(int nodeId) {
            return graphBuf.get(16 + nodeId);
        }

        /** 从 mmap graph buffer 读取 node 的邻居偏移 */
        int neighborOffset(int nodeId) {
            return graphBuf.getInt(16 + N + nodeId * 4);
        }

        /** 从 mmap graph buffer 读取单个邻居 ID */
        int neighborId(int offset) {
            return graphBuf.getInt(16 + N + (N + 1) * 4 + offset * 4);
        }

        /** 从 mmap vectors buffer 读取向量 */
        void readVector(int nodeId, float[] out) {
            int base = nodeId * dim * 4;
            for (int j = 0; j < dim; j++) {
                out[j] = vectorsBuf.getFloat(base + j * 4);
            }
        }

        /** 计算 node 的总槽位数 */
        int slotCount(int nodeId) {
            byte lc = levelCount(nodeId);
            return lc == 0 ? maxConnLevel0 : maxConnLevel0 + lc * maxConnPerLevel;
        }
    }

    // ==================== MetricType 转换 ====================

    static byte metricToByte(MetricType mt) {
        if (mt == null) return 0;
        return switch (mt) {
            case EUCLIDEAN -> 0;
            case SQUARED_EUCLIDEAN -> 1;
            case COSINE -> 2;
            default -> throw new IllegalArgumentException(
                    "HNSW persistence only supports euclidean, squared_euclidean, cosine metrics; got: " + mt);
        };
    }

    public static MetricType byteToMetric(byte b) {
        return switch (b) {
            case 1 -> MetricType.SQUARED_EUCLIDEAN;
            case 2 -> MetricType.COSINE;
            default -> MetricType.EUCLIDEAN;
        };
    }
}