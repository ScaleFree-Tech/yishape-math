package com.yishape.lab.math.autodiff.graph.binary;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.graph.ExportShapeValidator;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;

/**
 * Tensor-native binary graph protocol — mirrors {@link BinaryProtocol} but operates on
 * {@link RereDiffTensor} nodes. Tensors carry shape information via {@code shape()} which
 * is serialized naturally, supporting N-D tensors without flattening.
 *
 * <h3>Format (all little-endian)</h3>
 * <pre>
 * Header: u32 magic="YSGP", u32 version, u32 num_nodes
 *
 * Per node:
 *   u16 flags   — see flag bits below
 *   u16 op_len  — length of op string in bytes (UTF-8)
 *   u32 id
 *   [op_len] op_string (UTF-8, not null-terminated)
 *   u16 num_dims
 *   [num_dims × u32] shape
 *   u16 num_inputs
 *   [num_inputs × u32] inputs (refer to other nodes by id)
 *   if has_input_shapes: u16 count, then per input: u16 ndim, [ndim × u32]
 *   if has_scalar: f64 (always f64 — bit-packed params are denormal doubles)
 *   if has_param2: f64
 *   if has_data: u32 data_len, [data_len × f32]
 *   if has_indices: u32 indices_len, [indices_len × i32]
 *
 * Result (Rust→Java):
 *   f32 loss
 *   u32 num_grads
 *   for each: u32 grad_len, [grad_len × f32]
 * </pre>
 *
 * <h3>Version policy</h3>
 * <ul>
 *   <li><b>V1</b> (only wire version): fixed flag layout. The GPU/HPC Rust parsers
 *       reject any version != 1. A V2 (TLV extension block) opt-in existed but was
 *       removed — it produced output Rust refused to parse. Re-add V1+V2 together
 *       if extension blocks are ever needed.</li>
 * </ul>
 *
 * <h3>Flag metadata registry</h3>
 * All known flags are registered in {@link #FLAG_METADATA}. The scanner uses this
 * metadata to skip flag-dependent data correctly. Adding a new flag requires:
 * <ol>
 *   <li>Define the flag constant here</li>
 *   <li>Add a {@link FlagMeta} entry to {@link #FLAG_METADATA}</li>
 *   <li>Update {@code nodeSize()} and {@code writeNode()} to account for the new data</li>
 *   <li>Update the Rust parsers (GPU and HPC crates)</li>
 * </ol>
 */
public final class TensorBinaryProtocol {

    /** Magic number: "YSGP" in little-endian ASCII */
    public static final int MAGIC = 0x50535359;

    /** Current protocol version we can read (supports V1-V2). */
    public static final int VERSION = 2;

    /** Oldest protocol version we can read. */
    public static final int MIN_SUPPORTED_VERSION = 1;

    /**
     * Wire format version actually written. Fixed at 1: the GPU/HPC Rust parsers
     * (yishape_math_rust / yishape_math_gpu {@code binary_graph.rs}) reject any
     * version != 1, so a V2 wire format was a dead opt-in ({@code -Dyishape.ysgp.version=2})
     * that produced output Rust refused to parse → silent CPU fallback. Removed
     * (L1) to avoid the fake-feature footgun; re-add V1+V2 together if extension
     * blocks are ever needed.
     */
    public static final int WIRE_VERSION = 1;

    // Flag bits — keep in sync with BinaryProtocol + Rust parsers
    public static final int FLAG_HAS_DATA    = 1 << 0;
    public static final int FLAG_HAS_SCALAR  = 1 << 1;
    public static final int FLAG_HAS_PARAM2  = 1 << 2;
    public static final int FLAG_HAS_INDICES = 1 << 3;
    public static final int FLAG_IS_LEAF     = 1 << 4;
    /** Input shapes are included after standard node fields (for broadcast mode selection). */
    public static final int FLAG_HAS_INPUT_SHAPES = 1 << 5;
    /** Marks a node as an output node (for forward-only inference). */
    public static final int FLAG_IS_OUTPUT   = 1 << 6;
    /** Marks a leaf node as a weight/parameter (Adam-updated, not input/target). Bit 10. */
    public static final int FLAG_IS_WEIGHT   = 1 << 10;
    // YSGP v2-f32: leaf data fields are f32 when this flag is set (f64 otherwise, legacy).
    // Scalars are ALWAYS f64 — bit-packed ScalarParamEncoding values are denormal doubles
    // that flush to 0.0 if narrowed to f32 (audit M36).
    public static final int FLAG_HAS_DATA_F32 = 1 << 9;

    // V2 header flags — keep in sync with Rust binary_graph.rs
    /** Header flag: forward-only mode (skip backward pass). */
    public static final int HEADER_FLAG_FORWARD_ONLY = 1 << 0;

    // ── Flag metadata registry (A2) ──

    /** Describes how the data for a flag bit is structured in the binary stream. */
    public enum FlagDataKind {
        /** No trailing data (flag is purely a marker, e.g., IS_LEAF). */
        NONE,
        /** Fixed-size trailing data (e.g., FLAG_HAS_SCALAR = 4 bytes f32). */
        FIXED,
        /** u32-prefixed variable-length f32 data (e.g., FLAG_HAS_DATA). */
        LENGTH_PREFIXED_U32,
        /** u32-prefixed variable-length i32 data (e.g., FLAG_HAS_INDICES). */
        LENGTH_PREFIXED_I32,
        /**
         * u16 count + per-input (u16 ndim + ndim×u32 shape).
         * Used by FLAG_HAS_INPUT_SHAPES for broadcast mode selection.
         */
        INPUT_SHAPES,
    }

    /** Metadata for each defined flag bit. */
    public record FlagMeta(int bit, FlagDataKind kind, int fixedLength, String description) {}

    /**
     * All known flag bits mapped by their integer value (1, 2, 4, 8, 16, 32).
     * The scanner uses this to skip flag-dependent data deterministically.
     * Unknown bits not in this map are an error in V1 and skippable in V2.
     */
    public static final Map<Integer, FlagMeta> FLAG_METADATA = Map.of(
        FLAG_HAS_DATA,         new FlagMeta(0, FlagDataKind.LENGTH_PREFIXED_U32,  0, "leaf data (f32[])"),
        FLAG_HAS_SCALAR,       new FlagMeta(1, FlagDataKind.FIXED,                8, "scalar param (f64 — always)"),
        FLAG_HAS_PARAM2,       new FlagMeta(2, FlagDataKind.FIXED,                8, "second scalar param (f64 — always)"),
        FLAG_HAS_INDICES,      new FlagMeta(3, FlagDataKind.LENGTH_PREFIXED_I32,  0, "backward indices (i32[])"),
        FLAG_IS_LEAF,          new FlagMeta(4, FlagDataKind.NONE,                 0, "is leaf node"),
        FLAG_HAS_INPUT_SHAPES, new FlagMeta(5, FlagDataKind.INPUT_SHAPES,         0, "input shapes for broadcast"),
        FLAG_HAS_DATA_F32,     new FlagMeta(9, FlagDataKind.NONE,                 0, "leaf data is f32 (else legacy f64)"),
        FLAG_IS_WEIGHT,        new FlagMeta(10, FlagDataKind.NONE,                0, "weight leaf (Adam-updated)")
    );

    private TensorBinaryProtocol() {}

    // ── Graph Export ──

    /**
     * Serializes a tensor computation graph rooted at {@code root} into a binary buffer.
     * Writes {@link #WIRE_VERSION} (V1; GPU/HPC Rust parsers accept only version 1).
     *
     * @param root   the root of the computation graph
     * @param order  nodes in topological order (output positions = indices in this list)
     * @return ByteBuffer containing the serialized graph
     */
    public static ByteBuffer serializeGraph(RereDiffTensor root, List<RereDiffTensor> order) {
        java.util.Map<RereDiffTensor, Integer> posMap = new java.util.HashMap<>();
        for (int i = 0; i < order.size(); i++) posMap.put(order.get(i), i);

        // Pass 1: compute total size
        int size = 12; // header: magic + version + num_nodes
        int[] nodeSizes = new int[order.size()];
        for (int i = 0; i < order.size(); i++) {
            nodeSizes[i] = nodeSize(order.get(i), posMap);
            size += nodeSizes[i];
        }

        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);

        // Header — version field (WIRE_VERSION = 1, the only version Rust accepts)
        buf.putInt(MAGIC);
        buf.putInt(WIRE_VERSION);
        buf.putInt(order.size());

        // Nodes
        for (RereDiffTensor v : order) {
            writeNode(buf, v, posMap);
        }

        buf.flip();
        return buf;
    }

    /**
     * Phase 1.3: Serialize graph directly to an off-heap MemorySegment, avoiding
     * the byte[] intermediate allocation. The segment must be pre-allocated with
     * at least {@code computeSerializedSize(order, posMap)} bytes.
     *
     * @param seg   pre-allocated off-heap segment (16-byte aligned recommended)
     * @param root  graph root tensor
     * @param order topological order of tensors
     * @return number of bytes written
     */
    public static int serializeToSegment(MemorySegment seg,
                                          RereDiffTensor root, List<RereDiffTensor> order) {
        java.util.Map<RereDiffTensor, Integer> posMap = new java.util.HashMap<>();
        for (int i = 0; i < order.size(); i++) posMap.put(order.get(i), i);

        long off = 0;
        // Header
        seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, MAGIC); off += 4;
        seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, WIRE_VERSION); off += 4;
        seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, order.size()); off += 4;

        // Nodes
        for (RereDiffTensor v : order) {
            off = writeNodeToSegment(seg, off, v, posMap);
        }
        return (int) off;
    }

    /**
     * Compute exact byte size needed for serializeToSegment.
     */
    public static int computeSerializedSize(List<RereDiffTensor> order,
                                             java.util.Map<RereDiffTensor, Integer> posMap) {
        int size = 12; // header
        for (RereDiffTensor v : order) {
            size += nodeSize(v, posMap);
        }
        return size;
    }

    /**
     * Write a single node directly to a MemorySegment at the given offset.
     * Returns the new offset after writing.
     */
    private static long writeNodeToSegment(MemorySegment seg, long off,
                                            RereDiffTensor v,
                                            java.util.Map<RereDiffTensor, Integer> posMap) {
        byte[] opBytes = opTag(v).getBytes(StandardCharsets.UTF_8);
        int[] shape = v.serializationShape();

        boolean hasInputShapes = false;
        if (v.inputs() != null) {
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) {
                    if (!java.util.Arrays.equals(inp.shape(), shape)) {
                        hasInputShapes = true;
                        break;
                    }
                }
            }
        }

        int flags = (v.isLeaf() ? FLAG_IS_LEAF : 0)
                  | (v.isLeaf() ? FLAG_HAS_DATA : 0)
                  | (v.isLeaf() ? FLAG_HAS_DATA_F32 : 0)
                  | (!Double.isNaN(v.scalarParam()) ? FLAG_HAS_SCALAR : 0)
                  | (!Double.isNaN(v.scalarParam2()) ? FLAG_HAS_PARAM2 : 0)
                  | (v.backwardIndices() != null && v.backwardIndices().length > 0 ? FLAG_HAS_INDICES : 0)
                  | (hasInputShapes ? FLAG_HAS_INPUT_SHAPES : 0);

        int inputCount = 0;
        if (v.inputs() != null) {
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) { inputCount++; }
            }
        }

        seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) flags); off += 2;
        seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) opBytes.length); off += 2;
        seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, posMap.getOrDefault(v, -1)); off += 4;
        seg.asSlice(off, opBytes.length).copyFrom(MemorySegment.ofArray(opBytes));
        off += opBytes.length;
        seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) shape.length); off += 2;
        for (int d : shape) { seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, d); off += 4; }

        // Input references
        if (v.inputs() != null && !v.inputs().isEmpty()) {
            seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) inputCount); off += 2;
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) {
                    seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, posMap.get(inp)); off += 4;
                }
            }
        } else {
            seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) 0); off += 2;
        }

        // Input shapes (broadcast)
        if (hasInputShapes) {
            int shapeCount = 0;
            if (v.inputs() != null) {
                for (RereDiffTensor inp : v.inputs()) {
                    if (posMap.containsKey(inp)) shapeCount++;
                }
            }
            seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) shapeCount); off += 2;
            if (v.inputs() != null) {
                for (RereDiffTensor inp : v.inputs()) {
                    if (posMap.containsKey(inp)) {
                        int[] inShape = inp.shape();
                        seg.setAtIndex(ValueLayout.JAVA_SHORT, off / 2, (short) inShape.length); off += 2;
                        for (int d : inShape) { seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, d); off += 4; }
                    }
                }
            }
        }

        // Scalar params
        if (!Double.isNaN(v.scalarParam())) {
            seg.setAtIndex(ValueLayout.JAVA_DOUBLE, off / 8, v.scalarParam()); off += 8;
        }
        if (!Double.isNaN(v.scalarParam2())) {
            seg.setAtIndex(ValueLayout.JAVA_DOUBLE, off / 8, v.scalarParam2()); off += 8;
        }

        // Leaf data — bulk copy via MemorySegment.asSlice().copyFrom() (single FFM call)
        if (v.isLeaf()) {
            float[] data = leafDataToFloat(v);
            seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, data.length); off += 4;
            seg.asSlice(off, (long) data.length * 4).copyFrom(
                MemorySegment.ofArray(data));
            off += (long) data.length * 4;
        }

        // Backward indices
        if (v.backwardIndices() != null && v.backwardIndices().length > 0) {
            int[] idx = v.backwardIndices();
            seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, idx.length); off += 4;
            for (int i : idx) {
                seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, i); off += 4;
            }
        }

        return off;
    }

    // ── Result Serialization (shared with BinaryProtocol) ──

    /**
     * Serializes graph execution result (loss + gradients) into a binary buffer.
     */
    public static ByteBuffer serializeResult(double loss, List<double[]> grads) {
        int size = 4 + 4 + 1; // loss (f32) + num_grads (u32) + has_buf_ids (u8, M38)
        for (double[] g : grads) {
            size += 4 + g.length * 4; // grad_len (u32) + data (f32[])
        }

        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        buf.putFloat((float) loss);
        buf.putInt(grads.size());
        buf.put((byte) 0); // M38: explicit has_buf_ids flag (no buf-id results from this path)
        for (double[] g : grads) {
            buf.putInt(g.length);
            for (double v : g) buf.putFloat((float) v);
        }
        buf.flip();
        return buf;
    }

    // ── Result Deserialization ──

    /**
     * Parses a binary result buffer into loss + gradients.
     * Used on the Java side to read GPU/HPC results.
     */
    public static BinaryProtocol.GraphResult deserializeResult(ByteBuffer buf) {
        buf.order(ByteOrder.LITTLE_ENDIAN);
        // M1: bound-check before any allocation (see BinaryProtocol.deserializeResult).
        if (buf.remaining() < 8) { // loss(f32=4) + numGrads(u32=4)
            return new BinaryProtocol.GraphResult(Float.NaN, List.of(), null);
        }
        float loss = buf.getFloat();
        int numGrads = buf.getInt();
        if (numGrads < 0 || (long) numGrads * 4L > buf.remaining()) {
            return new BinaryProtocol.GraphResult(Float.NaN, List.of(), null);
        }
        List<float[]> grads = new ArrayList<>(Math.min(numGrads, 1024));
        for (int i = 0; i < numGrads; i++) {
            if (buf.remaining() < 4) {
                return new BinaryProtocol.GraphResult(Float.NaN, List.of(), null);
            }
            int len = buf.getInt();
            if (len < 0 || (long) len * 4L > buf.remaining()) {
                return new BinaryProtocol.GraphResult(Float.NaN, List.of(), null);
            }
            float[] g = new float[len];
            for (int j = 0; j < len; j++) g[j] = buf.getFloat();
            grads.add(g);
        }
        return new BinaryProtocol.GraphResult(loss, grads, null);
    }

    // ── Header validation ──

    /**
     * Validates YSGP graph binary buffer header (magic + version).
     * Delegates to {@link BinaryProtocol#validateHeader}.
     */
    public static void validateGraphHeader(ByteBuffer buf) {
        BinaryProtocol.validateHeader(buf);
        // num_nodes is read but not validated here — caller consumes it
    }

    // ── Flag-aware scanner helper (A3) ──

    /**
     * Skip flag-dependent data for one flag bit using the metadata registry.
     *
     * @param buf     the full byte array
     * @param pos     current buffer position
     * @param flagBit the flag bit value (1, 2, 4, 8, ...)
     * @param flags   the full flags u16 for this node
     * @return new buffer position after skipping this flag's data (if set)
     * @throws IllegalArgumentException if an unknown flag is set and we can't determine its size
     */
    public static int skipFlagData(byte[] buf, int pos, int flagBit, int flags, int wireVersion) {
        if ((flags & flagBit) == 0) return pos; // flag not set

        FlagMeta meta = FLAG_METADATA.get(flagBit);
        if (meta == null) {
            // Unknown flag — cannot determine data size in V1. In V2, unknown flags
            // go in the TLV extension block and we should never reach here for them.
            throw new IllegalArgumentException(
                "Unknown YSGP flag bit 0x" + Integer.toHexString(flagBit)
                + " at buffer position " + pos
                + " — protocol version " + wireVersion
                + " cannot skip unknown flag data. "
                + "Upgrade to V2 (TLV extensions) for forward-compatible flag handling.");
        }

        return switch (meta.kind()) {
            case NONE -> pos;
            case FIXED -> pos + meta.fixedLength();
            case LENGTH_PREFIXED_U32 -> {
                int len = ((buf[pos + 3] & 0xFF) << 24) | ((buf[pos + 2] & 0xFF) << 16)
                         | ((buf[pos + 1] & 0xFF) << 8) | (buf[pos] & 0xFF);
                yield pos + 4 + len * 4; // f32 data
            }
            case LENGTH_PREFIXED_I32 -> {
                int len = ((buf[pos + 3] & 0xFF) << 24) | ((buf[pos + 2] & 0xFF) << 16)
                         | ((buf[pos + 1] & 0xFF) << 8) | (buf[pos] & 0xFF);
                yield pos + 4 + len * 4;
            }
            case INPUT_SHAPES -> {
                int count = ((buf[pos + 1] & 0xFF) << 8) | (buf[pos] & 0xFF);
                pos += 2;
                for (int i = 0; i < count; i++) {
                    int nd = ((buf[pos + 1] & 0xFF) << 8) | (buf[pos] & 0xFF);
                    pos += 2 + nd * 4;
                }
                yield pos;
            }
        };
    }

    // ── Internal: node sizing ──

    private static int nodeSize(RereDiffTensor v, java.util.Map<RereDiffTensor, Integer> posMap) {
        int s = 2 + 2 + 4; // flags(u16) + op_len(u16) + id(u32)
        byte[] opBytes = opTag(v).getBytes(StandardCharsets.UTF_8);
        s += opBytes.length;
        s += 2; // num_dims (u16)
        int[] shape = v.serializationShape();
        s += shape.length * 4; // shape (u32[])
        s += 2; // num_inputs (u16)
        // Only count inputs that are in posMap (safe for Rust deserialization)
        int validInputCount = 0;
        if (v.inputs() != null) {
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) validInputCount++;
            }
        }
        s += validInputCount * 4; // inputs (u32[])

        // Input shapes: only for broadcast nodes (shape mismatch)
        if (v.inputs() != null) {
            boolean anyDiff = false;
            int[] vShape = v.serializationShape();
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp) && !java.util.Arrays.equals(inp.shape(), vShape)) {
                    anyDiff = true;
                    break;
                }
            }
            if (anyDiff) {
                s += 2; // count field (u16)
                for (RereDiffTensor inp : v.inputs()) {
                    if (posMap.containsKey(inp)) {
                        int[] inShape = inp.shape();
                        s += 2 + inShape.length * 4;
                    }
                }
            }
        }

        if (!Double.isNaN(v.scalarParam())) s += 8; // f64 (M36: bit-packed scalars must not flush)
        if (!Double.isNaN(v.scalarParam2())) s += 8; // f64
        if (v.isLeaf()) s += 4 + v.totalSize() * 4; // data_len (u32) + data (f32[])
        if (v.backwardIndices() != null && v.backwardIndices().length > 0)
            s += 4 + v.backwardIndices().length * 4; // indices_len + indices (i32[])

        return s;
    }

    // ── Internal: node writing ──

    private static void writeNode(ByteBuffer buf, RereDiffTensor v,
                                   java.util.Map<RereDiffTensor, Integer> posMap) {
        byte[] opBytes = opTag(v).getBytes(StandardCharsets.UTF_8);
        int[] shape = v.serializationShape();

        // FLAG_HAS_INPUT_SHAPES: set when at least one input shape differs from
        // the output shape (broadcasting needed), OR for ops that require source
        // shape info (expand, broadcast).
        boolean hasInputShapes = "expand".equals(opTag(v));
        if (!hasInputShapes && v.inputs() != null) {
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) {
                    int[] inShape = inp.shape();
                    if (!java.util.Arrays.equals(inShape, shape)) {
                        hasInputShapes = true;
                        break;
                    }
                }
            }
        }

        // Flags
        int flags = (v.isLeaf() ? FLAG_IS_LEAF : 0)
                  | (v.isLeaf() ? FLAG_HAS_DATA : 0)
                  | (v.isLeaf() ? FLAG_HAS_DATA_F32 : 0)
                  | (!Double.isNaN(v.scalarParam()) ? FLAG_HAS_SCALAR : 0)
                  | (!Double.isNaN(v.scalarParam2()) ? FLAG_HAS_PARAM2 : 0)
                  | (v.backwardIndices() != null && v.backwardIndices().length > 0 ? FLAG_HAS_INDICES : 0)
                  | (hasInputShapes ? FLAG_HAS_INPUT_SHAPES : 0);

        int inputCount = 0;
        if (v.inputs() != null) {
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) { inputCount++; }
            }
        }

        buf.putShort((short) flags);
        buf.putShort((short) opBytes.length);
        buf.putInt(posMap.getOrDefault(v, -1)); // id = position in order
        buf.put(opBytes);
        buf.putShort((short) shape.length);
        for (int d : shape) buf.putInt(d);

        // Input references — only write inputs that are in posMap (matching JSON exporter behavior)
        if (v.inputs() != null && !v.inputs().isEmpty()) {
            buf.putShort((short) inputCount);
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) {
                    buf.putInt(posMap.get(inp));
                }
            }
        } else {
            buf.putShort((short) 0);
        }

        // Input shapes (for GPU/HPC broadcast mode selection)
        if (hasInputShapes) {
            buf.putShort((short) inputCount);
            for (RereDiffTensor inp : v.inputs()) {
                if (posMap.containsKey(inp)) {
                    int[] inShape = inp.shape();
                    buf.putShort((short) inShape.length);
                    for (int d : inShape) buf.putInt(d);
                }
            }
        }

        if ((flags & FLAG_HAS_SCALAR) != 0) { buf.putDouble(v.scalarParam()); }
        if ((flags & FLAG_HAS_PARAM2) != 0) { buf.putDouble(v.scalarParam2()); }
        if ((flags & FLAG_HAS_DATA) != 0) {
            float[] data = leafDataToFloat(v);
            buf.putInt(data.length);
            bulkPutFloats(buf, data);
        }
        if ((flags & FLAG_HAS_INDICES) != 0) {
            int[] indices = v.backwardIndices();
            buf.putInt(indices.length);
            bulkPutInts(buf, indices);
        }
    }

    // ── Internal: op tag resolution ──

    private static String opTag(RereDiffTensor v) {
        return v.opTag() != null ? v.opTag() : (v.isLeaf() ? "leaf" : "unknown");
    }

    // ── Graph skeleton cache ──

    /**
     * Cached graph skeleton with leaf data offset tracking.
     * First pass records leaf positions via buffer parsing; subsequent calls
     * clone the skeleton byte[] and overwrite leaf data at known offsets,
     * avoiding topology re-serialization (~5-15ms saving per step).
     */
    public static final class CachedGraph {
        final byte[] skeleton;
        final int[] dataOffsets;  // [leafIdx] = byte offset of data_len field in skeleton
        private final int structureHash;
        private final long structureHash64; // M2: authoritative key — defeats 32-bit hash collisions

        CachedGraph(byte[] skeleton, int[] dataOffsets, int structureHash, long structureHash64) {
            this.skeleton = skeleton;
            this.dataOffsets = dataOffsets;
            this.structureHash = structureHash;
            this.structureHash64 = structureHash64;
        }

        public int structureHash() { return structureHash; }
        public long structureHash64() { return structureHash64; }

        /**
         * Clone skeleton and overwrite leaf data at pre-recorded offsets.
         * @return ready-to-send byte[] (658KB clone ~0.1ms)
         */
        public byte[] updateLeafData(java.util.List<RereDiffTensor> order) {
            byte[] buf = skeleton.clone();
            int leafIdx = 0;
            for (RereDiffTensor v : order) {
                if (v.isLeaf()) {
                    if (leafIdx >= dataOffsets.length) {
                        throw new IllegalStateException(
                            "CachedGraph leaf count mismatch: graph has more leaves than cached skeleton");
                    }
                    float[] data = leafDataToFloat(v);
                    int off = dataOffsets[leafIdx++];
                    int dataEnd = off + 4 + data.length * 4;
                    if (dataEnd > buf.length) {
                        throw new IllegalStateException(
                            "CachedGraph buffer overflow: leaf data (" + data.length
                            + " elements, " + dataEnd + " bytes) exceeds skeleton buffer ("
                            + buf.length + " bytes). Leaf tensor size increased since caching.");
                    }
                    // ⚠️ ByteBuffer.wrap() defaults to BIG_ENDIAN. The YSGP binary protocol
                    // uses LITTLE_ENDIAN. Without .order(LITTLE_ENDIAN), data_len is written
                    // as {0x00,0x00,0x00,0x80} instead of {0x80,0x00,0x00,0x00}, and Rust
                    // read_u32 LE interprets it as 0x80000000 (~2GB) → instant EOF crash.
                    java.nio.ByteBuffer.wrap(buf, off, 4)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(data.length);
                    // Same LE fix for the float data values
                    java.nio.ByteBuffer fb = java.nio.ByteBuffer.wrap(buf, off + 4, data.length * 4)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                    fb.asFloatBuffer().put(data);
                }
            }
            return buf;
        }

        /**
         * Phase 1.3: Overwrite leaf data directly in a pre-allocated off-heap MemorySegment.
         * Avoids the skeleton clone + byte[] allocation entirely.
         *
         * @param seg   off-heap segment containing the skeleton (written by serializeToSegment)
         * @param order topological order (must match the order used during serialization)
         * @return number of bytes written (should equal seg.byteSize())
         */
        public int updateLeafDataToSegment(MemorySegment seg,
                                            java.util.List<RereDiffTensor> order) {
            int leafIdx = 0;
            for (RereDiffTensor v : order) {
                if (v.isLeaf()) {
                    if (leafIdx >= dataOffsets.length) {
                        throw new IllegalStateException("CachedGraph leaf count mismatch");
                    }
                    float[] data = leafDataToFloat(v);
                    int off = dataOffsets[leafIdx++];
                    int dataEnd = off + 4 + data.length * 4;
                    if (dataEnd > seg.byteSize()) {
                        throw new IllegalStateException("CachedGraph segment overflow");
                    }
                    // Write data_len (u32 LE)
                    seg.setAtIndex(ValueLayout.JAVA_INT, off / 4, data.length);
                    // Write float data — bulk copy (single FFM call)
                    seg.asSlice(off + 4, (long) data.length * 4).copyFrom(
                        MemorySegment.ofArray(data));
                }
            }
            return (int) seg.byteSize();
        }
    }

    /**
     * First-pass serialization: records byte offsets of each leaf's data_len field.
     * The full buffer is serialized normally, then scanned to locate leaf data.
     */
    public static CachedGraph serializeGraphCached(RereDiffTensor root,
            java.util.List<RereDiffTensor> order, int structureHash) {
        return serializeGraphCached(root, order, structureHash,
            ExportShapeValidator.computeStructureHash64(order));
    }

    /**
     * Variant carrying the authoritative 64-bit structure hash (M2). The 32-bit
     * {@code structureHash} is retained only for backward-compatible accessors.
     */
    public static CachedGraph serializeGraphCached(RereDiffTensor root,
            java.util.List<RereDiffTensor> order, int structureHash, long structureHash64) {
        ByteBuffer buf = serializeGraph(root, order);
        byte[] fullBytes = toByteArray(buf);

        // Validate header
        int pos = 0;
        int magic = ((fullBytes[pos + 3] & 0xFF) << 24) | ((fullBytes[pos + 2] & 0xFF) << 16)
                  | ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF);
        if (magic != MAGIC) {
            throw new BinaryProtocol.ProtocolVersionException(
                "CachedGraph scanner: bad magic 0x" + Integer.toHexString(magic));
        }
        pos += 4;
        int wireVersion = ((fullBytes[pos + 3] & 0xFF) << 24) | ((fullBytes[pos + 2] & 0xFF) << 16)
                        | ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF);
        pos += 4;
        int numNodes = ((fullBytes[pos + 3] & 0xFF) << 24) | ((fullBytes[pos + 2] & 0xFF) << 16)
                      | ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF);
        pos += 4;

        // Count leaves
        int leafCount = 0;
        for (RereDiffTensor v : order) { if (v.isLeaf()) leafCount++; }
        int[] dataOffsets = new int[leafCount];

        // Scan buffer using flag metadata registry (A3)
        int leafIdx = 0;
        for (int nodeIdx = 0; nodeIdx < numNodes; nodeIdx++) {
            int flags = ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF); pos += 2;
            int opLen = ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF); pos += 2;
            pos += 4; // id (u32)
            pos += opLen; // op string
            int numDims = ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF); pos += 2;
            pos += numDims * 4; // shape
            int numInputs = ((fullBytes[pos + 1] & 0xFF) << 8) | (fullBytes[pos] & 0xFF); pos += 2;
            pos += numInputs * 4; // inputs

            // Skip flag-dependent data in writeNode's WRITE order (M4):
            // INPUT_SHAPES, SCALAR, PARAM2, DATA, INDICES. Iterating by raw bit order
            // (0,1,2,3,5) would desync whenever a node sets INPUT_SHAPES (bit 5) alongside
            // SCALAR/PARAM2/INDICES, because writeNode emits INPUT_SHAPES FIRST — a
            // bit-order scanner would then read the input-shapes bytes as if they were the
            // scalar/param2/indices payload and advance pos incorrectly, corrupting every
            // subsequent leaf offset. (DATA is leaf-only and leaves have no inputs, so
            // DATA+INPUT_SHAPES never co-occur — but SCALAR/PARAM2/INDICES + INPUT_SHAPES
            // can, e.g. a broadcast op with a scalar parameter.)
            int knownMask = FLAG_HAS_DATA | FLAG_HAS_SCALAR | FLAG_HAS_PARAM2
                          | FLAG_HAS_INDICES | FLAG_IS_LEAF | FLAG_HAS_INPUT_SHAPES
                          | FLAG_HAS_DATA_F32 | FLAG_IS_WEIGHT;
            if ((flags & ~knownMask) != 0) {
                // Preserve the old all-16-bit loop's fail-fast: a flag the scanner
                // cannot size must abort rather than silently desync.
                throw new IllegalArgumentException(
                    "Unknown YSGP flag bits 0x" + Integer.toHexString(flags & ~knownMask)
                    + " at node " + nodeIdx + " — scanner cannot skip unknown flag data");
            }
            int[] writeOrder = {
                FLAG_HAS_INPUT_SHAPES, FLAG_HAS_SCALAR, FLAG_HAS_PARAM2,
                FLAG_HAS_DATA, FLAG_HAS_INDICES
            };
            for (int flagVal : writeOrder) {
                // FLAG_HAS_DATA needs special handling to capture leaf offsets
                if (flagVal == FLAG_HAS_DATA && (flags & FLAG_HAS_DATA) != 0) {
                    dataOffsets[leafIdx++] = pos;
                }
                pos = skipFlagData(fullBytes, pos, flagVal, flags, wireVersion);
            }
        }
        return new CachedGraph(fullBytes, dataOffsets, structureHash, structureHash64);
    }

    // ── Bulk write helpers (avoid per-element loop overhead) ──

    /** Bulk-write float[] via FloatBuffer view (single boundary check). */
    private static void bulkPutFloats(ByteBuffer buf, float[] data) {
        int pos = buf.position();
        buf.asFloatBuffer().put(data);
        buf.position(pos + data.length * 4);
    }

    /** Bulk-write int[] via IntBuffer view (single boundary check). */
    private static void bulkPutInts(ByteBuffer buf, int[] data) {
        int pos = buf.position();
        buf.asIntBuffer().put(data);
        buf.position(pos + data.length * 4);
    }

    public static byte[] toByteArray(ByteBuffer buf) {
        byte[] bytes = new byte[buf.remaining()];
        buf.get(bytes);
        buf.rewind();
        return bytes;
    }

    // ── Phase 6.6a: serialize from a recorded trace (no live graph walk) ──

    /**
     * Serializes a {@link com.yishape.lab.math.autodiff.graph.trace.GraphTrace} into the
     * same YSGP binary format as {@link #serializeGraph}, but without a live graph walk —
     * the trace already carries the topological structure. Leaf data is read from the
     * trace's retained live leaf {@code RereDiffTensor} refs (6.1 keeps leaves valid across
     * steps; only their data is refreshed per step).
     *
     * <p><b>Byte-identity contract</b>: for a trace recorded from an intact graph, this
     * method produces byte-identical output to {@code serializeGraph(root, order)} where
     * {@code order} is the topo order the trace was recorded from. The {@code TapeOp}
     * fields mirror exactly what {@code nodeSize}/{@code writeNode} read per node.
     *
     * @param trace the recorded trace
     * @return byte[] ready to send to the native runtime (little-endian YSGP)
     */
    public static byte[] serializeFromTrace(com.yishape.lab.math.autodiff.graph.trace.GraphTrace trace) {
        return serializeFromTrace(trace, trace.weightLeafIndices());
    }

    /**
     * Serialize a trace to binary graph format with explicit weight leaf marking.
     * Weight leaves get FLAG_IS_WEIGHT so Rust can correctly classify them
     * (instead of relying on the positional heuristic [input, weights..., target]).
     *
     * @param trace the recorded trace
     * @param weightLeafIndices set of leaf indices that are weights (null = use trace's info, or none)
     * @return byte[] ready to send to the native runtime (little-endian YSGP)
     */
    public static byte[] serializeFromTrace(com.yishape.lab.math.autodiff.graph.trace.GraphTrace trace,
                                             java.util.List<Integer> weightLeafIndices) {
        com.yishape.lab.math.autodiff.graph.trace.TapeOp[] ops = trace.ops();
        java.util.List<RereDiffTensor> leaves = trace.leaves();

        // Leaf slots are encountered in topo order while iterating ops. Track the index so
        // each leaf op maps to its live leaf (for data). Single-threaded per model, so the
        // leaf data length read here (size pass) matches the write pass.
        int leafIdx = 0;
        int size = 12; // header
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafIdx < leaves.size()) ? leaves.get(leafIdx) : null;
            if (ops[i].isLeaf()) leafIdx++;
            size += traceNodeSize(ops[i], leaf);
        }

        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(MAGIC);
        buf.putInt(WIRE_VERSION);
        buf.putInt(ops.length);

        leafIdx = 0;
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafIdx < leaves.size()) ? leaves.get(leafIdx) : null;
            boolean isWeight = ops[i].isLeaf() && weightLeafIndices != null && weightLeafIndices.contains(leafIdx);
            if (ops[i].isLeaf()) leafIdx++;
            writeTraceNode(buf, ops[i], i, leaf, isWeight);
        }

        buf.flip();
        return toByteArray(buf);
    }

    /**
     * Build a skeleton binary from a trace (topology + shape info, leaf data zeroed)
     * and record the byte offset of each leaf's data_len field. On subsequent calls,
     * the caller can clone the skeleton and overwrite leaf data at the cached offsets
     * (~0.1ms) instead of full re-serialization (~30ms).
     *
     * @param trace the graph trace
     * @return [skeleton bytes, data_offsets array] — data_offsets[i] is the byte offset
     *         of leaf i's data_len field in the skeleton
     */
    public static byte[][] buildTraceSkeleton(com.yishape.lab.math.autodiff.graph.trace.GraphTrace trace) {
        com.yishape.lab.math.autodiff.graph.trace.TapeOp[] ops = trace.ops();
        java.util.List<RereDiffTensor> leaves = trace.leaves();

        // Build set of op indices that are weight leaves (FLAG_IS_WEIGHT).
        // This is critical for GPU Adam: without FLAG_IS_WEIGHT, the Rust side
        // classifies ALL leaves as input, re-uploading weight data from Java
        // every step and overwriting GPU Adam's updates.
        java.util.Set<Integer> weightOpIndices = new java.util.HashSet<>();
        java.util.List<Integer> weightLeafIdxList = trace.weightLeafIndices();
        if (weightLeafIdxList != null) {
            // Map leaf indices to op indices
            int leafCount = 0;
            for (int i = 0; i < ops.length; i++) {
                if (ops[i].isLeaf()) {
                    if (weightLeafIdxList.contains(leafCount)) {
                        weightOpIndices.add(i);
                    }
                    leafCount++;
                }
            }
        }

        // Count leaves and compute total size with leaf data zeroed
        int leafCount = 0;
        int size = 12; // header
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafCount < leaves.size()) ? leaves.get(leafCount) : null;
            if (ops[i].isLeaf()) leafCount++;
            size += traceNodeSize(ops[i], leaf);
        }

        // Build skeleton: same as serializeFromTrace but leaf data is zeroed
        int[] dataOffsets = new int[leafCount];
        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(MAGIC);
        buf.putInt(WIRE_VERSION);
        buf.putInt(ops.length);

        int leafIdx = 0;
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafIdx < leaves.size()) ? leaves.get(leafIdx) : null;
            boolean isWeight = weightOpIndices.contains(i);
            if (ops[i].isLeaf()) {
                writeTraceNodeSkeleton(buf, ops[i], i, leaf, isWeight);
                leafIdx++;
            } else {
                writeTraceNodeSkeleton(buf, ops[i], i, null, false);
            }
        }

        buf.flip();
        byte[] skeleton = toByteArray(buf);

        // Second pass: find the data_len offsets by scanning the skeleton
        // Re-serialize to find exact offsets
        ByteBuffer scan = ByteBuffer.wrap(skeleton).order(ByteOrder.LITTLE_ENDIAN);
        scan.getInt(); // magic
        scan.getInt(); // version
        int nodeCount = scan.getInt();
        leafIdx = 0;
        for (int i = 0; i < nodeCount; i++) {
            int flags = scan.getShort() & 0xFFFF;
            int opLen = scan.getShort() & 0xFFFF;
            scan.getInt(); // id
            scan.position(scan.position() + opLen); // skip op tag
            int numDims = scan.getShort() & 0xFFFF;
            scan.position(scan.position() + numDims * 4); // skip shape
            int numInputs = scan.getShort() & 0xFFFF;
            scan.position(scan.position() + numInputs * 4); // skip inputs
            if ((flags & FLAG_HAS_INPUT_SHAPES) != 0) {
                int count = scan.getShort() & 0xFFFF;
                for (int j = 0; j < count; j++) {
                    int slen = scan.getShort() & 0xFFFF;
                    scan.position(scan.position() + slen * 4);
                }
            }
            if ((flags & FLAG_HAS_SCALAR) != 0) scan.getFloat();
            if ((flags & FLAG_HAS_PARAM2) != 0) scan.getFloat();
            if ((flags & FLAG_HAS_DATA) != 0) {
                dataOffsets[leafIdx++] = scan.position(); // offset of data_len field
                int dataLen = scan.getInt() & 0xFFFFFFFF;
                scan.position(scan.position() + dataLen * 4); // skip data (f32)
            }
            if ((flags & FLAG_HAS_INDICES) != 0) {
                int idxLen = scan.getInt();
                scan.position(scan.position() + idxLen * 4);
            }
        }

        return new byte[][] { skeleton, intArrayToByteArray(dataOffsets) };
    }

    /**
     * Build a forward-only skeleton for GPU inference. Same as {@link #buildTraceSkeleton}
     * but uses v2 header format with {@code HEADER_FLAG_FORWARD_ONLY} flag and marks
     * the root node with {@code FLAG_IS_OUTPUT}.
     *
     * <p>The v2 header adds a {@code header_flags} field after {@code num_nodes}:
     * <pre>
     * V1: magic(u32) version(u32) num_nodes(u32)
     * V2: magic(u32) version(u32) num_nodes(u32) header_flags(u32)
     * </pre>
     *
     * @return same format as {@link #buildTraceSkeleton}: {@code [skeleton, dataOffsets]}
     */
    public static byte[][] buildTraceSkeletonForwardOnly(com.yishape.lab.math.autodiff.graph.trace.GraphTrace trace) {
        com.yishape.lab.math.autodiff.graph.trace.TapeOp[] ops = trace.ops();
        java.util.List<RereDiffTensor> leaves = trace.leaves();

        // Build set of op indices that are weight leaves
        java.util.Set<Integer> weightOpIndices = new java.util.HashSet<>();
        java.util.List<Integer> weightLeafIdxList = trace.weightLeafIndices();
        if (weightLeafIdxList != null) {
            int lc = 0;
            for (int i = 0; i < ops.length; i++) {
                if (ops[i].isLeaf()) {
                    if (weightLeafIdxList.contains(lc)) weightOpIndices.add(i);
                    lc++;
                }
            }
        }

        // Count leaves and compute total size
        int leafCount = 0;
        int size = 16; // v2 header: magic(4) + version(4) + num_nodes(4) + header_flags(4)
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafCount < leaves.size()) ? leaves.get(leafCount) : null;
            if (ops[i].isLeaf()) leafCount++;
            size += traceNodeSize(ops[i], leaf);
        }

        int[] dataOffsets = new int[leafCount];
        // V2 wire version (Rust accepts v1, v2, v3)
        final int V2_WIRE_VERSION = 2;
        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        buf.putInt(MAGIC);
        buf.putInt(V2_WIRE_VERSION);
        buf.putInt(ops.length);
        buf.putInt(HEADER_FLAG_FORWARD_ONLY); // v2 header_flags

        int leafIdx = 0;
        for (int i = 0; i < ops.length; i++) {
            RereDiffTensor leaf = (ops[i].isLeaf() && leafIdx < leaves.size()) ? leaves.get(leafIdx) : null;
            boolean isWeight = weightOpIndices.contains(i);
            if (ops[i].isLeaf()) {
                writeTraceNodeSkeletonForwardOnly(buf, ops[i], i, leaf, false, isWeight);
                leafIdx++;
            } else {
                // Mark the last non-leaf node (root/output) with FLAG_IS_OUTPUT
                boolean isRoot = (i == ops.length - 1);
                writeTraceNodeSkeletonForwardOnly(buf, ops[i], i, null, isRoot, false);
            }
        }

        buf.flip();
        byte[] skeleton = toByteArray(buf);

        // Second pass: find the data_len offsets
        ByteBuffer scan = ByteBuffer.wrap(skeleton).order(ByteOrder.LITTLE_ENDIAN);
        scan.getInt(); // magic
        scan.getInt(); // version
        int nodeCount = scan.getInt();
        scan.getInt(); // header_flags (v2)
        leafIdx = 0;
        for (int i = 0; i < nodeCount; i++) {
            int flags = scan.getShort() & 0xFFFF;
            int opLen = scan.getShort() & 0xFFFF;
            scan.getInt(); // id
            scan.position(scan.position() + opLen);
            int numDims = scan.getShort() & 0xFFFF;
            scan.position(scan.position() + numDims * 4);
            int numInputs = scan.getShort() & 0xFFFF;
            scan.position(scan.position() + numInputs * 4);
            if ((flags & FLAG_HAS_INPUT_SHAPES) != 0) {
                int count = scan.getShort() & 0xFFFF;
                for (int j = 0; j < count; j++) {
                    int slen = scan.getShort() & 0xFFFF;
                    scan.position(scan.position() + slen * 4);
                }
            }
            if ((flags & FLAG_HAS_SCALAR) != 0) scan.getFloat();
            if ((flags & FLAG_HAS_PARAM2) != 0) scan.getFloat();
            if ((flags & FLAG_HAS_DATA) != 0) {
                dataOffsets[leafIdx++] = scan.position();
                int dataLen = scan.getInt() & 0xFFFFFFFF;
                scan.position(scan.position() + dataLen * 4); // skip data (f32)
            }
            if ((flags & FLAG_HAS_INDICES) != 0) {
                int idxLen = scan.getInt();
                scan.position(scan.position() + idxLen * 4);
            }
        }

        return new byte[][] { skeleton, intArrayToByteArray(dataOffsets) };
    }

    /** Write one node for forward-only skeleton, with optional FLAG_IS_OUTPUT. */
    private static void writeTraceNodeSkeletonForwardOnly(ByteBuffer buf,
                                                            com.yishape.lab.math.autodiff.graph.trace.TapeOp op,
                                                            int id, RereDiffTensor leaf, boolean isOutput, boolean isWeight) {
        byte[] opBytes = op.opTag().getBytes(StandardCharsets.UTF_8);
        int[] shape = op.shape();
        int[] inputSlots = op.inputs();

        int flags = (op.isLeaf() ? FLAG_IS_LEAF : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA_F32 : 0)
                  | (isWeight ? FLAG_IS_WEIGHT : 0)
                  | (!Double.isNaN(op.scalar()) ? FLAG_HAS_SCALAR : 0)
                  | (!Double.isNaN(op.scalar2()) ? FLAG_HAS_PARAM2 : 0)
                  | (op.indices() != null && op.indices().length > 0 ? FLAG_HAS_INDICES : 0)
                  | (op.hasInputShapes() ? FLAG_HAS_INPUT_SHAPES : 0)
                  | (isOutput ? FLAG_IS_OUTPUT : 0);

        buf.putShort((short) flags);
        buf.putShort((short) opBytes.length);
        buf.putInt(id);
        buf.put(opBytes);
        buf.putShort((short) shape.length);
        for (int d : shape) buf.putInt(d);

        buf.putShort((short) inputSlots.length);
        for (int slot : inputSlots) buf.putInt(slot);

        if (op.hasInputShapes()) {
            buf.putShort((short) inputSlots.length);
            for (int[] inShape : op.inputShapes()) {
                buf.putShort((short) inShape.length);
                for (int d : inShape) buf.putInt(d);
            }
        }

        if (!Double.isNaN(op.scalar())) buf.putDouble(op.scalar());
        if (!Double.isNaN(op.scalar2())) buf.putDouble(op.scalar2());
        if (op.isLeaf()) {
            // Zero leaf data in skeleton — actual data will be overwritten later
            int dataLen = (int) leaf.totalSize();
            buf.putInt(dataLen);
            for (int j = 0; j < dataLen; j++) buf.putFloat(0.0f);
        }
        if (op.indices() != null && op.indices().length > 0) {
            buf.putInt(op.indices().length);
            for (int idx : op.indices()) buf.putInt(idx);
        }
    }

    /** Write one node from its TapeOp, zeroing leaf data (for skeleton building). */
    private static void writeTraceNodeSkeleton(ByteBuffer buf,
                                                com.yishape.lab.math.autodiff.graph.trace.TapeOp op,
                                                int id, RereDiffTensor leaf, boolean isWeight) {
        byte[] opBytes = op.opTag().getBytes(StandardCharsets.UTF_8);
        int[] shape = op.shape();
        int[] inputSlots = op.inputs();

        int flags = (op.isLeaf() ? FLAG_IS_LEAF : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA_F32 : 0)
                  | (isWeight ? FLAG_IS_WEIGHT : 0)
                  | (!Double.isNaN(op.scalar()) ? FLAG_HAS_SCALAR : 0)
                  | (!Double.isNaN(op.scalar2()) ? FLAG_HAS_PARAM2 : 0)
                  | (op.indices() != null && op.indices().length > 0 ? FLAG_HAS_INDICES : 0)
                  | (op.hasInputShapes() ? FLAG_HAS_INPUT_SHAPES : 0);

        buf.putShort((short) flags);
        buf.putShort((short) opBytes.length);
        buf.putInt(id);
        buf.put(opBytes);
        buf.putShort((short) shape.length);
        for (int d : shape) buf.putInt(d);

        buf.putShort((short) inputSlots.length);
        for (int slot : inputSlots) buf.putInt(slot);

        if (op.hasInputShapes()) {
            buf.putShort((short) inputSlots.length);
            for (int[] inShape : op.inputShapes()) {
                buf.putShort((short) inShape.length);
                for (int d : inShape) buf.putInt(d);
            }
        }

        if (!Double.isNaN(op.scalar())) buf.putDouble(op.scalar());
        if (!Double.isNaN(op.scalar2())) buf.putDouble(op.scalar2());
        if (op.isLeaf()) {
            // Zero leaf data in skeleton — actual data will be overwritten later
            int dataLen = (int) leaf.totalSize();
            buf.putInt(dataLen);
            for (int j = 0; j < dataLen; j++) buf.putFloat(0.0f);
        }
        if (op.indices() != null && op.indices().length > 0) {
            buf.putInt(op.indices().length);
            for (int idx : op.indices()) buf.putInt(idx);
        }
    }

    private static byte[] intArrayToByteArray(int[] arr) {
        byte[] result = new byte[arr.length * 4];
        ByteBuffer.wrap(result).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().put(arr);
        return result;
    }

    /** Convert IFloatTensor leaf data to float[] for binary protocol serialization (f32 wire format). */
    private static float[] leafDataToFloat(RereDiffTensor v) {
        return v.value().toFloatArray();
    }

    /** Size of one node serialized from its TapeOp (+ leaf data, if a leaf). */
    private static int traceNodeSize(com.yishape.lab.math.autodiff.graph.trace.TapeOp op,
                                     RereDiffTensor leaf) {
        int s = 2 + 2 + 4; // flags(u16) + op_len(u16) + id(u32)
        byte[] opBytes = op.opTag().getBytes(StandardCharsets.UTF_8);
        s += opBytes.length;
        s += 2; // num_dims (u16)
        s += op.shape().length * 4; // shape (u32[])
        s += 2; // num_inputs (u16)
        s += op.inputs().length * 4; // inputs (u32[])

        if (op.hasInputShapes()) {
            s += 2; // count (u16)
            for (int[] inShape : op.inputShapes()) {
                s += 2 + inShape.length * 4;
            }
        }
        if (!Double.isNaN(op.scalar())) s += 8; // f64 (v2-f32 协议：scalar 恒 f64，防位打包 denormal flush)
        if (!Double.isNaN(op.scalar2())) s += 8; // f64
        if (op.isLeaf()) {
            // Leaf data length is dynamic (weights/input update per step); read from the
            // live leaf's totalSize. Stable within one single-threaded serialize call.
            s += 4 + (int) leaf.totalSize() * 4; // data_len (u32) + data (f32[])
        }
        if (op.indices() != null && op.indices().length > 0) {
            s += 4 + op.indices().length * 4;
        }
        return s;
    }

    /** Write one node from its TapeOp (+ leaf data, if a leaf). Mirrors {@link #writeNode}. */
    private static void writeTraceNode(ByteBuffer buf,
                                        com.yishape.lab.math.autodiff.graph.trace.TapeOp op,
                                        int id, RereDiffTensor leaf) {
        writeTraceNode(buf, op, id, leaf, false);
    }

    private static void writeTraceNode(ByteBuffer buf,
                                        com.yishape.lab.math.autodiff.graph.trace.TapeOp op,
                                        int id, RereDiffTensor leaf, boolean isWeight) {
        byte[] opBytes = op.opTag().getBytes(StandardCharsets.UTF_8);
        int[] shape = op.shape();
        int[] inputSlots = op.inputs();

        int flags = (op.isLeaf() ? FLAG_IS_LEAF : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA : 0)
                  | (op.isLeaf() ? FLAG_HAS_DATA_F32 : 0)
                  | (isWeight ? FLAG_IS_WEIGHT : 0)
                  | (!Double.isNaN(op.scalar()) ? FLAG_HAS_SCALAR : 0)
                  | (!Double.isNaN(op.scalar2()) ? FLAG_HAS_PARAM2 : 0)
                  | (op.indices() != null && op.indices().length > 0 ? FLAG_HAS_INDICES : 0)
                  | (op.hasInputShapes() ? FLAG_HAS_INPUT_SHAPES : 0);

        buf.putShort((short) flags);
        buf.putShort((short) opBytes.length);
        buf.putInt(id);
        buf.put(opBytes);
        buf.putShort((short) shape.length);
        for (int d : shape) buf.putInt(d);

        buf.putShort((short) inputSlots.length);
        for (int slot : inputSlots) buf.putInt(slot);

        if (op.hasInputShapes()) {
            buf.putShort((short) inputSlots.length);
            for (int[] inShape : op.inputShapes()) {
                buf.putShort((short) inShape.length);
                for (int d : inShape) buf.putInt(d);
            }
        }

        if ((flags & FLAG_HAS_SCALAR) != 0) buf.putDouble(op.scalar());
        if ((flags & FLAG_HAS_PARAM2) != 0) buf.putDouble(op.scalar2());
        if ((flags & FLAG_HAS_DATA) != 0) {
            float[] data = leafDataToFloat(leaf);
            buf.putInt(data.length);
            bulkPutFloats(buf, data);
        }
        if ((flags & FLAG_HAS_INDICES) != 0) {
            int[] indices = op.indices();
            buf.putInt(indices.length);
            bulkPutInts(buf, indices);
        }
    }
}
