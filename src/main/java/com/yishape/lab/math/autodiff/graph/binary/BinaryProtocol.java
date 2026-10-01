package com.yishape.lab.math.autodiff.graph.binary;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;


/**
 * Zero-dependency binary graph protocol replacing JSON for GPU/HPC graph execution.
 *
 * <h3>Format (all little-endian)</h3>
 * <pre>
 * Header: u32 magic="YSGP", u32 version=1, u32 num_nodes
 *
 * Per node:
 *   u16 flags   — bit0=has_data, bit1=has_scalar, bit2=has_param2, bit3=has_indices, bit4=is_leaf
 *   u16 op_len  — length of op string in bytes (UTF-8)
 *   u32 id
 *   [op_len] op_string (UTF-8, not null-terminated)
 *   u16 num_dims
 *   [num_dims × u32] shape
 *   u16 num_inputs
 *   [num_inputs × u32] inputs (refer to other nodes by id)
 *   if has_scalar: f32 (IEEE 754 single precision)
 *   if has_param2: f32
 *   if has_data: u32 data_len, [data_len × f32]
 *   if has_indices: u32 indices_len, [indices_len × i32]
 *
 * Result (Rust→Java):
 *   f32 loss
 *   u32 num_grads
 *   for each: u32 grad_len, [grad_len × f32]
 * </pre>
 *
 * <h3>Key advantages over JSON</h3>
 * - scalar params stored as f32 (4 bytes) — half the wire size of f64
 * - No string parsing overhead → 10-100× faster
 * - Fixed offsets for fast field access
 * - No NaN/Infinity serialization issues
 * - Zero external dependencies
 */
public final class BinaryProtocol {

    /** Magic number: "YSGP" in little-endian ASCII */
    public static final int MAGIC = 0x50535359;

    /** Current protocol version we can read (supports V1-V2). */
    public static final int VERSION = 2;

    /** Oldest protocol version we can read. */
    public static final int MIN_SUPPORTED_VERSION = 1;

    /**
     * Wire format version actually written. Fixed at 1 (GPU/HPC Rust parsers
     * reject version != 1; the V2 opt-in was a dead path — see
     * {@link TensorBinaryProtocol#WIRE_VERSION}). Retained as a constant for
     * callers that read it.
     */
    public static final int WIRE_VERSION = 1;

    // Flag bits
    public static final int FLAG_HAS_DATA    = 1 << 0;
    public static final int FLAG_HAS_SCALAR  = 1 << 1;
    public static final int FLAG_HAS_PARAM2  = 1 << 2;
    public static final int FLAG_HAS_INDICES = 1 << 3;
    public static final int FLAG_IS_LEAF     = 1 << 4;

    private BinaryProtocol() {}

    // ── Result Serialization ──

    /**
     * Serializes graph execution result (loss + gradients) into a binary buffer.
     */
    public static ByteBuffer serializeResult(double loss, List<double[]> grads) {
        int size = 4 + 4; // loss (f32) + num_grads (u32)
        for (double[] g : grads) {
            size += 4 + g.length * 4; // grad_len (u32) + data (f32[])
        }

        ByteBuffer buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN);
        buf.putFloat((float) loss);
        buf.putInt(grads.size());
        for (double[] g : grads) {
            buf.putInt(g.length);
            for (double v : g) buf.putFloat((float) v);
        }
        buf.flip();
        return buf;
    }

    // ── Header Validation ──

    /**
     * Validates a YSGP binary buffer header (magic + version).
     * Call before {@link #deserializeResult} to fail-fast on corrupt/mismatched data.
     *
     * @throws ProtocolVersionException if magic or version is unsupported
     */
    public static void validateHeader(ByteBuffer buf) {
        buf.order(ByteOrder.LITTLE_ENDIAN);
        int magic = buf.getInt();
        if (magic != MAGIC) {
            throw new ProtocolVersionException(
                String.format("Invalid YSGP magic: expected 0x%08X, got 0x%08X", MAGIC, magic));
        }
        int version = buf.getInt();
        if (version < MIN_SUPPORTED_VERSION || version > VERSION) {
            throw new ProtocolVersionException(
                String.format("Unsupported YSGP protocol version %d (supported: %d-%d)",
                    version, MIN_SUPPORTED_VERSION, VERSION));
        }
    }

    /**
     * Thrown when a YSGP binary buffer has an unsupported magic or version.
     */
    public static final class ProtocolVersionException extends IllegalArgumentException {
        public ProtocolVersionException(String message) { super(message); }
    }

    // ── Result Deserialization ──

    /**
     * Parses a binary result buffer into loss + gradients.
     * Used on the Java side to read GPU/HPC results.
     */
    public static GraphResult deserializeResult(ByteBuffer buf) {
        buf.order(ByteOrder.LITTLE_ENDIAN);
        // M1: bound-check before any allocation. A malformed/hostile buffer (or a
        // truncated native result) must not trigger OOM via new float[hugeLen] nor
        // throw a raw BufferUnderflowException. Minimum valid payload = loss(f32=4)+numGrads(u32=4).
        // On any violation return a NaN-loss empty result so callers' NaN fallback fires.
        if (buf.remaining() < 8) {
            return new GraphResult(Float.NaN, List.of(), null);
        }
        float loss = buf.getFloat();
        int numGrads = buf.getInt();
        if (numGrads < 0 || (long) numGrads * 4L > buf.remaining()) {
            // Each grad needs at least its 4-byte length field; reject absurd counts.
            return new GraphResult(Float.NaN, List.of(), null);
        }
        List<float[]> grads = new ArrayList<>(Math.min(numGrads, 1024));
        for (int i = 0; i < numGrads; i++) {
            if (buf.remaining() < 4) {
                return new GraphResult(Float.NaN, List.of(), null);
            }
            int len = buf.getInt();
            if (len < 0 || (long) len * 4L > buf.remaining()) {
                return new GraphResult(Float.NaN, List.of(), null);
            }
            float[] g = new float[len];
            for (int j = 0; j < len; j++) g[j] = buf.getFloat();
            grads.add(g);
        }
        return new GraphResult(loss, grads, null);
    }

    /**
     * Parses a binary result buffer into loss + gradients + optional GPU buffer IDs.
     *
     * <p>Supports two formats:
     * <ul>
     *   <li>Standard: [loss_f32][num_grads_u32][grad_len_u32 grad_data...]...</li>
     *   <li>Extended: [loss_f32][num_grads_u32][has_buf_ids_u8=1][grad_len_u32 grad_data... buf_id_u64]...</li>
     * </ul>
     *
     * <p>The extended format is returned when the GPU has persistent weight buffers.
     * The buffer IDs allow Java to call {@code gpu_update_leaf_buffers} after the
     * optimizer step, avoiding full graph re-serialization.</p>
     */
    public static GraphResult deserializeResultExtended(ByteBuffer buf) {
        buf.order(ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 8) { // loss(f32=4) + numGrads(u32=4)
            return new GraphResult(Float.NaN, List.of(), null);
        }
        float loss = buf.getFloat();
        int numGrads = buf.getInt();
        if (numGrads < 0 || (long) numGrads * 4L > buf.remaining()) {
            return new GraphResult(Float.NaN, List.of(), null);
        }

        // M38: this method handles the EXTENDED format only (Rust serialize_result_with_buf_ids
        // writes has_buf_ids=1 after num_grads). The previous peek-guess (position byte == 1)
        // misfired whenever a standard-format first grad length had low byte 1. Standard
        // results go through deserializeResult (no flag byte).
        boolean hasBufIds = buf.remaining() > 0 && buf.get() == 1;
        // Standard format (has_buf_ids=0): no buf IDs, grad data follows immediately
        // Extended format (has_buf_ids=1): each grad is followed by a u64 buf ID

        List<float[]> grads = new ArrayList<>(Math.min(numGrads, 1024));
        long[] bufIds = hasBufIds ? new long[numGrads] : null;

        for (int i = 0; i < numGrads; i++) {
            if (buf.remaining() < 4) {
                return new GraphResult(Float.NaN, List.of(), null);
            }
            int len = buf.getInt();
            if (len < 0 || (long) len * 4L > buf.remaining()) {
                return new GraphResult(Float.NaN, List.of(), null);
            }
            float[] g = new float[len];
            for (int j = 0; j < len; j++) g[j] = buf.getFloat();
            grads.add(g);

            // Read buffer ID in extended format
            if (hasBufIds) {
                if (buf.remaining() < 8) {
                    return new GraphResult(loss, grads, null); // partial: no buf IDs
                }
                bufIds[i] = buf.getLong();
            }
        }
        return new GraphResult(loss, grads, bufIds);
    }

    /**
     * Result of graph execution: loss value, per-leaf gradients, and optional
     * GPU buffer IDs for weight leaves (when persistent weight optimization is active).
     *
     * @param loss   the scalar loss value
     * @param grads  per-leaf gradient arrays (aligned with graph leaves)
     * @param bufIds GPU buffer IDs for weight leaves, or null if not available.
     *               When non-null, length equals {@code grads.size()}.
     *               Java uses these to call {@code gpu_update_leaf_buffers} after
     *               the optimizer step, avoiding full graph re-serialization.
     */
    public record GraphResult(float loss, List<float[]> grads, long[] bufIds) {}

    // ── Forward-Only Result Deserialization ──

    /**
     * Result of forward-only graph execution (inference).
     * Contains only the output tensor data — no loss, no gradients.
     *
     * <p>Wire format (all little-endian):
     * <pre>
     *   u32 num_outputs
     *   for each output:
     *     u32 node_id
     *     u32 data_len
     *     [data_len × f32] data
     * </pre>
     *
     * @param outputData the flattened output tensor data
     * @param outputShape the output tensor shape (set by caller based on model knowledge)
     */
    public record ForwardResult(float[] outputData, int[] outputShape) {}

    /**
     * Parses a forward-only result buffer from GPU execution.
     *
     * <p>The forward-only format is different from the training format:
     * <ul>
     *   <li>Training: {@code f32 loss, u32 num_grads, [u32 grad_len, f32[] grad]...}</li>
     *   <li>Forward-only: {@code u32 num_outputs, [u32 node_id, u32 len, f32[] data]...}</li>
     * </ul>
     *
     * @param resultBytes raw bytes from GPU execution
     * @return parsed result, or {@code null} on malformed data
     */
    public static ForwardResult deserializeForwardResult(byte[] resultBytes) {
        if (resultBytes == null || resultBytes.length < 4) {
            return null;
        }
        ByteBuffer buf = ByteBuffer.wrap(resultBytes).order(ByteOrder.LITTLE_ENDIAN);
        if (buf.remaining() < 4) return null;
        int numOutputs = buf.getInt();
        if (numOutputs <= 0 || numOutputs > 1024) return null;

        // Read the first output (the model output node)
        if (buf.remaining() < 8) return null; // nodeId(4) + len(4)
        int nodeId = buf.getInt();
        int dataLen = buf.getInt();
        if (dataLen <= 0 || (long) dataLen * 4L > buf.remaining()) return null;

        float[] data = new float[dataLen];
        for (int i = 0; i < dataLen; i++) {
            data[i] = buf.getFloat();
        }
        return new ForwardResult(data, null);
    }

    // ── Helpers for Rust FFI compatibility ──

    /**
     * Converts a direct ByteBuffer to a byte array for JNI/FFM transfer.
     * The buffer position is reset after this call.
     */
    public static byte[] toByteArray(ByteBuffer buf) {
        byte[] bytes = new byte[buf.remaining()];
        buf.get(bytes);
        buf.rewind();
        return bytes;
    }
}
