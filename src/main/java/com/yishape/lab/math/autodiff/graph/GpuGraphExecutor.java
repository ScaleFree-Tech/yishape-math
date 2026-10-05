package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.graph.binary.BinaryProtocol;
import com.yishape.lab.math.autodiff.graph.binary.TensorBinaryProtocol;
import com.yishape.lab.math.autodiff.graph.trace.GraphTrace;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.gpu.GpuConfig;
import com.yishape.lab.util.YishapeLogger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;

/**
 * GPU graph-level execution. Exports the autodiff graph to JSON,
 * executes on GPU via wgpu, and applies gradients to leaf nodes.
 * Mirrors {@link HpcGraphExecutor} but delegates to GPU runtime.
 */
public final class GpuGraphExecutor {

    private static final YishapeLogger log = YishapeLogger.getLogger(GpuGraphExecutor.class);

    // GPU-side Adam optimizer hyperparameters (default values, can be overridden via system properties)
    private static final float ADAM_LR = Float.parseFloat(System.getProperty("yishape.gpu.adam.lr", "0.001"));
    private static final float ADAM_BETA1 = Float.parseFloat(System.getProperty("yishape.gpu.adam.beta1", "0.9"));
    private static final float ADAM_BETA2 = Float.parseFloat(System.getProperty("yishape.gpu.adam.beta2", "0.999"));
    private static final float ADAM_EPS = Float.parseFloat(System.getProperty("yishape.gpu.adam.eps", "1e-8"));

    /** Graphs with more nodes than this threshold should use binary protocol, not JSON. */
    public static final int BINARY_THRESHOLD = 500;

    /**
     * Default minimum total leaf-element count for GPU execution. Graphs whose sum
     * of leaf-tensor sizes falls below this skip GPU to avoid kernel-launch and
     * serialization overhead dominating compute time.
     *
     * <p>The <strong>live</strong> threshold is read dynamically from the
     * {@code yishape.gpu.minElements} system property on each call via
     * {@link #minElements()}, so it can be changed at runtime (e.g. by tests via
     * {@code System.setProperty}) regardless of when this class is first loaded.
     *
     * <p>Prior to 2026-07-08 this was 1_000 and counted all intermediate tensors,
     * not just leaves. That let through graphs with many tiny ops (e.g. 640-node
     * LSTM unrolling) whose total element sum was inflated by intermediates while
     * the actual GPU data transfer was negligible.</p>
     */
    public static final int MIN_ELEMENTS = 10_000;

    /**
     * Live GPU min-elements threshold, read from {@code yishape.gpu.minElements}
     * on every call (default {@link #MIN_ELEMENTS}). Reading dynamically — rather
     * than baking the value into a {@code static final} field at class-load time —
     * ensures that runtime {@code System.setProperty} calls take effect even when
     * another class triggered this class's initialization first. (Baking the value
     * caused cross-test-class failures: a test's {@code @BeforeAll} that set the
     * property was silently ignored if the class had already loaded.)
     */
    public static int minElements() {
        return Math.max(0, Integer.getInteger("yishape.gpu.minElements", MIN_ELEMENTS));
    }

    /**
     * Enables verbose graph-level debug output (ops, shapes, params per node).
     * Read dynamically from {@code -Dyishape.gpu.verbose=true} so runtime changes
     * take effect regardless of class-load order.
     */
    private static boolean isVerbose() {
        return Boolean.getBoolean("yishape.gpu.verbose");
    }

    // --- GPU failure cooldown (per-thread, prevents cross-thread pollution) ---
    private static final int COOLDOWN_THRESHOLD = 3;
    private static final int COOLDOWN_STEPS = 100;
    private static final ThreadLocal<int[]> GPU_COOLDOWN =
        ThreadLocal.withInitial(() -> new int[]{0, 0}); // [0]=failures, [1]=remaining

    /** Tracks which unsupported ops have already been reported to stderr, to suppress duplicates. */
    private static final java.util.Set<String> REPORTED_UNSUPPORTED_OPS = java.util.concurrent.ConcurrentHashMap.newKeySet();
    /** Track whether we've already warned about GPU being unavailable/disabled (once per JVM). */
    private static volatile boolean GPU_UNAVAILABLE_WARNED = false;
    private static volatile boolean GPU_COOLDOWN_WARNED = false;
    private static volatile boolean GPU_BINARY_FAIL_WARNED = false;
    private static volatile boolean GPU_JSON_FAIL_WARNED = false;
    private static volatile boolean GPU_RESULT_FAIL_WARNED = false;

    /**
     * Ops supported in tensor-native GPU execution.
     * Reference: GraphOpSchema.Gpu.SUPPORTED.
     * NOTE: Ops NOT yet implemented in Rust GPU: reciprocal, scatter, narrow,
     * batchNorm (1D; only batchNorm2d is supported). Adding them here before
     * Rust supports them causes "unsupported forward op: <op>" worker errors
     * and NaN GPU results.
     * rsubScalar and rdivScalar were added to Rust GPU (2026-06).
     * expand, permute and slice were recently added (2026-06-16) — see Rust
     * gpu_worker graph.rs forward_dispatch/backward_dispatch for implementations.
     */
    private static final HashSet<String> TENSOR_SUPPORTED_OPS = new HashSet<>(GraphOpSchema.Gpu.SUPPORTED);

    // --- GPU binary skeleton cache (per-thread, same pattern as HpcGraphExecutor) ---
    private static final ThreadLocal<GpuCacheEntry> GPU_CACHE =
        ThreadLocal.withInitial(GpuCacheEntry::new);

    static final class GpuCacheEntry {
        int structureHash = 0;
        long structureHash64 = 0L; // M2: authoritative key — guards the int hash against collisions
        TensorBinaryProtocol.CachedGraph cachedGraph = null;

        void invalidate() {
            structureHash = 0;
            structureHash64 = 0L;
            cachedGraph = null;
        }
    }

    // --- Trace skeleton cache (per-thread) ---
    // Caches the binary skeleton from serializeFromTrace so subsequent steps
    // only overwrite leaf data (~0.1ms) instead of full re-serialization (~30ms).
    private static final ThreadLocal<TraceCacheEntry> TRACE_CACHE =
        ThreadLocal.withInitial(TraceCacheEntry::new);

    static final class TraceCacheEntry {
        long structureHash64 = 0L;
        byte[] skeleton = null;       // binary topology without leaf data
        int[] dataOffsets = null;     // byte offsets of each leaf's data_len field
        int leafCount = 0;

        void invalidate() {
            structureHash64 = 0L;
            skeleton = null;
            dataOffsets = null;
            leafCount = 0;
        }

        /** Clone skeleton and overwrite leaf data at cached offsets. */
        byte[] updateLeafData(java.util.List<RereDiffTensor> leaves) {
            if (skeleton == null || leaves.size() != leafCount) return null;
            byte[] buf = skeleton.clone();
            for (int i = 0; i < leaves.size(); i++) {
                RereDiffTensor leaf = leaves.get(i);
                float[] fdata = leaf.value().toFloatArray();
                float[] data = new float[fdata.length];
                for (int j = 0; j < fdata.length; j++) data[j] = fdata[j];
                int off = dataOffsets[i];
                int dataEnd = off + 4 + data.length * 4; // f32 skeleton slots (M39: was *8 from the f64 era)
                if (dataEnd > buf.length) return null; // size increased, invalidate
                // Read the original data length from the skeleton to detect batch size changes.
                // The skeleton preserves shapes from the initial capture — if the data length
                // differs, the binary graph would have mismatched shapes vs data, causing the
                // Rust HIT path to run with wrong buffer sizes.
                int originalDataLen = java.nio.ByteBuffer.wrap(buf, off, 4)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN).getInt();
                if (data.length > originalDataLen) {
                    // Data grew — skeleton buffer is too small, invalidate
                    return null;
                }
                // When data.length < originalDataLen (e.g., last batch has fewer samples),
                // the skeleton buffer has enough space. Write the new data_len and data;
                // the Rust batch dimension correction will fix stale shapes.
                // When data.length == originalDataLen, normal path (no shape mismatch).
                java.nio.ByteBuffer.wrap(buf, off, 4)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(data.length);
                java.nio.ByteBuffer db = java.nio.ByteBuffer.wrap(buf, off + 4, data.length * 4) // f32 slots (M39)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                db.asFloatBuffer().put(data);
            }
            return buf;
        }
    }

    // Tensor thread locals
    private static final ThreadLocal<ArrayList<RereDiffTensor>> TENSOR_TOPO =
        ThreadLocal.withInitial(ArrayList::new);
    private static final ThreadLocal<HashSet<RereDiffTensor>> TENSOR_VISITED =
        ThreadLocal.withInitial(HashSet::new);

    private GpuGraphExecutor() {}

    /**
     * Attempt GPU graph execution for a tensor-based computation graph, returning
     * the loss and per-leaf gradients WITHOUT mutating the live graph — the
     * pure (copy-on-execute) entry point. The native run snapshots the graph and
     * is a pure function of it; applying the returned gradients is a separate,
     * explicit step ({@link RereDiffTensor#applyNativeGrads}).
     *
     * <p>Because the live graph is left intact, a {@code null} return (native
     * unavailable or failed) lets the caller fall back to {@code loss.backward()}
     * on the very same graph, and shared/reused leaves are never polluted by a
     * detach side-effect. This is the contract that makes native graph execution
     * safe to leave ON in training.
     *
     * @param root the tensor graph root node
     * @return the loss + aligned per-leaf gradients, or {@code null} if GPU is
     *         unavailable or execution failed (caller falls back to CPU backward)
     */
    public static NativeGraphResult tryExecutePure(RereDiffTensor root) {
        return tryExecutePureInternal(root);
    }

    /** Vector overload — delegates to the tensor via {@link RereDiffVector#tensor}. */
    public static NativeGraphResult tryExecutePure(RereDiffVector root) {
        return tryExecutePure(root.tensor);
    }

    /**
     * Phase 6.6a — replay native GPU execution from a pre-recorded {@link GraphTrace},
     * skipping the per-step eager graph walk ({@code buildTopo}), structure-hash recompute,
     * shape validation, and node allocation. The trace carries the topology; only current
     * leaf data is read at serialize time.
     *
     * <p>Like {@link #tryExecutePure(RereDiffTensor)}, this is PURE: it does not call
     * {@code accGrad} and does not mutate the live graph. The caller applies the returned
     * grads explicitly via {@link RereDiffTensor#applyNativeGrads}.
     *
     * <p>The trace is assumed trusted (passed warmup validation against eager CPU). No
     * re-validation of supported-ops / shapes is done here — those are topology-invariant
     * and were checked at record/warmup time. Returns {@code null} when GPU is unavailable
     * or execution fails (caller falls back to eager).
     *
     * @param trace a trace previously recorded from an intact graph of the current topology
     * @return the loss + aligned per-leaf gradients, or {@code null} on unavailability/failure
     */
    public static NativeGraphResult tryExecutePureFromTrace(GraphTrace trace) {
        return tryExecutePureFromTrace(trace, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, false);
    }

    /**
     * Replay native GPU execution, optionally skipping GPU-side Adam.
     * @param skipAdam if {@code true}, skip GPU Adam (used during warmup to avoid dual-optimizer conflict)
     */
    public static NativeGraphResult tryExecutePureFromTrace(GraphTrace trace, boolean skipAdam) {
        return tryExecutePureFromTrace(trace, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, skipAdam);
    }

    /**
     * Replay native GPU execution with custom Adam hyperparameters (Adam always enabled).
     */
    public static NativeGraphResult tryExecutePureFromTrace(GraphTrace trace,
            float lr, float beta1, float beta2, float eps) {
        return tryExecutePureFromTrace(trace, lr, beta1, beta2, eps, false);
    }

    /**
     * Replay native GPU execution from a pre-recorded {@link GraphTrace} with custom Adam hyperparameters.
     * Used by Trainer to pass the optimizer's learning rate instead of the default.
     *
     * @param skipAdam if {@code true}, skip GPU-side Adam and return gradients only.
     *                 Used during trace warmup to avoid dual-optimizer conflict (GPU Adam
     *                 updates trace leaves while CPU Adam updates Parameter.data separately).
     */
    public static NativeGraphResult tryExecutePureFromTrace(GraphTrace trace,
            float lr, float beta1, float beta2, float eps, boolean skipAdam) {
        if (log.isDebugEnabled()) {
            log.debug("tryExecutePureFromTrace: ops={} leaves={}", trace.ops().length, trace.leafCount());
        }
        if (!GpuConfig.allowWholeGraphAttempts()) { return null; }
        if (!GpuOptionalRuntime.isGpuAvailable()) { return null; }

        int[] cd = GPU_COOLDOWN.get();
        if (cd[1] > 0) {
            cd[1]--;
            return null;
        }

        // L15: FloatDiffTensor master weights (floatValue) must be copied into value()
        // before any serialization — the trace path never synced, so native execution
        // read stale weights whenever the optimizer had updated only the master copy.
        com.yishape.lab.math.autodiff.impl.FloatDiffTensor.syncFloatLeaves(trace.leaves());

        // P1 Fast Path: If GPU cache is warm, bypass full serialization+parse.
        // Extract ALL leaf data (concatenated) and call the cached step FFI.
        // This eliminates: (1) skeleton clone + leaf data overwrite, (2) FFI byte transfer,
        // (3) graph parsing on the Rust side.
        if (GpuOptionalRuntime.isGpuCacheWarm()) {
            java.util.List<RereDiffTensor> leaves = trace.leaves();
            if (!leaves.isEmpty()) {
                // Concatenate ALL leaf data into one array (in leaf order)
                long t0 = System.nanoTime();
                float[] allLeafData = concatenateAllLeafData(leaves);
                long t1 = System.nanoTime();

                // Try GPU-side Adam first (highest performance path).
                // loss_only=false: GPU returns loss + updated weight leaf data.
                // We sync weights back to Java trace leaves so they stay fresh
                // (needed when GPU Adam fails later and falls back to trace path).
                // SKIP during warmup: GPU Adam would update trace leaves while CPU Adam
                // updates Parameter.data separately → dual-optimizer conflict.
                if (skipAdam) {
                    if (log.isDebugEnabled()) log.debug("tryExecutePureFromTrace: skipAdam=true, skipping GPU Adam");
                } else {
                byte[] adamRaw = GpuOptionalRuntime.tryExecuteCachedStepWithAdamRaw(
                    allLeafData, lr, beta1, beta2, eps, false);
                long t2 = System.nanoTime();
                if (adamRaw != null && adamRaw.length >= 8) {
                    java.nio.ByteBuffer adamBuf = java.nio.ByteBuffer.wrap(adamRaw)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                    // M37: Rust serialize_result writes loss as f64 (8 bytes) — reading it as
                    // f32 desynchronized the whole buffer (leafSize parsed from loss high bits).
                    float adamLoss = (float) adamBuf.getDouble();

                    if (Float.isNaN(adamLoss) || Float.isInfinite(adamLoss)) {
                        log.warn("GPU Adam: loss is NaN/Inf, falling back to CPU path");
                        // Fall through to standard cached step
                    } else {
                        // Parse weight data from GPU and refresh trace weight leaves.
                        // Binary format (Rust): [loss:8 f64] [leaf0_size:4] [leaf0_data: f64×size] ...
                        // Rust returns data for weight leaves in the order of weight_leaf_indices.
                        // Use trace.weightLeafIndices() to map back to correct trace leaves.
                        java.util.List<Integer> weightIndices = getWeightLeafIndices(trace);
                        int nWeightLeaves = weightIndices.size();
                        int parsedCount = 0;
                        if (nWeightLeaves == 0) {
                            // No weight metadata: GPU-Adam result cannot be synced back to Java.
                            // Do NOT report success — fall through to CPU path so Java weights
                            // stay authoritative (GPU weights are overwritten on next upload).
                            log.warn("GPU Adam: trace has no weightLeafIndices metadata — cannot sync weights, using CPU path");
                        } else {
                        if (adamBuf.remaining() >= 4) {
                            try {
                                for (int wi = 0; wi < nWeightLeaves; wi++) {
                                    if (adamBuf.remaining() < 4) break;
                                    int leafSize = adamBuf.getInt();
                                    if (leafSize <= 0 || adamBuf.remaining() < leafSize * 8L) break;
                                    float[] weightData = new float[leafSize];
                                    for (int k = 0; k < leafSize; k++) {
                                        weightData[k] = (float) adamBuf.getDouble();
                                    }
                                    // Refresh the trace leaf's backing data in-place (zero-alloc)
                                    int leafIdx = weightIndices.get(wi);
                                    leaves.get(leafIdx).refreshLeafData(weightData);
                                    parsedCount++;
                                }
                            } catch (Exception e) {
                                log.warn("GPU Adam: failed to parse weight data", e);
                            }
                        }
                        if (parsedCount < nWeightLeaves) {
                            // Partial sync is NOT success: some weights stale in Java while
                            // optimizer state advanced on GPU → silent train/eval divergence.
                            log.warn("GPU Adam: weight sync incomplete {}/{} — using CPU path", parsedCount, nWeightLeaves);
                        } else {
                        if (log.isInfoEnabled()) {
                            log.info("GPU P1 Adam timing: concat={}ms ffi+exec={}ms total={}ms loss={} weights_synced={}/{}",
                                (t1-t0)/1e6, (t2-t1)/1e6, (t2-t0)/1e6, adamLoss, parsedCount, nWeightLeaves);
                        }
                        GPU_COOLDOWN.get()[0] = 0;
                        GPU_COOLDOWN_WARNED = false;
                        // Return result with loss only — no gradients needed (Adam ran on GPU).
                        // Use empty grads list to signal GPU-Adam path to caller.
                        return new NativeGraphResult(adamLoss, new java.util.ArrayList<>(leaves),
                            java.util.Collections.emptyList(), null, true);
                        }
                        }
                    }
                }
                } // end if (!skipAdam)

                // Fall back to standard cached step (returns full gradients)
                byte[] resultBytes = GpuOptionalRuntime.tryExecuteCachedStep(allLeafData, false);
                long t3 = System.nanoTime();
                if (resultBytes != null && resultBytes.length > 0) {
                    // Quick pre-check: verify grad count matches leaf count before full parse.
                    // This avoids the expensive parseResultFromBytes when the cache is stale.
                    java.nio.ByteBuffer peek = java.nio.ByteBuffer.wrap(resultBytes)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN);
                    if (peek.remaining() >= 12) {
                        peek.getFloat(); // skip loss
                        int numGrads = peek.getInt();
                        if (numGrads == leaves.size()) {
                            NativeGraphResult r = parseResultFromBytes(leaves, resultBytes);
                            long t4 = System.nanoTime();
                            if (log.isInfoEnabled()) {
                                log.info("GPU P1 timing: concat={}ms ffi+exec={}ms parse={}ms total={}ms resultBytes={}",
                                    (t1-t0)/1e6, (t3-t1)/1e6, (t4-t3)/1e6, (t4-t0)/1e6, resultBytes.length);
                            }
                            if (r != null) {
                                GPU_COOLDOWN.get()[0] = 0;
                                GPU_COOLDOWN_WARNED = false;
                                return r;
                            }
                        } else if (log.isDebugEnabled()) {
                            log.debug("tryExecutePureFromTrace: cached step grad count {} != leaf count {} — cache stale, using full path",
                                numGrads, leaves.size());
                        }
                    }
                }
                // Cached step failed (cache invalidated, size mismatch, etc.)
                // Fall through to the full serialization path below.
                if (log.isDebugEnabled()) {
                    log.debug("tryExecutePureFromTrace: cached step failed, falling back to full path");
                }
            }
        }

        long tFullStart = System.nanoTime();
        byte[] data;
        try {
            // Use skeleton cache: on first call, build skeleton (topology without leaf data)
            // and record leaf data offsets. On subsequent calls, clone skeleton and overwrite
            // only leaf data (~0.1ms vs ~30ms for full re-serialization).
            TraceCacheEntry tce = TRACE_CACHE.get();
            long hash64 = trace.structureHash64();

            // Try cached skeleton first
            if (tce.skeleton != null && tce.structureHash64 == hash64) {
                data = tce.updateLeafData(trace.leaves());
            } else {
                data = null;
            }

            // Cache miss or invalidation — build fresh skeleton
            if (data == null) {
                byte[][] skeletonAndOffsets = TensorBinaryProtocol.buildTraceSkeleton(trace);
                tce.skeleton = skeletonAndOffsets[0];
                tce.dataOffsets = byteArrayToIntArray(skeletonAndOffsets[1]);
                tce.structureHash64 = hash64;
                tce.leafCount = trace.leaves().size();
                data = tce.updateLeafData(trace.leaves());
                if (data == null) {
                    // Fallback: full serialization (shouldn't happen after fresh skeleton build)
                    data = TensorBinaryProtocol.serializeFromTrace(trace, trace.weightLeafIndices());
                }
            }
        } catch (Exception e) {
            if (log.isDebugEnabled()) log.debug("GPU serializeFromTrace failed", e);
            trackGpuFailure();
            TRACE_CACHE.get().invalidate();
            return null;
        }
        long tSer = System.nanoTime();
        NativeGraphResult r = executeBinaryFromTrace(trace.leaves(), data);
        long tExec = System.nanoTime();
        if (log.isInfoEnabled()) {
            log.info("GPU full path timing: serialize={}ms exec+parse={}ms total={}ms dataLen={}",
                (tSer - tFullStart) / 1e6, (tExec - tSer) / 1e6,
                (tExec - tFullStart) / 1e6, data.length);
        }
        if (r != null) {
            GPU_COOLDOWN.get()[0] = 0;
            GPU_COOLDOWN_WARNED = false;
        }
        return r;
    }

    private static int[] byteArrayToIntArray(byte[] bytes) {
        int[] result = new int[bytes.length / 4];
        java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(result);
        return result;
    }

    /**
     * Get the ordered list of weight leaf indices from the trace.
     * Returns empty list when the trace has no weight metadata — GPU-Adam is
     * then skipped entirely. The previous positional heuristic [1..N-2] could
     * mark the target leaf as a weight and silently overwrite training labels.
     */
    private static java.util.List<Integer> getWeightLeafIndices(GraphTrace trace) {
        java.util.List<Integer> indices = trace.weightLeafIndices();
        if (indices != null && !indices.isEmpty()) {
            return indices;
        }
        // No metadata: do NOT guess. Empty list disables GPU-Adam (nWeightLeaves==0).
        return java.util.Collections.emptyList();
    }

    /** Concatenate all leaf data into one double[] array (in leaf list order). */
    // Cached leaf data for loss_only mode: avoids re-reading stale weight data every step.
    // Thread-confined (M26): a static shared array let concurrent training threads overwrite
    // each other's leaf data (sample/weight mismatch) — same isolation as GPU_CACHE/TRACE_CACHE.
    private static final ThreadLocal<float[]> CACHED_LEAF_DATA = new ThreadLocal<>();
    private static final ThreadLocal<int[]> CACHED_LEAF_COUNT = ThreadLocal.withInitial(() -> new int[]{0});

    /**
     * Concatenate all leaf data into one array, reusing a cached array to avoid allocation.
     *
     * <p><b>Important:</b> ALL leaf data is refreshed every step — not just the first leaf.
     * The trace contains input, target, and weight leaves. Both input and target change every
     * step. The Rust side uploads ALL input_leaf_set data (input + target) to GPU buffers.
     * Weight leaf data in this array is stale (GPU Adam updates weights on GPU, not in Java),
     * but the Rust code correctly skips uploading weight leaves.
     */
    private static float[] concatenateAllLeafData(java.util.List<RereDiffTensor> leaves) {
        int totalLen = 0;
        for (int i = 0; i < leaves.size(); i++) {
            totalLen += (int) leaves.get(i).totalSize();
        }

        // Reuse cached array if size matches (same topology) — avoids allocation
        float[] result;
        float[] cachedLeafData = CACHED_LEAF_DATA.get();
        int cachedLeafCount = CACHED_LEAF_COUNT.get()[0];
        if (cachedLeafData != null && cachedLeafData.length == totalLen && cachedLeafCount == leaves.size()) {
            result = cachedLeafData;
        } else {
            result = new float[totalLen];
            CACHED_LEAF_DATA.set(result);
            CACHED_LEAF_COUNT.get()[0] = leaves.size();
        }

        // Refresh ALL leaf data every step. Both input and target change each step;
        // weight data is stale but Rust ignores it (only uploads input_leaf_set nodes).
        int offset = 0;
        for (RereDiffTensor leaf : leaves) {
            float[] data = getLeafData(leaf);
            System.arraycopy(data, 0, result, offset, data.length);
            offset += data.length;
        }
        return result;
    }

    /**
     * Get leaf data array without cloning. Uses getStorageData() (zero-alloc)
     * when the tensor owns its data, falls back to toDoubleArray() for views.
     */
    private static float[] getLeafData(RereDiffTensor leaf) {
        float[] fdata = leaf.value().toFloatArray();
        float[] data = new float[fdata.length];
        for (int i = 0; i < fdata.length; i++) data[i] = fdata[i];
        return data;
    }

    /**
     * Send trace-serialized binary data to GPU and parse the result. Pure variant of
     * {@link #executeBinaryAndCollectGrads} for the traced path — no cache interaction
     * (the trace IS the cache). Validates grad count/length against the trace's leaves.
     */
    private static NativeGraphResult executeBinaryFromTrace(
            java.util.List<RereDiffTensor> leaves, byte[] data) {
        if (log.isDebugEnabled()) {
            log.debug("GPU trace binary serialized {} leaves, {} bytes", leaves.size(), data.length);
        }
        byte[] resultBytes = GpuOptionalRuntime.tryExecuteGraphBinary(data);
        if (resultBytes == null || resultBytes.length == 0) {
            log.debug("GPU trace binary execution returned null/empty result");
            trackGpuFailure();
            return null;
        }
        java.nio.ByteBuffer resultBuf = java.nio.ByteBuffer.wrap(resultBytes)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        var parsed = BinaryProtocol.deserializeResultExtended(resultBuf);
        float loss = parsed.loss();
        if (Float.isNaN(loss)) {
            trackGpuFailure();
            return null;
        }
        java.util.List<float[]> grads = parsed.grads();
        if (grads.size() != leaves.size()) {
            log.warn("GPU trace grad count mismatch: got {} expected {}",
                grads.size(), leaves.size());
            trackGpuFailure();
            return null;
        }
        for (int i = 0; i < grads.size(); i++) {
            long leafSize = leaves.get(i).totalSize();
            if (grads.get(i).length != leafSize) {
                log.warn("GPU trace gradient length mismatch at leaf {}: got {} expected {}",
                    i, grads.get(i).length, leafSize);
                trackGpuFailure();
                return null;
            }
        }
        long[] bufIds = parsed.bufIds();
        if (bufIds != null) {
            log.debug("GPU trace result includes {} weight buffer IDs", bufIds.length);
        }
        return new NativeGraphResult(loss, new java.util.ArrayList<>(leaves), grads, bufIds);
    }

    /**
     * Parse GPU result bytes into a {@link NativeGraphResult}. Shared by both the full
     * serialization path ({@link #executeBinaryFromTrace}) and the P1 cached step path.
     */
    private static NativeGraphResult parseResultFromBytes(
            java.util.List<RereDiffTensor> leaves, byte[] resultBytes) {
        java.nio.ByteBuffer resultBuf = java.nio.ByteBuffer.wrap(resultBytes)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        var parsed = BinaryProtocol.deserializeResultExtended(resultBuf);
        float loss = parsed.loss();
        if (Float.isNaN(loss)) {
            trackGpuFailure();
            return null;
        }
        java.util.List<float[]> grads = parsed.grads();
        if (grads.size() != leaves.size()) {
            log.warn("GPU grad count mismatch: got {} expected {}",
                grads.size(), leaves.size());
            trackGpuFailure();
            return null;
        }
        for (int i = 0; i < grads.size(); i++) {
            long leafSize = leaves.get(i).totalSize();
            if (grads.get(i).length != leafSize) {
                // Diagnostic: dump ALL leaf info to understand the mismatch
                for (int j = 0; j < leaves.size(); j++) {
                    RereDiffTensor lj = leaves.get(j);
                    log.warn("GPU leaf[{}]: op={} shape={} totalSize={} requiresGrad={} dataLen={}",
                        j, lj.opTag(), java.util.Arrays.toString(lj.shape()),
                        lj.totalSize(), lj.requiresGrad(),
                        lj.value() != null ? lj.value().toFloatArray().length : -1);
                }
                for (int j = 0; j < grads.size(); j++) {
                    log.warn("GPU grad[{}]: length={}", j, grads.get(j).length);
                }
                log.warn("GPU gradient length mismatch at leaf {}: got {} expected {}",
                    i, grads.get(i).length, leafSize);
                trackGpuFailure();
                return null;
            }
        }
        long[] bufIds = parsed.bufIds();
        if (bufIds != null) {
            log.debug("GPU result includes {} weight buffer IDs", bufIds.length);
        }
        return new NativeGraphResult(loss, new java.util.ArrayList<>(leaves), grads, bufIds);
    }

    /**
     * Attempt GPU graph execution — <strong>deprecated</strong> apply-and-detach
     * wrapper retained for migration. Returns the loss and, as a side effect,
     * accumulates the native grads onto the live leaves via {@code accGrad} and
     * detaches non-leaf nodes (nulls {@code inputs}/{@code backwardFn}).
     *
     * <p>Prefer {@link #tryExecutePure} + {@link RereDiffTensor#applyNativeGrads}:
     * that path does not mutate the live graph and is safe for training loops.
     * This wrapper exists so single-shot callers (optimization tests that rebuild
     * a throwaway graph each eval) are unaffected during migration.
     *
     * @return loss value, or {@link Double#NaN} if GPU is unavailable or fails
     */
    public static float tryExecute(RereDiffTensor root) {
        NativeGraphResult r = tryExecutePureInternal(root);
        if (r == null) return Float.NaN;
        // Binary protocol returns f64 grads; convert to float[] for applyNativeGrads
        java.util.List<float[]> floatGrads = new java.util.ArrayList<>(r.grads().size());
        for (float[] g : r.grads()) {
            float[] fg = new float[g.length];
            for (int i = 0; i < g.length; i++) fg[i] = (float) g[i];
            floatGrads.add(fg);
        }
        RereDiffTensor.applyNativeGrads(r.leaves(), floatGrads);
        // Detach + sync the (still-intact) live graph for backward compatibility.
        // tryExecutePureInternal leaves the per-thread topo populated with `order`.
        ArrayList<RereDiffTensor> order = TENSOR_TOPO.get();
        detachGraphAfterNativeExecution(order);
        com.yishape.lab.math.autodiff.impl.FloatDiffTensor.syncFloatLeaves(order);
        return r.loss();
    }

    /**
     * Attempt GPU graph execution for a vector-based graph.
     * Delegates to the tensor-native path via {@link RereDiffVector#tensor}.
     * @deprecated use {@link #tryExecutePure(RereDiffVector)}
     */
    @Deprecated
    public static double tryExecute(RereDiffVector root) {
        return tryExecute(root.tensor);
    }

    /**
     * Pure native run: does all the orchestration (cooldown, min-elements gate,
     * shape validation, supported-op check, binary path with skeleton cache, JSON
     * fallback) but returns the parsed gradients instead of applying+detaching.
     * The live {@code RereDiffTensor} tree is left byte-for-byte unchanged.
     * Returns {@code null} when GPU is unavailable or every path failed.
     */
    private static NativeGraphResult tryExecutePureInternal(RereDiffTensor root) {
        if (log.isDebugEnabled()) {
            log.debug("tryExecutePure called for op={} shape={}", root.opTag(), java.util.Arrays.toString(root.shape()));
        }
        if (!GpuConfig.allowWholeGraphAttempts()) {
            if (!GPU_UNAVAILABLE_WARNED) {
                GPU_UNAVAILABLE_WARNED = true;
                log.warn("GPU graph execution disabled (GpuConfig.allowWholeGraphAttempts=false) — using CPU");
            }
            return null;
        }
        if (!GpuOptionalRuntime.isGpuAvailable()) {
            if (!GPU_UNAVAILABLE_WARNED) {
                GPU_UNAVAILABLE_WARNED = true;
                log.warn("GPU not available (no GPU device or native library missing) — using CPU");
            }
            return null;
        }

        // GPU cooldown: skip after repeated consecutive failures (per-thread)
        int[] cd = GPU_COOLDOWN.get();
        if (cd[1] > 0) {
            if (!GPU_COOLDOWN_WARNED) {
                GPU_COOLDOWN_WARNED = true;
                log.warn("GPU in cooldown after {} consecutive failures — using CPU for {} steps",
                    cd[0], COOLDOWN_STEPS);
            }
            cd[1]--;
            return null;
        }

        ArrayList<RereDiffTensor> order = TENSOR_TOPO.get();
        order.clear();
        HashSet<RereDiffTensor> visited = TENSOR_VISITED.get();
        visited.clear();
        root.buildTopo(order, visited);

        // Phase 3.4: Auto-sync FloatDiffTensor FP32 master weights → FP64 value
        // before GPU serialization, so native execution reads the latest weights.
        com.yishape.lab.math.autodiff.impl.FloatDiffTensor.syncFloatLeaves(order);

        // Smart threshold: skip GPU for graphs where kernel launch overhead would
        // dominate compute time. Two gates controlled by system properties:
        //
        //   yishape.gpu.minElements  (default 10_000) — leaf elements threshold.
        //     Graphs whose total leaf-tensor elements fall below this skip GPU.
        //     Leaf elements measure the actual data uploaded to GPU; intermediate
        //     nodes can massively inflate the old all-node sum (a 640-node LSTM
        //     graph with 32-dim tensors reported 64K "elements" from intermediates
        //     but only ~10K of real data — GPU kernel-launch overhead dominated).
        //
        //   yishape.gpu.minAvgNodeElems (default 500) — average elements per node.
        //     Graphs where (totalElements / nodeCount) < threshold skip GPU.
        //     Protects against many-tiny-op graphs (RNN unrolling, small-dim
        //     transformers) where per-kernel-launch overhead exceeds compute.
        //
        // Both gates must pass for GPU execution to proceed.
        long totalElements = 0;
        long leafElements = 0;
        for (RereDiffTensor v : order) {
            totalElements += v.totalSize();
            if (v.isLeaf()) leafElements += v.totalSize();
        }
        int nodeCount = order.size();
        int minElements = minElements();
        if (leafElements < minElements) {
            if (log.isDebugEnabled()) {
                log.debug("GPU skipped: graph has {} leaf elements (<{} threshold for {} nodes)",
                    leafElements, minElements, nodeCount);
            }
            return null;
        }
        int minAvg = Integer.getInteger("yishape.gpu.minAvgNodeElems", 500);
        if (nodeCount > 0 && totalElements / nodeCount < minAvg) {
            if (log.isDebugEnabled()) {
                log.debug("GPU skipped: avg {} elements/node (<{} threshold for {} nodes, {} total)",
                    totalElements / nodeCount, minAvg, nodeCount, totalElements);
            }
            return null;
        }

        // Shape validation (per-thread cached: skip when topology unchanged).
        GpuCacheEntry cacheEntry = GPU_CACHE.get();
        int structureHash = ExportShapeValidator.computeStructureHash(order);
        long structureHash64 = ExportShapeValidator.computeStructureHash64(order);
        // M2: only treat topology as unchanged when BOTH the 32-bit and 64-bit hashes
        // match the cached values. The 32-bit hash alone collides too easily across
        // real graphs and would skip validation on a genuinely new topology.
        if (structureHash != cacheEntry.structureHash || structureHash64 != cacheEntry.structureHash64) {
            ExportShapeValidator.Result validation = ExportShapeValidator.validate(order);
            if (validation.hasErrors()) {
                log.error("GPU graph export BLOCKED: shape validation failed:\n{}", validation);
                return null;
            }
            if (validation.hasWarnings() && isVerbose()) {
                log.debug("GPU shape validation warning: {}", validation);
            }
            cacheEntry.structureHash = structureHash;
            cacheEntry.structureHash64 = structureHash64;
        }
        if (isVerbose() && log.isDebugEnabled()) {
            java.util.LinkedHashSet<String> seenOps = new java.util.LinkedHashSet<>();
            for (RereDiffTensor v : order) {
                if (v.opTag() != null) seenOps.add(v.opTag());
            }
            log.debug("GPU graph ops: {} nodes={}", seenOps, order.size());
            for (RereDiffTensor v : order) {
                if (v.totalSize() == 0) {
                    log.debug("GPU zero-size node: op='{}' shape={} exportShape={} scalar={} isLeaf={}",
                        v.opTag(), java.util.Arrays.toString(v.shape()),
                        java.util.Arrays.toString(v.exportShape()), v.scalarParam(), v.isLeaf());
                }
                if ("conv2d".equals(v.opTag())) {
                    long bits = Double.doubleToRawLongBits(v.scalarParam());
                    int kh = (int)((bits >> 16) & 0xFF);
                    int kw = (int)((bits >> 8) & 0xFF);
                    int stride = (int)(bits & 0xFF);
                    long bits2 = Double.doubleToRawLongBits(v.scalarParam2());
                    int pad = (int)((bits2 >> 16) & 0xFFFF);
                    int outCh = (int)(bits2 & 0xFFFF);
                    log.debug("GPU conv2d params: kh={} kw={} stride={} pad={} outCh={} shape={} exportShape={}",
                        kh, kw, stride, pad, outCh, java.util.Arrays.toString(v.shape()),
                        java.util.Arrays.toString(v.exportShape()));
                }
                if ("linear".equals(v.opTag())) {
                    log.debug("GPU linear shape={}", java.util.Arrays.toString(v.shape()));
                }
                if ("mha".equals(v.opTag())) {
                    long bits = Double.doubleToRawLongBits(v.scalarParam());
                    int nh = (int)((bits >> 32) & 0xFFFF);
                    int nkvh = (int)((bits >> 16) & 0xFFFF);
                    int dm = (int)(bits & 0xFFFF);
                    long bits2 = Double.doubleToRawLongBits(v.scalarParam2());
                    int sl = (int)((bits2 >> 32) & 0xFFFF);
                    boolean causal = (bits2 & 0x2) != 0;
                    boolean hasBias = (bits2 & 0x1) != 0;
                    log.debug("GPU mha params: shape={} exportShape={} numHeads={} numKVHeads={} dModel={} seqLen={} causal={} hasBias={}",
                        java.util.Arrays.toString(v.shape()), java.util.Arrays.toString(v.exportShape()),
                        nh, nkvh, dm, sl, causal, hasBias);
                }
                if ("maxpool2d".equals(v.opTag())) {
                    long bits = Double.doubleToRawLongBits(v.scalarParam());
                    int kh = (int)((bits >> 16) & 0xFF);
                    int kw = (int)((bits >> 8) & 0xFF);
                    int stride = (int)(bits & 0xFF);
                    long bits2 = Double.doubleToRawLongBits(v.scalarParam2());
                    int pad = (int)((bits2 >> 16) & 0xFFFF);
                    // C is from shape[1], not packed in param2 (param2 only carries padding)
                    log.debug("GPU maxpool2d params: kh={} kw={} stride={} pad={} shape={} exportShape={}",
                        kh, kw, stride, pad, java.util.Arrays.toString(v.shape()),
                        java.util.Arrays.toString(v.exportShape()));
                }
            }
        }
        // Guard: reject graphs with zero-size nodes (would cause wgpu crash)
        for (RereDiffTensor v : order) {
            if (v.totalSize() == 0 && !v.isLeaf()) {
                log.warn("GPU skipped: zero-size node op='{}' shape={} — would crash wgpu",
                    v.opTag(), java.util.Arrays.toString(v.shape()));
                return null;
            }
        }
        for (RereDiffTensor v : order) {
            if (v.opTag() != null && !TENSOR_SUPPORTED_OPS.contains(v.opTag())) {
                String msg = String.format("unsupported op='%s' (graph has %d nodes)",
                    v.opTag(), order.size());
                if (REPORTED_UNSUPPORTED_OPS.add(v.opTag())) {
                    log.warn("GPU tensor graph fallback: {}", msg);
                }
                return null;
            }
        }

        // Collect leaves (needed for both binary cache dispatch and JSON fallback)
        ArrayList<RereDiffTensor> leaves = new ArrayList<>();
        for (RereDiffTensor v : order) {
            if (v.isLeaf()) leaves.add(v);
        }

        // Try binary path first (use cached graph when topology unchanged).
        // M2: gate on the 64-bit hash (not just the 32-bit one) — a 32-bit collision
        // across two topologies would otherwise reuse graph A's skeleton for graph B,
        // writing graph B's leaf data at graph A's offsets → silently corrupt serialization.
        TensorBinaryProtocol.CachedGraph cached = cacheEntry.cachedGraph;
        NativeGraphResult binaryResult;
        if (cached != null && cacheEntry.structureHash64 == cached.structureHash64()) {
            binaryResult = tryExecuteTensorBinaryIncremental(order, leaves, cached, cacheEntry);
        } else {
            binaryResult = tryExecuteTensorBinaryFull(root, order, leaves, cacheEntry);
        }
        if (binaryResult != null) {
            GPU_COOLDOWN.get()[0] = 0; // reset on success
            GPU_COOLDOWN_WARNED = false;
            // Build cache skeleton AFTER successful execution. The pure path does NOT
            // detach, so the graph structure is intact for serialization regardless.
            if (cacheEntry.cachedGraph == null) {
                try {
                    cacheEntry.cachedGraph = TensorBinaryProtocol.serializeGraphCached(
                        root, order, cacheEntry.structureHash, cacheEntry.structureHash64);
                } catch (Exception e) {
                    if (log.isDebugEnabled()) log.debug("GPU cache build failed (non-fatal)", e);
                }
            }
            return binaryResult;
        }
        // In strict mode, binary path failure is a bug — surface it immediately
        if (NativeStrictMode.isStrict()) {
            throw new NativeStrictMode.NativeExecutionException("GPU",
                "Binary protocol execution returned NaN for op='" + root.opTag()
                + "' — likely unsupported op, protocol mismatch, or Rust bug. "
                + "Run without -Dyishape.strictNative to fall back to JSON.");
        }
        if (!GPU_BINARY_FAIL_WARNED) {
            GPU_BINARY_FAIL_WARNED = true;
            log.warn("GPU binary path failed for op='{}' ({} nodes, {} leaves) — falling back to JSON/CPU. "
                + "Subsequent binary failures suppressed.", root.opTag(), order.size(), leaves.size());
        } else if (log.isDebugEnabled()) {
            log.debug("GPU binary path returned null for op={}, trying JSON fallback", root.opTag());
        }

        // NOTE: The isolated worker guard that blocked JSON fallback has been REMOVED.
        // Previously, when an isolated worker existed and binary path failed, the guard
        // blocked JSON fallback to prevent wgpu 29.0.3 Storage::remove abort from
        // crashing the JVM. In practice this made GPU execution impossible whenever
        // the binary path encountered ANY error (unsupported op, execution bug, etc.)
        // — not just worker crashes. The JSON path uses YishapeGpu.getOrCreateContext()
        // (different code path from gpu_worker), and the isolated subprocess already
        // protects against Rust panics. HPC path never had this guard and is more robust.
        // Set -Dyishape.gpu.blockJsonFallback=true to restore old blocking behavior.
        if (Boolean.getBoolean("yishape.gpu.blockJsonFallback")) {
            log.warn("GPU binary path failed, blockJsonFallback=true blocks JSON fallback. "
                + "Remove -Dyishape.gpu.blockJsonFallback to permit in-process fallback.");
            return null;
        }

        if (isVerbose() && log.isDebugEnabled()) {
            log.debug("GPU binary path returned null for op={}, trying JSON fallback", root.opTag());
        }

        // Export and execute (JSON fallback, leaves already collected above)
        String json = TensorGraphExporter.toJson(root);
        if (isVerbose() && log.isDebugEnabled()) {
            log.debug("GPU toJson returned {} chars", json != null ? json.length() : 0);
        }
        if (json == null) {
            if (!GPU_JSON_FAIL_WARNED) {
                GPU_JSON_FAIL_WARNED = true;
                log.warn("GPU tensor graph fallback: JSON export failed ({} nodes) — using CPU", order.size());
            } else if (log.isDebugEnabled()) {
                log.debug("GPU tensor graph fallback: JSON export failed");
            }
            return null;
        }
        if (order.size() > BINARY_THRESHOLD) {
            log.warn("GPU graph has {} nodes (>{}); JSON path should be avoided — "
                + "binary protocol is preferred. Check why binary path failed.", order.size(), BINARY_THRESHOLD);
        }

        String resultJson = GpuOptionalRuntime.tryExecuteGraph(json);
        if (resultJson == null) {
            if (!GPU_JSON_FAIL_WARNED) {
                GPU_JSON_FAIL_WARNED = true;
                log.warn("GPU JSON execution returned null ({} nodes, {} leaves) — using CPU. "
                    + "Subsequent JSON failures suppressed.", order.size(), leaves.size());
            } else if (isVerbose() && log.isDebugEnabled()) {
                log.debug("GPU Rust execution returned null, nodes={} leaves={}", order.size(), leaves.size());
            }
            trackGpuFailure();
            return null;
        }

        try {
            // NOTE: Do NOT derive batchSize from root.scalarParam.
            // scalarParam is overloaded — it stores op-specific parameters:
            //   exponent for pow/powSum, divisor n for mean/div, alpha for activations.
            // Treating it as batchSize would incorrectly divide loss/grads (e.g. powSum
            // with scalarParam=2 gives halved results). Each GPU op must be self-contained.
            NativeGraphResult r = parseTensorGradientsFromJson(leaves, resultJson);
            if (r != null) {
                GPU_COOLDOWN.get()[0] = 0; // reset cooldown on success
                GPU_COOLDOWN_WARNED = false;
            }
            return r;
        } catch (Exception e) {
            trackGpuFailure();
            log.debug("GPU graph execution failed", e);
            return null;
        }
    }

    /**
     * Parse JSON result into a {@link NativeGraphResult} — pure: does NOT call
     * {@code accGrad} and does NOT mutate the live graph. The caller applies the
     * returned gradients explicitly via {@link RereDiffTensor#applyNativeGrads}.
     * Returns {@code null} on any parse/validation failure (count or length
     * mismatch); no partial result is returned.
     */
    private static NativeGraphResult parseTensorGradientsFromJson(
            ArrayList<RereDiffTensor> leaves, String resultJson) {
        float loss = extractFloatField(resultJson, "loss");
        if (Float.isNaN(loss)) return null;

        int gradStart = resultJson.indexOf("\"grads\"");
        if (gradStart < 0) gradStart = resultJson.indexOf("\"gradients\"");
        if (gradStart < 0) return null;
        int arrStart = resultJson.indexOf('[', gradStart);
        if (arrStart < 0) return null;
        int arrEnd = findMatchingBracket(resultJson, arrStart);
        if (arrEnd < 0) return null;

        int pos = arrStart + 1;
        java.util.List<float[]> parsed = new java.util.ArrayList<>();
        while (pos < arrEnd) {
            while (pos < arrEnd && (resultJson.charAt(pos) == ',' || Character.isWhitespace(resultJson.charAt(pos)))) {
                pos++;
            }
            if (pos >= arrEnd || resultJson.charAt(pos) != '[') break;
            int innerEnd = findMatchingBracket(resultJson, pos);
            if (innerEnd < 0) break;

            String inner = resultJson.substring(pos + 1, innerEnd);
            String[] rawTokens = inner.split(",");
            int validCount = 0;
            for (String t : rawTokens) {
                if (!t.trim().isEmpty()) validCount++;
            }
            float[] gradData = new float[validCount];
            int idx = 0;
            for (String t : rawTokens) {
                String trimmed = t.trim();
                if (trimmed.isEmpty()) continue;
                gradData[idx++] = Float.parseFloat(trimmed);
            }
            parsed.add(gradData);
            pos = innerEnd + 1;
        }

        if (parsed.size() != leaves.size()) {
            log.warn("GPU tensor returned {} gradients, expected {} leaves — falling back to CPU (no grads written)",
                parsed.size(), leaves.size());
            trackGpuFailure();
            return null;
        }
        for (int i = 0; i < parsed.size(); i++) {
            long leafSize = leaves.get(i).totalSize();
            if (parsed.get(i).length != leafSize) {
                log.warn("GPU tensor gradient length mismatch at leaf {}: got {} expected {} — falling back to CPU (no grads written)",
                    i, parsed.get(i).length, leafSize);
                trackGpuFailure();
                return null;
            }
        }
        return new NativeGraphResult(loss, new java.util.ArrayList<>(leaves), parsed);
    }

    /**
     * Detach graph references after successful native execution.
     * Clears backwardFn and inputs on intermediate nodes to prevent
     * double gradient accumulation if {@code backward()} is called again.
     * Mirrors the cleanup in {@code RereDiffTensor.backwardImpl()} (lines 298-305).
     */
    private static void detachGraphAfterNativeExecution(ArrayList<RereDiffTensor> order) {
        for (int i = order.size() - 1; i >= 0; i--) {
            RereDiffTensor v = order.get(i);
            if (!v.isLeaf()) {
                v.inputs = null;
                v.backwardFn = null;
                v.symbolicBackwardFn = null;
            }
        }
    }

    /** Track a GPU failure: increment counter, enter cooldown if threshold reached. */
    private static void trackGpuFailure() {
        int[] cd = GPU_COOLDOWN.get();
        int failures = ++cd[0];
        if (failures >= COOLDOWN_THRESHOLD) {
            cd[1] = COOLDOWN_STEPS;
            if (log.isDebugEnabled()) {
                log.debug("GPU cooldown: {} consecutive failures, cooling for {} steps",
                    failures, COOLDOWN_STEPS);
            }
        }
    }

    /**
     * Reset the GPU cooldown for the current thread.
     * Call this before test suites to ensure GPU failures from a prior test
     * class don't poison subsequent GPU tests. Idempotent and safe to call
     * when GPU is not in use.
     */
    public static void resetCooldown() {
        GPU_COOLDOWN.get()[0] = 0;
        GPU_COOLDOWN.get()[1] = 0;
        GPU_COOLDOWN_WARNED = false;
    }

    // ── Binary execution with skeleton cache (same pattern as HpcGraphExecutor) ──

    /**
     * Full serialization: serialize fresh via {@link TensorBinaryProtocol#serializeGraph}.
     * Cache skeleton is built AFTER successful GPU execution (not here) to avoid
     * side-effects from {@code serializeGraphCached} during the critical path.
     */
    private static NativeGraphResult tryExecuteTensorBinaryFull(RereDiffTensor root,
            ArrayList<RereDiffTensor> order, ArrayList<RereDiffTensor> leaves,
            GpuCacheEntry cacheEntry) {
        try {
            java.nio.ByteBuffer buf = TensorBinaryProtocol.serializeGraph(root, order);
            byte[] data = new byte[buf.remaining()];
            buf.get(data);
            return executeBinaryAndCollectGrads(order, leaves, data, cacheEntry);
        } catch (Exception e) {
            if (log.isDebugEnabled()) log.debug("GPU full binary execution failed", e);
            trackGpuFailure();
            cacheEntry.invalidate();
            return null;
        }
    }

    /** Incremental: clone cached skeleton, overwrite leaf data, execute. */
    private static NativeGraphResult tryExecuteTensorBinaryIncremental(
            ArrayList<RereDiffTensor> order, ArrayList<RereDiffTensor> leaves,
            TensorBinaryProtocol.CachedGraph cached, GpuCacheEntry cacheEntry) {
        try {
            byte[] data = cached.updateLeafData(order);
            return executeBinaryAndCollectGrads(order, leaves, data, cacheEntry);
        } catch (Exception e) {
            if (log.isDebugEnabled()) log.debug("GPU incremental binary execution failed", e);
            trackGpuFailure();
            cacheEntry.invalidate();
            return null;
        }
    }

    /**
     * Send binary data to GPU, parse result into a {@link NativeGraphResult} — pure:
     * does NOT call {@code accGrad} and does NOT mutate the live graph. Returns
     * {@code null} on any failure (null result, NaN loss, count/length mismatch);
     * on a mid-loop length mismatch no partial result is returned.
     */
    private static NativeGraphResult executeBinaryAndCollectGrads(
            ArrayList<RereDiffTensor> order, ArrayList<RereDiffTensor> leaves,
            byte[] data, GpuCacheEntry cacheEntry) {
        if (log.isDebugEnabled()) {
            log.debug("GPU binary serialized {} nodes, {} bytes", order.size(), data.length);
        }

        byte[] resultBytes = GpuOptionalRuntime.tryExecuteGraphBinary(data);
        if (resultBytes == null || resultBytes.length == 0) {
            if (!GPU_RESULT_FAIL_WARNED) {
                GPU_RESULT_FAIL_WARNED = true;
                log.warn("GPU binary execution returned null/empty result ({} nodes, {} bytes sent)",
                    order.size(), data.length);
            }
            cacheEntry.invalidate();
            return null;
        }
        if (log.isDebugEnabled()) {
            log.debug("GPU binary execution returned {} bytes", resultBytes.length);
        }

        java.nio.ByteBuffer resultBuf = java.nio.ByteBuffer.wrap(resultBytes)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);

        var parsed = com.yishape.lab.math.autodiff.graph.binary.BinaryProtocol.deserializeResultExtended(resultBuf);
        float loss = parsed.loss();
        if (Float.isNaN(loss)) {
            cacheEntry.invalidate();
            return null;
        }

        // NOTE: no batchSize normalization. root.scalarParam stores op-specific
        // parameters (exponent, divisor, alpha), NOT batch size. Each GPU op must
        // produce correct loss/grads independently.
        java.util.List<float[]> grads = parsed.grads();
        if (grads.size() != leaves.size()) {
            log.warn("GPU binary grad count mismatch: got {} leaves, expected {}",
                grads.size(), leaves.size());
            trackGpuFailure();
            cacheEntry.invalidate();
            return null;
        }

        if (log.isDebugEnabled()) {
            log.debug("GPU binary result: loss={} numGrads={} orderSize={}",
                loss, grads.size(), order.size());
        }

        for (int i = 0; i < grads.size(); i++) {
            long leafSize = leaves.get(i).totalSize();
            if (grads.get(i).length != leafSize) {
                log.warn("GPU binary gradient length mismatch at leaf {}: got {} expected {} — falling back to CPU (no grads written)",
                    i, grads.get(i).length, leafSize);
                trackGpuFailure();
                cacheEntry.invalidate();
                return null;
            }
        }
        long[] bufIds = parsed.bufIds();
        if (bufIds != null) {
            log.debug("GPU binary result includes {} weight buffer IDs", bufIds.length);
        }
        return new NativeGraphResult(loss, new java.util.ArrayList<>(leaves), grads, bufIds);
    }

    private static float extractFloatField(String json, String field) {
        String key = "\"" + field + "\"";
        int idx = json.indexOf(key);
        if (idx < 0) return Float.NaN;
        idx = json.indexOf(':', idx);
        if (idx < 0) return Float.NaN;
        int start = idx + 1;
        while (start < json.length() && Character.isWhitespace(json.charAt(start))) start++;
        int end = start;
        while (end < json.length() && json.charAt(end) != ',' && json.charAt(end) != '}') end++;
        try {
            return Float.parseFloat(json.substring(start, end).trim());
        } catch (NumberFormatException e) {
            log.debug("GPU graph result JSON number parse failed", e);
            return Float.NaN;
        }
    }

    /** Public test-access wrapper for {@link #findMatchingBracket}. */
    static int findMatchingBracketPublic(String s, int openPos) {
        return findMatchingBracket(s, openPos);
    }

    private static int findMatchingBracket(String s, int openPos) {
        if (s.charAt(openPos) != '[') return -1;
        int depth = 0;
        for (int i = openPos; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '[') depth++;
            else if (c == ']') {
                depth--;
                if (depth == 0) return i;
            }
        }
        return -1;
    }

    // ── Forward-Only GPU Inference ──

    /**
     * Execute a forward-only pass on GPU (inference mode). No backward pass,
     * no gradient computation, no optimizer update. Returns the output tensor
     * data as a flat double array, or {@code null} if GPU is unavailable or
     * execution failed.
     *
     * <p>Uses the cached GPU graph when available (warm path), falling back
     * to full graph serialization (cold path). The forward-only mode enables
     * activation fusion (conv2d+relu) which is disabled during training due
     * to backward gradient issues.
     *
     * @param trace a trace previously recorded from an intact graph
     * @return flat output data array, or {@code null} on failure
     */
    public static float[] tryExecuteForwardOnly(GraphTrace trace) {
        if (!GpuConfig.allowWholeGraphAttempts()) { return null; }
        if (!GpuOptionalRuntime.isGpuAvailable()) { return null; }

        int[] cd = GPU_COOLDOWN.get();
        if (cd[1] > 0) {
            cd[1]--;
            return null;
        }

        // Warm path: GPU cache is warm from previous training/inference.
        // Send ALL leaf data and call executeCachedStep with forwardOnly=true.
        if (GpuOptionalRuntime.isGpuCacheWarm()) {
            java.util.List<RereDiffTensor> leaves = trace.leaves();
            if (!leaves.isEmpty()) {
                long t0 = System.nanoTime();
                float[] allLeafData = concatenateAllLeafData(leaves);
                long t1 = System.nanoTime();

                byte[] resultBytes = GpuOptionalRuntime.tryExecuteCachedStep(allLeafData, true);
                long t2 = System.nanoTime();

                if (resultBytes != null && resultBytes.length > 0) {
                    float[] output = parseForwardOnlyResultBytes(resultBytes);
                    if (output != null) {
                        GPU_COOLDOWN.get()[0] = 0;
                        GPU_COOLDOWN_WARNED = false;
                        if (log.isInfoEnabled()) {
                            log.info("GPU forward-only (warm): concat={}ms ffi+exec={}ms total={}ms outputLen={}",
                                (t1-t0)/1e6, (t2-t1)/1e6, (t2-t0)/1e6, output.length);
                        }
                        return output;
                    }
                }
                if (log.isDebugEnabled()) {
                    log.debug("GPU forward-only warm path failed, falling back to cold path");
                }
            }
        }

        // Cold path: serialize graph with FORWARD_ONLY flag, send to GPU.
        // Uses the same skeleton cache as training traces.
        long tFullStart = System.nanoTime();
        byte[] data;
        try {
            TraceCacheEntry tce = TRACE_CACHE.get();
            long hash64 = trace.structureHash64();

            // Try cached skeleton first (reuse from previous inference calls)
            if (tce.skeleton != null && tce.structureHash64 == hash64) {
                data = tce.updateLeafData(trace.leaves());
            } else {
                data = null;
            }

            // Cache miss — build fresh skeleton with FORWARD_ONLY flag
            if (data == null) {
                byte[][] skeletonAndOffsets = TensorBinaryProtocol.buildTraceSkeletonForwardOnly(trace);
                if (skeletonAndOffsets == null || skeletonAndOffsets.length < 2 || skeletonAndOffsets[0] == null) {
                    trackGpuFailure();
                    return null;
                }
                tce.skeleton = skeletonAndOffsets[0];
                tce.dataOffsets = byteArrayToIntArray(skeletonAndOffsets[1]);
                tce.structureHash64 = hash64;
                tce.leafCount = trace.leaves().size();
                data = tce.updateLeafData(trace.leaves());
                if (data == null) {
                    trackGpuFailure();
                    return null;
                }
            }
        } catch (Exception e) {
            log.warn("GPU forward-only serialization failed", e);
            trackGpuFailure();
            return null;
        }

        long tSer = System.nanoTime();

        if (data == null || data.length == 0) {
            trackGpuFailure();
            return null;
        }

        byte[] resultBytes = GpuOptionalRuntime.tryExecuteGraphBinary(data);
        long tExec = System.nanoTime();

        if (resultBytes == null || resultBytes.length == 0) {
            trackGpuFailure();
            return null;
        }

        float[] output = parseForwardOnlyResultBytes(resultBytes);
        long tParse = System.nanoTime();

        if (output != null) {
            GPU_COOLDOWN.get()[0] = 0;
            GPU_COOLDOWN_WARNED = false;
            if (log.isInfoEnabled()) {
                log.info("GPU forward-only (cold): ser={}ms exec={}ms parse={}ms total={}ms outputLen={}",
                    (tSer-tFullStart)/1e6, (tExec-tSer)/1e6, (tParse-tExec)/1e6,
                    (tParse-tFullStart)/1e6, output.length);
            }
        } else {
            trackGpuFailure();
        }
        return output;
    }

    /**
     * Parse forward-only result bytes. The format is:
     * {@code u32 num_outputs, [u32 node_id, u32 len, f64[len]]...}
     *
     * @return output data array, or {@code null} on malformed data
     */
    private static float[] parseForwardOnlyResultBytes(byte[] resultBytes) {
        var result = BinaryProtocol.deserializeForwardResult(resultBytes);
        if (result == null || result.outputData() == null) {
            return null;
        }
        return result.outputData();
    }

}
