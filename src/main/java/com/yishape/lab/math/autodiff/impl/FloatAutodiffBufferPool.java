package com.yishape.lab.math.autodiff.impl;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.Map;

/**
 * Thread-local float[] buffer pool for autodiff fused ops.
 * <p>
 * Same bucketing strategy as {@link AutodiffBufferPool} but for float arrays.
 * Slab region: 256 floats (1KB) granularity, up to 8192 floats (32KB).
 * Power-of-2 region: 2^13 to 2^27.
 *
 * <p>Buffers acquired from this pool are zeroed before reuse.</p>
 */
public final class FloatAutodiffBufferPool {

    // --- slab region ---
    private static final int SLAB_SIZE = 256;
    private static final int SLAB_MAX_ELEMS = 8192;
    private static final int SLAB_BUCKETS = SLAB_MAX_ELEMS / SLAB_SIZE; // 32
    // --- power-of-2 region ---
    private static final int POW2_BUCKETS = 22;
    private static final int TOTAL_BUCKETS = SLAB_BUCKETS + POW2_BUCKETS; // 54

    private static final int MAX_PER_BUCKET = 16;

    private static final ThreadLocal<Deque<float[]>[]> POOLS = ThreadLocal.withInitial(() -> {
        @SuppressWarnings("unchecked")
        Deque<float[]>[] qs = new Deque[TOTAL_BUCKETS];
        for (int i = 0; i < TOTAL_BUCKETS; i++) qs[i] = new ArrayDeque<>(MAX_PER_BUCKET);
        return qs;
    });

    private static final ThreadLocal<Map<float[], Boolean>> LEASED = ThreadLocal.withInitial(IdentityHashMap::new);

    private FloatAutodiffBufferPool() {}

    /**
     * Acquire a buffer of at least {@code minSize} elements.
     * Returns a zeroed array (either from pool or freshly allocated).
     */
    public static float[] acquire(int minSize) {
        if (minSize <= 0) return new float[0];
        int bucket = bucketFor(minSize);
        if (bucket < 0) {
            return new float[minSize];
        }
        int allocSize = allocSizeForBucket(bucket);
        Deque<float[]> q = POOLS.get()[bucket];
        float[] buf = q.pollFirst();
        if (buf != null && buf.length >= minSize) {
            Arrays.fill(buf, 0.0f);
            LEASED.get().put(buf, Boolean.TRUE);
            return buf;
        }
        buf = new float[allocSize];
        LEASED.get().put(buf, Boolean.TRUE);
        return buf;
    }

    /**
     * Release a buffer back to the pool.
     */
    public static void release(float[] buf) {
        if (buf == null || buf.length == 0) return;
        LEASED.get().remove(buf);
        int bucket = releaseBucketFor(buf.length);
        if (bucket < 0) return;
        Deque<float[]> q = POOLS.get()[bucket];
        if (q.size() < MAX_PER_BUCKET) {
            q.offerLast(buf);
        }
    }

    /**
     * Release all buffers acquired by this thread that were not explicitly released.
     */
    public static void cleanupThread() {
        Map<float[], Boolean> leased = LEASED.get();
        if (!leased.isEmpty()) {
            for (float[] buf : leased.keySet().toArray(new float[0][])) {
                release(buf);
            }
            leased.clear();
        }
    }

    private static int bucketFor(int minSize) {
        if (minSize <= SLAB_MAX_ELEMS) {
            int b = (minSize + SLAB_SIZE - 1) / SLAB_SIZE - 1;
            return Math.max(0, Math.min(b, SLAB_BUCKETS - 1));
        }
        int p = 32 - Integer.numberOfLeadingZeros(minSize - 1);
        if (p > 27) return -1;
        return SLAB_BUCKETS + (p - 13);
    }

    private static int releaseBucketFor(int length) {
        if (length <= 0) return -1;
        int b = bucketFor(length);
        if (b < 0) return -1;
        while (b > 0 && allocSizeForBucket(b) > length) {
            b--;
        }
        return b;
    }

    private static int allocSizeForBucket(int bucket) {
        if (bucket < SLAB_BUCKETS) {
            return (bucket + 1) * SLAB_SIZE;
        }
        return 1 << (bucket - SLAB_BUCKETS + 13);
    }

    public static int bucketCount() { return TOTAL_BUCKETS; }
    public static int slabBuckets() { return SLAB_BUCKETS; }
    public static int pow2Buckets() { return POW2_BUCKETS; }
    public static int slabSize() { return SLAB_SIZE; }
    public static int slabMaxElems() { return SLAB_MAX_ELEMS; }

    /** Clear all per-thread pools. Safe to call from shutdown hooks. */
    public static void resetThreadLocals() {
        POOLS.remove();
    }
}
