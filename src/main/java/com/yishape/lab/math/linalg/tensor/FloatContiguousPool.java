package com.yishape.lab.math.linalg.tensor;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Thread-local pool of float[] buffers for contiguous() materialization.
 * Power-of-2 bucketed, max 64 buffers per thread.
 */
public final class FloatContiguousPool {

    private static final int MAX_PER_BUCKET = 64;

    private static final ThreadLocal<Deque<float[]>[]> POOLS = ThreadLocal.withInitial(() -> {
        @SuppressWarnings("unchecked")
        Deque<float[]>[] buckets = new Deque[32]; // 2^0 through 2^31
        return buckets;
    });

    private FloatContiguousPool() {}

    public static float[] acquire(int size) {
        int bucket = 32 - Integer.numberOfLeadingZeros(Math.max(size, 1) - 1);
        if (bucket >= 32) return new float[size];
        Deque<float[]>[] buckets = POOLS.get();
        Deque<float[]> q = buckets[bucket];
        if (q != null && !q.isEmpty()) {
            float[] buf = q.pollFirst();
            if (buf != null) return buf;
        }
        return new float[1 << bucket];
    }

    public static void release(float[] buf) {
        if (buf == null) return;
        int bucket = 32 - Integer.numberOfLeadingZeros(buf.length - 1);
        if (bucket >= 32) return;
        Deque<float[]>[] buckets = POOLS.get();
        Deque<float[]> q = buckets[bucket];
        if (q == null) {
            q = new ArrayDeque<>(MAX_PER_BUCKET);
            buckets[bucket] = q;
        }
        if (q.size() < MAX_PER_BUCKET) {
            q.addLast(buf);
        }
    }

    public static void clear() {
        Deque<float[]>[] buckets = POOLS.get();
        for (int i = 0; i < buckets.length; i++) {
            buckets[i] = null;
        }
    }
}
