package com.yishape.lab.math.autodiff.graph.trace;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Per-thread cache of the last recorded {@link GraphTrace}, keyed on the 64-bit structure
 * hash. Also tracks the warmup state (steps validated) and a permanent-disable flag for a
 * topology whose trace failed validation.
 *
 * <p>One trace per thread per topology is enough for the steady-state training loop (a
 * single thread drives one model's training). The cache holds the most recent trace; a
 * topology change (hash miss) replaces it.
 *
 * <p>State machine per topology:
 * <pre>
 *   first step   → record trace, run warmup (traced-native vs eager-CPU), validate
 *   warmup pass  → trace enters "trusted" state; subsequent steps replay alone
 *   warmup fail  → mark topology permanently disabled; eager forever for it
 *   leaf stale   → invalidate; re-record next step (new topology hash if shape changed)
 * </pre>
 */
public final class TraceCache {

    private GraphTrace trace;
    private long cachedHash64;
    private int warmupStepsDone;
    private boolean trusted;
    private boolean disabled;

    /** Remaining warmup steps before the trace runs alone.
     *  Reduced from 3 to 1: GPU Adam runs during warmup to accumulate m/v state,
     *  so only 1 faithfulness validation step is needed. */
    private static final int WARMUP_STEPS = 1;

    public GraphTrace trace() { return trace; }

    public boolean hasTraceFor(long hash64) {
        return trace != null && cachedHash64 == hash64 && !disabled;
    }

    public boolean isTrusted() { return trusted; }
    public boolean isDisabled() { return disabled; }

    public void store(GraphTrace t) {
        this.trace = t;
        this.cachedHash64 = t.structureHash64();
        this.warmupStepsDone = 0;
        this.trusted = false;
        this.disabled = false;
    }

    /** Record one successful warmup validation step. Returns true once warmup is complete. */
    public boolean warmupStepPassed() {
        warmupStepsDone++;
        if (warmupStepsDone >= WARMUP_STEPS) {
            trusted = true;
            return true;
        }
        return false;
    }

    /** Mark the current topology's trace as untrusted → eager forever for this hash. */
    public void disable() {
        disabled = true;
        trusted = false;
        trace = null;
    }

    /** Clear the cache (e.g. on a leaf-staleness detection — caller re-records next step). */
    public void invalidate() {
        trace = null;
        cachedHash64 = 0;
        warmupStepsDone = 0;
        trusted = false;
        disabled = false;
    }

    public int warmupStepsRemaining() {
        return Math.max(0, WARMUP_STEPS - warmupStepsDone);
    }

    /**
     * Detect whether a retained leaf has gone stale — i.e. the live leaf object recorded
     * in the trace no longer matches the current model state. This happens when a
     * {@code Parameter} rebuilds its leaf (lazy re-init, shape change) or the input leaf
     * was re-allocated. The caller supplies the current leaf at a given slot index; if the
     * identity differs, the trace is stale and must be re-recorded.
     *
     * @param slot the leaf slot to check
     * @param currentLeaf the live leaf currently at that slot
     * @return true if the recorded leaf at {@code slot} is a different object than
     *         {@code currentLeaf} (stale), false if same (or slot out of range)
     */
    public boolean leafStale(int slot, RereDiffTensor currentLeaf) {
        if (trace == null || slot < 0 || slot >= trace.leafCount()) return false;
        return trace.leaves().get(slot) != currentLeaf;
    }
}
