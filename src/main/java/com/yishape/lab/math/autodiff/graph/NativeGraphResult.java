package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import java.util.List;

/**
 * Immutable result of a pure (copy-on-execute) native graph run — see
 * {@link GpuGraphExecutor#tryExecutePure} / {@link HpcGraphExecutor#tryExecutePure}.
 *
 * <p>A native run snapshots the autodiff graph, executes forward+backward on the
 * native backend, and returns the scalar loss plus the per-leaf gradients aligned
 * 1:1 with {@link #leaves()}. The native run is a <strong>pure function of the
 * live graph</strong>: it does NOT mutate the live {@code RereDiffTensor} tree —
 * no {@code accGrad}, no detach, no {@code backwardFn} nulling. Applying the
 * returned gradients to the live leaves is an explicit, separate step
 * ({@link com.yishape.lab.math.autodiff.impl.RereDiffTensor#applyNativeGrads}).
 *
 * <p>This is the contract that makes native graph execution safe to leave ON in
 * training: because the live graph is left intact, a native failure can fall back
 * to {@code loss.backward()} on the very same graph, and shared/reused leaves are
 * never polluted by a detach side-effect.
 *
 * <p>When {@code bufIds} is non-null, the GPU has persistent weight buffers.
 * After the optimizer step updates weight data, call
 * {@code GpuOptionalRuntime.gpuUpdateLeafBuffers()} with these IDs to
 * upload only the changed weight buffers, avoiding full graph re-serialization.</p>
 *
 * @param loss   scalar loss from the native forward pass
 * @param leaves the leaves the graph was executed for, in topological order
 * @param grads  per-leaf gradients, aligned 1:1 with {@code leaves}
 * @param bufIds GPU buffer IDs for weight leaves (aligned with {@code leaves}),
 *               or {@code null} if not available (HPC path or first execution)
 */
public record NativeGraphResult(
    float loss,
    List<RereDiffTensor> leaves,
    List<float[]> grads,
    long[] bufIds,
    boolean gpuAdamUsed
) {
    /** Convenience constructor without buffer IDs (HPC path, JSON path). */
    public NativeGraphResult(float loss, List<RereDiffTensor> leaves, List<float[]> grads) {
        this(loss, leaves, grads, null, false);
    }

    /** Convenience constructor without GPU Adam flag. */
    public NativeGraphResult(float loss, List<RereDiffTensor> leaves, List<float[]> grads, long[] bufIds) {
        this(loss, leaves, grads, bufIds, false);
    }

    /** True iff every returned gradient is finite (no NaN/Inf). Always true for GPU-Adam path. */
    public boolean gradsFinite() {
        if (gpuAdamUsed) return true; // Adam ran on GPU, no gradients to check
        for (float[] g : grads) {
            for (double v : g) {
                if (!Double.isFinite(v)) return false;
            }
        }
        return true;
    }

    /** True if the GPU returned persistent weight buffer IDs. */
    public boolean hasBufIds() {
        return bufIds != null && bufIds.length > 0;
    }
}
