package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import java.util.function.Function;

/**
 * Phase 6.1 validation mode — the backward-consistency guard for native graph
 * execution. Counterpart to the existing {@code graphForwardConsistent} forward
 * check: it runs a native pass ({@link GpuGraphExecutor#tryExecutePure} /
 * {@link HpcGraphExecutor#tryExecutePure}) <em>and</em> a CPU
 * {@code backward()} on the very same, still-intact graph (possible because the
 * pure native run does not detach), then compares the per-leaf gradients
 * elementwise.
 *
 * <p>This is the missing proof that a native backward is correct — "forward
 * matches CPU" alone is not. Intended as a validation/warmup mode
 * ({@code -Dyishape.train.nativeValidate}), not a per-step cost: a mismatch
 * demotes native (caller treats the native result as untrusted and falls back to
 * the CPU backward it just ran).
 *
 * <pre>
 * NativeGraphValidator.Result r = NativeGraphValidator.validate(loss, 1e-4);
 * if (r.nativeRan() &amp;&amp; !r.gradMatch()) {
 *     // native backward disagrees with CPU — don't trust it; CPU grads are already on the leaves
 * }
 * </pre>
 */
public final class NativeGraphValidator {

    /** Outcome of a native-vs-CPU backward consistency check. */
    public record Result(
        /** True iff the native run produced a result (false ⇒ native unavailable/failed). */
        boolean nativeRan,
        /** True iff every leaf's native grad matched the CPU grad within {@link #tolerance()}. */
        boolean gradMatch,
        /** Max elementwise |native − cpu| across all leaves (NaN if not comparable). */
        double maxAbsDiff,
        /** Tolerance used for {@link #gradMatch()}. */
        double tolerance,
        /** Human-readable detail (ok / mismatch reason). */
        String detail
    ) {}

    private NativeGraphValidator() {}

    /** Validate against the GPU native backend with a default f32-vs-f64 tolerance. */
    public static Result validate(RereDiffTensor root) {
        return validate(root, 1e-4, GpuGraphExecutor::tryExecutePure);
    }

    /** Validate against the GPU native backend with an explicit tolerance. */
    public static Result validate(RereDiffTensor root, double tolerance) {
        return validate(root, tolerance, GpuGraphExecutor::tryExecutePure);
    }

    /** Validate against the HPC native backend. */
    public static Result validateHpc(RereDiffTensor root, double tolerance) {
        return validate(root, tolerance, HpcGraphExecutor::tryExecutePure);
    }

    /** Vector overload — delegates to the tensor via {@link RereDiffVector#tensor}. */
    public static Result validate(RereDiffVector root, double tolerance) {
        return validate(root.tensor, tolerance, GpuGraphExecutor::tryExecutePure);
    }

    /**
     * Run the native executor, then a CPU {@code backward()} on the same intact
     * graph, and compare per-leaf grads. The CPU backward writes grads onto the
     * live leaves (its usual side effect); the caller may read them directly
     * whether or not native is trusted.
     *
     * @param nativeFn the pure native executor (GPU or HPC)
     */
    public static Result validate(RereDiffTensor root, double tolerance,
            Function<RereDiffTensor, NativeGraphResult> nativeFn) {
        NativeGraphResult r = nativeFn.apply(root);
        if (r == null) {
            return new Result(false, false, Double.NaN, tolerance, "native unavailable or failed");
        }
        if (!r.gradsFinite()) {
            return new Result(true, false, Double.NaN, tolerance, "native grads contain NaN/Inf");
        }
        // CPU backward on the intact graph — tryExecutePure did not detach.
        root.backward();
        double maxDiff = 0.0;
        for (int i = 0; i < r.leaves().size(); i++) {
            float[] nativeG = r.grads().get(i);
            float[] cpuG = r.leaves().get(i).gradData();
            if (cpuG == null) {
                return new Result(true, false, Float.NaN, tolerance, "leaf " + i + " CPU grad is null");
            }
            if (nativeG.length != cpuG.length) {
                return new Result(true, false, Float.NaN, tolerance,
                    "leaf " + i + " length mismatch: native=" + nativeG.length + " cpu=" + cpuG.length);
            }
            for (int j = 0; j < nativeG.length; j++) {
                float d = (float)Math.abs(nativeG[j] - cpuG[j]);
                if (d > maxDiff) maxDiff = d;
            }
        }
        boolean match = maxDiff <= tolerance;
        return new Result(true, match, maxDiff, tolerance,
            match ? "ok" : "mismatch (maxAbsDiff=" + maxDiff + " > " + tolerance + ")");
    }
}
