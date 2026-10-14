package com.yishape.lab.math.autodiff;

import java.util.function.Function;

import com.yishape.lab.math.linalg.IFloatMatrix;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.autodiff.impl.TangentDiffVector;

/**
 * Mixed-mode automatic differentiation: forward-over-reverse for Hessian-vector
 * products (HVP) and Jacobian-vector products (JVP).
 *
 * <p>Uses a combination of reverse-mode (tape-of-tape via {@link AD#grad})
 * and forward-mode (TangentDiffVector via {@link AD#tangent}) to compute
 * second-order quantities without materializing the full Hessian.</p>
 */
public final class MixedMode {

    private MixedMode() {}

    /**
     * Hessian-vector product: computes H @ v where H = ∇²f(x).
     *
     * <p>Algorithm (tape-of-tape):</p>
     * <ol>
     *   <li>Compute y = fn(x) in the primal graph</li>
     *   <li>Compute gradVec = AD.grad(y, x)[0] — tape-of-tape gradient</li>
     *   <li>Define g = gradVec · v (dot product) — scalar in the grad graph</li>
     *   <li>g.backward() propagates through the tape-of-tape to x</li>
     *   <li>x.getGradient() yields H @ v</li>
     * </ol>
     *
     * @param fn  scalar-valued function R^n → R, returning a scalar IDiffVector
     * @param x   input leaf variable
     * @param v   direction vector
     * @return H @ v as double[]
     */
    public static float[] hvp(Function<IDiffVector, IDiffVector> fn, IDiffVector x, IFloatVector v) {
        IDiffVector y = fn.apply(x);
        IDiffVector[] grads = AD.grad(y, x);
        IDiffVector gradVec = grads[0];
        IDiffVector vConst = AD.constant(v);
        IDiffVector g = gradVec.dot(vConst);
        x.zeroGradient();
        backwardPrefer(g);
        return x.getGradient().getData();
    }

    /**
     * Runs a scalar root's backward on the CPU tape.
     *
     * <p>Historically this routed through a "preferred native backend" and fell
     * back to CPU. The native tiers are gone: HPC DL/AD was withdrawn 2026-10-01,
     * and the GPU stage moved to yishape-dl's whole-graph channel
     * (TrainerProxy / GpuInferenceSession) on 2026-10-14 — see
     * {@code private_docs/2026-10-14-gpu-infra-move-math-to-dl-design.md} §4.
     * math's AD is CPU-only; there is deliberately no backend parameter and no
     * dead "GPU" branch.</p>
     *
     * <p>Existing callers ({@code HvpCorrectnessTest}, {@code MixedModeTest}) are
     * unaffected — they always took the CPU path.</p>
     */
    private static void backwardPrefer(IDiffVector g) {
        g.backward();
    }

    /**
     * Jacobian-vector product: computes J @ v where J = ∂f/∂x.
     * Uses forward-mode AD (TangentDiffVector).
     *
     * @param fn  vector-valued function R^n → R^m
     * @param x   input leaf variable
     * @param v   direction vector (length n)
     * @return J @ v as double[] (length m)
     */
    public static float[] jvp(Function<IDiffVector, IDiffVector> fn, IDiffVector x, IFloatVector v) {
        IDiffVector tangentV = AD.vector(v);
        IDiffVector tangentX = AD.tangent(x, tangentV);
        IDiffVector result = fn.apply(tangentX);
        if (result instanceof TangentDiffVector tdv) {
            float[] d = tdv.getTangent().getData();
            return d;
        }
        // F-CRIT-5: fn escaped TangentDiffVector tracking — an op inside fn is not
        // overridden for forward-mode (e.g. TangentDiffVector.pow(double)). The old
        // code silently returned the PRIMAL VALUE as if it were the JVP (x² instead
        // of 2x·v). Fail loudly instead.
        throw new IllegalStateException(
            "MixedMode.jvp: fn escaped forward-mode tracking — result type "
            + result.getClass().getName() + " is not a TangentDiffVector. An op inside fn "
            + "is not overridden for forward-mode (e.g. pow(double)); the primal value would "
            + "silently masquerade as the JVP. Wrap the op in a tangent-aware form or use reverse mode.");
    }

    /**
     * Full Hessian matrix computed via n HVP calls.
     * Only practical for small n (e.g., n &lt; 100).
     */
    public static IFloatMatrix hessian(Function<IDiffVector, IDiffVector> fn, IDiffVector x) {
        int n = x.getValue().length();
        float[][] H = new float[n][n];
        for (int i = 0; i < n; i++) {
            float[] ei = new float[n];
            ei[i] = 1.0f;
            float[] col = hvp(fn, x, IFloatVector.of(ei));
            for (int j = 0; j < n; j++) {
                H[j][i] = col[j];
            }
        }
        return IFloatMatrix.of(H);
    }

    /**
     * Vector-Jacobian product: computes J<sup>T</sup> @ g where J = ∂f/∂x.
     * Uses reverse-mode AD (VJP transform).
     *
     * <p>向量-雅可比积：计算 J<sup>T</sup> @ g，其中 J = ∂f/∂x。
     * 使用反向模式 AD（VJP 变换）。
     *
     * @param fn                vector-valued function R^n → R^m
     * @param x                 input leaf variable
     * @param upstreamGradient  upstream gradient vector (length m)
     * @return J<sup>T</sup> @ g as double[] (length n)
     */
    public static float[] vjp(Function<IDiffVector, IDiffVector> fn, IDiffVector x,
            IFloatVector upstreamGradient) {
        var result = AD.vjp(fn, x);
        return result.vjpFn().apply(AD.vector(upstreamGradient)).getValue().getData();
    }

    /**
     * Full Jacobian matrix computed via n JVP calls.
     * Only practical for small n.
     */
    public static IFloatMatrix jacobianFull(Function<IDiffVector, IDiffVector> fn, IDiffVector x) {
        int n = x.getValue().length();
        IDiffVector y = fn.apply(x);
        int m = y.getValue().length();
        float[][] J = new float[m][n];
        for (int i = 0; i < n; i++) {
            float[] ei = new float[n];
            ei[i] = 1.0f;
            float[] col = jvp(fn, x, IFloatVector.of(ei));
            for (int j = 0; j < m; j++) {
                J[j][i] = col[j];
            }
        }
        return IFloatMatrix.of(J);
    }
}
