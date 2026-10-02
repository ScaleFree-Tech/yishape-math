package com.yishape.lab.math.autodiff.loss;

import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.ConstantDiffTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import java.util.List;
import java.util.function.Consumer;

/**
 * Smooth L1 Loss (Huber loss with beta threshold).
 *
 * <p>Forward: loss = mean( |x-y| &lt;= beta ? 0.5*(x-y)&sup2;/beta : |x-y|-0.5*beta )</p>
 *
 * <p>Acceleration strategy:
 * <ul>
 *   <li>{@code diff = x - y} and {@code |diff|} via FloatVectorComputer (GPU&rarr;SIMD&rarr;SISD)</li>
 *   <li>Forward/backward raw gradients are conditional per-element &mdash;
 *       no FloatVectorComputer where/select exists, hand-written loop required</li>
 *   <li>Scaling of raw gradients via FloatVectorComputer.binaryOperate(MULTIPLY)</li>
 * </ul>
 */
public final class SmoothL1Loss {
    private SmoothL1Loss() { /* utility class */ }

    public static IDiffTensor apply(RereDiffTensor tensor, IDiffTensor target, float beta) {
        // AD-HIGH-7: unwrap any IDiffTensor target (ConstantDiffTensor previously CCE'd)
        RereDiffTensor tgt = com.yishape.lab.math.autodiff.impl.DiffTensorUtil.unwrapTarget(target);
        if (beta <= 0f) {
            throw new IllegalArgumentException(
                "smoothL1Loss: beta must be > 0 (beta<=0 divides by zero in the quadratic branch), got " + beta);
        }
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        int ni = Math.toIntExact(n);
        float[] loss = new float[1];
        float halfBeta = 0.5f * beta;

        FloatVectorComputer vc = new FloatVectorComputer();

        // diff = x - y (vectorized)
        float[] diff = vc.binaryOperate(xd, td, BinaryOperation.SUBTRACT);
        // absDiff = |diff| (vectorized)
        float[] absDiff = vc.universalOperate(diff, UniversalOperation.ABS, 0);

        // Forward: conditional per-element — no FloatVectorComputer where/select, hand-written loop
        double totalLoss = 0;
        for (int i = 0; i < ni; i++) {
            double ad = absDiff[i];
            if (ad <= beta) {
                totalLoss += 0.5 * diff[i] * diff[i] / beta;
            } else {
                totalLoss += ad - halfBeta;
            }
        }
        loss[0] = (float) (totalLoss / n);

        if (!tensor.requiresGrad && !tgt.requiresGrad) {
            return new ConstantDiffTensor(new RereFloatTensor(loss, new int[]{1}));
        }

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpX = self.inputs.get(0);
            RereDiffTensor inpT = self.inputs.get(1);
            float[] g = self.grad;
            float scale = g[0] / n;

            // Backward: conditional per-element raw gradient — hand-written loop
            float[] rawGrad = new float[ni];
            for (int i = 0; i < ni; i++) {
                double d = diff[i];
                double ad = absDiff[i];
                rawGrad[i] = (ad <= beta) ? (float) (d / beta) : (float) Math.signum(d);
            }
            // Scale via FloatVectorComputer
            float[] dx = vc.binaryOperate(rawGrad, scale, BinaryOperation.MULTIPLY);
            float[] dt = vc.binaryOperate(rawGrad, -scale, BinaryOperation.MULTIPLY);

            inpX.accGrad(dx);
            // AD-MED-18: only accGrad target when it actually requires grad
            if (tgt.requiresGrad) inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "smoothL1Loss");
    }
}
