package com.yishape.lab.math.autodiff.loss;

import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.compute.gpu.GpuActivation;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.ConstantDiffTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import java.util.List;
import java.util.function.Consumer;

/**
 * Binary Cross Entropy Loss.
 *
 * <p>Forward: loss = mean( -y*log(p) - (1-y)*log(1-p) ) where p = clamp(x, eps, 1-eps)</p>
 *
 * <p>Acceleration strategy:
 * <ul>
 *   <li>Clamp uses hand-written loop &mdash; FloatVectorComputer has no MIN/MAX</li>
 *   <li>All other element-wise ops use FloatVectorComputer (GPU&rarr;SIMD&rarr;SISD)</li>
 *   <li>Forward reduce via FloatVectorComputer.reduceOperate(SUM)</li>
 *   <li>Backward fully vectorized (same as original DiffTensorLoss)</li>
 * </ul>
 */
public final class BceLoss {
    private BceLoss() { /* utility class */ }

    public static IDiffTensor apply(RereDiffTensor tensor, IDiffTensor target) {
        // AD-HIGH-7: unwrap any IDiffTensor target (ConstantDiffTensor previously CCE'd)
        RereDiffTensor tgt = com.yishape.lab.math.autodiff.impl.DiffTensorUtil.unwrapTarget(target);
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        int ni = Math.toIntExact(n);
        float[] loss = new float[1];
        final float eps = 1e-7f;

        FloatVectorComputer vc = new FloatVectorComputer();

        // clamp(x, eps, 1-eps) — hand-written: BinaryOperation has no MIN/MAX
        float[] clamped = new float[ni];
        for (int i = 0; i < ni; i++) {
            clamped[i] = Math.max(eps, Math.min(1.0f - eps, xd[i]));
        }

        // Vectorized forward: lossPerElem = -y*log(p) - (1-y)*log(1-p)
        final float[] logP;
        float[] logPTemp = GpuActivation.tryFloatLog(clamped);
        if (logPTemp == null) logPTemp = vc.universalOperate(clamped, UniversalOperation.LOG, 0);
        logP = logPTemp;

        float[] pMinus1 = vc.binaryOperate(clamped, 1.0f, BinaryOperation.SUBTRACT);
        float[] oneMinusP = vc.binaryOperate(pMinus1, -1.0f, BinaryOperation.MULTIPLY);
        final float[] logOneMinusP;
        float[] logOneMinusPTemp = GpuActivation.tryFloatLog(oneMinusP);
        if (logOneMinusPTemp == null) logOneMinusPTemp = vc.universalOperate(oneMinusP, UniversalOperation.LOG, 0);
        logOneMinusP = logOneMinusPTemp;

        float[] yTimesLogP = vc.binaryOperate(td, logP, BinaryOperation.MULTIPLY);
        float[] negTerm1 = vc.binaryOperate(yTimesLogP, -1.0f, BinaryOperation.MULTIPLY);

        float[] yMinus1 = vc.binaryOperate(td, 1.0f, BinaryOperation.SUBTRACT);
        float[] oneMinusY = vc.binaryOperate(yMinus1, -1.0f, BinaryOperation.MULTIPLY);
        float[] oneMinusYTimesLogOneMinusP = vc.binaryOperate(oneMinusY, logOneMinusP, BinaryOperation.MULTIPLY);

        float[] lossPerElem = vc.binaryOperate(negTerm1, oneMinusYTimesLogOneMinusP, BinaryOperation.SUBTRACT);
        loss[0] = vc.reduceOperate(lossPerElem, ReduceOperation.SUM) / n;

        if (!tensor.requiresGrad && !tgt.requiresGrad) {
            return new ConstantDiffTensor(new RereFloatTensor(loss, new int[]{1}));
        }

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpX = self.inputs.get(0);
            RereDiffTensor inpT = self.inputs.get(1);
            float[] g = self.grad;
            float scale = g[0] / n;

            // dx = scale * (p - y) / (p * (1 - p))
            float[] p2 = vc.binaryOperate(clamped, clamped, BinaryOperation.MULTIPLY);
            float[] denom = vc.binaryOperate(clamped, p2, BinaryOperation.SUBTRACT);
            float[] diff = vc.binaryOperate(clamped, td, BinaryOperation.SUBTRACT);
            float[] ratio = vc.binaryOperate(diff, denom, BinaryOperation.DIVIDE);
            float[] dx = vc.binaryOperate(ratio, scale, BinaryOperation.MULTIPLY);
            // M6: outside the clamp region the clamp derivative is 0 — zero those
            // gradients instead of evaluating (p-y)/(p(1-p)) at the clamped endpoint
            // (≈1e7 blow-up for saturated confident misclassifications).
            for (int i = 0; i < ni; i++) {
                if (xd[i] <= eps || xd[i] >= 1.0f - eps) dx[i] = 0.0f;
            }

            // dt = scale * (log(1-p) - log(p))
            float[] logDiff = vc.binaryOperate(logOneMinusP, logP, BinaryOperation.SUBTRACT);
            float[] dt = vc.binaryOperate(logDiff, scale, BinaryOperation.MULTIPLY);

            inpX.accGrad(dx);
            // AD-MED-18: only accGrad target when it actually requires grad
            // (constant targets must not grow populated grad arrays)
            if (tgt.requiresGrad) inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "bceLoss");
    }
}
