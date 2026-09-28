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
 * Focal Loss (Lin et al., 2017) for class-imbalanced classification.
 *
 * <p>FL(p_t) = alpha_t * (1 - p_t)^gamma * (-log(p_t))</p>
 * <p>p_t = p if y=1, else 1-p; alpha_t = alpha if y=1, else 1-alpha</p>
 *
 * <p>Forward and backward use hand-written conditional per-element loops.
 * FloatVectorComputer has no where/select operation, so per-element conditionals
 * must remain hand-written. Raw gradients are scaled via FloatVectorComputer.</p>
 */
public final class FocalLoss {
    private FocalLoss() { /* utility class */ }

    public static IDiffTensor apply(RereDiffTensor tensor, IDiffTensor target, float alpha, float gamma) {
        RereDiffTensor tgt = (RereDiffTensor) target;
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        int ni = Math.toIntExact(n);
        float[] loss = new float[1];
        final double eps = 1e-7;
        double oneMinusAlpha = 1.0 - alpha;

        // clamp(x, eps, 1-eps) — hand-written: BinaryOperation has no MIN/MAX
        float[] clamped = new float[ni];
        for (int i = 0; i < ni; i++) {
            clamped[i] = (float) Math.max(eps, Math.min(1.0 - eps, xd[i]));
        }

        // Forward: conditional per-element reduce — hand-written
        double totalLoss = 0;
        for (int i = 0; i < ni; i++) {
            double p = clamped[i];
            double y = td[i];
            double pT = (y > 0.5) ? p : 1.0 - p;
            double aT = (y > 0.5) ? alpha : oneMinusAlpha;
            double focalWeight = Math.pow(1.0 - pT, gamma);
            totalLoss += aT * focalWeight * (-Math.log(pT));
        }
        loss[0] = (float) (totalLoss / n);

        if (!tensor.requiresGrad && !tgt.requiresGrad) {
            return new ConstantDiffTensor(new RereFloatTensor(loss, new int[]{1}));
        }

        FloatVectorComputer vc = new FloatVectorComputer();

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpX = self.inputs.get(0);
            RereDiffTensor inpT = self.inputs.get(1);
            float[] g = self.grad;
            float scale = g[0] / n;

            // Backward: conditional per-element raw gradient — hand-written
            float[] rawDx = new float[ni];
            float[] rawDt = new float[ni];
            for (int i = 0; i < ni; i++) {
                double p = clamped[i];
                double y = td[i];
                if (y > 0.5) {
                    double oneMinusP = 1.0 - p;
                    double term1 = gamma * Math.pow(oneMinusP, gamma - 1.0) * (-Math.log(p));
                    double term2 = Math.pow(oneMinusP, gamma) / p;
                    rawDx[i] = (float) (alpha * (term1 - term2));
                    rawDt[i] = (float) (alpha * Math.pow(oneMinusP, gamma) * Math.log(p));
                } else {
                    double term1 = gamma * Math.pow(p, gamma - 1.0) * (-Math.log(1.0 - p));
                    double term2 = Math.pow(p, gamma) / (1.0 - p);
                    rawDx[i] = (float) (oneMinusAlpha * (term1 - term2));
                    rawDt[i] = (float) (oneMinusAlpha * Math.pow(p, gamma) * Math.log(1.0 - p));
                }
            }
            // Scale via FloatVectorComputer
            float[] dx = vc.binaryOperate(rawDx, scale, BinaryOperation.MULTIPLY);
            float[] dt = vc.binaryOperate(rawDt, scale, BinaryOperation.MULTIPLY);

            inpX.accGrad(dx);
            inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "focalLoss");
    }
}
