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
        // AD-HIGH-7: unwrap any IDiffTensor target (ConstantDiffTensor previously CCE'd)
        RereDiffTensor tgt = com.yishape.lab.math.autodiff.impl.DiffTensorUtil.unwrapTarget(target);
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        int ni = Math.toIntExact(n);
        float[] loss = new float[1];
        final float eps = 1e-7f;
        float oneMinusAlpha = 1.0f - alpha;

        // clamp(x, eps, 1-eps) — hand-written: BinaryOperation has no MIN/MAX
        float[] clamped = new float[ni];
        for (int i = 0; i < ni; i++) {
            clamped[i] = Math.max(eps, Math.min(1.0f - eps, xd[i]));
        }

        // Forward: conditional per-element reduce — hand-written
        float totalLoss = 0;
        for (int i = 0; i < ni; i++) {
            float p = clamped[i];
            float y = td[i];
            float pT = (y > 0.5f) ? p : 1.0f - p;
            float aT = (y > 0.5f) ? alpha : oneMinusAlpha;
            float focalWeight = (float) Math.pow(1.0f - pT, gamma);
            totalLoss += aT * focalWeight * (-(float) Math.log(pT));
        }
        loss[0] = totalLoss / n;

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
                float p = clamped[i];
                float y = td[i];
                // Outside the clamp region the clamp has zero derivative — dL/dx = 0 there.
                if (xd[i] <= eps || xd[i] >= 1.0f - eps) {
                    rawDx[i] = 0.0f;
                    rawDt[i] = 0.0f;
                    continue;
                }
                if (y > 0.5f) {
                    // L = α(1-p)^γ·(-log p)
                    // dL/dp = -α[γ(1-p)^{γ-1}·(-log p) + (1-p)^γ/p] = -α(term1 + term2)
                    float oneMinusP = 1.0f - p;
                    float term1 = gamma * (float) Math.pow(oneMinusP, gamma - 1.0f) * (-(float) Math.log(p));
                    float term2 = (float) Math.pow(oneMinusP, gamma) / p;
                    rawDx[i] = -alpha * (term1 + term2);
                } else {
                    // L = (1-α)p^γ·(-log(1-p))
                    // dL/dp = (1-α)[γp^{γ-1}·(-log(1-p)) + p^γ/(1-p)] = (1-α)(term1 + term2)
                    float term1 = gamma * (float) Math.pow(p, gamma - 1.0f) * (-(float) Math.log(1.0f - p));
                    float term2 = (float) Math.pow(p, gamma) / (1.0f - p);
                    rawDx[i] = oneMinusAlpha * (term1 + term2);
                }
                // Labels enter only through the discrete branch y>0.5 — dL/dy = 0 a.e.
                rawDt[i] = 0.0f;
            }
            // Scale via FloatVectorComputer
            float[] dx = vc.binaryOperate(rawDx, scale, BinaryOperation.MULTIPLY);
            float[] dt = vc.binaryOperate(rawDt, scale, BinaryOperation.MULTIPLY);

            inpX.accGrad(dx);
            // AD-MED-18: only accGrad target when it actually requires grad
            if (tgt.requiresGrad) inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "focalLoss");
    }
}
