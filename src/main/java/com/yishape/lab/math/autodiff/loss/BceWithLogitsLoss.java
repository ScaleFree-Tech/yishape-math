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
 * Numerically stable BCE with logits (fused custom op).
 *
 * <p>Uses log-sum-exp trick: max(x,0) - x*t + log(1+exp(-|x|)).</p>
 * <p>Backward: (sigmoid(x) - target) / n &mdash; no division by p*(1-p).</p>
 * <p>Prefer this over {@link BceLoss} when inputs are raw logits.</p>
 */
public final class BceWithLogitsLoss {
    private BceWithLogitsLoss() { /* utility class */ }

    public static IDiffTensor apply(RereDiffTensor tensor, IDiffTensor target) {
        // AD-HIGH-7: unwrap any IDiffTensor target (ConstantDiffTensor previously CCE'd)
        RereDiffTensor tgt = com.yishape.lab.math.autodiff.impl.DiffTensorUtil.unwrapTarget(target);
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        int ni = Math.toIntExact(n);
        float[] loss = new float[1];
        float[] logits = new float[ni];
        System.arraycopy(xd, 0, logits, 0, ni);

        FloatVectorComputer vc = new FloatVectorComputer();

        // posPart = relu(x)
        float[] posPart = GpuActivation.tryFloatRelu(xd);
        if (posPart == null) posPart = vc.universalOperate(xd, UniversalOperation.RELU, 0);

        // xTarget = x * t
        float[] xTarget = vc.binaryOperate(xd, td, BinaryOperation.MULTIPLY);

        // absX = |x|
        float[] absX = vc.universalOperate(xd, UniversalOperation.ABS, 0);

        // negAbsX = -absX
        float[] negAbsX = vc.binaryOperate(absX, -1.0f, BinaryOperation.MULTIPLY);

        // expNegAbsX = exp(-|x|)
        float[] expNegAbsX = GpuActivation.tryFloatExp(negAbsX);
        if (expNegAbsX == null) expNegAbsX = vc.universalOperate(negAbsX, UniversalOperation.EXP, 0);

        // log1pArg = 1 + exp(-|x|)
        float[] log1pArg = vc.binaryOperate(expNegAbsX, 1.0f, BinaryOperation.ADD);

        // logTerm = log(1 + exp(-|x|))
        float[] logTerm = GpuActivation.tryFloatLog(log1pArg);
        if (logTerm == null) logTerm = vc.universalOperate(log1pArg, UniversalOperation.LOG, 0);

        // lossPerElem = posPart - xTarget + logTerm
        float[] lossElem = vc.binaryOperate(posPart, xTarget, BinaryOperation.SUBTRACT);
        lossElem = vc.binaryOperate(lossElem, logTerm, BinaryOperation.ADD);
        loss[0] = vc.reduceOperate(lossElem, ReduceOperation.SUM) / n;

        if (!tensor.requiresGrad && !tgt.requiresGrad) {
            return new ConstantDiffTensor(new RereFloatTensor(loss, new int[]{1}));
        }

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpX = self.inputs.get(0);
            RereDiffTensor inpT = self.inputs.get(1);
            float[] g = self.grad;
            float scale = g[0] / n;

            // probs = sigmoid(logits)
            float[] probs = GpuActivation.tryFloatSigmoid(logits);
            if (probs == null) probs = vc.universalOperate(logits, UniversalOperation.SIGMOID, 0);

            // dx = scale * (probs - target)
            float[] diff = vc.binaryOperate(probs, td, BinaryOperation.SUBTRACT);
            float[] dx = vc.binaryOperate(diff, scale, BinaryOperation.MULTIPLY);

            // dt = -scale * logits
            float[] dt = vc.binaryOperate(logits, -scale, BinaryOperation.MULTIPLY);

            inpX.accGrad(dx);
            // AD-MED-18: only accGrad target when it actually requires grad
            if (tgt.requiresGrad) inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "bceWithLogitsLoss");
    }
}
