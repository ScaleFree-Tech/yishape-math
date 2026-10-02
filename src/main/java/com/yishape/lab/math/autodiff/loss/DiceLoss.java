package com.yishape.lab.math.autodiff.loss;

import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.ops.BinaryOperation;
import com.yishape.lab.math.compute.ops.ReduceOperation;
import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.ConstantDiffTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import java.util.List;
import java.util.function.Consumer;

/**
 * Dice Loss for segmentation tasks.
 *
 * <p>Forward: loss = 1 - (2*I + smooth) / (Sp + St + smooth)</p>
 * <p>I = sum(x*y), Sp = sum(x), St = sum(y)</p>
 *
 * <p>Acceleration strategy:
 * <ul>
 *   <li>All element-wise ops use FloatVectorComputer (GPU&rarr;SIMD&rarr;SISD)</li>
 *   <li>All reduces via FloatVectorComputer.reduceOperate(SUM)</li>
 *   <li>No hand-written loops in forward or backward</li>
 * </ul>
 */
public final class DiceLoss {
    private DiceLoss() { /* utility class */ }

    public static IDiffTensor apply(RereDiffTensor tensor, IDiffTensor target, float smooth) {
        // AD-HIGH-7: unwrap any IDiffTensor target (ConstantDiffTensor previously CCE'd)
        RereDiffTensor tgt = com.yishape.lab.math.autodiff.impl.DiffTensorUtil.unwrapTarget(target);
        float[] xd = tensor.value.toFloatArray();
        float[] td = tgt.value.toFloatArray();
        long n = tensor.value.totalSize();
        float[] loss = new float[1];

        FloatVectorComputer vc = new FloatVectorComputer();

        // Vectorized forward: all reduces via FloatVectorComputer
        float[] prod = vc.binaryOperate(xd, td, BinaryOperation.MULTIPLY);
        float I = vc.reduceOperate(prod, ReduceOperation.SUM);
        float Sp = vc.reduceOperate(xd, ReduceOperation.SUM);
        float St = vc.reduceOperate(td, ReduceOperation.SUM);

        float denom = Sp + St + smooth;
        // AD-MED-19: smooth=0 with empty masks (Sp=St=0) yields 0/0 NaN — fail loudly.
        if (denom == 0f) {
            throw new ArithmeticException(
                "diceLoss: denominator is 0 (empty masks with smooth=0) — loss is undefined");
        }
        float dice = (2.0f * I + smooth) / denom;
        final float If = I;
        final float denomf = denom;
        loss[0] = 1.0f - dice;

        if (!tensor.requiresGrad && !tgt.requiresGrad) {
            return new ConstantDiffTensor(new RereFloatTensor(loss, new int[]{1}));
        }

        Consumer<RereDiffTensor> bw = self -> {
            RereDiffTensor inpX = self.inputs.get(0);
            RereDiffTensor inpT = self.inputs.get(1);
            float g = self.grad[0];
            float invDenom2 = 1.0f / (denomf * denomf);
            float twoIplusSmooth = 2.0f * If + smooth;

            // dx = g * invDenom2 * (twoIplusSmooth - 2 * denomf * td)
            //    = A * twoIplusSmooth + coeff * td
            float A = g * invDenom2;
            float constTerm = A * twoIplusSmooth;
            float coeff = -A * 2.0f * denomf;
            float[] dx = vc.binaryOperate(td, coeff, BinaryOperation.MULTIPLY);
            dx = vc.binaryOperate(dx, constTerm, BinaryOperation.ADD);

            // dt = g * invDenom2 * (twoIplusSmooth - 2 * denomf * xd)
            float[] dt = vc.binaryOperate(xd, coeff, BinaryOperation.MULTIPLY);
            dt = vc.binaryOperate(dt, constTerm, BinaryOperation.ADD);

            inpX.accGrad(dx);
            // AD-MED-18: only accGrad target when it actually requires grad
            if (tgt.requiresGrad) inpT.accGrad(dt);
        };

        return new RereDiffTensor(loss, new int[]{1}, List.of(tensor, tgt), bw, "diceLoss");
    }
}
