package com.yishape.lab.math.autodiff.impl.delegate;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.compute.FloatFlatGemm;
import com.yishape.lab.math.compute.FloatVectorComputer;
import com.yishape.lab.math.compute.gpu.GpuActivation;
import com.yishape.lab.math.compute.gpu.GpuReduce;
import com.yishape.lab.math.compute.ops.UniversalOperation;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.tensor.EinsumParser;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.linalg.tensor.TensorShape;
import com.yishape.lab.math.compute.gpu.GpuGroupNorm;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;

/**
 * Extracted from {@link RereDiffTensor}.
 * All methods are static, taking the tensor as first parameter.
 */
public final class DiffTensorDecomp {
    private DiffTensorDecomp() { /* utility class */ }

// ==================== Matrix Decomposition Ops ====================

public static IDiffTensor logDet(RereDiffTensor tensor) {
    int[] s = tensor.shape();
    if (tensor.rank() != 2 || s[0] != s[1]) {
        throw new IllegalArgumentException(
            "logDet requires square 2D matrix, got shape " + Arrays.toString(s));
    }
    int n = s[0];
    float[] xd = tensor.value.toFloatArray();
    // Double precision required: LU decomposition and determinant computation are
    // numerically unstable in float32 (catastrophic cancellation for large matrices).
    double[] xdd = new double[xd.length];
    for (int i = 0; i < xd.length; i++) xdd[i] = xd[i];
    IMatrix<Double> A = Linalg.fromArray(xdd, n, n);
    double logDet;
    com.yishape.lab.math.linalg.decomposition.ILUDecomposition cachedLU = null;
    try {
        cachedLU = com.yishape.lab.math.linalg.decomposition.Decomps.createLU();
        cachedLU.decompose(A);
        double det = cachedLU.getDeterminant();
        logDet = Math.log(Math.abs(det));
    } catch (Exception e) {
        // Singular matrix: log|det| = -inf
        logDet = Double.NEGATIVE_INFINITY;
    }
    float[] result = {(float) logDet};
    final int fN = n;
    final double fLogDet = logDet;
    final var fLU = cachedLU;

    Consumer<RereDiffTensor> bw = self -> {
        if (Double.isInfinite(fLogDet)) return; // no gradient for singular matrix
        RereDiffTensor inp = self.inputs.get(0);
        float gradOut = self.grad[0];
        // ∂log|det(A)|/∂A = A^{-T} — reuse cached LU from forward pass
        IMatrix<Double> I = Linalg.eye(fN);
        IMatrix<Double> Ainv;
        if (fLU != null) {
            Ainv = fLU.getSolver().solve(I);
        } else {
            float[] inpData = inp.value.toFloatArray();
            double[] inpD = new double[inpData.length];
            for (int i = 0; i < inpData.length; i++) inpD[i] = inpData[i];
            IMatrix<Double> Amat = Linalg.fromArray(inpD, fN, fN);
            Ainv = Amat.solve(I);
        }
        IMatrix<Double> AinvT = Ainv.transpose();
        float[] gradA = AinvT.flatten().toFloatArray();
        for (int i = 0; i < gradA.length; i++) gradA[i] *= gradOut;
        inp.accGrad(gradA);
    };

    return new RereDiffTensor(result, new int[]{1}, List.of(tensor), bw, "logDet");
}

public static IDiffTensor[] slogDet(RereDiffTensor tensor) {
    int[] s = tensor.shape();
    if (tensor.rank() != 2 || s[0] != s[1]) {
        throw new IllegalArgumentException(
            "slogDet requires square 2D matrix, got shape " + Arrays.toString(s));
    }
    int n = s[0];
    float[] xd = tensor.value.toFloatArray();
    // Double precision required: LU decomposition and determinant computation are
    // numerically unstable in float32 (catastrophic cancellation for large matrices).
    double[] xdd = new double[xd.length];
    for (int i = 0; i < xd.length; i++) xdd[i] = xd[i];
    IMatrix<Double> A = Linalg.fromArray(xdd, n, n);
    var luDecomp = com.yishape.lab.math.linalg.decomposition.Decomps.createLU();
    luDecomp.decompose(A);
    double det = luDecomp.getDeterminant();
    double signVal = Math.signum(det);
    double logDet = Math.log(Math.abs(det));
    float[] signArr = {(float) signVal};
    float[] logDetArr = {(float) logDet};
    final int fN = n;
    final var fLU = luDecomp;

    // sign tensor — no gradient flow (constant)
    RereDiffTensor signTensor = new RereDiffTensor(signArr, new int[]{1});
    signTensor.setRequiresGrad(false);

    // logDet tensor — differentiable
    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float gradOut = self.grad[0];
        IMatrix<Double> I = Linalg.eye(fN);
        IMatrix<Double> Ainv = fLU.getSolver().solve(I);
        IMatrix<Double> AinvT = Ainv.transpose();
        float[] gradA = AinvT.flatten().toFloatArray();
        for (int i = 0; i < gradA.length; i++) gradA[i] *= gradOut;
        inp.accGrad(gradA);
    };

    RereDiffTensor logDetTensor = new RereDiffTensor(logDetArr, new int[]{1}, List.of(tensor), bw, "logDet");
    return new IDiffTensor[]{signTensor, logDetTensor};
}

public static IDiffTensor nuclearNorm(RereDiffTensor tensor) {
    int[] s = tensor.shape();
    if (tensor.rank() != 2) {
        throw new IllegalArgumentException(
            "nuclearNorm requires 2D matrix, got rank " + tensor.rank());
    }
    int m = s[0], nDim = s[1];
    float[] xd = tensor.value.toFloatArray();
    double[] xdd = new double[xd.length];
    for (int i = 0; i < xd.length; i++) xdd[i] = xd[i];
    IMatrix<Double> A = Linalg.fromArray(xdd, m, nDim);
    var svdResult = A.svd();
    IMatrix<Double> U = svdResult.getFirst();
    var Svec = svdResult.getSecond();
    IMatrix<Double> VT = svdResult.getThird();

    float[] sVals = Svec.toFloatArray();
    double nuclear = 0;
    for (float sv : sVals) nuclear += sv;
    float[] result = {(float) nuclear};
    final int fM = m;
    final int fN = nDim;
    final int k = sVals.length;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float gradOut = self.grad[0];
        // ∂||A||_* / ∂A = U @ V^T (using thin SVD factors)
        float[][] uData = U.toFloatArray();    // m×k (2D)
        float[][] vtData = VT.toFloatArray();   // n×n (2D)
        // Extract V from V^T: V_hat = first k rows of VT (shape k×n)
        float[] vFlat = new float[k * fN];
        for (int i = 0; i < k; i++) {
            System.arraycopy(vtData[i], 0, vFlat, i * fN, fN);
        }
        // Compute U(m×k) @ V_hat(k×n) via matrix multiply
        float[] uFlat = U.flatten().toFloatArray();
        double[] uD = new double[uFlat.length];
        for (int i = 0; i < uFlat.length; i++) uD[i] = uFlat[i];
        IMatrix<Double> Umat = Linalg.fromArray(uD, fM, k);
        double[] vD = new double[vFlat.length];
        for (int i = 0; i < vFlat.length; i++) vD[i] = vFlat[i];
        IMatrix<Double> Vmat = Linalg.fromArray(vD, k, fN);
        IMatrix<Double> gradMat = Umat.mmul(Vmat);
        float[] gradA = gradMat.flatten().toFloatArray();
        for (int i = 0; i < gradA.length; i++) gradA[i] *= gradOut;
        inp.accGrad(gradA);
    };

    return new RereDiffTensor(result, new int[]{1}, List.of(tensor), bw, "nuclearNorm");
}

public static IDiffTensor ctcLoss(RereDiffTensor tensor, IDiffTensor targets, IDiffTensor inputLengths, IDiffTensor targetLengths, int blank) {
    int[] s = tensor.shape();
    if (tensor.rank() != 3) {
        throw new IllegalArgumentException(
            "ctcLoss requires 3D input [T, N, C], got shape " + Arrays.toString(s));
    }
    int T = s[0], N = s[1], C = s[2];
    if (blank < 0 || blank >= C) {
        throw new IllegalArgumentException("blank=" + blank + " out of range [0, " + C + ")");
    }
    float[] xd = tensor.value.toFloatArray();          // [T, N, C] row-major
    float[] tgtData = targets.toFloatArray();    // [N, S] row-major
    float[] inLenData = inputLengths.toFloatArray(); // [N]
    float[] tgtLenData = targetLengths.toFloatArray(); // [N]
    int S = targets.shape()[targets.rank() - 1];

    // If blank != 0, remap: swap class 0 ↔ blank in logProbs and labels.
    // CtcLossJava assumes blank=0 internally (HPC CTC 已随 DL 裁撤移除 2026-10-01).
    final boolean needsRemap = (blank != 0);

    double totalLoss = 0;
    float[][] batchGrads = new float[N][];

    for (int batch = 0; batch < N; batch++) {
        int inLen = (int) inLenData[batch];
        int tgtLen = (int) tgtLenData[batch];
        if (inLen <= 0 || inLen > T) {
            // M31: silently rewriting the caller's input length changes the CTC alignment
            // semantics — surface it instead of quietly training on wrong lengths.
            com.yishape.lab.util.YishapeLogger.getLogger(DiffTensorDecomp.class)
                    .warn("ctcLoss: inputLengths[{}]={} out of range (1..{}) — clamped to T", batch, inLen, T);
            inLen = T;
        }

        // Extract logProbs for this batch: [T, C] row-major → flat [T*C]
        float[] batchLP = new float[T * C];
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < C; c++) {
                batchLP[t * C + c] = xd[t * (N * C) + batch * C + c];
            }
        }

        // Extract labels for this batch
        int[] labels = new int[tgtLen];
        for (int i = 0; i < tgtLen; i++) {
            labels[i] = (int) tgtData[batch * S + i];
        }

        // Remap blank ↔ 0 if needed (HPC and Java CTC both assume blank=0)
        if (needsRemap) {
            // Swap columns 0 and blank in logProbs for every time step
            for (int t = 0; t < inLen; t++) {
                int off = t * C;
                float tmp = batchLP[off + 0];
                batchLP[off + 0] = batchLP[off + blank];
                batchLP[off + blank] = tmp;
            }
            // Remap labels: 0→blank, blank→0
            for (int i = 0; i < tgtLen; i++) {
                if (labels[i] == 0) labels[i] = blank;
                else if (labels[i] == blank) labels[i] = 0;
            }
        }

        float[] lossOut = new float[1];
        float[] gradOut = new float[T * C];
        // Try float CTC first (no double conversion needed)
        boolean ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackwardFloat(
                batchLP, labels, tgtLen, inLen, C, lossOut, gradOut);
        if (!ok) {
            // Fallback to the double-precision Java path (HPC CTC 已随 DL 裁撤移除 2026-10-01)
            double[] batchLPd = new double[batchLP.length];
            for (int i = 0; i < batchLP.length; i++) batchLPd[i] = batchLP[i];
            double[] lossOutd = new double[1];
            double[] gradOutd = new double[T * C];
            ok = com.yishape.lab.math.autodiff.loss.CtcLossJava.tryForwardBackward(
                    batchLPd, labels, tgtLen, inLen, C, lossOutd, gradOutd);
            if (ok) {
                lossOut[0] = (float) lossOutd[0];
                for (int i = 0; i < gradOutd.length; i++) gradOut[i] = (float) gradOutd[i];
            }
        }
        if (!ok) {
            throw new IllegalStateException(
                    "CTC computation failed: both Java float and double paths returned false.");
        }

        // Un-remap gradients: swap columns 0 and blank back
        if (needsRemap) {
            for (int t = 0; t < inLen; t++) {
                int off = t * C;
                float tmp = gradOut[off + 0];
                gradOut[off + 0] = gradOut[off + blank];
                gradOut[off + blank] = tmp;
            }
        }

        batchGrads[batch] = gradOut;
        totalLoss += lossOut[0];
    }

    double avgLoss = totalLoss / N;
    float[] lossArr = {(float) avgLoss};
    final int fT = T, fN = N, fC = C;
    final float[][] fBatchGrads = batchGrads;
    final float[] fInLenData = inLenData;

    Consumer<RereDiffTensor> bw = self -> {
        RereDiffTensor inp = self.inputs.get(0);
        float gradOut = self.grad[0];
        float[] dx = new float[(int) inp.value.totalSize()];

        for (int batch = 0; batch < fN; batch++) {
            int inLen = (int) fInLenData[batch];
            if (inLen <= 0 || inLen > fT) inLen = fT;
            float[] g = fBatchGrads[batch];
            if (g != null) {
                for (int t = 0; t < inLen; t++) {
                    for (int c = 0; c < fC; c++) {
                        dx[t * (fN * fC) + batch * fC + c] += g[t * fC + c] * gradOut / fN;
                    }
                }
            }
        }
        inp.accGrad(dx);
    };

    List<RereDiffTensor> inputs = new ArrayList<>();
    inputs.add(tensor);
    // M30: targets/lengths are discrete metadata — must not participate as differentiable
    // leaves (§7b: constants mislabeled as variables trip the IC5 grad-assert hook and
    // waste graph traversal). Unwrap non-RereDiffTensor impls to non-diff carriers.
    inputs.add(nonDiffCarrier(targets, "ctcLoss targets"));
    inputs.add(nonDiffCarrier(inputLengths, "ctcLoss inputLengths"));
    inputs.add(nonDiffCarrier(targetLengths, "ctcLoss targetLengths"));

    return new RereDiffTensor(lossArr, new int[]{1}, inputs, bw, "ctcLoss");
}

/** M30 helper: non-diff RereDiffTensor carrier for discrete CTC metadata inputs. */
private static RereDiffTensor nonDiffCarrier(IDiffTensor t, String what) {
    // MED-18: never mutate the caller's tensor — setRequiresGrad(false) on a shared
    // RereDiffTensor silently cut gradient flow if reused elsewhere. Always copy.
    RereDiffTensor c = new RereDiffTensor(t.toFloatArray(), t.shape());
    c.setRequiresGrad(false);
    return c;
}
}
