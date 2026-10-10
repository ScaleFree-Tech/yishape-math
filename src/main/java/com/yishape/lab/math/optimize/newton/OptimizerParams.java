package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.IVector;

/**
 * Shared helpers for the online optimizer family ({@code RereOnline*}).
 *
 * <p>AD-HIGH-12: every {@code RereOnline*}.step() hard-casts {@code currentParams}
 * (and momentum/accumulator buffers) to {@link IFloatVector}. Storing a
 * double-backed {@link IDoubleVector} from {@code initialize(IVector)} therefore
 * threw ClassCastException on the first step — the common path when callers pass
 * {@code AD.optimize}/{@code onlineLearn} parameters. Convert once at the entry
 * points so all subsequent state stays float-backed.</p>
 */
final class OptimizerParams {
    private OptimizerParams() { /* utility */ }

    /** Float-backed deep copy of any IVector (no-op copy when already float). */
    static IFloatVector asFloatCopy(IVector<?> src) {
        if (src instanceof IFloatVector ff) {
            return ff.copy();
        }
        if (src instanceof IDoubleVector df) {
            double[] d = df.getData();
            float[] f = new float[d.length];
            for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
            return IFloatVector.of(f);
        }
        int n = src.size();
        float[] f = new float[n];
        for (int i = 0; i < n; i++) {
            Object v = src.get(i);
            f[i] = (v instanceof Number num) ? num.floatValue() : Float.NaN;
        }
        return IFloatVector.of(f);
    }

    /** Zero-filled float buffer with the same length as {@code proto}. */
    static IFloatVector zerosLike(IVector<?> proto) {
        return IFloatVector.of(new float[proto.size()]);
    }

    /** Double-backed deep copy of any IVector (no-op copy when already double). */
    static IDoubleVector asDoubleCopy(IVector<?> src) {
        if (src instanceof IDoubleVector df) {
            return df.copy();
        }
        if (src instanceof IFloatVector ff) {
            float[] f = ff.getData();
            double[] d = new double[f.length];
            for (int i = 0; i < f.length; i++) d[i] = f[i];
            return IDoubleVector.of(d);
        }
        int n = src.size();
        double[] d = new double[n];
        for (int i = 0; i < n; i++) {
            Object v = src.get(i);
            d[i] = (v instanceof Number num) ? num.doubleValue() : Double.NaN;
        }
        return IDoubleVector.of(d);
    }

    /** Extract raw double[] from any IVector backing (float/double/generic). */
    static double[] dataOf(IVector<?> src) {
        if (src instanceof IDoubleVector df) {
            return df.getData();
        }
        return asDoubleCopy(src).getData();
    }

    /**
     * Extract raw float[] from any IVector backing (float/double/generic).
     * Zero-copy when already float-backed; otherwise converts once via
     * {@link #asFloatCopy} so {@code step()} accepts double gradients.
     */
    static float[] floatDataOf(IVector<?> src) {
        if (src instanceof IFloatVector ff) {
            return ff.getData();
        }
        return asFloatCopy(src).getData();
    }
}
