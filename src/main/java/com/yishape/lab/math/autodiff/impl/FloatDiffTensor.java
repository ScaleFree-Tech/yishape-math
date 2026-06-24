package com.yishape.lab.math.autodiff.impl;

import java.util.Arrays;

/**
 * Mixed-precision differentiable tensor: FP32 primal storage, FP64 gradient accumulation.
 *
 * <h3>Master Weight Pattern</h3>
 * The FP32 {@code floatValue} array is the "master" (high-precision) copy of the weights.
 * The FP64 {@code value} (inherited from {@link RereDiffTensor}) is used for gradient
 * computation. Before the forward pass, call {@link #syncFloatToDouble()} to copy the
 * master FP32 weights into the FP64 value buffer. After the optimizer step, call
 * {@link #syncDoubleToFloat()} to update the master copy.
 *
 * <h3>Memory Savings</h3>
 * Halves parameter memory vs pure FP64 (8→4 bytes per element). Gradient accumulation
 * remains in FP64 for numerical stability.
 */
public class FloatDiffTensor extends RereDiffTensor {

    private static final long serialVersionUID = 1L;
    /** Master weight in FP32 precision. */
    private float[] floatValue;

    public FloatDiffTensor(float[] data, int... shape) {
        super(floatToDouble(data), shape);
        this.floatValue = data.clone();
    }

    /**
     * Widening conversion: float[] -> double[].
     * This is a type representation change (memory layout), not an arithmetic operation.
     * No GPU/HPC/SIMD equivalent exists for float[]→double[] memory widening.
     * JIT auto-vectorizes this loop via x86 VCVTPS2PD / AArch64 FCVTL.
     */
    private static double[] floatToDouble(float[] data) {
        double[] d = new double[data.length];
        for (int i = 0; i < data.length; i++) d[i] = data[i];
        return d;
    }

    /**
     * Narrowing conversion: double[] -> float[].
     * Same as {@link #floatToDouble(float[])}: type conversion, not arithmetic.
     * JIT auto-vectorizes via x86 VCVTPD2PS / AArch64 FCVTN.
     */
    private static float[] doubleToFloat(double[] data) {
        float[] f = new float[data.length];
        for (int i = 0; i < data.length; i++) f[i] = (float) data[i];
        return f;
    }

    // ---- Master weight sync ----

    /**
     * Copy master FP32 weights into the FP64 value buffer (for forward pass).
     * Must be called before forward when using master weight optimization.
     * This is a widening type conversion (float→double), not arithmetic — JIT
     * auto-vectorizes the loop. No GPU/HPC/SIMD equivalent exists.
     *
     * <p>Each call allocates a fresh {@code double[]} and wraps it in a new
     * {@link com.yishape.lab.math.linalg.tensor.RereDoubleTensor}. This is
     * mandatory: {@code RereDoubleTensor(double[], ...)} holds a <b>reference</b>
     * to the passed array (it does not copy), so reusing a shared buffer would
     * alias the value arrays of every same-sized FP32 leaf — the second sync
     * would silently overwrite the first's weights. The previous ThreadLocal
     * {@code SYNC_BUF} did exactly that (C3).
     */
    public void syncFloatToDouble() {
        double[] dv = floatToDouble(floatValue);
        setValue(new com.yishape.lab.math.linalg.tensor.RereDoubleTensor(dv, shape()));
    }

    /**
     * Copy FP64 weights back to master FP32 storage (after optimizer step).
     * Must be called after optimizer.step() when using master weight optimization.
     * This is a narrowing type conversion (double→float), not arithmetic — JIT
     * auto-vectorizes the loop. No GPU/HPC/SIMD equivalent exists.
     */
    public void syncDoubleToFloat() {
        double[] dv = value().toDoubleArray();
        for (int i = 0; i < floatValue.length; i++) floatValue[i] = (float) dv[i];
    }

    /** @return a copy of the FP32 master weight array */
    public float[] getFloatData() {
        return floatValue.clone();
    }

    /**
     * Replace the master FP32 data. Does NOT sync to FP64 value — call
     * {@link #syncFloatToDouble()} separately if needed.
     */
    public void setFloatData(float[] data) {
        if (data.length != floatValue.length) {
            throw new IllegalArgumentException(
                "Data length " + data.length + " != current " + floatValue.length);
        }
        this.floatValue = data.clone();
    }

    /**
     * Auto-sync all {@link FloatDiffTensor} instances in a topo-ordered node list
     * from FP32 master weights to FP64 value buffers. Called by GPU/HPC executors
     * before serialization to ensure native execution reads the latest FP32 master
     * weights.
     *
     * @param topoOrder topologically sorted computation graph nodes
     */
    public static void syncFloatLeaves(Iterable<? extends RereDiffTensor> topoOrder) {
        for (RereDiffTensor node : topoOrder) {
            if (node instanceof FloatDiffTensor fdt) {
                fdt.syncFloatToDouble();
            }
        }
    }

    /**
     * Auto-sync all {@link FloatDiffTensor} instances in a topo-ordered node list
     * from FP64 value buffers back to FP32 master weights. Called by GPU/HPC
     * executors after native execution completes, ensuring the FP32 master
     * weights reflect any value updates made during the native computation.
     *
     * <p>This is the counterpart to {@link #syncFloatLeaves(Iterable)}.
     * After the optimizer updates FP64 values, call this to persist the changes
     * back to FP32 master storage.
     *
     * @param topoOrder topologically sorted computation graph nodes
     */
    public static void syncDoubleLeaves(Iterable<? extends RereDiffTensor> topoOrder) {
        for (RereDiffTensor node : topoOrder) {
            if (node instanceof FloatDiffTensor fdt) {
                fdt.syncDoubleToFloat();
            }
        }
    }
}
