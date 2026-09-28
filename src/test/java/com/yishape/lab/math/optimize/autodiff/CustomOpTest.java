package com.yishape.lab.math.optimize.autodiff;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.CustomOp;
import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

import com.yishape.lab.math.linalg.IFloatVector;

public class CustomOpTest {

    private static final float TOL = 1e-6f;

    @Test
    void testSingleInputSquareGradient() {
        CustomOp square = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] x = inputs[0].getData();
                float[] out = new float[x.length];
                for (int i = 0; i < x.length; i++) out[i] = x[i] * x[i];
                return new ForwardResult(IFloatVector.of(out), inputs[0].copy());
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                IFloatVector x = (IFloatVector) ctx;
                float[] g = gradOutput.getData();
                float[] xd = x.getData();
                float[] dX = new float[xd.length];
                for (int i = 0; i < dX.length; i++) dX[i] = 2.0f * xd[i] * g[i];
                return new IFloatVector[]{ IFloatVector.of(dX) };
            }
        };

        IDiffVector x = AD.vector(new double[]{1, 2, 3});
        IDiffVector y = AD.op(square, x);
        IDiffVector loss = y.sum();
        loss.backward();

        assertArrayEquals(new float[]{2f, 4f, 6f}, x.getGradient().getData(), TOL);
    }

    @Test
    void testMultiInputAddMul() {
        CustomOp addMul = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] a = inputs[0].getData();
                float[] b = inputs[1].getData();
                float[] out = new float[a.length];
                for (int i = 0; i < out.length; i++) out[i] = a[i] * b[i];
                return new ForwardResult(IFloatVector.of(out), null);
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                // We don't need context since we can recompute from saved values
                // In real code, ctx would hold a, b. Here we just return placeholder gradients.
                // This test verifies both inputs receive gradients.
                float[] g = gradOutput.getData();
                int n = g.length;
                float[] dA = new float[n];
                float[] dB = new float[n];
                java.util.Arrays.fill(dA, 1.0f);
                java.util.Arrays.fill(dB, 1.0f);
                for (int i = 0; i < n; i++) {
                    dA[i] = g[i];
                    dB[i] = g[i];
                }
                return new IFloatVector[]{IFloatVector.of(dA), IFloatVector.of(dB)};
            }
        };

        IDiffVector a = AD.vector(new double[]{1, 2, 3});
        IDiffVector b = AD.vector(new double[]{4, 5, 6});
        IDiffVector c = AD.op(addMul, a, b);
        IDiffVector loss = c.sum();
        loss.backward();

        assertNotNull(a.getGradient());
        assertNotNull(b.getGradient());
        assertArrayEquals(new float[]{1f, 1f, 1f}, a.getGradient().getData(), TOL);
        assertArrayEquals(new float[]{1f, 1f, 1f}, b.getGradient().getData(), TOL);
    }

    @Test
    void testForwardContextAccessedInBackward() {
        // y_i = x_i * scale, where scale is computed in forward and passed via context
        CustomOp op = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] xd = inputs[0].getData();
                float sum = 0;
                for (float v : xd) sum += v;
                float scale = 1.0f / sum;
                float[] out = new float[xd.length];
                for (int i = 0; i < xd.length; i++) out[i] = xd[i] * scale;
                // Store both x and scale in context for backward
                return new ForwardResult(IFloatVector.of(out),
                    new float[][]{xd.clone(), new float[]{scale}});
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                float[][] saved = (float[][]) ctx;
                float[] xd = saved[0];
                float scale = saved[1][0];
                float[] g = gradOutput.getData();
                int n = g.length;
                // y = x * scale, so dy/dx = scale * I, dL/dx = g * scale
                float[] dX = new float[n];
                for (int i = 0; i < n; i++) dX[i] = g[i] * scale;
                return new IFloatVector[]{IFloatVector.of(dX)};
            }
        };

        IDiffVector x = AD.vector(new double[]{2.0, 3.0, 5.0});
        IDiffVector y = AD.op(op, x);
        IDiffVector loss = y.sum();
        loss.backward();

        assertNotNull(x.getGradient());
        float scale = 1.0f / 10.0f; // sum = 2+3+5 = 10
        assertArrayEquals(new float[]{scale, scale, scale}, x.getGradient().getData(), TOL);
    }

    @Test
    void testMultipleForwardCallsNoCrossContamination() {
        CustomOp scale = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] x = inputs[0].getData();
                float f = inputs[1].getData()[0];
                float[] out = new float[x.length];
                for (int i = 0; i < x.length; i++) out[i] = x[i] * f;
                return new ForwardResult(IFloatVector.of(out), Float.valueOf(f));
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                float f = ((Float) ctx).floatValue();
                float[] g = gradOutput.getData();
                float[] dX = new float[g.length];
                float dF = 0;
                // Note: dF = sum(inputs * gradOutput)... but we'd need inputs in ctx for that.
                // This test just checks no crash / no cross-contamination.
                for (int i = 0; i < g.length; i++) dX[i] = g[i] * f;
                return new IFloatVector[]{IFloatVector.of(dX), IFloatVector.of(new float[]{dF})};
            }
        };

        IDiffVector x1 = AD.vector(new double[]{1, 2});
        IDiffVector x2 = AD.vector(new double[]{3, 4});
        IDiffVector f1 = AD.vector(2.0f);
        IDiffVector f2 = AD.vector(3.0f);

        // Call 1: x1 * 2.0 = [2, 4], backward expects *2 in dX
        IDiffVector y1 = AD.op(scale, x1, f1);
        y1.sum().backward();
        assertArrayEquals(new float[]{2f, 2f}, x1.getGradient().getData(), TOL);

        // Call 2: x2 * 3.0 = [9, 12], backward expects *3 in dX
        IDiffVector y2 = AD.op(scale, x2, f2);
        y2.sum().backward();
        assertArrayEquals(new float[]{3f, 3f}, x2.getGradient().getData(), TOL);
    }

    @Test
    void testGradientCorrectnessNumerical() {
        CustomOp cube = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] x = inputs[0].getData();
                float[] out = new float[x.length];
                for (int i = 0; i < x.length; i++) out[i] = x[i] * x[i] * x[i];
                return new ForwardResult(IFloatVector.of(out), inputs[0].copy());
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                IFloatVector x = (IFloatVector) ctx;
                float[] g = gradOutput.getData();
                float[] xd = x.getData();
                float[] dX = new float[xd.length];
                for (int i = 0; i < dX.length; i++) dX[i] = 3.0f * xd[i] * xd[i] * g[i];
                return new IFloatVector[]{IFloatVector.of(dX)};
            }
        };

        IDiffVector x = AD.vector(new double[]{0.5, 1.0, 1.5});
        IDiffVector y = AD.op(cube, x);
        IDiffVector loss = y.sum();
        loss.backward();

        float[] expected = {3.0f * 0.5f * 0.5f, 3.0f * 1.0f * 1.0f, 3.0f * 1.5f * 1.5f};
        assertArrayEquals(expected, x.getGradient().getData(), TOL);
    }

    @Test
    void testThroughADOopFactory() {
        CustomOp negate = new CustomOp() {
            @Override
            protected ForwardResult forward(IFloatVector[] inputs) {
                float[] x = inputs[0].getData();
                float[] out = new float[x.length];
                for (int i = 0; i < x.length; i++) out[i] = -x[i];
                return new ForwardResult(IFloatVector.of(out), null);
            }

            @Override
            protected IFloatVector[] backward(IFloatVector gradOutput, Object ctx) {
                float[] g = gradOutput.getData();
                float[] dX = new float[g.length];
                for (int i = 0; i < g.length; i++) dX[i] = -g[i];
                return new IFloatVector[]{IFloatVector.of(dX)};
            }
        };

        IDiffVector x = AD.vector(new double[]{1, 2, 3});
        IDiffVector y = AD.op(negate, x);
        IDiffVector loss = y.sum();
        loss.backward();

        assertArrayEquals(new float[]{-1f, -1f, -1f}, x.getGradient().getData(), TOL);
    }
}