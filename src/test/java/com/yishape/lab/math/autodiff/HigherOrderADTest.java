package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * Phase 3a: Higher-order AD via AD.gradData() and symbolicBackwardFn.
 */
public class HigherOrderADTest {

    @Test
    void testFirstOrderGrad() {
        // f(x) = sum(relu(x)), x = [-1, 2, -3, 4]
        RereDiffTensor x = new RereDiffTensor(new double[]{-1, 2, -3, 4}, 4);
        x.setRequiresGrad(true);
        IDiffTensor f = x.relu().sum();

        IDiffTensor[] grads = AD.grad(f, x);
        float[] g = grads[0].toFloatArray();
        assertArrayEquals(new float[]{0f, 1f, 0f, 1f}, g, 1e-12f);
    }

    @Test
    void testFirstOrderGradExp() {
        // f(x) = sum(exp(x)), x = [0, 1, 2]
        RereDiffTensor x = new RereDiffTensor(new double[]{0, 1, 2}, 3);
        x.setRequiresGrad(true);
        IDiffTensor f = x.exp().sum();

        IDiffTensor[] grads = AD.grad(f, x);
        float[] g = grads[0].toFloatArray();
        assertArrayEquals(new float[]{1f, (float) Math.E, (float) (Math.E * Math.E)}, g, 1e-10f);
    }

    @Test
    void testFirstOrderGradSquare() {
        RereDiffTensor x = new RereDiffTensor(new double[]{1, 2, 3}, 3);
        x.setRequiresGrad(true);
        IDiffTensor f = x.square().sum();

        IDiffTensor[] grads = AD.grad(f, x);
        float[] g = grads[0].toFloatArray();
        assertArrayEquals(new float[]{2f, 4f, 6f}, g, 1e-12f);
    }

    @Test
    void testFirstOrderGradNeg() {
        RereDiffTensor x = new RereDiffTensor(new double[]{1, 2, 3}, 3);
        x.setRequiresGrad(true);
        IDiffTensor f = x.neg().sum();

        IDiffTensor[] grads = AD.grad(f, x);
        float[] g = grads[0].toFloatArray();
        assertArrayEquals(new float[]{-1f, -1f, -1f}, g, 1e-12f);
    }

    @Test
    void testSecondOrderThroughGrad() {
        // f(x) = sum(exp(x))
        // g = AD.grad(f, x)[0] = exp(x)
        // h = sum(g) -> gradient should be exp(x)
        RereDiffTensor x = new RereDiffTensor(new double[]{0, 1, 2}, 3);
        x.setRequiresGrad(true);
        IDiffTensor f = x.exp().sum();

        IDiffTensor[] grads = AD.grad(f, x);
        IDiffTensor g = grads[0];  // g = exp(x), still differentiable

        // Second order: sum(g) -> gradient = d(exp(x))/dx = exp(x)
        RereDiffTensor gTensor = (RereDiffTensor) g;
        gTensor.setRequiresGrad(true);
        IDiffTensor h = g.sum();

        h.backward();
        float[] d2 = x.gradData();
        assertArrayEquals(new float[]{1f, (float) Math.E, (float) (Math.E * Math.E)}, d2, 1e-10f);
    }

    @Test
    void testGradWithMultipleInputs() {
        RereDiffTensor a = new RereDiffTensor(new double[]{1, 2, 3}, 3);
        a.setRequiresGrad(true);
        RereDiffTensor b = new RereDiffTensor(new double[]{4, 5, 6}, 3);
        b.setRequiresGrad(true);

        IDiffTensor c = a.add(b);
        IDiffTensor f = c.sum();

        IDiffTensor[] grads = AD.grad(f, a, b);
        assertArrayEquals(new float[]{1f, 1f, 1f}, grads[0].toFloatArray(), 1e-12f);
        assertArrayEquals(new float[]{1f, 1f, 1f}, grads[1].toFloatArray(), 1e-12f);
    }

    @Test
    void testGradWithMul() {
        RereDiffTensor a = new RereDiffTensor(new double[]{1, 2, 3}, 3);
        a.setRequiresGrad(true);
        RereDiffTensor b = new RereDiffTensor(new double[]{4, 5, 6}, 3);
        b.setRequiresGrad(true);

        IDiffTensor c = a.mul(b);
        IDiffTensor f = c.sum();

        IDiffTensor[] grads = AD.grad(f, a, b);
        assertArrayEquals(new float[]{4f, 5f, 6f}, grads[0].toFloatArray(), 1e-12f);
        assertArrayEquals(new float[]{1f, 2f, 3f}, grads[1].toFloatArray(), 1e-12f);
    }
}
