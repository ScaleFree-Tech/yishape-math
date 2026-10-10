package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Item 28: {@code step(IVector)} must accept double AND float gradients with
 * either param precision. The float-migration left a bare
 * {@code ((IFloatVector) gradient).getData()} cast that threw
 * ClassCastException on double-backed input.
 */
class RereOnlineStepInputTypeBugfixTest {

    /** D-case pin: SGD lr=1.0, p=[1,2], g=[0.01,0.02] → [0.99, 1.98]. */
    private static final float[] D_PARAMS = {1.0f, 2.0f};
    private static final float[] D_GRAD = {0.01f, 0.02f};

    private static void assertFiniteAndChanged(IVector<?> updated, float[] initial) {
        assertNotNull(updated, "step() must return updated params");
        assertEquals(initial.length, updated.size());
        for (int i = 0; i < initial.length; i++) {
            double v = ((Number) updated.get(i)).doubleValue();
            assertTrue(Double.isFinite(v), "updated param[" + i + "] must be finite, got " + v);
            assertNotEquals((double) initial[i], v, "param[" + i + "] must change after step()");
        }
    }

    // ---- SGD ----

    @Test
    void sgd_doubleParams_doubleGrad() {
        RereOnlineSGD sgd = new RereOnlineSGD(1.0);
        IVector<?> params = Linalg.vector(new double[]{D_PARAMS[0], D_PARAMS[1]});
        sgd.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = sgd.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void sgd_doubleParams_floatGrad() {
        RereOnlineSGD sgd = new RereOnlineSGD(1.0);
        IVector<?> params = Linalg.vector(new double[]{D_PARAMS[0], D_PARAMS[1]});
        sgd.initialize(params);
        IVector<?> grad = Linalg.vector(new float[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = sgd.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void sgd_floatParams_doubleGrad() {
        RereOnlineSGD sgd = new RereOnlineSGD(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        sgd.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = sgd.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void sgd_floatParams_floatGrad_knownGoodDCase() {
        RereOnlineSGD sgd = new RereOnlineSGD(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        sgd.initialize(params);
        IVector<?> grad = Linalg.vector(new float[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = sgd.step(grad);
        assertEquals(0.99, ((Number) updated.get(0)).doubleValue(), 1e-5);
        assertEquals(1.98, ((Number) updated.get(1)).doubleValue(), 1e-5);
    }

    // ---- Adam ----

    @Test
    void adam_doubleParams_doubleGrad() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<?> params = Linalg.vector(new double[]{D_PARAMS[0], D_PARAMS[1]});
        adam.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = adam.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void adam_doubleParams_floatGrad() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<?> params = Linalg.vector(new double[]{D_PARAMS[0], D_PARAMS[1]});
        adam.initialize(params);
        IVector<?> grad = Linalg.vector(new float[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = adam.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void adam_floatParams_doubleGrad() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        adam.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = adam.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void adam_floatParams_floatGrad_noThrowAndFinite() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        adam.initialize(params);
        IVector<?> grad = Linalg.vector(new float[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = adam.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    // ---- residual-5: Adadelta / Adagrad / AdamW / LAMB / RMSprop ----
    // Each must accept a double gradient when params are float-backed
    // (bare IFloatVector cast CCE on double grads).

    @Test
    void adadelta_floatParams_doubleGrad() {
        RereOnlineAdadelta opt = new RereOnlineAdadelta();
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        opt.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = opt.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void adagrad_floatParams_doubleGrad() {
        RereOnlineAdagrad opt = new RereOnlineAdagrad(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        opt.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = opt.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void adamw_floatParams_doubleGrad() {
        RereOnlineAdamW opt = new RereOnlineAdamW(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        opt.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = opt.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void lamb_floatParams_doubleGrad() {
        RereOnlineLAMB opt = new RereOnlineLAMB(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        opt.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = opt.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }

    @Test
    void rmsprop_floatParams_doubleGrad() {
        RereOnlineRMSprop opt = new RereOnlineRMSprop(1.0);
        IVector<?> params = Linalg.vector(new float[]{D_PARAMS[0], D_PARAMS[1]});
        opt.initialize(params);
        IVector<?> grad = Linalg.vector(new double[]{D_GRAD[0], D_GRAD[1]});
        IVector<?> updated = opt.step(grad);
        assertFiniteAndChanged(updated, D_PARAMS);
    }
}
