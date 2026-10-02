package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link RereOnlineSGD}.
 */
class RereOnlineSGDTest {

    @Test
    void defaultConstructor() {
        RereOnlineSGD sgd = new RereOnlineSGD();
        // Optimizer state is float32 (OPT-H1): default 0.01f widens to 0.009999999776482582.
        assertEquals(0.01, sgd.getCurrentLearningRate(), 1e-6);
        assertEquals(0, sgd.getCurrentStep());
        assertFalse(sgd.isInitialized());
    }

    @Test
    void constructor_withLR() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f);
        // float32 state: 0.1f widens to 0.10000000149011612 — tolerance must be float32-scale.
        assertEquals(0.1, sgd.getCurrentLearningRate(), 1e-6);
    }

    @Test
    void constructor_withMomentum() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f, 0.9f);
        assertNotNull(sgd);
    }

    @Test
    void initialize() {
        RereOnlineSGD sgd = new RereOnlineSGD();
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f});
        sgd.initialize(params);
        assertTrue(sgd.isInitialized());
        IVector<Float> current = sgd.getCurrentParams();
        assertEquals(3, current.size());
    }

    @Test
    void step_updatesParams() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        sgd.initialize(params);

        IVector<Float> grad = Linalg.vector(new float[]{0.5f, 0.3f});
        IVector<Float> newParams = sgd.step(grad);

        assertNotNull(newParams);
        assertEquals(1, sgd.getCurrentStep());
        // params should have moved in negative gradient direction
        assertTrue(newParams.get(0) < 1.0);
    }

    @Test
    void step_withLoss() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        sgd.initialize(params);

        IVector<Float> grad = Linalg.vector(new float[]{0.5f, 0.3f});
        IVector<Float> newParams = sgd.step(grad, 1.5f);
        assertNotNull(newParams);
    }

    @Test
    void reset() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        sgd.initialize(params);

        sgd.step(Linalg.vector(new float[]{0.1f, 0.1f}));
        sgd.step(Linalg.vector(new float[]{0.1f, 0.1f}));
        assertEquals(2, sgd.getCurrentStep());

        sgd.reset();
        assertEquals(0, sgd.getCurrentStep());
        assertFalse(sgd.isInitialized());
    }

    @Test
    void clone_createsCopy() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f, 0.9f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        sgd.initialize(params);
        sgd.step(Linalg.vector(new float[]{0.1f, 0.1f}));

        var clone = sgd.clone();
        assertEquals(sgd.getCurrentStep(), clone.getCurrentStep());
        assertEquals(sgd.getCurrentLearningRate(), clone.getCurrentLearningRate());
    }

    @Test
    void setLearningRate() {
        RereOnlineSGD sgd = new RereOnlineSGD();
        sgd.setLearningRate(0.5f);
        assertEquals(0.5, sgd.getCurrentLearningRate(), 1e-10);
    }

    @Test
    void setCurrentParams() {
        RereOnlineSGD sgd = new RereOnlineSGD();
        IVector<Float> params = Linalg.vector(new float[]{5.0f, 6.0f});
        sgd.initialize(params);

        IVector<Float> newParams = Linalg.vector(new float[]{7.0f, 8.0f});
        sgd.setCurrentParams(newParams);
        assertEquals(7.0, sgd.getCurrentParams().get(0), 1e-10);
    }

    @Test
    void stateDict() {
        RereOnlineSGD sgd = new RereOnlineSGD(0.1f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        sgd.initialize(params);
        sgd.step(Linalg.vector(new float[]{0.1f, 0.1f}));

        java.util.Map<String, float[]> state = sgd.optimizerStateDict();
        assertNotNull(state);
        assertFalse(state.isEmpty());
    }

    @Test
    void convergenceOnSimpleFunction() {
        // Minimize f(x) = x^2, gradient = 2x
        RereOnlineSGD sgd = new RereOnlineSGD(0.01f);
        IVector<Float> params = Linalg.vector(new float[]{5.0f});
        sgd.initialize(params);

        for (int i = 0; i < 500; i++) {
            IVector<Float> p = sgd.getCurrentParams();
            IVector<Float> grad = Linalg.vector(new float[]{2f * (float)p.get(0)});
            sgd.step(grad);
        }

        IVector<Float> finalParams = sgd.getCurrentParams();
        assertEquals(0.0, finalParams.get(0), 0.5);
    }
}
