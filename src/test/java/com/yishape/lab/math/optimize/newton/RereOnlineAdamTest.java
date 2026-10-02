package com.yishape.lab.math.optimize.newton;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link RereOnlineAdam}.
 */
class RereOnlineAdamTest {

    @Test
    void defaultConstructor() {
        RereOnlineAdam adam = new RereOnlineAdam();
        assertEquals(0.001, adam.getCurrentLearningRate(), 1e-10);
        assertEquals(0, adam.getCurrentStep());
        assertFalse(adam.isInitialized());
    }

    @Test
    void constructor_withLR() {
        RereOnlineAdam adam = new RereOnlineAdam(0.01f);
        // Optimizer state is float32 (OPT-H1): 0.01f widens to 0.009999999776482582.
        // Tolerance must be float32-scale (~1e-7), not double-scale 1e-10.
        assertEquals(0.01, adam.getCurrentLearningRate(), 1e-6);
    }

    @Test
    void constructor_fullParams() {
        RereOnlineAdam adam = new RereOnlineAdam(0.001f, 0.9f, 0.999f);
        assertNotNull(adam);
    }

    @Test
    void initialize() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f, 3.0f});
        adam.initialize(params);
        assertTrue(adam.isInitialized());
    }

    @Test
    void step_updatesParams() {
        RereOnlineAdam adam = new RereOnlineAdam(0.01f);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        adam.initialize(params);

        IVector<Float> grad = Linalg.vector(new float[]{0.5f, 0.3f});
        IVector<Float> newParams = adam.step(grad);

        assertNotNull(newParams);
        assertEquals(1, adam.getCurrentStep());
    }

    @Test
    void reset() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        adam.initialize(params);
        adam.step(Linalg.vector(new float[]{0.1f, 0.1f}));

        adam.reset();
        assertEquals(0, adam.getCurrentStep());
        assertFalse(adam.isInitialized());
    }

    @Test
    void clone_createsDeepCopy() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        adam.initialize(params);
        adam.step(Linalg.vector(new float[]{0.1f, 0.1f}));

        var clone = adam.clone();
        assertEquals(adam.getCurrentStep(), clone.getCurrentStep());
        assertEquals(adam.getCurrentLearningRate(), clone.getCurrentLearningRate());
    }

    @Test
    void amsgrad() {
        RereOnlineAdam adam = new RereOnlineAdam();
        adam.setAmsgrad(true);
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        adam.initialize(params);

        IVector<Float> grad = Linalg.vector(new float[]{0.5f, 0.3f});
        IVector<Float> result = adam.step(grad);
        assertNotNull(result);
    }

    @Test
    void setBeta1Beta2() {
        RereOnlineAdam adam = new RereOnlineAdam();
        adam.setBeta1(0.8f).setBeta2(0.99f);
        assertNotNull(adam);
    }

    @Test
    void convergenceOnSimpleFunction() {
        // Minimize f(x) = x^2, gradient = 2x
        RereOnlineAdam adam = new RereOnlineAdam(0.01f);
        IVector<Float> params = Linalg.vector(new float[]{5.0f});
        adam.initialize(params);

        for (int i = 0; i < 1000; i++) {
            IVector<Float> p = adam.getCurrentParams();
            IVector<Float> grad = Linalg.vector(new float[]{2f * (float)p.get(0)});
            adam.step(grad);
        }

        IVector<Float> finalParams = adam.getCurrentParams();
        assertEquals(0.0, finalParams.get(0), 0.5);
    }

    @Test
    void stateDict() {
        RereOnlineAdam adam = new RereOnlineAdam();
        IVector<Float> params = Linalg.vector(new float[]{1.0f, 2.0f});
        adam.initialize(params);
        adam.step(Linalg.vector(new float[]{0.1f, 0.1f}));

        java.util.Map<String, float[]> state = adam.optimizerStateDict();
        assertNotNull(state);
        assertTrue(state.containsKey("step"));
    }

    @Test
    void setters_returnThis() {
        RereOnlineAdam adam = new RereOnlineAdam();
        RereOnlineAdam result = adam.setEpsilon(1e-6f)
            .setWeightDecay(0.001f)
            .setVerbose(false)
            .setSkipGradientValidation(true)
            .setLrDecayRate(0.01f)
            .setLrDecayStep(100);
        assertSame(adam, result);
    }
}
