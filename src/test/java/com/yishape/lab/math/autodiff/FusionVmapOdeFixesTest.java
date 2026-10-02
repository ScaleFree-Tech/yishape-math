package com.yishape.lab.math.autodiff;

import com.yishape.lab.math.autodiff.impl.FusedReductionOps;
import com.yishape.lab.math.autodiff.impl.ODEDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.autodiff.impl.TangentDiffTensor;
import com.yishape.lab.math.autodiff.support.OdeintConfig;
import com.yishape.lab.math.autodiff.vmap.VMapTransform;
import com.yishape.lab.math.linalg.IFloatVector;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import com.yishape.lab.math.optimize.ode.impl.RereDopri5Integrator;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression tests for the fusion/vmap/ODE/forward-mode agent supplement
 * (2026-10-02, strict-audit appendix A F-* findings).
 */
public class FusionVmapOdeFixesTest {

    private static TangentDiffTensor seed(double[] pv, float[] tv, int... shape) {
        RereDiffTensor p = (RereDiffTensor) AD.leafTensor(pv, shape);
        return TangentDiffTensor.seed(p, new RereFloatTensor(tv, shape));
    }

    // ---------- F-CRIT-1: in-place activation JVPs ----------

    @Test
    void inplaceReluJvpUsesMaskNotActivation() {
        // x=[-2,3], t=[1,1]; relu_ → tangent must be [0,1] (mask), not relu(t)=[1,1]
        TangentDiffTensor x = seed(new double[]{-2, 3}, new float[]{1, 1}, 2);
        x.relu_();
        float[] tan = x.getTangent().toFloatArray();
        assertEquals(0f, tan[0], 1e-6f, "negative lane tangent must be masked to 0");
        assertEquals(1f, tan[1], 1e-6f, "positive lane tangent passes through");
        float[] val = x.toFloatArray();
        assertEquals(0f, val[0], 1e-6f);
        assertEquals(3f, val[1], 1e-6f);
    }

    @Test
    void inplaceSigmoidJvpUsesDerivative() {
        // x=[0], t=[1]; σ(0)=0.5 → JVP = 0.5*(1-0.5)*1 = 0.25, not σ(1)≈0.731
        TangentDiffTensor x = seed(new double[]{0}, new float[]{1}, 1);
        x.sigmoid_();
        assertEquals(0.25f, x.getTangent().toFloatArray()[0], 1e-5f,
            "sigmoid_ JVP must be s(1-s)·t");
    }

    @Test
    void inplaceTanhJvpUsesDerivative() {
        // x=[0], t=[1]; tanh(0)=0 → JVP = (1-0)·1 = 1, and tanh_(1)=0.761 would be wrong for t=2
        TangentDiffTensor x = seed(new double[]{0}, new float[]{2}, 1);
        x.tanh_();
        assertEquals(2f, x.getTangent().toFloatArray()[0], 1e-5f,
            "tanh_ JVP must be (1-th²)·t");
    }

    @Test
    void inplaceAbsJvpUsesOldSign() {
        // x=[-2,3], t=[1,1]; abs_ → tangent [-1,1] (sign of OLD primal)
        TangentDiffTensor x = seed(new double[]{-2, 3}, new float[]{1, 1}, 2);
        x.abs_();
        float[] tan = x.getTangent().toFloatArray();
        assertEquals(-1f, tan[0], 1e-6f, "negative lane flips tangent by sign(old x)");
        assertEquals(1f, tan[1], 1e-6f);
    }

    // ---------- F-CRIT-2: rdiv JVP sign ----------

    @Test
    void rdivJvpHasCorrectSign() {
        // x=[2], t=[1]; rdiv(2.0): y=2/x, dy/dx=-2/x²=-0.5 → JVP=-0.5
        TangentDiffTensor x = seed(new double[]{2}, new float[]{1}, 1);
        IDiffTensor y = x.rdiv(2.0f);
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(-0.5f, tan[0], 1e-4f, "rdiv JVP must be -scalar·t/x² (sign was double-flipped)");
    }

    // ---------- F-CRIT-3: fill_ zero tangent ----------

    @Test
    void fillZeroesTangent() {
        TangentDiffTensor x = seed(new double[]{1, 2}, new float[]{5, 5}, 2);
        x.fill_(0f);
        float[] tan = x.getTangent().toFloatArray();
        assertEquals(0f, tan[0], 1e-6f, "constant has zero derivative");
        assertEquals(0f, tan[1], 1e-6f);
        assertEquals(0f, x.toFloatArray()[0], 1e-6f);
    }

    // ---------- F-CRIT-4: where with constant other ----------

    @Test
    void whereConstantOtherAppliesOp() {
        // condition nonzero → keep this; zero → take other(=0)
        TangentDiffTensor x = seed(new double[]{1, 2}, new float[]{10, 20}, 2);
        RereFloatTensor cond = new RereFloatTensor(new float[]{1, 0}, 2);
        RereFloatTensor other = new RereFloatTensor(new float[]{0, 0}, 2);
        IDiffTensor y = x.where(cond, other);
        float[] val = y.toFloatArray();
        float[] tan = ((TangentDiffTensor) y).getTangent().toFloatArray();
        assertEquals(1f, val[0], 1e-6f, "selected lane keeps primal");
        assertEquals(0f, val[1], 1e-6f, "unselected lane takes other");
        assertEquals(10f, tan[0], 1e-6f, "selected lane keeps tangent");
        assertEquals(0f, tan[1], 1e-6f, "unselected lane tangent is 0");
    }

    // ---------- F-CRIT-5: MixedMode.jvp must throw on escape ----------

    @Test
    void jvpThrowsWhenFnEscapesTangentTracking() {
        RereDiffVector xVec = new RereDiffVector((RereDiffTensor) AD.leafTensor(new double[]{3}, 1));
        IFloatVector tan = IFloatVector.of(new float[]{1});
        // Note: pow(float) IS correctly overridden (JVP = n·x^(n-1)·t) — the agent's
        // escape example was pow(double), whose IFloatVector return type cannot flow
        // through jvp's IDiffVector signature anyway. The guard must still catch ANY
        // escape; here we force one by rebuilding a non-tangent vector from the primal.
        assertThrows(IllegalStateException.class,
            () -> MixedMode.jvp(v -> AD.vector(v.getValue()), xVec, tan),
            "jvp must throw when fn escapes tangent tracking, not silently return the primal value");
    }

    // ---------- F-CRIT-7: normalize must not corrupt the input leaf ----------

    @Test
    void normalizeDoesNotMutateInputLeaf() {
        RereDiffVector x = new RereDiffVector((RereDiffTensor) AD.leafTensor(new double[]{3, 4}, 2));
        float[] before = x.getValue().getData().clone();
        FusedReductionOps ops = new FusedReductionOps(x);
        IDiffVector out = ops.normalize(2.0);
        assertNotNull(out);
        float[] after = x.getValue().getData();
        for (int i = 0; i < before.length; i++) {
            assertEquals(before[i], after[i], 1e-6f,
                "input leaf storage must not be overwritten by normalize (F-CRIT-7 aliasing)");
        }
    }

    // ---------- F-HIGH-1: vector vmap preserves gradient flow ----------

    @Test
    void vectorVmapGradientsReachInputs() {
        RereDiffTensor p1 = (RereDiffTensor) AD.leafTensor(new double[]{1, 2}, 2);
        RereDiffTensor p2 = (RereDiffTensor) AD.leafTensor(new double[]{3, 4}, 2);
        IDiffVector[] ys = VMapTransform.vmap(
            v -> v.mul(2f),
            List.of(new RereDiffVector(p1), new RereDiffVector(p2)));
        assertEquals(2, ys.length);
        // sum both outputs and backward — grads must land on p1 and p2
        IDiffVector total = ys[0].add(ys[1]);
        total.sum().backward();
        assertNotNull(p1.grad(), "vector vmap must propagate gradient to input 1");
        assertNotNull(p2.grad(), "vector vmap must propagate gradient to input 2");
        // d(sum(2·p1 + 2·p2))/dp1 = 2
        float[] g1 = p1.grad().toFloatArray();
        assertEquals(2f, g1[0], 1e-4f);
        assertEquals(2f, g1[1], 1e-4f);
    }

    // ---------- F-HIGH-2: Dopri5 checkpoints carry real times ----------

    @Test
    void dopri5CheckpointsCarryTimes() {
        // dy/dt = y, y0=1 on [0,1] → y(1)=e; adaptive steps give non-uniform checkpoints
        com.yishape.lab.math.linalg.IDoubleVector y0 =
            com.yishape.lab.math.linalg.IDoubleVector.of(new double[]{1.0});
        RereDopri5Integrator.Dopri5Result r = RereDopri5Integrator.integrateForward(
            v -> v, y0, 0.0, 1.0, OdeintConfig.dopri5());
        List<RereDopri5Integrator.Checkpoint> cps = r.checkpoints();
        assertFalse(cps.isEmpty());
        assertEquals(0.0, cps.get(0).t(), 1e-12, "first checkpoint must be at t0");
        assertEquals(1.0, cps.get(cps.size() - 1).t(), 1e-9, "final checkpoint must be at t1");
        for (int i = 1; i < cps.size(); i++) {
            assertTrue(cps.get(i).t() >= cps.get(i - 1).t() - 1e-12,
                "checkpoint times must be non-decreasing");
        }
        // forward value sanity: y(1) ≈ e
        assertEquals(Math.E, r.y().get(0), 1e-4);
    }

    @Test
    void odeintAdaptiveBackwardProducesFiniteGrad() {
        RereDiffVector z0 = new RereDiffVector((RereDiffTensor) AD.leafTensor(new double[]{1.0}, 1));
        ODEDiffVector out = new ODEDiffVector(v -> v, z0, 0.0, 1.0, 0.1, OdeintConfig.dopri5());
        out.sum().backward();
        float[] g = z0.grad().toFloatArray();
        assertFalse(Float.isNaN(g[0]) || Float.isInfinite(g[0]),
            "adaptive ODE adjoint gradient must be finite (F-HIGH-2 per-interval dt)");
        // dy/dt=y on [0,1]: d(y(1))/dy0 = e ≈ 2.718
        assertEquals(Math.E, g[0], 1e-2);
    }
}
