package com.yishape.lab.math.autodiff.impl;

import com.yishape.lab.math.autodiff.IDiffTensor;
import com.yishape.lab.math.linalg.tensor.IFloatTensor;
import com.yishape.lab.math.linalg.tensor.ITensor;
import com.yishape.lab.math.linalg.tensor.RereFloatTensor;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * Differentiable Neural ODE layer (tensor version): RK4 forward integration and adjoint backward.
 * 可微 Neural ODE 层（张量版）：RK4 前向积分与伴随法反向。
 *
 * <p>Stores the state trajectory during forward; backward walks adjoint equations in reverse time.
 * Supports any N-D tensor primal type (batches of features, images, etc.).
 */
public class ODEDiffTensor extends RereDiffTensor {

    public ODEDiffTensor(Function<IDiffTensor, IDiffTensor> dynamics, IDiffTensor z0,
                         double t0, double t1, double dt) {
        super(new double[1], 1); // placeholder, will overwrite in body
        RereDiffTensor z0r = (RereDiffTensor) z0;
        List<IFloatTensor> trajectory = new ArrayList<>();
        IFloatTensor y0 = z0r.value().copy();
        trajectory.add(y0.copy());
        IFloatTensor y = integrateForward(dynamics, y0, t0, t1, dt, trajectory);
        this.setValue((RereFloatTensor) y);
        this.setIsLeaf(false);
        this.setInputs(new ArrayList<>());
        this.inputs().add(z0r);
        this.setBackwardFn(buildAdjointBackward(dynamics, z0r, trajectory, t0, t1, dt));
    }

    private static IFloatTensor integrateForward(Function<IDiffTensor, IDiffTensor> dynamics,
                                                  IFloatTensor y0, double t0, double t1, double dt,
                                                  List<IFloatTensor> trajectory) {
        IFloatTensor y = y0;
        double t = t0;
        while (t < t1) {
            double h = Math.min(dt, t1 - t);
            y = rk4Step(dynamics, y, h);
            trajectory.add(y.copy());
            t += h;
        }
        return y;
    }

    private static IFloatTensor rk4Step(Function<IDiffTensor, IDiffTensor> dynamics,
                                         IFloatTensor y, double h) {
        float hf = (float) h;
        IFloatTensor k1 = evalDynamics(dynamics, y);
        IFloatTensor k2 = evalDynamics(dynamics, y.add(k1.mul(hf / 2.0f)));
        IFloatTensor k3 = evalDynamics(dynamics, y.add(k2.mul(hf / 2.0f)));
        IFloatTensor k4 = evalDynamics(dynamics, y.add(k3.mul(hf)));
        return y.add(k1.add(k2.mul(2.0f)).add(k3.mul(2.0f)).add(k4).mul(hf / 6.0f));
    }

    /** Evaluate dynamics as a pure tensor function (no gradient tracking). */
    private static IFloatTensor evalDynamics(Function<IDiffTensor, IDiffTensor> dynamics,
                                              IFloatTensor z) {
        RereDiffTensor zv = new RereDiffTensor(z.toFloatArray(), z.shape());
        return ((RereDiffTensor) dynamics.apply(zv)).value();
    }

    private static Consumer<RereDiffTensor> buildAdjointBackward(
            Function<IDiffTensor, IDiffTensor> dynamics, RereDiffTensor z0r,
            List<IFloatTensor> trajectory, double t0, double t1, double dt) {
        return (self) -> {
            IFloatTensor a = IFloatTensor.tensor(self.gradData().clone(), trajectory.get(0).shape());
            for (int i = trajectory.size() - 1; i > 0; i--) {
                double h = (i == trajectory.size() - 1)
                    ? t1 - (t0 + (trajectory.size() - 2) * dt) : dt;
                IFloatTensor zi = trajectory.get(i);
                a = adjointRk4Step(dynamics, zi, a, -Math.abs(h));
            }
            z0r.accGrad(a.toFloatArray());
        };
    }

    private static IFloatTensor adjointRk4Step(Function<IDiffTensor, IDiffTensor> dynamics,
                                                IFloatTensor z, IFloatTensor a, double h) {
        // Adjoint equation: da/dt = -J^T*a = -VJP.  The RK4 assumes dz/dt = f(z),
        // so we negate h to account for the extra negative in the adjoint.
        float hf = (float) h;
        IFloatTensor k1 = computeVJP(dynamics, z, a);
        IFloatTensor k2 = computeVJP(dynamics, z, a.add(k1.mul(-hf / 2.0f)));
        IFloatTensor k3 = computeVJP(dynamics, z, a.add(k2.mul(-hf / 2.0f)));
        IFloatTensor k4 = computeVJP(dynamics, z, a.add(k3.mul(-hf)));
        return a.add(k1.add(k2.mul(2.0f)).add(k3.mul(2.0f)).add(k4).mul(-hf / 6.0f));
    }

    /** Vector-Jacobian product ∂(dynamics(z))ᵀ·a via one local backward pass. / 单次局部反向求 VJP。 */
    private static IFloatTensor computeVJP(Function<IDiffTensor, IDiffTensor> dynamics,
                                            IFloatTensor z, IFloatTensor a) {
        RereDiffTensor zv = new RereDiffTensor(z.toFloatArray(), z.shape());
        RereDiffTensor fz = (RereDiffTensor) dynamics.apply(zv);
        fz.setGradData(a.toFloatArray());  // set gradient directly (no ThreadLocal state)
        fz.propagateGrad();           // backward with local collections (safe for nested calls)
        float[] grad = zv.gradData();
        zv.setGradData(null);               // clean up to avoid memory leak
        zv.setRequiresGrad(false);      // detach local graph
        return IFloatTensor.tensor(grad, z.shape());
    }
}
