package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.gpu.GpuSwitch;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

public class GpuDebugTest {

    private static List<float[]> toFloatGrads(List<double[]> in) {
        List<float[]> out = new ArrayList<>(in.size());
        for (double[] d : in) {
            float[] f = new float[d.length];
            for (int i = 0; i < d.length; i++) f[i] = (float) d[i];
            out.add(f);
        }
        return out;
    }

    @BeforeAll
    static void setup() {
        System.setProperty("yishape.gpu.minElements", "0");
        System.setProperty("yishape.gpu.minAvgNodeElems", "0");
        // WHY: whole-graph GPU is opt-in (GpuConfig.allowWholeGraphAttempts defaults
        // to false); this test exercises tryExecutePure directly, so the gate must be
        // opened here — same pattern as GpuCacheTest/GpuGraphExecutorTest/MixedModeGpuTest.
        System.setProperty("yishape.gpu.wholegraph", "true");
        GpuGraphExecutor.resetCooldown();
    }

    @AfterAll
    static void tearDown() {
        // restore defaults so batch siblings in the same JVM keep the opt-in gate closed
        System.clearProperty("yishape.gpu.wholegraph");
        System.clearProperty("yishape.gpu.minElements");
        System.clearProperty("yishape.gpu.minAvgNodeElems");
    }

    @Test
    void debugAbsMulSum() {
        if (!GpuOptionalRuntime.isGpuAvailable()) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffTensor wT = ((RereDiffVector) w).tensor;
        RereDiffTensor xT = ((RereDiffVector) x).tensor;
        // abs(mul(w,x)).sum()
        IDiffVector mul = w.mul(x);
        IDiffVector abs = mul.abs();
        RereDiffVector loss = (RereDiffVector) abs.sum();

        // Check graph structure
        RereDiffTensor root = loss.tensor;
        System.out.println("[DEBUG] Root op=" + root.opTag() + " shape=" + java.util.Arrays.toString(root.shape()) + " exportShape=" + java.util.Arrays.toString(root.exportShape()));
        if (root.inputs() != null) {
            for (int i = 0; i < root.inputs().size(); i++) {
                RereDiffTensor inp = root.inputs().get(i);
                System.out.println("[DEBUG]   input[" + i + "] op=" + inp.opTag() + " shape=" + java.util.Arrays.toString(inp.shape()) + " exportShape=" + java.util.Arrays.toString(inp.exportShape()));
            }
        }

        // Native execution
        NativeGraphResult r = GpuGraphExecutor.tryExecutePure(root);
        assertNotNull(r, "GPU should succeed");
        System.out.println("[DEBUG] GPU loss=" + r.loss());
        for (int i = 0; i < r.leaves().size(); i++) {
            float[] g = r.grads().get(i);
            System.out.println("[DEBUG] GPU leaf[" + i + "] grad=" + java.util.Arrays.toString(java.util.Arrays.copyOf(g, Math.min(g.length, 5))) + " len=" + g.length);
        }

        // Apply native grads
        RereDiffTensor.applyNativeGrads(r.leaves(), r.grads());
        System.out.println("[DEBUG] After applyNativeGrads: w.grad=" + java.util.Arrays.toString(wT.gradData()));
        System.out.println("[DEBUG] After applyNativeGrads: x.grad=" + java.util.Arrays.toString(xT.gradData()));

        // CPU backward
        float[] wGradCpu = wT.gradData().clone();
        float[] xGradCpu = xT.gradData().clone();
        wT.setGradData(null);
        xT.setGradData(null);
        loss.backward();
        System.out.println("[DEBUG] CPU w.grad=" + java.util.Arrays.toString(wT.gradData()));
        System.out.println("[DEBUG] CPU x.grad=" + java.util.Arrays.toString(xT.gradData()));
    }
}
