package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

public class GpuDebugTest2 {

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
        GpuGraphExecutor.resetCooldown();
    }

    private IDiffVector noFusion(IDiffVector x) { return x.abs(); }
    private RereDiffVector lossOf(IDiffVector w, IDiffVector x) {
        return (RereDiffVector) noFusion(w.mul(x)).sum();
    }

    @Test
    void debugSameGraphTwoSteps() {
        if (!GpuOptionalRuntime.isGpuAvailable()) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;
        RereDiffTensor xT = ((RereDiffVector) x).tensor;

        // Step 1
        NativeGraphResult r1 = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(r1);
        System.out.println("[DBG2] Step1 native loss=" + r1.loss() + " leaves=" + r1.leaves().size());
        for (int i = 0; i < r1.grads().size(); i++) {
            System.out.println("[DBG2] Step1 native grad[" + i + "]=" + java.util.Arrays.toString(r1.grads().get(i)));
        }
        System.out.println("[DBG2] Step1 before apply: wT.gradData=" + wT.gradData());
        RereDiffTensor.applyNativeGrads(r1.leaves(), r1.grads());
        System.out.println("[DBG2] Step1 after apply: wT.gradData=" + java.util.Arrays.toString(wT.gradData()));
        float[] gradAfterStep1 = wT.gradData().clone();
        System.out.println("[DBG2] Step1 gradAfterStep1=" + java.util.Arrays.toString(gradAfterStep1));

        // Zero grad
        wT.setGradData(null);
        xT.setGradData(null);
        System.out.println("[DBG2] After zero: wT.gradData=" + wT.gradData());

        // Step 2
        NativeGraphResult r2 = GpuGraphExecutor.tryExecutePure(loss);
        assertNotNull(r2);
        System.out.println("[DBG2] Step2 native loss=" + r2.loss());
        for (int i = 0; i < r2.grads().size(); i++) {
            System.out.println("[DBG2] Step2 native grad[" + i + "]=" + java.util.Arrays.toString(r2.grads().get(i)));
        }
        System.out.println("[DBG2] Step2 before apply: wT.gradData=" + wT.gradData());
        RereDiffTensor.applyNativeGrads(r2.leaves(), r2.grads());
        System.out.println("[DBG2] Step2 after apply: wT.gradData=" + java.util.Arrays.toString(wT.gradData()));
        
        System.out.println("[DBG2] gradAfterStep1=" + java.util.Arrays.toString(gradAfterStep1));
        System.out.println("[DBG2] wT after step2=" + java.util.Arrays.toString(wT.gradData()));
        
        assertArrayEquals(gradAfterStep1, wT.gradData(), (float) 1e-9);
    }
}
