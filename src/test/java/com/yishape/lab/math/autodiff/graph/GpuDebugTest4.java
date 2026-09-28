package com.yishape.lab.math.autodiff.graph;

import com.yishape.lab.math.autodiff.AD;
import com.yishape.lab.math.autodiff.IDiffVector;
import com.yishape.lab.math.autodiff.impl.RereDiffTensor;
import com.yishape.lab.math.autodiff.impl.RereDiffVector;
import com.yishape.lab.math.compute.gpu.GpuOptionalRuntime;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

public class GpuDebugTest4 {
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
    void debugHpcSameGraphTwoSteps() {
        if (!HpcOptionalRuntime.isNativeRuntimeAvailable()) return;
        IDiffVector w = AD.vector(new double[]{2, 2, 2});
        IDiffVector x = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss = lossOf(w, x);
        RereDiffTensor wT = ((RereDiffVector) w).tensor;

        // Step 1
        NativeGraphResult r1 = HpcGraphExecutor.tryExecutePure(loss);
        assertNotNull(r1);
        System.out.println("[DBG4-HPC] Step1 native loss=" + r1.loss());
        for (int i = 0; i < r1.grads().size(); i++) {
            System.out.println("[DBG4-HPC] Step1 native grad[" + i + "]=" + java.util.Arrays.toString(r1.grads().get(i)));
        }
        RereDiffTensor.applyNativeGrads(r1.leaves(), r1.grads().stream().map(arr -> { float[] f = new float[arr.length]; for (int i = 0; i < arr.length; i++) f[i] = (float) arr[i]; return f; }).collect(java.util.stream.Collectors.toList()));
        float[] gradAfterStep1 = wT.gradData().clone();

        // Zero
        wT.setGradData(null);
        ((RereDiffVector) x).tensor.setGradData(null);

        // Step 2 - same graph
        NativeGraphResult r2 = HpcGraphExecutor.tryExecutePure(loss);
        assertNotNull(r2);
        System.out.println("[DBG4-HPC] Step2 native loss=" + r2.loss());
        for (int i = 0; i < r2.grads().size(); i++) {
            System.out.println("[DBG4-HPC] Step2 native grad[" + i + "]=" + java.util.Arrays.toString(r2.grads().get(i)));
        }
        RereDiffTensor.applyNativeGrads(r2.leaves(), r2.grads().stream().map(arr -> { float[] f = new float[arr.length]; for (int i = 0; i < arr.length; i++) f[i] = (float) arr[i]; return f; }).collect(java.util.stream.Collectors.toList()));
        
        System.out.println("[DBG4-HPC] gradAfterStep1=" + java.util.Arrays.toString(gradAfterStep1));
        System.out.println("[DBG4-HPC] wT after step2=" + java.util.Arrays.toString(wT.gradData()));
        assertArrayEquals(gradAfterStep1, wT.gradData(), 1e-9f,
            "HPC step 2 grads must equal step 1");
    }

    @Test
    void debugGpuSingleCallBinaryDirect() {
        if (!GpuOptionalRuntime.isGpuAvailable()) return;
        
        // Build two IDENTICAL graphs with the SAME data
        IDiffVector w1 = AD.vector(new double[]{2, 2, 2});
        IDiffVector x1 = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss1 = lossOf(w1, x1);
        
        IDiffVector w2 = AD.vector(new double[]{2, 2, 2});
        IDiffVector x2 = AD.vector(new double[]{3, 4, 5});
        RereDiffVector loss2 = lossOf(w2, x2);
        
        // Call 1
        NativeGraphResult r1 = GpuGraphExecutor.tryExecutePure(loss1.tensor);
        assertNotNull(r1);
        System.out.println("[DBG4-GPU] Call1 loss=" + r1.loss() + " grad0=" + java.util.Arrays.toString(r1.grads().get(0)));
        
        // Call 2 on DIFFERENT graph, same data
        NativeGraphResult r2 = GpuGraphExecutor.tryExecutePure(loss2.tensor);
        assertNotNull(r2);
        System.out.println("[DBG4-GPU] Call2 loss=" + r2.loss() + " grad0=" + java.util.Arrays.toString(r2.grads().get(0)));
        
        assertArrayEquals(r1.grads().get(0), r2.grads().get(0), 1e-9f,
            "Two identical graphs should produce same grads");
    }
}
