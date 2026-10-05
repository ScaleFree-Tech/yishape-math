package com.yishape.lab.math.compute.gpu;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Structural guard for per-op GPU surface removal (migration plan Task 1.2/1.3).
 * The decorator/dispatch classes must no longer exist on the classpath;
 * whole-graph classes (GpuOptionalRuntime, GpuGraphExecutor) must stay.
 */
public class PerOpGpuSurfaceAbsentTest {

    @Test
    void gpuComputerDecoratorsGone() {
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.compute.GPUFloatComputer"));
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.compute.GPUDoubleComputer"));
    }

    @Test
    void gpuOpFamilyGone() {
        for (String cls : new String[]{
                "com.yishape.lab.math.compute.gpu.GpuGemm",
                "com.yishape.lab.math.compute.gpu.GpuActivation",
                "com.yishape.lab.math.compute.gpu.GpuReduce",
                "com.yishape.lab.math.compute.gpu.GpuLayerNorm",
                "com.yishape.lab.math.compute.gpu.GpuBatchNorm",
                "com.yishape.lab.math.compute.gpu.GpuGroupNorm",
                "com.yishape.lab.math.autodiff.vmap.GpuVMap"}) {
            assertThrows(ClassNotFoundException.class, () -> Class.forName(cls),
                    cls + " must be deleted");
        }
    }

    @Test
    void perOpTryMethodsGoneFromOptionalRuntime() throws Exception {
        Class<?> rt = Class.forName("com.yishape.lab.math.compute.gpu.GpuOptionalRuntime");
        for (String m : new String[]{
                "tryMatMul", "tryFlatMatMul", "tryAdd", "trySub", "tryMul", "tryDiv",
                "tryRelu", "tryGelu", "trySigmoid", "tryTanh", "tryReduce",
                "tryLayerNorm", "tryBatchNorm", "tryIm2col", "tryGather",
                "tryFloatMatMul", "tryFloatFlatMatMul", "tryFloatAdd", "tryFloatRelu",
                "tryFloatExp", "tryFloatReduce", "tryFloatActivation", "tryFloatSigmoid"}) {
            for (var method : rt.getDeclaredMethods()) {
                if (method.getName().equals(m)) {
                    throw new AssertionError("per-op method still present: " + m);
                }
            }
        }
    }

    @Test
    void wholeGraphSurfaceStillPresent() throws Exception {
        // Migration keeps the whole-graph bridge — must NOT be deleted
        Class<?> rt = Class.forName("com.yishape.lab.math.compute.gpu.GpuOptionalRuntime");
        for (String m : new String[]{
                "isGpuAvailable", "tryExecuteGraph", "tryExecuteGraphBinary",
                "tryExecuteCachedStep", "tryExecuteCachedStepWithAdamRaw",
                "tryDownloadAdamWeightsRaw", "isGpuCacheWarm"}) {
            boolean found = false;
            for (var method : rt.getDeclaredMethods()) {
                if (method.getName().equals(m)) { found = true; break; }
            }
            if (!found) throw new AssertionError("whole-graph method missing: " + m);
        }
        Class.forName("com.yishape.lab.math.autodiff.graph.GpuGraphExecutor");
    }
}
