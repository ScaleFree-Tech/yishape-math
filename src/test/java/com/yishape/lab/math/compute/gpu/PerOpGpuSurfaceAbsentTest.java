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
    void wholeGraphSurfaceStillPresent() throws Exception {
        // Migration keeps the whole-graph bridge — must NOT be deleted
        Class.forName("com.yishape.lab.math.compute.gpu.GpuOptionalRuntime");
        Class.forName("com.yishape.lab.math.autodiff.graph.GpuGraphExecutor");
    }
}
