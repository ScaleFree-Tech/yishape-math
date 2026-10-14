package com.yishape.lab.math.compute.gpu;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * yishape-math must carry NO GPU surface at all (2026-10-14).
 *
 * <p>History: this file started as {@code PerOpGpuSurfaceAbsentTest}, which
 * pinned "no per-OP GPU surface" after the 2026-10-06 whole-graph migration.
 * The contract is now stronger — the entire GPU infrastructure moved to
 * yishape-dl ({@code com.yishape.lab.dl.device.gpu}), so yishape-math must not
 * reference the Rust GPU side in any form.</p>
 *
 * <p>The empty {@code com.yishape.lab.math.compute.gpu} package is deliberate:
 * it is the "this package used to hold the GPU switch" marker this test asserts
 * against.</p>
 */
class NoGpuSurfaceTest {

    @Test
    void computeGpuPackageIsGone() {
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.compute.gpu.GpuSwitch"),
                "yishape-math must not carry GpuSwitch — it lives in yishape-dl now");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.compute.gpu.GpuOptionalRuntime"),
                "yishape-math must not carry GpuOptionalRuntime — it lives in yishape-dl now");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.compute.gpu.GpuConfig"),
                "yishape-math must not carry GpuConfig — it lives in yishape-dl now");
    }

    @Test
    void gpuGraphExecutorIsGone() {
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.autodiff.graph.GpuGraphExecutor"),
                "yishape-math must not carry the AD GPU stage executor");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.autodiff.graph.NativeGraphResult"),
                "yishape-math must not carry NativeGraphResult");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.autodiff.graph.NativeGraphValidator"),
                "yishape-math must not carry NativeGraphValidator");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.autodiff.graph.NativeStrictMode"),
                "yishape-math must not carry NativeStrictMode");
    }

    @Test
    void adHasNoGpuStage() throws Exception {
        Class<?> ad = Class.forName("com.yishape.lab.math.autodiff.AD");
        Class<?> diffVector = Class.forName("com.yishape.lab.math.autodiff.IDiffVector");
        assertThrows(NoSuchMethodException.class,
                () -> ad.getMethod("tryGpuExecute", diffVector),
                "AD.tryGpuExecute must be gone — the GPU stage moved to yishape-dl");
        assertThrows(ClassNotFoundException.class,
                () -> Class.forName("com.yishape.lab.math.autodiff.AD$Backend"),
                "AD.Backend must be gone — a {CPU}-only enum is a dead branch");
    }
}
