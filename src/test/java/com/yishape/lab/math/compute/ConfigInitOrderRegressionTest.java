package com.yishape.lab.math.compute;

import com.yishape.lab.math.autodiff.graph.GpuGraphExecutor;
import com.yishape.lab.math.autodiff.graph.NativeStrictMode;
import com.yishape.lab.math.compute.gpu.GpuSwitch;
import com.yishape.lab.math.compute.hpc.HpcConfig;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Regression test for the static-final property-baking init-order bug.
 *
 * <p>Root cause (2026-06-23): several config classes baked values from system
 * properties into {@code static final} fields at class-load time. A test's
 * {@code @BeforeAll} that set a property via {@code System.setProperty} was
 * silently ignored if another class had already triggered initialization —
 * e.g. {@code GpuGraphExecutor.MIN_ELEMENTS} stayed 1000 even after tests set
 * {@code yishape.gpu.minElements=0}, causing small-graph GPU tests to skip and
 * return NaN. The GPU/Rust worker was healthy the whole time.
 *
 * <p>This test proves the fix: every threshold/flag is now read dynamically on
 * each call, so {@code System.setProperty} takes effect regardless of when the
 * holding class was first loaded. Only public API is exercised (package-private
 * threshold getters are covered indirectly by their public callers / the same
 * dynamic-read pattern).
 */
public class ConfigInitOrderRegressionTest {

    @AfterEach
    void cleanup() {
        System.clearProperty("yishape.gpu.minElements");
        System.clearProperty("yishape.math.use.simd");
        System.clearProperty("yishape.math.use.gpu");
        System.clearProperty(HpcConfig.PROP_ENABLE);
        System.clearProperty(HpcConfig.PROP_GEMM_MIN_FLOPS);
        System.clearProperty(HpcConfig.PROP_CHOLESKY_MIN_DIM);
        System.clearProperty(HpcConfig.PROP_SVD_MIN_TOTAL_ELEMENTS);
        System.clearProperty("yishape.strictNative");
        GpuSwitch.enable();
    }

    @Test
    void gpuMinElementsTakesEffectAfterClassLoad() {
        // Class is already loaded (this test references it). A baked field would
        // be frozen at its default (1000); the dynamic getter must reflect the
        // property set HERE, after load.
        assertEquals(10_000, GpuGraphExecutor.minElements(),
            "default minElements should be 10_000");

        System.setProperty("yishape.gpu.minElements", "0");
        assertEquals(0, GpuGraphExecutor.minElements(),
            "setProperty after class-load must take effect (was baked pre-fix)");

        System.setProperty("yishape.gpu.minElements", "42");
        assertEquals(42, GpuGraphExecutor.minElements());
    }

    @Test
    void gpuMinElementsClampsNegativeToZero() {
        System.setProperty("yishape.gpu.minElements", "-5");
        assertEquals(0, GpuGraphExecutor.minElements());
    }

    @Test
    void computerConfigUseGpuTakesEffectAfterClassLoad() {
        assertTrue(ComputerConfig.useGpu(), "default should be true");

        System.setProperty("yishape.math.use.gpu", "false");
        assertFalse(ComputerConfig.useGpu(),
            "setProperty after class-load must take effect");

        System.setProperty("yishape.math.use.gpu", "true");
        assertTrue(ComputerConfig.useGpu());
    }

    @Test
    void computerConfigUseSimdTakesEffectAfterClassLoad() {
        assertTrue(ComputerConfig.useSimd());

        System.setProperty("yishape.math.use.simd", "false");
        assertFalse(ComputerConfig.useSimd());

        System.setProperty("yishape.math.use.simd", "true");
        assertTrue(ComputerConfig.useSimd());
    }

    @Test
    void hpcAllowAttemptsReflectsRuntimeProperty() {
        GpuSwitch.enable();
        System.setProperty(HpcConfig.PROP_ENABLE, "false");
        assertFalse(HpcConfig.allowAttempts(),
            "setProperty yishape.hpc=false after class-load must disable HPC");

        System.setProperty(HpcConfig.PROP_ENABLE, "true");
        assertTrue(HpcConfig.allowAttempts());
    }

    @Test
    void hpcGemmMinFlopsTakesEffectAfterClassLoad() {
        assertEquals(5_000_000L, HpcConfig.gemmMinFlops());

        System.setProperty(HpcConfig.PROP_GEMM_MIN_FLOPS, "999");
        assertEquals(999L, HpcConfig.gemmMinFlops());
    }

    @Test
    void hpcIsHnswEnabledTakesEffectAfterClassLoad() {
        assertTrue(HpcConfig.isHnswEnabled());

        System.setProperty("yishape.hpc.hnswEnabled", "false");
        assertFalse(HpcConfig.isHnswEnabled());

        System.setProperty("yishape.hpc.hnswEnabled", "true");
        assertTrue(HpcConfig.isHnswEnabled());
    }

    @Test
    void nativeStrictModeTakesEffectAfterClassLoad() {
        // H9: STRICT was baked into a static final field at class-load, so a
        // runtime setProperty was ignored. isStrict() must read dynamically.
        assertFalse(NativeStrictMode.isStrict(), "default should be false");

        System.setProperty("yishape.strictNative", "true");
        assertTrue(NativeStrictMode.isStrict(),
            "setProperty after class-load must take effect (was baked pre-fix)");

        System.setProperty("yishape.strictNative", "false");
        assertFalse(NativeStrictMode.isStrict());
    }

    @Test
    void nativeStrictModeFailOrNaNReflectsRuntimeProperty() {
        // Strict off → failOrNaN returns NaN (no throw).
        System.clearProperty("yishape.strictNative");
        assertEquals(Double.NaN, NativeStrictMode.failOrNaN("GPU", "test reason"));

        // Strict on (set at runtime, after class-load) → failOrNaN throws.
        System.setProperty("yishape.strictNative", "true");
        NativeStrictMode.NativeExecutionException ex = assertThrows(
            NativeStrictMode.NativeExecutionException.class,
            () -> NativeStrictMode.failOrNaN("HPC", "synthetic %s failure", "grad"));
        assertTrue(ex.getMessage().contains("HPC-STRICT"),
            "exception should carry the backend tag");
    }
}
