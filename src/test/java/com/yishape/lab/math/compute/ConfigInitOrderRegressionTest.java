package com.yishape.lab.math.compute;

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
 * silently ignored if another class had already triggered initialization. The
 * GPU/Rust worker was healthy the whole time.
 *
 * <p>This test proves the fix: every threshold/flag is now read dynamically on
 * each call, so {@code System.setProperty} takes effect regardless of when the
 * holding class was first loaded.
 *
 * <p><b>2026-10-14:</b> the GPU-side half of this test
 * ({@code GpuGraphExecutor.minElements}, {@code NativeStrictMode}) was removed
 * along with those classes — the AD GPU stage moved to yishape-dl. The dynamic
 * property-read pattern it guarded is still asserted here for the surviving
 * {@code ComputerConfig} / {@code HpcConfig} thresholds.</p>
 */
public class ConfigInitOrderRegressionTest {

    @AfterEach
    void cleanup() {
        System.clearProperty("yishape.math.use.simd");
        System.clearProperty("yishape.math.use.gpu");
        System.clearProperty(HpcConfig.PROP_ENABLE);
        System.clearProperty(HpcConfig.PROP_GEMM_MIN_FLOPS);
        System.clearProperty(HpcConfig.PROP_CHOLESKY_MIN_DIM);
        System.clearProperty(HpcConfig.PROP_SVD_MIN_TOTAL_ELEMENTS);
        System.clearProperty("yishape.hpc.hnswEnabled");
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
}
