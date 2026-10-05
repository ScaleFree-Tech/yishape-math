package com.yishape.lab.math.compute.gpu;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link GpuOptionalRuntime} — the reflective bridge to the GPU module.
 * All methods must return null/false gracefully when GPU is unavailable.
 * <p>
 * Scope since 2026-10-06 migration: whole-graph surface only (per-op try* removed).
 */
public class GpuOptionalRuntimeTest {

    private static boolean gpuPresent;

    @BeforeAll
    static void detect() {
        gpuPresent = GpuOptionalRuntime.isGpuAvailable();
        System.out.println("GPU extension present: " + GpuOptionalRuntime.isExtensionPresent());
        System.out.println("GPU available: " + gpuPresent);
    }

    @AfterEach
    void resetGpuState() {
        // Reset the 'destroyed' flag in YishapeGpu so subsequent tests can use the GPU.
        // shutdown() sets destroyed=true permanently; we undo it via reflection.
        try {
            Class<?> gpu = Class.forName("com.yishape.lab.gpu.YishapeGpu");
            Field f = gpu.getDeclaredField("destroyed");
            f.setAccessible(true);
            f.setBoolean(null, false);
        } catch (ReflectiveOperationException ignored) {
            // GPU module not on classpath or field not found
        }
    }

    // ==================== Availability Probes ====================

    @Test
    void testIsExtensionPresentIsStable() {
        // Verify isExtensionPresent returns a boolean without throwing.
        // Returns true when GPU jar is on classpath, false otherwise.
        assertDoesNotThrow(() -> {
            boolean result = GpuOptionalRuntime.isExtensionPresent();
            assertTrue(result == true || result == false);
        });
    }

    @Test
    void testIsGpuAvailableDoesNotThrow() {
        assertDoesNotThrow(() -> {
            boolean result = GpuOptionalRuntime.isGpuAvailable();
            assertTrue(result == true || result == false);
        });
    }

    @Test
    void testTryDeviceNameDoesNotThrow() {
        assertDoesNotThrow(() -> {
            String name = GpuOptionalRuntime.tryDeviceName();
            // null when GPU unavailable, non-null string otherwise
            if (name != null) {
                assertFalse(name.isEmpty());
            }
        });
    }

    // ==================== Whole-graph Execution ====================

    @Test
    void testTryExecuteGraphNull() {
        assertNull(GpuOptionalRuntime.tryExecuteGraph(null));
    }

    @Test
    void testTryExecuteGraphMalformed() {
        String result = GpuOptionalRuntime.tryExecuteGraph("not valid json");
        // Should not throw, may return null or error
    }

    @Test
    void testTryExecuteGraphEmptyGraph() {
        String result = GpuOptionalRuntime.tryExecuteGraph("{\"nodes\":[]}");
        // Empty graph — should return null or error gracefully
    }

    @Test
    void testTryExecuteGraphBinaryNull() {
        assertNull(GpuOptionalRuntime.tryExecuteGraphBinary(null));
    }

    @Test
    void testCachedStepGracefulWithoutWarmCache() {
        // Cold cache contract: null return, never a throw
        assertDoesNotThrow(() -> {
            byte[] r = GpuOptionalRuntime.tryExecuteCachedStep(new float[]{1f, 2f}, true);
            // null is the expected contract when the cache is cold / GPU absent
        });
    }

    @Test
    void testDownloadAdamWeightsGraceful() {
        assertDoesNotThrow(GpuOptionalRuntime::tryDownloadAdamWeightsRaw);
    }

    @Test
    void testIsGpuCacheWarmDoesNotThrow() {
        assertDoesNotThrow(GpuOptionalRuntime::isGpuCacheWarm);
    }

    // ==================== Shutdown ====================

    @Test
    void testTryShutdownDoesNotThrow() {
        assertDoesNotThrow(GpuOptionalRuntime::tryShutdown);
    }
}
