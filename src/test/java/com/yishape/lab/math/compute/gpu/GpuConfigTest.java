package com.yishape.lab.math.compute.gpu;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests for {@link GpuConfig} and {@link GpuSwitch} ¡ª configuration and runtime switching.
 */
public class GpuConfigTest {

    @AfterEach
    void restoreSwitch() {
        GpuSwitch.enable();
    }

    // ==================== GpuSwitch ====================

    @Test
    void testSwitchDefaultEnabled() {
        GpuSwitch.enable();
        assertTrue(GpuSwitch.isEnabled());
    }

    @Test
    void testSwitchDisable() {
        GpuSwitch.disable();
        assertFalse(GpuSwitch.isEnabled());
    }

    @Test
    void testSwitchToggle() {
        GpuSwitch.enable();
        boolean newState = GpuSwitch.toggle();
        assertFalse(newState);
        assertFalse(GpuSwitch.isEnabled());

        newState = GpuSwitch.toggle();
        assertTrue(newState);
        assertTrue(GpuSwitch.isEnabled());
    }

    @Test
    void testSwitchRunWith() {
        GpuSwitch.enable();
        GpuSwitch.runWith(false, () -> {
            assertFalse(GpuSwitch.isEnabled());
        });
        // Should restore after runWith
        assertTrue(GpuSwitch.isEnabled());
    }

    @Test
    void testSwitchRunWithNestedRestore() {
        GpuSwitch.enable();
        GpuSwitch.runWith(false, () -> {
            assertFalse(GpuSwitch.isEnabled());
            // Nested runWith
            GpuSwitch.runWith(false, () -> {
                assertFalse(GpuSwitch.isEnabled());
            });
            // Inner runWith restores to outer's value (false)
            assertFalse(GpuSwitch.isEnabled());
        });
        // Outer runWith restores to original (true)
        assertTrue(GpuSwitch.isEnabled());
    }

    // ==================== GpuConfig.allowWholeGraphAttempts ====================

    @Test
    void testWholeGraphGateIsOptInDefaultOff() {
        GpuSwitch.enable();
        System.clearProperty("yishape.gpu.wholegraph");
        // Default OFF (review finding I8): whole-graph conv/pool path is wrong
        // on GPU until the external NHWC WIP lands. Opt-in via
        // -Dyishape.gpu.wholegraph=true. Matches pre-migration default.
        assertFalse(GpuConfig.allowWholeGraphAttempts());
    }

    @Test
    void testWholeGraphGateExplicitEnable() {
        GpuSwitch.enable();
        System.setProperty("yishape.gpu.wholegraph", "true");
        try {
            assertTrue(GpuConfig.allowWholeGraphAttempts());
        } finally {
            System.clearProperty("yishape.gpu.wholegraph");
        }
    }

    @Test
    void testWholeGraphGateRespectsSwitch() {
        GpuSwitch.disable();
        System.setProperty("yishape.gpu.wholegraph", "true");
        try {
            assertFalse(GpuConfig.allowWholeGraphAttempts());
        } finally {
            System.clearProperty("yishape.gpu.wholegraph");
        }
    }

    // ==================== GpuConfig Whole-Graph Infra ====================

    @Test
    void testMaxMemoryBytesDefault() {
        assertEquals(0, GpuConfig.maxMemoryBytes());
    }

    @Test
    void testExecutionTimeoutDefault() {
        assertEquals(300, GpuConfig.executionTimeoutSeconds());
    }





}
