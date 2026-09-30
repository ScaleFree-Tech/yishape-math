package com.yishape.lab.math.compute.gpu;

import java.lang.reflect.Method;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Runtime toggle for GPU acceleration. Analogous to {@link com.yishape.lab.math.compute.hpc.HpcSwitch}.
 *
 * <p>Supports auto-detection of GPU backend (CUDA/WGPU) and automatic
 * delegation to the Rust training engine when available.</p>
 */
public final class GpuSwitch {
    private static final Logger log = Logger.getLogger(GpuSwitch.class.getName());

    private static volatile boolean enabled = true;

    // Cached Rust GPU availability
    private static volatile Boolean rustGpuAvailable = null;
    private static volatile String detectedBackend = null;

    private GpuSwitch() {}

    public static void enable() { enabled = true; }
    public static void disable() { enabled = false; }
    public static boolean toggle() { enabled = !enabled; return enabled; }
    public static boolean isEnabled() { return enabled; }

    public static void runWith(boolean state, Runnable task) {
        synchronized (GpuSwitch.class) {
            boolean prev = enabled;
            try {
                enabled = state;
                task.run();
            } finally {
                enabled = prev;
            }
        }
    }

    // ── GPU Backend Detection ──

    /**
     * GPU backend type detected on this system.
     */
    public enum GpuBackend {
        /** No GPU available */
        NONE,
        /** NVIDIA CUDA via Rust (yishape_math_gpu.dll) */
        CUDA,
        /** WebGPU (wgpu) via Rust fallback */
        WGPU
    }

    /**
     * Check if the Rust GPU training engine is available.
     * This checks:
     * 1. GpuSwitch master toggle
     * 2. YishapeGpuRust class on classpath
     * 3. gpu_start_training_job FFI function available
     *
     * @return true if Rust GPU training can be used
     */
    public static boolean isRustGpuAvailable() {
        if (!enabled) return false;
        if (rustGpuAvailable != null) return rustGpuAvailable;

        synchronized (GpuSwitch.class) {
            if (rustGpuAvailable != null) return rustGpuAvailable;

            try {
                // Check if YishapeGpuRust is on classpath
                Class<?> rustClass = Class.forName("com.yishape.lab.gpu.internal.YishapeGpuRust");

                // Check if gpuStartTrainingJob method exists (parameter is TrainingStatusCallback, not Object)
                Class<?> callbackClass = Class.forName("com.yishape.lab.gpu.TrainingStatusCallback");
                Method m = rustClass.getMethod("gpuStartTrainingJob", byte[].class, callbackClass);
                rustGpuAvailable = (m != null);

                if (rustGpuAvailable) {
                    log.info("Rust GPU training engine detected");
                }
            } catch (ClassNotFoundException e) {
                rustGpuAvailable = false;
                log.fine("YishapeGpuRust not on classpath — Rust GPU unavailable");
            } catch (NoSuchMethodException e) {
                rustGpuAvailable = false;
                log.fine("gpuStartTrainingJob method not found — Rust GPU unavailable");
            } catch (Exception e) {
                rustGpuAvailable = false;
                log.log(Level.FINE, "Rust GPU detection failed", e);
            }
        }
        return rustGpuAvailable;
    }

    /**
     * Detect the GPU backend type (CUDA, WGPU, or NONE).
     * Result is cached after first detection.
     *
     * @return the detected GPU backend
     */
    public static GpuBackend detectBackend() {
        if (!isRustGpuAvailable()) return GpuBackend.NONE;

        if (detectedBackend != null) {
            return parseBackend(detectedBackend);
        }

        synchronized (GpuSwitch.class) {
            if (detectedBackend != null) return parseBackend(detectedBackend);

            try {
                Class<?> rustClass = Class.forName("com.yishape.lab.gpu.internal.YishapeGpuRust");
                Method m = rustClass.getMethod("gpuGetDeviceName");
                String name = (String) m.invoke(null);
                detectedBackend = name != null ? name : "unknown";

                if (name != null && name.toLowerCase().contains("cuda")) {
                    log.info("GPU backend: CUDA (" + name + ")");
                    return GpuBackend.CUDA;
                } else if (name != null) {
                    log.info("GPU backend: WGPU (" + name + ")");
                    return GpuBackend.WGPU;
                }
            } catch (Exception e) {
                log.log(Level.FINE, "GPU backend detection failed", e);
            }

            // Default to WGPU if Rust GPU is available but can't determine backend
            detectedBackend = "WGPU";
            return GpuBackend.WGPU;
        }
    }

    private static GpuBackend parseBackend(String name) {
        if ("CUDA".equals(name)) return GpuBackend.CUDA;
        if ("WGPU".equals(name)) return GpuBackend.WGPU;
        return GpuBackend.NONE;
    }

    /**
     * Reset cached detection results. Useful for testing.
     */
    public static void resetDetection() {
        rustGpuAvailable = null;
        detectedBackend = null;
    }
}
