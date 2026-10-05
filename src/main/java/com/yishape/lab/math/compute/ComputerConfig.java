package com.yishape.lab.math.compute;

/**
 *
 * @author lteb2
 */
public class ComputerConfig {
    /**
     * 是否尝试使用 SIMD（Vector API）。默认 true；若 JVM 未 {@code --add-modules jdk.incubator.vector}，
     * 探测会失败并自动回退到 SISD。可通过 {@code -Dyishape.math.use.simd=false} 强制标量路径。
     *
     * <p>Read dynamically on each call (not baked into a {@code static final} field)
     * so runtime {@code System.setProperty} calls take effect regardless of class-load
     * order.
     */
    public static boolean useSimd() {
        return Boolean.parseBoolean(System.getProperty("yishape.math.use.simd", "true"));
    }


    // Cached SIMD support detection — computed once at class load
    private static volatile Boolean simdSupported = null;

    /**
     * 检测SIMD是否被支持（结果缓存，避免重复反射）
     * @return
     */
    public static boolean checkIfSIMDSupported(){
        Boolean cached = simdSupported;
        if (cached != null) return cached;
        try {
            Class<?> simdClass = Class.forName("com.yishape.lab.math.compute.SIMDDoubleComputer");
            cached = (Boolean) simdClass.getMethod("checkIfSupport").invoke(null);
        } catch (Throwable t) {
            cached = false;
        }
        simdSupported = cached;
        return cached;
    }

}