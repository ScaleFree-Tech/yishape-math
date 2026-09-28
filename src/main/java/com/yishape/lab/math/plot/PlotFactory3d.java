package com.yishape.lab.math.plot;

import com.yishape.lab.util.Messages;

import java.util.Map;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 按 {@link Plots.PlotProvider3d} 创建 {@link I3dPlot} 实例。
 * <p>
 * 通过 {@link IPlotProvider3d} SPI 自动发现或反射回退加载3D绘图后端。
 * </p>
 */
public final class PlotFactory3d {

    private static final String CLZ_JAVA_FX_3D = "com.yishape.lab.math.plot.javafx.j3d.JavaFx3dPlot";
    private static final String CLZ_ECHARTS_3D = "com.yishape.lab.math.plot.echarts.j3d.Echarts3dPlot";

    /** SPI 提供者注册表 */
    private static final Map<Plots.PlotProvider3d, IPlotProvider3d> PROVIDERS = new ConcurrentHashMap<>();

    /** 是否已执行 ServiceLoader 扫描 */
    private static volatile boolean spiLoaded;

    private PlotFactory3d() {}

    /**
     * 手动注册一个3D绘图后端提供者。
     */
    public static void registerProvider(IPlotProvider3d provider) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        PROVIDERS.put(provider.supportedProvider3d(), provider);
    }

    /**
     * 通过 ServiceLoader 自动发现并注册所有可用的 {@link IPlotProvider3d} 实现。
     */
    public static synchronized void loadProviders() {
        if (spiLoaded) return;
        spiLoaded = true;
        try {
            ServiceLoader<IPlotProvider3d> loader = ServiceLoader.load(IPlotProvider3d.class);
            for (IPlotProvider3d p : loader) {
                PROVIDERS.putIfAbsent(p.supportedProvider3d(), p);
            }
        } catch (Exception e) {
            // SPI 加载失败不阻塞，回退到反射机制
        }
    }

    public static I3dPlot create(Plots.PlotProvider3d provider) {
        return create(provider, 800, 600, null);
    }

    public static I3dPlot create(Plots.PlotProvider3d provider, int width, int height) {
        return create(provider, width, height, null);
    }

    public static I3dPlot create(Plots.PlotProvider3d provider, int width, int height, String theme) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        IPlotProvider3d ext = getProvider(provider);
        if (ext != null) {
            return theme != null ? ext.createPlot3d(width, height, theme) : ext.createPlot3d(width, height);
        }
        return fallbackReflect(provider, width, height, theme);
    }

    private static IPlotProvider3d getProvider(Plots.PlotProvider3d provider) {
        if (!spiLoaded) {
            loadProviders();
        }
        return PROVIDERS.get(provider);
    }

    private static I3dPlot fallbackReflect(Plots.PlotProvider3d provider, int width, int height, String theme) {
        String className = switch (provider) {
            case JavaFx -> CLZ_JAVA_FX_3D;
            case EchartsGL -> CLZ_ECHARTS_3D;
        };
        String label = provider.name();
        try {
            Class<?> cl = loadExtClass(className);
            if (theme != null) {
                return (I3dPlot) cl.getDeclaredConstructor(int.class, int.class, String.class)
                        .newInstance(width, height, theme);
            }
            return (I3dPlot) cl.getDeclaredConstructor(int.class, int.class)
                    .newInstance(width, height);
        } catch (ClassNotFoundException e) {
            throw missingExt(label, e);
        } catch (ReflectiveOperationException e) {
            throw new PlotException(
                    Messages.get("plot.backend.instantiate_failed", label, e.getMessage()), e);
        }
    }

    private static Class<?> loadExtClass(String className) throws ClassNotFoundException {
        ClassLoader cl = Thread.currentThread().getContextClassLoader();
        if (cl == null) {
            cl = PlotFactory3d.class.getClassLoader();
        }
        return Class.forName(className, false, cl);
    }

    private static PlotException missingExt(String backend, ClassNotFoundException cause) {
        return new PlotException(Messages.get("plot.backend.missing_ext", backend), cause);
    }
}
