package com.yishape.lab.math.plot;

import com.yishape.lab.math.plot.svg.SvgPlot;
import com.yishape.lab.util.Messages;

import java.util.Map;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 按 {@link PlotProvider} 创建 {@link IPlot} 实例。
 * <p>
 * {@link PlotProvider#Svg} 由本库直接提供；JavaFX / ECharts 通过两种机制加载：
 * <ul>
 *   <li>优先使用 {@link IPlotProvider} SPI 自动发现（ServiceLoader）</li>
 *   <li>回退到反射加载 yishape-plot-ext 中的具体类</li>
 * </ul>
 * </p>
 */
public final class PlotFactory {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(PlotFactory.class);

    private static final String CLZ_JAVA_FX = "com.yishape.lab.math.plot.javafx.JavaFxPlot";
    private static final String CLZ_ECHARTS = "com.yishape.lab.math.plot.echarts.EchartsPlot";

    /** SPI 提供者注册表（通过 {@link #registerProvider} 或 ServiceLoader 自动填充） */
    private static final Map<PlotProvider, IPlotProvider> PROVIDERS = new ConcurrentHashMap<>();

    /** 是否已执行 ServiceLoader 扫描 */
    private static volatile boolean spiLoaded;

    private PlotFactory() {}

    // ──────────────────────────────────────────────────────
    // SPI 注册 API
    // ──────────────────────────────────────────────────────

    /**
     * 手动注册一个绘图后端提供者。适用于显式配置或测试场景。
     *
     * @param provider 要注册的提供者
     */
    public static void registerProvider(IPlotProvider provider) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        PROVIDERS.put(provider.supportedProvider(), provider);
    }

    /**
     * 通过 ServiceLoader 自动发现并注册所有可用的 {@link IPlotProvider} 实现。
     * <p>
     * 该方法是幂等的——多次调用只执行一次扫描。yishape-plot-ext 的 JAR 中包含
     * {@code META-INF/services/com.yishape.lab.math.plot.IPlotProvider} 文件，
     * ServiceLoader 会自动发现其中列出的实现类。
     * </p>
     */
    public static synchronized void loadProviders() {
        if (spiLoaded) return;
        spiLoaded = true;
        try {
            ServiceLoader<IPlotProvider> loader = ServiceLoader.load(IPlotProvider.class);
            for (IPlotProvider p : loader) {
                PROVIDERS.putIfAbsent(p.supportedProvider(), p);
            }
        } catch (Exception e) {
            // SPI 发现失败不阻塞（回退反射），但必须留下诊断线索——静默吞异常违反项目规则
            log.warn("SPI plot provider discovery failed for {}, falling back to reflection: {}",
                    IPlotProvider.class.getName(), e.getMessage(), e);
        }
    }

    // ──────────────────────────────────────────────────────
    // 工厂方法（优先 SPI，回退反射）
    // ──────────────────────────────────────────────────────

    public static IPlot create(PlotProvider provider) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        if (provider == PlotProvider.Svg) {
            return new SvgPlot();
        }
        IPlotProvider ext = getProvider(provider);
        if (ext != null) {
            return ext.createPlot(800, 600);
        }
        return fallbackReflect(provider, 800, 600, null);
    }

    public static IPlot create(PlotProvider provider, int width, int height) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        if (provider == PlotProvider.Svg) {
            return new SvgPlot(width, height);
        }
        IPlotProvider ext = getProvider(provider);
        if (ext != null) {
            return ext.createPlot(width, height);
        }
        return fallbackReflect(provider, width, height, null);
    }

    public static IPlot create(PlotProvider provider, int width, int height, String theme) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        if (provider == PlotProvider.Svg) {
            return new SvgPlot(width, height, theme);
        }
        IPlotProvider ext = getProvider(provider);
        if (ext != null) {
            return ext.createPlot(width, height, theme);
        }
        return fallbackReflect(provider, width, height, theme);
    }

    // ──────────────────────────────────────────────────────
    // 内部：获取 SPI 提供者（延迟加载 ServiceLoader）
    // ──────────────────────────────────────────────────────

    private static IPlotProvider getProvider(PlotProvider provider) {
        if (!spiLoaded) {
            loadProviders();
        }
        return PROVIDERS.get(provider);
    }

    // ──────────────────────────────────────────────────────
    // 内部：反射回退（兼容旧版 yishape-plot-ext）
    // ──────────────────────────────────────────────────────

    private static IPlot fallbackReflect(PlotProvider provider, int width, int height, String theme) {
        String className = switch (provider) {
            case JavaFx -> CLZ_JAVA_FX;
            case Echarts -> CLZ_ECHARTS;
            default -> throw new IllegalArgumentException("Unsupported provider: " + provider);
        };
        String label = provider.name();
        try {
            Class<?> cl = loadExtClass(className);
            if (theme != null) {
                return (IPlot) cl.getDeclaredConstructor(int.class, int.class, String.class)
                        .newInstance(width, height, theme);
            }
            return (IPlot) cl.getDeclaredConstructor(int.class, int.class)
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
            cl = PlotFactory.class.getClassLoader();
        }
        return Class.forName(className, false, cl);
    }

    private static PlotException missingExt(String backend, ClassNotFoundException cause) {
        return new PlotException(Messages.get("plot.backend.missing_ext", backend), cause);
    }
}
