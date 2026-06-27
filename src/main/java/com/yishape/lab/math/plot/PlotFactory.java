package com.yishape.lab.math.plot;

import com.yishape.lab.math.plot.svg.SvgPlot;
import com.yishape.lab.util.Messages;

/**
 * 按 {@link PlotProvider} 创建 {@link IPlot} 实例。
 * {@link PlotProvider#Svg} 由本库直接提供；JavaFX / ECharts 通过反射加载 yishape-plot-ext。
 */
public final class PlotFactory {

    private static final String CLZ_JAVA_FX = "com.yishape.lab.math.plot.javafx.JavaFxPlot";
    private static final String CLZ_ECHARTS = "com.yishape.lab.math.plot.echarts.EchartsPlot";

    private PlotFactory() {}

    public static IPlot create(PlotProvider provider) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        return switch (provider) {
            case Svg -> new SvgPlot();
            case JavaFx -> newExtNoArg(CLZ_JAVA_FX, "JavaFX");
            case Echarts -> newExtNoArg(CLZ_ECHARTS, "ECharts");
        };
    }

    public static IPlot create(PlotProvider provider, int width, int height) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        return switch (provider) {
            case Svg -> new SvgPlot(width, height);
            case JavaFx -> newExtSized(CLZ_JAVA_FX, "JavaFX", width, height);
            case Echarts -> newExtSized(CLZ_ECHARTS, "ECharts", width, height);
        };
    }

    public static IPlot create(PlotProvider provider, int width, int height, String theme) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        return switch (provider) {
            case Svg -> new SvgPlot(width, height, theme);
            case JavaFx -> newExtThemed(CLZ_JAVA_FX, "JavaFX", width, height, theme);
            case Echarts -> newExtThemed(CLZ_ECHARTS, "ECharts", width, height, theme);
        };
    }

    private static IPlot newExtNoArg(String className, String label) {
        try {
            Class<?> cl = loadExtClass(className);
            return (IPlot) cl.getDeclaredConstructor().newInstance();
        } catch (ClassNotFoundException e) {
            throw missingExt(label, e);
        } catch (ReflectiveOperationException e) {
            throw new PlotException(
                    Messages.get("plot.backend.instantiate_failed", label, e.getMessage()), e);
        }
    }

    private static IPlot newExtSized(String className, String label, int width, int height) {
        try {
            Class<?> cl = loadExtClass(className);
            return (IPlot) cl.getDeclaredConstructor(int.class, int.class).newInstance(width, height);
        } catch (ClassNotFoundException e) {
            throw missingExt(label, e);
        } catch (ReflectiveOperationException e) {
            throw new PlotException(
                    Messages.get("plot.backend.instantiate_failed", label, e.getMessage()), e);
        }
    }

    private static IPlot newExtThemed(String className, String label, int width, int height, String theme) {
        try {
            Class<?> cl = loadExtClass(className);
            return (IPlot) cl.getDeclaredConstructor(int.class, int.class, String.class)
                    .newInstance(width, height, theme);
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
