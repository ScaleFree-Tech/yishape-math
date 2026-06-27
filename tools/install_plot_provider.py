#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLOT = ROOT / "src/main/java/com/yishape/lab/math/plot"

(PLOT / "PlotFactory.java").write_text(
    """package com.yishape.lab.math.plot;

import com.yishape.lab.math.plot.svg.SvgPlot;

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
                    "无法实例化 " + label + " 绘图后端（yishape-plot-ext）: " + e.getMessage(), e);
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
                    "无法实例化 " + label + " 绘图后端（yishape-plot-ext）: " + e.getMessage(), e);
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
                    "无法实例化 " + label + " 绘图后端（yishape-plot-ext）: " + e.getMessage(), e);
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
        return new PlotException(
                "绘图后端 "
                        + backend
                        + " 需要可选库 yishape-plot-ext（Maven 坐标 com.yishape.lab:yishape-plot-ext）。"
                        + "请将 plot-ext 及其传递依赖加入 classpath，或使用 PlotProvider.Svg / Plots.ofSvg()。",
                cause);
    }
}
""",
    encoding="utf-8",
    newline="\n",
)

(PLOT / "PlotProvider.java").write_text(
    """package com.yishape.lab.math.plot;

/**
 * 二维绘图后端。
 * <ul>
 *   <li>{@link #Svg} — 本库内置矢量 SVG，无额外依赖</li>
 *   <li>{@link #JavaFx} — 桌面 JavaFX 画布，需 classpath 上的可选库 yishape-plot-ext</li>
 *   <li>{@link #Echarts} — 浏览器/ECharts HTML，需 classpath 上的可选库 yishape-plot-ext</li>
 * </ul>
 * 通过 {@link Plots#setProvider(PlotProvider)} 切换全局默认后端；未加载 plot-ext 时
 * {@link #JavaFx} / {@link #Echarts} 会在创建实例时抛出 {@link PlotException}。
 */
public enum PlotProvider {
    /** 内置 SVG 矢量后端（默认） */
    Svg,
    /** JavaFX 桌面后端（yishape-plot-ext） */
    JavaFx,
    /** ECharts Web 后端（yishape-plot-ext） */
    Echarts
}
""",
    encoding="utf-8",
    newline="\n",
)

plots = PLOT / "Plots.java"
text = plots.read_text(encoding="utf-8")

text = text.replace(
    " * {@link PlotProvider} 决定（当前为 SVG 矢量后端）。",
    " * {@link PlotProvider} 决定（默认 SVG；JavaFX / ECharts 需可选库 yishape-plot-ext）。",
)

text = text.replace(
    """    public static void setProvider(PlotProvider provider) {
        Plots.provider = provider;
    }""",
    """    public static void setProvider(PlotProvider provider) {
        if (provider == null) {
            throw new IllegalArgumentException("provider must not be null");
        }
        Plots.provider = provider;
    }

    /** 当前全局默认绘图后端 */
    public static PlotProvider getProvider() {
        return provider;
    }""",
)

text = text.replace(
    """    public static IPlot of() {
        return new SvgPlot();
    }

    public static IPlot of(PlotProvider provider) {
        return new SvgPlot();
    }""",
    """    public static IPlot of() {
        return PlotFactory.create(provider);
    }

    public static IPlot of(PlotProvider provider) {
        return PlotFactory.create(provider);
    }""",
)

text = text.replace(
    "        return new SvgPlot(width, height);\n    }\n\n    /**\n     * Create a plot object with specified dimensions and theme",
    "        return PlotFactory.create(provider, width, height);\n    }\n\n    /**\n     * Create a plot object with specified dimensions and theme",
)

text = text.replace(
    "        return new SvgPlot(width, height, theme);\n    }\n\n    /**\n     * 新建绘图实例并设置主题名",
    "        return PlotFactory.create(provider, width, height, theme);\n    }\n\n    /** JavaFX 后端（需 yishape-plot-ext） */\n    public static IPlot ofJavaFx() {\n        return PlotFactory.create(PlotProvider.JavaFx);\n    }\n\n    public static IPlot ofJavaFx(int width, int height) {\n        return PlotFactory.create(PlotProvider.JavaFx, width, height);\n    }\n\n    public static IPlot ofJavaFx(int width, int height, String theme) {\n        return PlotFactory.create(PlotProvider.JavaFx, width, height, theme);\n    }\n\n    /** ECharts 后端（需 yishape-plot-ext） */\n    public static IPlot ofEcharts() {\n        return PlotFactory.create(PlotProvider.Echarts);\n    }\n\n    public static IPlot ofEcharts(int width, int height) {\n        return PlotFactory.create(PlotProvider.Echarts, width, height);\n    }\n\n    public static IPlot ofEcharts(int width, int height, String theme) {\n        return PlotFactory.create(PlotProvider.Echarts, width, height, theme);\n    }\n\n    /**\n     * 新建绘图实例并设置主题名",
)

plots.write_text(text, encoding="utf-8", newline="\n")
print("done")
