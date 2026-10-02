package com.yishape.lab.math.plot.jmh;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

/**
 * 绘图渲染 JMH 基准（T12）。
 * 运行：mvn test-compile exec:java -Dexec.mainClass=org.openjdk.jmh.Main \
 *   -Dexec.classpathScope=test -Dexec.args="PlotRenderBenchmark -f 1 -wi 3 -i 5"
 * 或 IDE 直接运行本类 main。
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@State(Scope.Thread)
public class PlotRenderBenchmark {

    private double[] xs;
    private double[] ys;

    @Setup
    public void setup() {
        xs = new double[10_000];
        ys = new double[10_000];
        for (int i = 0; i < 10_000; i++) {
            xs[i] = i * 0.001;
            ys[i] = Math.sin(xs[i]);
        }
    }

    @Benchmark
    public String line10k() {
        return new SvgPlot(800, 600)
                .line(Linalg.vector(xs), Linalg.vector(ys))
                .toSvgString();
    }

    @Benchmark
    public String scatter10kDownsampled() {
        return new SvgPlot(800, 600)
                .maxScatterPoints(2000)
                .scatter(Linalg.vector(xs), Linalg.vector(ys))
                .toSvgString();
    }

    /**
     * 简易微基准（不依赖 JMH annotation processor 的 BenchmarkList）：
     * 预热后取平均耗时，写入 stdout 供填基线表。
     */
    public static void main(String[] args) {
        PlotRenderBenchmark b = new PlotRenderBenchmark();
        b.setup();
        int warmup = 5;
        int iters = 20;
        // warmup
        for (int i = 0; i < warmup; i++) {
            b.line10k();
            b.scatter10kDownsampled();
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            b.line10k();
        }
        double lineMs = (System.nanoTime() - t0) / 1e6 / iters;
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            b.scatter10kDownsampled();
        }
        double scatterMs = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("line10k=%.3f ms/op%n", lineMs);
        System.out.printf("scatter10kDownsampled=%.3f ms/op%n", scatterMs);
    }
}
