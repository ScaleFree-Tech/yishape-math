package com.yishape.lab.math.optimize.linpg.highs;

import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import com.yishape.lab.math.compute.hpc.HpcConfig;
import com.yishape.lab.math.compute.hpc.HpcDenseLpResult;
import com.yishape.lab.math.compute.hpc.HpcOptionalRuntime;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.optimize.OptResult;
import com.yishape.lab.math.optimize.linpg.ILinProgSolver;
import com.yishape.lab.math.optimize.linpg.simplex.RereSimplexLinProgSolver;
import com.yishape.lab.util.YishapeLogger;

/**
 * 优先通过 HiGHS（经 yishape-math-hpc）求解与 {@link ILinProgSolver} 约定的非负稠密 LP；
 * 扩展未在 classpath、原生不可用、或返回需重试的错误码时回退到指定的 Java 求解器。
 * 每个回退分支都必须打日志（§1：GPU/HPC 失败绝不允许静默降级）。
 *
 * <p><b>退化顶点契约</b>：多最优解 LP 上 HiGHS 与 Simplex 可以合法返回<b>不同的最优顶点</b>
 * （目标值相同）。实测 tie LP（max x+y s.t. x+y≤4, x≤3, y≤3，目标恒为 −4）：
 * 原生返回 x=[1,3]，Simplex 返回 x=[3,1]——同一份代码随原生可用性翻转返回的顶点。
 * 因此下游断言最优值即可，<b>不要</b>钉死具体顶点坐标；对唯一最优解的 LP 两后端一致。</p>
 */
@SuppressWarnings("rawtypes")
public final class HighsLinProgSolver implements ILinProgSolver {

    private static final YishapeLogger log = YishapeLogger.getLogger(HighsLinProgSolver.class);

    /** 原生不可用的 warn 只发一次，避免每个 LP 都刷屏（后续调用降级为 debug） */
    private static final AtomicBoolean NATIVE_UNAVAILABLE_WARNED = new AtomicBoolean(false);

    private final ILinProgSolver fallback;

    public HighsLinProgSolver() {
        this(new RereSimplexLinProgSolver());
    }

    public HighsLinProgSolver(ILinProgSolver fallback) {
        this.fallback = Objects.requireNonNull(fallback, "fallback");
    }

    @Override
    public OptResult solve(IVector c, IMatrix A_ub, IVector b_ub, IMatrix A_eq, IVector b_eq, IVector initX) {
        HighsNativeAdapt.DenseLpPack pack = HighsNativeAdapt.packDenseOrNull(c, A_ub, b_ub, A_eq, b_eq);
        if (pack == null) {
            // 无约束或维度不匹配的 LP：交给 fallback（Simplex 处理平凡/不兼容输入）
            if (log.isDebugEnabled()) {
                log.debug("HiGHS pack is null (no constraints or dimension mismatch), using fallback solver");
            }
            return fallback.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
        }
        if (!HpcConfig.allowAttempts() || !HpcOptionalRuntime.isNativeRuntimeAvailable()) {
            if (NATIVE_UNAVAILABLE_WARNED.compareAndSet(false, true)) {
                log.warn("HiGHS native runtime unavailable (allowAttempts={}, nativeAvailable={}), "
                                + "falling back to {}; further LPs will also use fallback (logged at debug)",
                        HpcConfig.allowAttempts(), HpcOptionalRuntime.isNativeRuntimeAvailable(),
                        fallback.getClass().getSimpleName());
            } else if (log.isDebugEnabled()) {
                log.debug("HiGHS native runtime unavailable, using fallback {}", fallback.getClass().getSimpleName());
            }
            return fallback.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
        }
        HpcDenseLpResult r = HighsNativeAdapt.runDenseNonnegative(pack, null);
        if (HighsNativeAdapt.shouldRetryWithFallback(r.status())) {
            log.warn("HiGHS LP failed with status {}, falling back to {}",
                    r.status(), fallback.getClass().getSimpleName());
            return fallback.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
        }
        OptResult converted = HighsNativeAdapt.toOptResult(r, pack.n);
        if (converted == null) {
            log.warn("HiGHS LP status {} ok but result conversion failed (n={}), falling back to {}",
                    r.status(), pack.n, fallback.getClass().getSimpleName());
            return fallback.solve(c, A_ub, b_ub, A_eq, b_eq, initX);
        }
        return converted;
    }
}
