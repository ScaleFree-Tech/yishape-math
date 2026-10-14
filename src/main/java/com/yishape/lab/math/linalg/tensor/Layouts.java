package com.yishape.lab.math.linalg.tensor;

/**
 * 布局标签校验工具（显式化契约的消费端入口，见
 * {@code private_docs/2026-10-11-layout-explicit-refactor-design.md}）。
 *
 * <p>语义：{@link TensorLayout#UNKNOWN} 一律放行（兼容存量、零行为变化）；
 * 明确的错误标签（NCHW 进 NHWC-only 路径）立即大声失败并带 shape/上下文。
 */
public final class Layouts {

    private Layouts() {
    }

    /**
     * 校验张量不是 NCHW（NHWC-only 路径守卫）：NCHW 标签抛异常；UNKNOWN/NHWC 放行。
     */
    public static void checkNotNchw(IFloatTensor t, String context) {
        if (t != null && t.layout() == TensorLayout.NCHW) {
            throw new IllegalArgumentException(context + ": 期望 NHWC，但张量标签为 NCHW，shape="
                    + java.util.Arrays.toString(t.shape())
                    + "——请在调用前 permute 或用 withLayout(NHWC) 正确声明");
        }
    }

    /** 严格校验：标签必须等于期望（UNKNOWN 也拒绝）。用于已强制声明的边界。 */
    public static void require(IFloatTensor t, TensorLayout expected, String context) {
        if (t == null || t.layout() != expected) {
            throw new IllegalArgumentException(context + ": 期望布局 " + expected + "，得到 "
                    + (t == null ? "null" : t.layout() + " shape=" + java.util.Arrays.toString(t.shape())));
        }
    }

    /**
     * 容错打标：张量实现支持标签则打 NHWC，否则原样返回（保持 UNKNOWN）。
     * 供图像解码/translator 输出等边界声明使用。
     */
    public static IFloatTensor tagNhwc(IFloatTensor t) {
        try {
            return t.withLayout(TensorLayout.NHWC);
        } catch (UnsupportedOperationException e) {
            return t;
        }
    }

    /**
     * 布局决策（执行器用）：显式标签优先于推断；分歧返回标签值并要求调用方 WARN。
     *
     * @param inferred 推断结果（如 provenance 名集）；仅当标签为 UNKNOWN 时采用
     * @return 有效布局判定是否取 NHWC（true=按 NHWC 物理序处理）
     */
    public static boolean resolveNhwc(IFloatTensor t, boolean inferred, String context) {
        if (t == null) {
            return inferred;
        }
        switch (t.layout()) {
            case NHWC:
                return true;
            case NCHW:
                return false;
            default:
                return inferred; // UNKNOWN：零行为变化，完全回退推断
        }
    }
}
