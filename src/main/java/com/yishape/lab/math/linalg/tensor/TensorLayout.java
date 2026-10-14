package com.yishape.lab.math.linalg.tensor;

/**
 * 张量布局标签（显式化布局契约，见
 * {@code private_docs/2026-10-11-layout-explicit-refactor-design.md}）。
 *
 * <p>三条语义规则：
 * <ol>
 *   <li><b>标签是边界声明</b>：在 I/O 边界（图像解码、translator 输出、引擎入口）attach，
 *       不在算法中间态猜测；</li>
 *   <li><b>形状语义变化的 op 产出 UNKNOWN</b>：transpose/permute/reshape 等产出的新张量
 *       默认无标签（通用 op 无法知道布局被变成了什么）；</li>
 *   <li><b>显式标签优先于名集推断</b>：UNKNOWN 完全回退旧推断路径（零行为变化），
 *       NCHW 标签进入 NHWC-only 路径应立即大声失败。</li>
 * </ol>
 */
public enum TensorLayout {

    /** 通道在最内（图像铁律布局）。 */
    NHWC,

    /** 通道在轴 1（仅 ONNX/cuDNN 边界出现）。 */
    NCHW,

    /** 未声明（默认）：消费方按既有推断/约定处理。 */
    UNKNOWN
}
