package com.yishape.lab.math.linalg.tensor;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * {@link TensorLayout} 显式化契约测试：attach / 形状类 op 剥离 / 校验三态。
 */
class TensorLayoutTest {

    @Test
    void newTensorIsUnknownAndAttachWorks() {
        IFloatTensor t = IFloatTensor.tensor(new float[2 * 3 * 4], 2, 3, 4);
        assertEquals(TensorLayout.UNKNOWN, t.layout(), "新张量默认 UNKNOWN");
        IFloatTensor tagged = t.withLayout(TensorLayout.NHWC);
        assertSame(t, tagged, "withLayout 返回自身（标签为附注元数据）");
        assertEquals(TensorLayout.NHWC, t.layout());
    }

    @Test
    void shapeChangingOpsProduceUntaggedTensors() {
        // 规则 2：transpose/permute/reshape 产出的新实例默认 UNKNOWN（不猜测布局）
        IFloatTensor t = IFloatTensor.tensor(new float[2 * 3 * 4], 2, 3, 4).withLayout(TensorLayout.NHWC);
        assertEquals(TensorLayout.UNKNOWN, t.transpose(1, 2).layout(), "transpose 产出不带标签");
        assertEquals(TensorLayout.UNKNOWN, t.permute(0, 2, 1).layout(), "permute 产出不带标签");
        assertEquals(TensorLayout.UNKNOWN, t.reshape(6, 4).layout(), "reshape 产出不带标签");
    }

    @Test
    void checkNotNchwThreeStates() {
        Layouts.checkNotNchw(null, "null 入参");
        Layouts.checkNotNchw(IFloatTensor.tensor(new float[8], 2, 4), "UNKNOWN 放行");
        Layouts.checkNotNchw(IFloatTensor.tensor(new float[8], 2, 4).withLayout(TensorLayout.NHWC), "NHWC 放行");
        assertThrows(IllegalArgumentException.class,
                () -> Layouts.checkNotNchw(IFloatTensor.tensor(new float[8], 2, 4).withLayout(TensorLayout.NCHW), "NCHW 必须抛"));
    }

    @Test
    void resolveNhwcPrefersExplicitTag() {
        IFloatTensor unknown = IFloatTensor.tensor(new float[8], 2, 4);
        IFloatTensor nhwc = IFloatTensor.tensor(new float[8], 2, 4).withLayout(TensorLayout.NHWC);
        IFloatTensor nchw = IFloatTensor.tensor(new float[8], 2, 4).withLayout(TensorLayout.NCHW);
        // 规则 3：标签优先于推断；UNKNOWN 回退推断
        assertFalse(Layouts.resolveNhwc(unknown, false, "ctx"), "UNKNOWN → 用推断(false)");
        assertTrue(Layouts.resolveNhwc(unknown, true, "ctx"), "UNKNOWN → 用推断(true)");
        assertTrue(Layouts.resolveNhwc(nhwc, false, "ctx"), "NHWC 标签胜过错误推断");
        assertFalse(Layouts.resolveNhwc(nchw, true, "ctx"), "NCHW 标签胜过错误推断");
    }

    @Test
    void imageSemanticsAccessors() {
        IFloatTensor t = IFloatTensor.tensor(new float[1 * 5 * 7 * 3], 1, 5, 7, 3);
        assertEquals(5, t.height());
        assertEquals(7, t.width());
        assertEquals(3, t.channels());
    }
}
