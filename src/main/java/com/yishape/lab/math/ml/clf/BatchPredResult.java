package com.yishape.lab.math.ml.clf;

import com.yishape.lab.util.IRichReport;
import com.yishape.lab.util.ReportBuilder;

/**
 * 批量预测结果类，包含预测标签和概率
 *
 * @author lteb2
 */
public class BatchPredResult implements IRichReport {

    private final String[] predictions;
    private final double[] probabilities; // 二分类时使用
    private final double[][] classProbabilities; // 多分类时使用
    private final boolean isBinaryClassification;
    /** 类序：classProbabilities[i][j] 对应 classes[j]；旧构造器产出为 null（无类序信息）。 */
    private final String[] classes;

    /**
     * 构造函数（二分类）
     * @param predictions
     * @param probabilities
     * @deprecated 概率语义靠构造器二选一易错（isBinaryClassification 与模型事实脱钩）。
     *             请使用 {@link #BatchPredResult(String[], double[][], String[])} 满矩阵+类序。
     */
    @Deprecated
    public BatchPredResult(String[] predictions, double[] probabilities) {
        this.predictions = predictions;
        this.probabilities = probabilities;
        this.classProbabilities = null;
        this.isBinaryClassification = true;
        this.classes = null;
    }

    /**
     * 构造函数（多分类）
     * @param predictions
     * @param classProbabilities
     * @deprecated 不带类序，消费端只能按下标猜标签（synset/字典序/首现序错位根源）。
     *             请使用 {@link #BatchPredResult(String[], double[][], String[])}。
     */
    @Deprecated
    public BatchPredResult(String[] predictions, double[][] classProbabilities) {
        this.predictions = predictions;
        this.probabilities = null;
        this.classProbabilities = classProbabilities;
        this.isBinaryClassification = false;
        this.classes = null;
    }

    /**
     * 自描述构造器（推荐）：概率恒为满矩阵 [样本][类]（二分类也 2 列），
     * {@code classes} 给出列 ↔ 标签的对应顺序（classes[j] ↔ classProbabilities[*][j]）。
     * 消费端零猜测：既可按列取，也可用 {@link #asMap(int)} 展开。
     */
    public BatchPredResult(String[] predictions, double[][] classProbabilities, String[] classes) {
        if (classProbabilities != null && classes != null
                && classProbabilities.length > 0 && classProbabilities[0] != null
                && classProbabilities[0].length != classes.length) {
            throw new IllegalArgumentException(
                    "概率列数(" + classProbabilities[0].length + ")与类序长度(" + classes.length + ")不一致");
        }
        this.predictions = predictions;
        this.probabilities = null;
        this.classProbabilities = classProbabilities;
        // 恒为"满矩阵"形态：isBinaryClassification 语义保留给旧一维构造器，
        // 使旧消费端的二分类分支不会误入 getProbabilities()（一维）而崩溃；
        // 类数/二分类判定请用 getClasses().length 或 asMap
        this.isBinaryClassification = false;
        this.classes = classes == null ? null : classes.clone();
    }

    /** 类序（classes[j] ↔ classProbabilities 第 j 列）；旧构造器产出返回 null。 */
    public String[] getClasses() {
        return classes == null ? null : classes.clone();
    }

    /** 是否携带类序信息（true 时可安全使用 {@link #asMap(int)}）。 */
    public boolean hasClassOrder() {
        return classes != null;
    }

    /**
     * 按类序展开单样本概率：{@code {标签: 概率}}。
     *
     * @throws IllegalStateException 旧构造器产出无类序时（请改用自描述构造器）
     */
    public java.util.Map<String, Double> asMap(int sampleIndex) {
        if (classes == null) {
            throw new IllegalStateException("结果无类序（旧构造器产出），无法按标签展开；请使用带 classes 的构造器");
        }
        if (classProbabilities == null || sampleIndex < 0 || sampleIndex >= classProbabilities.length) {
            throw new IndexOutOfBoundsException("样本下标越界: " + sampleIndex);
        }
        java.util.Map<String, Double> out = new java.util.LinkedHashMap<>(classes.length);
        for (int j = 0; j < classes.length; j++) {
            out.put(classes[j], classProbabilities[sampleIndex][j]);
        }
        return out;
    }

    /**
     * 获取预测标签数组
     * @return 
     */
    public String[] getPredictions() {
        return predictions;
    }

    /**
     * 获取二分类概率数组（仅适用于二分类）
     * @return 
     */
    public double[] getProbabilities() {
        if (probabilities == null) {
            throw new IllegalStateException("该结果无一维二分类概率（满矩阵形式请用 getClassProbabilities/asMap）");
        }
        return probabilities;
    }

    /**
     * 获取多分类概率矩阵（仅适用于多分类）
     * @return 
     */
    public double[][] getClassProbabilities() {
        if (classProbabilities == null) {
            throw new IllegalStateException("该结果无满矩阵概率（一维二分类形式请用 getProbabilities）");
        }
        return classProbabilities;
    }

    /**
     * 检查是否为二分类结果
     * @return 
     */
    public boolean isBinaryClassification() {
        return isBinaryClassification;
    }

    /**
     * 获取样本数量
     * @return 
     */
    public int getSampleCount() {
        return predictions.length;
    }

    @Override
    public String toReport() {
        ReportBuilder rb = new ReportBuilder("Batch Prediction Result");
        rb.kv("Sample count", getSampleCount());
        rb.kv("Type", isBinaryClassification ? "Binary" : "Multiclass");
        if (isBinaryClassification && probabilities != null && probabilities.length > 0) {
            double min = Double.MAX_VALUE, max = Double.MIN_VALUE, sum = 0;
            for (double p : probabilities) {
                if (p < min) min = p;
                if (p > max) max = p;
                sum += p;
            }
            rb.kv("Prob range", String.format("[%.4f, %.4f]", min, max));
            rb.kv("Prob mean", sum / probabilities.length);
        } else if (!isBinaryClassification && classProbabilities != null && classProbabilities.length > 0) {
            rb.kv("Class count", classProbabilities[0].length);
        }
        return rb.build();
    }

    @Override
    public String toBriefReport() {
        return String.format("BatchPred | samples=%d | %s",
                getSampleCount(), isBinaryClassification ? "binary" : "multiclass");
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("BatchPredictionResult{");
        sb.append("样本数=").append(getSampleCount());
        sb.append(", 类型=").append(isBinaryClassification ? "二分类" : "多分类");
        if (isBinaryClassification) {
            sb.append(", 概率范围=[");
            if (probabilities.length > 0) {
                double min = Double.MAX_VALUE;
                double max = Double.MIN_VALUE;
                for (double p : probabilities) {
                    if (p < min) {
                        min = p;
                    }
                    if (p > max) {
                        max = p;
                    }
                }
                sb.append(String.format("%.4f, %.4f", min, max));
            }
            sb.append("]");
        } else {
            sb.append(", 类别数=").append(classProbabilities[0].length);
        }
        sb.append("}");
        return sb.toString();
    }
}
