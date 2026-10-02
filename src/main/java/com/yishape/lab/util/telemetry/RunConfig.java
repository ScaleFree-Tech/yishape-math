package com.yishape.lab.util.telemetry;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Hyper-parameter snapshot for a training run (serializable map form).
 */
public final class RunConfig {

    private String optimizer = "";
    private double learningRate = Double.NaN;
    private double weightDecay = Double.NaN;
    private int batchSize = -1;
    private int epochs = -1;
    private String loss = "";
    private final Map<String, String> extra = new LinkedHashMap<>();

    public String optimizer() { return optimizer; }
    public RunConfig optimizer(String v) { this.optimizer = v == null ? "" : v; return this; }

    public double learningRate() { return learningRate; }
    public RunConfig learningRate(double v) { this.learningRate = v; return this; }

    public double weightDecay() { return weightDecay; }
    public RunConfig weightDecay(double v) { this.weightDecay = v; return this; }

    public int batchSize() { return batchSize; }
    public RunConfig batchSize(int v) { this.batchSize = v; return this; }

    public int epochs() { return epochs; }
    public RunConfig epochs(int v) { this.epochs = v; return this; }

    public String loss() { return loss; }
    public RunConfig loss(String v) { this.loss = v == null ? "" : v; return this; }

    public Map<String, String> extra() { return extra; }
    public RunConfig put(String key, String value) {
        if (key != null) extra.put(key, value);
        return this;
    }

    public Map<String, String> toMap() {
        Map<String, String> m = new LinkedHashMap<>(extra);
        if (!optimizer.isEmpty()) m.put("optimizer", optimizer);
        if (!Double.isNaN(learningRate)) m.put("lr", Double.toString(learningRate));
        if (!Double.isNaN(weightDecay)) m.put("wd", Double.toString(weightDecay));
        if (batchSize > 0) m.put("batchSize", Integer.toString(batchSize));
        if (epochs > 0) m.put("epochs", Integer.toString(epochs));
        if (!loss.isEmpty()) m.put("loss", loss);
        return m;
    }
}
