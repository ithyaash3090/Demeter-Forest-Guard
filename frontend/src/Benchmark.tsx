import { ChartNoAxesColumn, ChevronDown, Download } from "lucide-react";
import release from "../../ml/forest_change_v1.json";
import "./benchmark.css";

const model = release.models.siamese_unet_resnet34;
const { tp, tn, fp, fn } = model.metrics;
const precision = tp / (tp + fp);
const recall = tp / (tp + fn);
const f1 = 2 * tp / (2 * tp + fp + fn);
const iou = tp / (tp + fp + fn);
const falsePositiveRate = fp / (fp + tn);
const pixels = tp + tn + fp + fn;
const accuracy = (tp + tn) / pixels;
const splits = release.split_counts;
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
const count = (value: number) => value.toLocaleString("en");
const report = {
  dataset: release.dataset_id, dataset_revision: release.dataset_revision, split_counts: splits,
  evaluation_split: release.evaluation_split, evaluation_sha256: release.evaluation_sha256,
  model: model.model_version, checkpoint_sha256: model.checkpoint_sha256,
  metrics: { ...model.metrics, pixel_accuracy: accuracy }, pixel_count: pixels,
  decision_threshold: model.decision_threshold, calibration: model.parameters,
  threshold_selected_on: release.threshold_selected_on, scope: release.scope_limitation,
};

export function Benchmark() {
  return (
    <section className="benchmark" aria-label="Model performance">
      <details>
        <summary>
          <span className="bench-heading">
            <ChartNoAxesColumn aria-hidden="true" size={21} />
            <strong>Siamese U-Net</strong>
            <span>{release.dataset_id} · {splits.test} test pairs</span>
            <ChevronDown aria-hidden="true" size={18} />
          </span>
          <span className="bench-stats">
            {([["Change F1", f1], ["Precision", precision], ["Recall", recall], ["Pixel accuracy", accuracy]] as const)
              .map(([label, value]) => <span key={label}>{label}<strong>{percent(value)}</strong></span>)}
          </span>
          <span className="bench-context">Held-out test only. {percent((tn + fp) / pixels)} of pixels were unchanged.
            Site accuracy is unknown.</span>
        </summary>
        <div className="bench-more">
          <h3>Training and evaluation</h3>
          <p>The shared ResNet-34 encoder trained on {splits.train} image pairs. The team used {splits.val} more
            to calibrate scores and set the {model.decision_threshold} threshold.
            The {splits.test} held-out pairs contained {count(pixels)} labelled pixels.</p>
          <p>Across those pairs the model found {count(tp)} of {count(tp + fn)} changed pixels,
            missed {count(fn)} and flagged {count(fp)} unchanged pixels.
            Predicting no change everywhere would give {percent((tn + fp) / pixels)} pixel accuracy and zero recall.</p>
          <p>Change overlap (IoU) <strong>{percent(iou)}</strong> · False positive rate <strong>{percent(falsePositiveRate)}</strong></p>
          <p>{release.scope_limitation}</p>
          <a download="Demeter-Siamese-UNet-benchmark.json"
            href={`data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(report, null, 2))}`}>
            <Download size={15} aria-hidden="true" /> Download test results
          </a>
        </div>
      </details>
    </section>
  );
}
