"""
Evaluation Module — Bone Fracture Detection
Computes: mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1, Confusion Matrix
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from ultralytics import YOLO
from utils.preprocessing import FRACTURE_CLASSES, NUM_CLASSES

# CORE EVALUATION

def evaluate_model(
    weights_path: str,
    data_yaml: str,
    img_size: int = 640,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    device: str = "cpu",
    split: str = "val",
) -> Dict:
    """
    Run full evaluation on the validation (or test) set.

    Returns a dict with all key metrics:
        precision, recall, f1, map50, map50_95,
        per_class_ap, confusion_matrix
    """
    model = YOLO(weights_path)

    results = model.val(
        data=data_yaml,
        imgsz=img_size,
        conf=conf_threshold,
        iou=iou_threshold,
        device=device,
        split=split,
        plots=True,
        save_json=True,
        verbose=True,
    )
    # Extract metrics
    metrics = {
        "precision":    float(results.box.mp),
        "recall":       float(results.box.mr),
        "map50":        float(results.box.map50),
        "map50_95":     float(results.box.map),
        "f1":           _compute_f1(results.box.mp, results.box.mr),
        "per_class_ap": _per_class_ap(results),
    }

    print_evaluation_report(metrics)
    return metrics


def _compute_f1(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def _per_class_ap(results) -> Dict[str, float]:
    """Extract per-class AP@0.5 from Ultralytics results."""
    ap_per_class = {}
    if hasattr(results.box, 'ap_class_index') and hasattr(results.box, 'ap50'):
        for idx, ap in zip(results.box.ap_class_index, results.box.ap50):
            class_name = FRACTURE_CLASSES.get(int(idx), f"class_{idx}")
            ap_per_class[class_name] = float(ap)
    return ap_per_class

# CONFIDENCE THRESHOLD TUNING

def find_optimal_threshold(
    weights_path: str,
    data_yaml: str,
    thresholds: Optional[List[float]] = None,
    device: str = "cpu",
) -> Tuple[float, float]:
    """
    Sweep confidence thresholds to find the value maximising F1.

    Args:
        thresholds: List of conf values to test (default: 0.1 to 0.9)

    Returns:
        (best_threshold, best_f1)
    """
    if thresholds is None:
        thresholds = [round(x * 0.1, 1) for x in range(1, 10)]

    model = YOLO(weights_path)
    best_thresh, best_f1 = 0.25, 0.0
    results_log = []

    print(f"\n{'Threshold':>12} {'Precision':>12} {'Recall':>10} {'F1':>10}")
    print("-" * 48)

    for thresh in thresholds:
        r = model.val(data=data_yaml, conf=thresh, device=device,
                      verbose=False, plots=False)
        p  = float(r.box.mp)
        rc = float(r.box.mr)
        f1 = _compute_f1(p, rc)
        results_log.append({"conf": thresh, "precision": p, "recall": rc, "f1": f1})
        print(f"{thresh:>12.1f} {p:>12.4f} {rc:>10.4f} {f1:>10.4f}")

        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh

    print(f"\n[★] Best threshold: {best_thresh:.2f}  (F1={best_f1:.4f})")
    return best_thresh, best_f1


# INFERENCE ON SINGLE IMAGE

def predict_single(
    weights_path: str,
    image_path: str,
    conf: float = 0.25,
    iou: float = 0.45,
    device: str = "cpu",
    save_annotated: bool = False,
) -> List[Dict]:
    """
    Run inference on a single X-ray image.

    Returns:
        List of detections, each:
        {
            "class_id":   int,
            "class_name": str,
            "confidence": float,
            "bbox_xyxy":  [x1, y1, x2, y2],
            "bbox_xywh":  [cx, cy, w, h]   (normalised)
        }
    """
    model = YOLO(weights_path)
    preds = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        device=device,
        save=save_annotated,
        verbose=False,
    )

    detections = []
    for result in preds:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id   = int(box.cls[0])
            conf_val = float(box.conf[0])
            xyxy     = box.xyxy[0].tolist()
            xywhn    = box.xywhn[0].tolist()

            detections.append({
                "class_id":   cls_id,
                "class_name": FRACTURE_CLASSES.get(cls_id, "Unknown"),
                "confidence": round(conf_val, 4),
                "bbox_xyxy":  [round(v, 1) for v in xyxy],
                "bbox_xywhn": [round(v, 4) for v in xywhn],
            })

    return detections


# BATCH PREDICTION

def predict_batch(
    weights_path: str,
    image_dir: str,
    output_json: str = "predictions.json",
    conf: float = 0.25,
    device: str = "cpu",
) -> None:
    """
    Run inference on all images in a directory and save results to JSON.
    """
    model = YOLO(weights_path)
    image_paths = list(Path(image_dir).glob("*.jpg")) + \
                  list(Path(image_dir).glob("*.png"))

    all_results = {}
    print(f"[→] Running inference on {len(image_paths)} images...")

    for path in image_paths:
        dets = predict_single(weights_path, str(path), conf=conf, device=device)
        all_results[path.name] = dets

    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2)

    total_dets = sum(len(v) for v in all_results.values())
    print(f"[✓] Predictions saved → {output_json}")
    print(f"    {len(image_paths)} images | {total_dets} detections total")

# CONSOLE REPORT

def print_evaluation_report(metrics: Dict) -> None:
    """Pretty-print evaluation metrics to console."""
    border = "═" * 52
    print(f"\n{border}")
    print(f"  BONE FRACTURE DETECTION — EVALUATION REPORT")
    print(border)
    print(f"  {'Precision':<22}: {metrics['precision']:.4f}")
    print(f"  {'Recall':<22}: {metrics['recall']:.4f}")
    print(f"  {'F1 Score':<22}: {metrics['f1']:.4f}")
    print(f"  {'mAP@0.5':<22}: {metrics['map50']:.4f}")
    print(f"  {'mAP@0.5:0.95':<22}: {metrics['map50_95']:.4f}")

    if metrics.get("per_class_ap"):
        print(f"\n  {'Class':<28} {'AP@0.5':>8}")
        print(f"  {'-'*36}")
        for cls, ap in sorted(metrics["per_class_ap"].items(),
                               key=lambda x: -x[1]):
            print(f"  {cls:<28} {ap:>8.4f}")
    print(border + "\n")
