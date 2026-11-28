import time
from pathlib import Path
import cv2
import numpy as np

from src.hybrid_inspector import HybridQualityInspector
import sys
TEST_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test")

CATEGORIES = ["bottle", "capsule", "metal_nut"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

inspector = HybridQualityInspector(onnx_model_path="best_defect_detector.onnx")


# 1. تمت إضافة معامل conf_thresh هنا
def run_eval(mode_name: str, enable_color: bool, enable_shape: bool, conf_thresh: float = 0.25):
    overall = {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "times": []}
    rows = []

    for cat in CATEGORIES:
        cat_dir = TEST_ROOT / cat
        if not cat_dir.exists():
            continue

        tp = tn = fp = fn = 0
        times = []

        for label_name, ground_truth_defect in [("good", False), ("defect", True)]:
            folder = cat_dir / label_name
            if not folder.exists():
                continue

            for img_path in folder.iterdir():
                if img_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue

                t0 = time.perf_counter()
                # 2. تم تمرير conf_thresh هنا إلى دالة الكشف
                detections = inspector.detect_all(
                    img,
                    profile=cat,
                    enable_color_check=enable_color,
                    enable_shape_check=enable_shape,
                    conf_thresh=conf_thresh,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                times.append(dt_ms)

                pred_defect = len(detections) > 0

                if ground_truth_defect and pred_defect:
                    tp += 1
                elif not ground_truth_defect and not pred_defect:
                    tn += 1
                elif not ground_truth_defect and pred_defect:
                    fp += 1
                else:
                    fn += 1

        total = tp + tn + fp + fn
        if total == 0:
            continue

        acc = (tp + tn) / total * 100
        recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
        fpr = (fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0
        avg_ms = sum(times) / len(times)

        rows.append((cat, total, acc, recall, fpr, avg_ms))
        overall["tp"] += tp
        overall["tn"] += tn
        overall["fp"] += fp
        overall["fn"] += fn
        overall["times"].extend(times)

    o_total = overall["tp"] + overall["tn"] + overall["fp"] + overall["fn"]
    o_acc = (overall["tp"] + overall["tn"]) / o_total * 100
    o_recall = overall["tp"] / (overall["tp"] + overall["fn"]) * 100
    o_fpr = overall["fp"] / (overall["fp"] + overall["tn"]) * 100
    o_ms = sum(overall["times"]) / len(overall["times"])

    print(f"\n📊 {mode_name}:")
    print("| الصنف | عدد الصور | الدقة (Accuracy) | اصطياد العيوب (Recall) | الإنذار الكاذب (FPR) | زمن الفحص (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for cat, total, acc, recall, fpr, avg_ms in rows:
        print(f"| `{cat}` | {total} | {acc:.1f}% | {recall:.1f}% | {fpr:.1f}% | {avg_ms:.1f} ms |")
    print(f"| **الإجمالي** | **{o_total}** | **{o_acc:.1f}%** | **{o_recall:.1f}%** | **{o_fpr:.1f}%** | **{o_ms:.1f} ms** |")


if __name__ == "__main__":
    # 3. تجربة 4 قيم مختلفة لعتبة الثقة تلقائياً
    for conf in [0.25, 0.15, 0.10, 0.05]:
        run_eval(
            f"YOLO11 فقط (conf={conf})",
            enable_color=False,
            enable_shape=False,
            conf_thresh=conf,
        )