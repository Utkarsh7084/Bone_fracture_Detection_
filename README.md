# 🦴 Bone Fracture Detection & Classification
### Attention-Enhanced YOLOv8 | End-to-End ML Project

> Paper: *"Bone Fracture Detection and Type Classification using Attention-Enhanced YOLOv8"*  
> ICCSС-2026 | Paper ID: 591

---

## Overview

Real-time bone fracture detection system built on **YOLOv8** augmented with **CBAM attention modules** (Channel + Spatial Attention). Detects and classifies **10 fracture types + Normal** from X-ray images with bounding box localisation.

| Component         | Details                                  |
|-------------------|------------------------------------------|
| **Model**         | YOLOv8-M + CBAM Attention                |
| **Dataset**       | Bone Fracture v2 (1,247 images, 11 cls)  |
| **Input**         | 640×640 X-ray images                     |
| **Loss**          | BCE + CIoU + DFL                         |
| **Training**      | 80–100 epochs, Adam, COCO pretrained     |
| **Framework**     | PyTorch + Ultralytics                    |
| **Deployment**    | FastAPI REST API                         |

---

## 11 Fracture Classes

| ID | Class                  |
|----|------------------------|
| 0  | Normal                 |
| 1  | Avulsion Fracture      |
| 2  | Comminuted Fracture    |
| 3  | Fracture Dislocation   |
| 4  | Greenstick Fracture    |
| 5  | Hairline Fracture      |
| 6  | Impacted Fracture      |
| 7  | Longitudinal Fracture  |
| 8  | Oblique Fracture       |
| 9  | Pathological Fracture  |
| 10 | Spiral Fracture        |

---

## Project Structure

```
bone-fracture-ml/
├── data/
│   ├── fracture.yaml           # YOLOv8 dataset config
│   └── bone_fracture_v2/       # Dataset root (download separately)
│       ├── images/train|val/
│       └── labels/train|val/
├── models/
│   └── attention_yolov8.py     # CBAM modules + model factory
├── utils/
│   └── preprocessing.py        # Preprocessing + augmentation pipeline
├── app/
│   └── api.py                  # FastAPI inference server
├── train.py                    # Training entry point
├── evaluate.py                 # Evaluation + metrics
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare dataset
Download **Bone Fracture v2** from [Roboflow Universe](https://universe.roboflow.com) and place it under `data/bone_fracture_v2/` in YOLO format.

### 3. Train
```bash
# Default: YOLOv8-M, 100 epochs, GPU 0
python train.py

# Custom options
python train.py --model s --epochs 80 --batch 32 --device 0
```

### 4. Evaluate
```python
from evaluate import evaluate_model
metrics = evaluate_model(
    weights_path="runs/train/best.pt",
    data_yaml="data/fracture.yaml",
)
```

### 5. Run the API
```bash
MODEL_PATH=runs/train/best.pt uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Then send a POST request:
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@xray.jpg" \
  -F "conf=0.25" \
  -F "return_image=true"
```

---

## Architecture: CBAM Attention

```
Input Feature Map
      │
      ▼
┌─────────────────────┐
│  Channel Attention  │  ← SE block: "What" features matter
│  (Squeeze-Excite)   │     Global avg pool → FC → sigmoid
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Spatial Attention  │  ← "Where" fractures are
│  (Avg+Max → Conv)   │     Avg & max pool → 7×7 conv → sigmoid
└─────────────────────┘
      │
      ▼
Attended Feature Map
```

CBAM is inserted after the **C2f blocks** at P3, P4, P5 backbone levels, helping the model focus on subtle fracture regions across multiple scales.

---

## Loss Function

```
Total Loss = 7.5 × CIoU  +  0.5 × BCE  +  1.5 × DFL
             └─ box reg ─┘  └─ cls ─┘   └─ distribution ─┘
```

- **CIoU**: Penalises poor overlap, center distance, and aspect ratio
- **BCE**: Binary cross-entropy for objectness and class logits  
- **DFL**: Distribution focal loss for precise edge regression

---

## Preprocessing Pipeline

```
Raw X-ray
    │
    ├─ Resize → 640×640
    ├─ Grayscale conversion
    ├─ CLAHE (contrast enhancement)
    ├─ Canny edge detection
    ├─ Adaptive thresholding
    └─ 3-channel normalised float
```

---

## Future Work (from paper)
- Multi-modal imaging (CT + MRI)
- Explainable AI (Grad-CAM visualisations)
- Deployment on edge devices (ONNX / TensorRT)
- Federated learning across hospital systems
