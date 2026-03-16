"""
Training Script — Attention-Enhanced YOLOv8 Bone Fracture Detection
Dataset : Bone Fracture v2 (1247 images, 11 classes)
Framework: Ultralytics YOLOv8 + PyTorch
"""

import os
import yaml
import argparse
import torch
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from utils.preprocessing import FRACTURE_CLASSES, NUM_CLASSES, verify_dataset_integrity

# CONFIGURATION

DEFAULT_CFG = {
    # Paths
    "data_root":    "data/bone_fracture_v2",
    "output_dir":   "runs/train",

    # Model
    "model_size":   "m",          
    "pretrained":   True,
    "resume":       None,         

    # Training hyperparameters
    "epochs":       100,
    "img_size":     640,
    "batch_size":   16,
    "workers":      4,

    # Optimizer
    "lr0":          0.01,         
    "lrf":          0.01,         
    "momentum":     0.937,
    "weight_decay": 0.0005,
    "warmup_epochs":3.0,
    "warmup_momentum": 0.8,

    # Augmentation (Mosaic, MixUp, etc.)
    "mosaic":       1.0,
    "mixup":        0.1,
    "degrees":      10.0,        
    "translate":    0.1,
    "scale":        0.5,
    "fliplr":       0.5,
    "flipud":       0.0,          # X-rays: no vertical flips

    # Loss weights  (BCE / CIoU / DFL)
    "box":          7.5,
    "cls":          0.5,
    "dfl":          1.5,

    # Validation
    "val_period":   5,            # validate every N epochs
    "save_period":  10,
    "patience":     20,           # early stopping

    # Hardware
    "device":       "0" if torch.cuda.is_available() else "cpu",
    "amp":          True,         # automatic mixed precision
}

# DATA YAML GENERATION

def generate_data_yaml(data_root: str, output_path: str = "data/fracture.yaml") -> str:
    """
    Generate the YOLO data.yaml configuration file.

    Expected dataset structure:
        data_root/
            images/
                train/  *.jpg / *.png
                val/    *.jpg / *.png
            labels/
                train/  *.txt  (YOLO format: class cx cy w h)
                val/    *.txt
    """
    data_root = Path(data_root).resolve()
    config = {
        "path":  str(data_root),
        "train": "images/train",
        "val":   "images/val",
        "nc":    NUM_CLASSES,
        "names": list(FRACTURE_CLASSES.values()),
    }

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"[✓] Data YAML written → {output_path}")
    return output_path

# TRAINING ENTRY POINT

def train(cfg: dict) -> None:
    """Run the full training pipeline."""

    run_name = f"fracture_yolov8{cfg['model_size']}_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"\n{'='*60}")
    print(f"  Bone Fracture Detection — Training Run")
    print(f"  Run name : {run_name}")
    print(f"  Device   : {cfg['device']}")
    print(f"  Epochs   : {cfg['epochs']}")
    print(f"  Batch    : {cfg['batch_size']}")
    print(f"{'='*60}\n")

    # 1. Verify dataset
    print("[1/4] Verifying dataset integrity...")
    verify_dataset_integrity(cfg["data_root"])

    # 2. Generate data YAML
    print("\n[2/4] Generating data configuration...")
    data_yaml = generate_data_yaml(cfg["data_root"])

    # 3. Load model
    print("\n[3/4] Loading model...")
    if cfg.get("resume"):
        model = YOLO(cfg["resume"])
        print(f"      Resuming from: {cfg['resume']}")
    else:
        base = f"yolov8{cfg['model_size']}.pt" if cfg["pretrained"] else \
               f"yolov8{cfg['model_size']}.yaml"
        model = YOLO(base)
        print(f"      YOLOv8-{cfg['model_size'].upper()} "
              f"({'pretrained on COCO' if cfg['pretrained'] else 'scratch'})")

    # 4. Train
    print("\n[4/4] Starting training...\n")
    results = model.train(
        data=data_yaml,
        epochs=cfg["epochs"],
        imgsz=cfg["img_size"],
        batch=cfg["batch_size"],
        workers=cfg["workers"],
        name=run_name,
        project=cfg["output_dir"],
        device=cfg["device"],
        amp=cfg["amp"],

        # Optimizer
        lr0=cfg["lr0"],
        lrf=cfg["lrf"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
        warmup_epochs=cfg["warmup_epochs"],
        warmup_momentum=cfg["warmup_momentum"],

        # Loss
        box=cfg["box"],
        cls=cfg["cls"],
        dfl=cfg["dfl"],

        # Augmentation
        mosaic=cfg["mosaic"],
        mixup=cfg["mixup"],
        degrees=cfg["degrees"],
        translate=cfg["translate"],
        scale=cfg["scale"],
        fliplr=cfg["fliplr"],
        flipud=cfg["flipud"],

        # Checkpointing / validation
        val=True,
        save=True,
        save_period=cfg["save_period"],
        patience=cfg["patience"],

        # Verbosity
        verbose=True,
        plots=True,
    )

    print(f"\n[✓] Training complete!")
    print(f"    Best weights: {cfg['output_dir']}/{run_name}/weights/best.pt")
    return results

# CLI

def parse_args():
    parser = argparse.ArgumentParser(description="Train Attention-YOLOv8 Fracture Detector")
    parser.add_argument("--data",       default=DEFAULT_CFG["data_root"],  help="Dataset root path")
    parser.add_argument("--model",      default=DEFAULT_CFG["model_size"], choices=["n","s","m","l","x"])
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_CFG["epochs"])
    parser.add_argument("--batch",      type=int,   default=DEFAULT_CFG["batch_size"])
    parser.add_argument("--img-size",   type=int,   default=DEFAULT_CFG["img_size"])
    parser.add_argument("--device",     default=DEFAULT_CFG["device"])
    parser.add_argument("--resume",     default=None,  help="Resume from .pt checkpoint")
    parser.add_argument("--no-pretrain", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DEFAULT_CFG.copy()
    cfg.update({
        "data_root":  args.data,
        "model_size": args.model,
        "epochs":     args.epochs,
        "batch_size": args.batch,
        "img_size":   args.img_size,
        "device":     args.device,
        "resume":     args.resume,
        "pretrained": not args.no_pretrain,
    })
    train(cfg)
