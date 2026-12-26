"""使用扩展后的训练子集和 YOLOv8s，从官方 COCO 权重开始训练。"""

import sys
from pathlib import Path
from detector import BASE
import torch
from ultralytics import YOLO
from ultralytics.data import utils


if __name__ == "__main__":
    utils.check_font = lambda *args, **kwargs: None
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/strong").resolve()
    if folder.exists():
        raise FileExistsError("请指定新的输出目录")
    assert (BASE / "expanded/data.yaml").exists(), "先执行 prepare.py 原包路径 --expanded"
    model = YOLO("models/yolov8s.pt")
    model.train(
        data=str(BASE / "expanded/data.yaml"),
        project=str(folder.parent),
        name=folder.name,
        epochs=24,
        patience=8,
        imgsz=416,
        batch=16,
        workers=0,
        seed=2027,
        device=0 if torch.cuda.is_available() else "cpu",
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=1.0,
        cos_lr=True,
        weight_decay=0.0005,
        mosaic=0.3,
        close_mosaic=6,
        scale=0.25,
        translate=0.08,
        amp=torch.cuda.is_available(),
        cache="ram",
        plots=False,
        verbose=False,
    )
