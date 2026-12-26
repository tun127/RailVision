"""在项目目录执行。生成全新训练目录，避免将旧指标混入新模型。"""

import sys
from pathlib import Path
from detector import BASE
import torch
from ultralytics import YOLO
from ultralytics.data import utils

if __name__ == "__main__":
    # 脚本自行画评估图，禁用训练器额外的绘图字体下载。
    utils.check_font = lambda *args, **kwargs: None
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/refine").resolve()
    if folder.exists():
        raise FileExistsError("请指定一个全新的实验目录")
    model = YOLO("models/rail_best.pt")
    model.train(
        data=str(BASE / "dataset/data.yaml"),
        project=str(folder.parent),
        name=folder.name,
        epochs=18,
        batch=16,
        imgsz=416,
        workers=0,
        seed=2027,
        device=0 if torch.cuda.is_available() else "cpu",
        optimizer="AdamW",
        lr0=0.0005,
        cos_lr=True,
        warmup_epochs=1,
        mosaic=0.15,
        scale=0.22,
        close_mosaic=6,
        amp=False,
        cache=False,
        plots=False,
        verbose=False,
        patience=16,
    )

