import os
import hashlib
import threading
import time
from pathlib import Path
from datetime import datetime
import railguard

BASE = Path(__file__).resolve().parent
(BASE / "runtime" / "yolo").mkdir(parents=True, exist_ok=True)
os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_CONFIG_DIR=str(BASE / "runtime" / "yolo"),
    MPLCONFIGDIR=str(BASE / "runtime" / "mpl"),
    KMP_DUPLICATE_LIB_OK="TRUE",
)
RAIL = ["spalling", "wheel burn", "squat"]


class Detector:
    def __init__(self, path):
        import torch
        from ultralytics import YOLO

        self.path = Path(path)
        if self.path.suffix.lower() != ".pt" or not self.path.is_file():
            raise ValueError("请放入本地可信的检测权重")
        raw = self.path.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        if self.path.name.lower() == railguard.FILE.name or self.sha in railguard.DIGESTS:
            self.model = railguard.load_detector(raw, BASE / "models/rail_s512.pt")
        else:
            self.model = YOLO(str(self.path.resolve()))
        if self.model.task != "detect":
            raise ValueError("仅支持 detect 目标检测模型")
        self.names = list(self.model.names.values())
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()

    def predict(self, image, conf=0.25, iou=0.5, size=416):
        with self.lock:
            start = time.perf_counter()
            result = self.model.predict(
                image, conf=conf, iou=iou, imgsz=size, device=self.device, verbose=False, save=False
            )[0]
            b = result.boxes
            pred = [
                [int(c), *box, float(s)]
                for c, box, s in zip(b.cls.tolist(), b.xywhn.tolist(), b.conf.tolist())
            ]
            elapsed = (time.perf_counter() - start) * 1000
            return pred, dict(
                model=self.path.name,
                sha256=self.sha,
                device=self.device,
                conf=conf,
                iou=iou,
                size=size,
                time=datetime.now().isoformat(timespec="seconds"),
                ms=round(elapsed, 2),
                network_ms=round(result.speed["inference"], 2),
            )
