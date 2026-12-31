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
    def __init__(self, path, multitask=False):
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
        if self.model.task != "detect" and not (multitask and self.model.task in {"segment","pose","classify"}):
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
            ] if b is not None else []
            shapes = []
            if result.probs is not None:
                score = float(result.probs.top1conf)
                if score>=conf:
                    pred = [[int(result.probs.top1),.5,.5,1.,1.,score]]
                    shapes = [{"classify":True}]
            elif result.masks is not None:
                from annotations import envelope
                pairs = []
                for box,poly in zip(pred,result.masks.xyn):
                    pts = poly.clip(0,1).tolist()
                    if len(pts)<3:
                        raise ValueError("模型返回退化轮廓")
                    pairs.append(envelope(box[0],pts)+[box[5]])
                    shapes.append(dict(polygon=pts))
                pred = pairs
            elif result.keypoints is not None:
                kp = result.keypoints
                for i,pts in enumerate(kp.xyn.clamp(0,1).tolist()):
                    scores = kp.conf[i].tolist() if kp.conf is not None else [1.]*len(pts)
                    shapes.append(dict(pose=[[x,y,2 if s>=.5 else 0] for (x,y),s in zip(pts,scores)]))
            elapsed = (time.perf_counter() - start) * 1000
            return pred, dict(
                model=self.path.name,task=self.model.task,shapes=shapes or [{} for _ in pred],speed=result.speed,
                sha256=self.sha,
                device=self.device,
                conf=conf,
                iou=iou,
                size=size,
                time=datetime.now().isoformat(timespec="seconds"),
                ms=round(elapsed, 2),
                network_ms=round(result.speed["inference"], 2),
            )
