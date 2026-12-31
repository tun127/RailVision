"""使用公开钢轨图片检查本机设备包、视频告警、回流和切片。不会修改正式图库。"""
from contextlib import closing
from pathlib import Path
import argparse
import json
import tempfile
import sys

import cv2
from detector import BASE, Detector
from edge import Engine, stream
from inference import run
from quality import audit_pairs, inspect
from store import Library, decode


def verify(device):
    if (BASE/"runtime_deploy").exists():
        sys.path.append(str(BASE/"runtime_deploy"))
    engine = Engine(device)
    detector = Detector(BASE/"models/rail_refined.pt")
    detector.device = "cpu"
    if engine.names!=detector.names:
        raise ValueError("请使用 rail_refined.pt 的设备包")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = root/"replay.avi"
        video = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(640,416))
        if not video.isOpened():
            raise RuntimeError("MJPG 编码器不可用")
        for p in sorted((BASE/"sample/images").glob("*.jpg")):
            im = cv2.copyMakeBorder(decode(p.read_bytes()),0,0,112,112,cv2.BORDER_CONSTANT,value=(114,114,114))
            for _ in range(4):
                video.write(im)
        video.release()
        events = root/"events"
        for _,_,stats in stream(engine,str(path),events,cooldown=1,save=True):
            pass
        print(json.dumps(stats))
        records = [json.loads(s) for s in (events/"events.jsonl").read_text(encoding="utf8").splitlines()]
        assert records and stats["frames"]==80
        lib = Library(root/"review")
        with closing(lib.db):
            sid = lib.create("复核验证",engine.names)
            for event in records:
                raw = (events/event["image"]).read_bytes()
                i, = lib.add_ids(sid,[(event["image"],raw,None)])
                lib.update(lib.sample(sid,i),event["boxes"],run=dict(model="ONNX",sha256=engine.sha))
            rows = inspect(lib.rows(sid))
            assert all(not r["human"] and r["pred"] and r["state"]=="已预标注" for r in rows)
            assert lib.remember_batch(sid,rows,"离线回放")
            boxes,meta = run(detector,lib.image(rows[0]),.25,.5,416,{"squat":.4},512)
            assert meta["count"]==2
            print("tiles",meta["count"],"candidates",len(boxes))
        matches,total = [],0
        for p in sorted((BASE/"sample/images").glob("*.jpg")):
            im = decode(p.read_bytes())
            a,_ = detector.predict(im,.3,.5,416)
            b,_ = engine.infer(im)
            total += len(a)+len(b)
            matches.extend(v for _,_,v in audit_pairs(a,b,.5) if v>=.5)
        assert matches and len(matches)*2==total and min(matches)>.98
        print("PT-ONNX geometric matches",len(matches),"minimum IoU",min(matches))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device",type=Path)
    verify(parser.parse_args().device)
