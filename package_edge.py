"""从本地可信检测权重生成可拷贝的独立推理目录。"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from detector import Detector, BASE


def package(weights, out, size=416, alerts=None, thresholds=None, half=False):
    import torch
    import onnx
    from ultralytics.nn.modules import Detect
    if size%32 or not 128<=size<=2048:
        raise ValueError("输入边长应为 128 到 2048 之间的 32 倍数")
    det = Detector(weights)
    names = det.names
    if not set(alerts or []).union(thresholds or {}) <= set(names):
        raise ValueError("告警或阈值包含未知类别")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    net = det.model.model.float().eval().fuse(verbose=False)
    for layer in net.modules():
        if isinstance(layer, Detect):
            layer.export = True
            layer.format = "onnx"
    dummy = torch.zeros(1,3,size,size)
    if half:
        net, dummy = net.cuda().half(), dummy.cuda().half()
    path = out/"model.onnx"
    with torch.no_grad():
        raw = net(dummy)
        if not torch.is_tensor(raw) or raw.shape[1]!=4+len(names):
            raise ValueError("只支持原始 YOLOv8 风格检测头")
        torch.onnx.export(net,dummy,str(path),input_names=["images"],output_names=["boxes"],opset_version=17)
    onnx.checker.check_model(str(path))
    meta = dict(task="detect",sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_sha=det.sha,names=names,size=size,thresholds=thresholds or {},
                alerts=names if alerts is None else alerts,iou=.5)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
    for f in ["edge.py","requirements-edge.txt","LICENSE"]:
        shutil.copy2(BASE/f,out/f)
    return path


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--size",type=int,default=416)
    p.add_argument("--half",action="store_true")
    p.add_argument("--alerts",nargs="*")
    p.add_argument("--thresholds",type=json.loads)
    print(package(**vars(p.parse_args())))
