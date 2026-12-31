"""离线实验入口。训练仅使用 train 和 val，锁定模型后另行运行 test。"""
import argparse
import json
import hashlib
from pathlib import Path

import yaml

from detector import BASE
from data_engine import partition
from quality import features
from store import files, decode


def audit(root):
    """仅接受标准 images/{train,val,test} 布局。防止配置绕过隔离检查。"""
    manifest = root/"manifest.json"
    hints = {r["file"]:r["info"] for r in json.loads(manifest.read_bytes())} if manifest.exists() else {}
    rows = []
    frozen = {}
    for part in ("train","val","test"):
        directory = root/"images"/part
        if part=="test" and not directory.exists():
            continue
        before = len(rows)
        for path,data,label in files(str(directory)):
            path = Path(path)
            if label is None:
                raise ValueError(f"缺少标签 {path.name}")
            f = dict(hints.get(path.relative_to(root).as_posix(),{}))
            live = features(data,decode(data))
            if not live["width"] or f.get("sha",live["sha"])!=live["sha"]:
                raise ValueError(f"损坏或与版本不符 {path.name}")
            f.update(live)
            rows.append(dict(id=len(rows),info=f))
            frozen[len(rows)-1]=part
        if len(rows)==before:
            raise ValueError("缺少非空分区 "+part)
    partition(rows,near=5,frozen=frozen)
    return len(rows)


def main():
    import torch
    from ultralytics import YOLO
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","val","test","resume"])
    p.add_argument("weights",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--size",type=int,default=416)
    p.add_argument("--device",default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--name",default="run")
    p.add_argument("--augment",type=json.loads,default={})
    args = p.parse_args()
    root = args.root.resolve()
    if not args.weights.is_file() or args.weights.suffix!=".pt":
        raise ValueError("请指定本机可信 .pt")
    if Path(args.name).name!=args.name or args.name in ("",".",".."):
        raise ValueError("实验名仅允许单段名称")
    n = audit(root)
    print(f"已检查 {n} 张图的分区和相似性")
    model = YOLO(str(args.weights.resolve()))
    if model.task not in ("detect","pose","segment"):
        raise ValueError("训练入口支持检测、分割与姿态")
    cfg = yaml.safe_load((root/"data.yaml").read_bytes())
    project = BASE/"runs"/"v20"
    project.mkdir(exist_ok=True,parents=True)
    settings = dict(path=str(root),names=cfg["names"],train="images/train",val="images/val")
    if args.mode=="test":
        if not (root/"images/test").is_dir():
            raise ValueError("缺少独立测试集")
        settings["test"]="images/test"
    if model.task=="pose":
        settings["kpt_shape"]=cfg["kpt_shape"]
    raw = yaml.safe_dump(settings,allow_unicode=True)
    target = project/(hashlib.sha256(raw.encode()).hexdigest()[:20]+".yaml")
    target.write_text(raw,encoding="utf8")
    if args.mode!="resume" and (project/args.name).exists():
        raise ValueError("实验名已存在，请使用新名称")
    options = dict(data=str(target),imgsz=args.size,batch=args.batch,workers=0,device=args.device,
                   plots=True,project=str(project),name=args.name,exist_ok=False)
    if args.mode=="resume":
        prior = Path(model.ckpt.get("train_args",{}).get("data",""))
        if prior.resolve()!=target.resolve():
            raise ValueError("断点数据配置不同，请使用原训练数据和 last.pt")
        model.train(resume=True,device=args.device,workers=0)
        return
    if args.mode=="train":
        if not isinstance(args.augment,dict) or set(args.augment)-{
                "fliplr","flipud","degrees","translate","scale","mosaic","mixup","hsv_v","hsv_s","copy_paste"}:
            raise ValueError("未知增强参数")
        model.train(**options,epochs=args.epochs,amp=False,seed=42,**args.augment)
        return
    names = cfg["names"]
    if list(model.names.values())!=([names[i] for i in range(len(names))] if isinstance(names,dict) else names):
        raise ValueError("权重类别顺序与数据集不一致")
    result = model.val(**options,split=args.mode)
    metrics = {k:float(v) for k,v in result.results_dict.items()}
    for kind in ("box","seg","pose"):
        part = getattr(result,kind,None)
        if part is not None:
            metrics[kind+"_F1"] = float(part.f1.mean()) if len(part.f1) else None
    out = project/args.name
    print(json.dumps(metrics,ensure_ascii=False))
    if out.exists() and not (out/"summary.json").exists():
        (out/"summary.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
