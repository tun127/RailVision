"""控制实验。原始目录只读，训练在独立副本执行；只比较续训的输入尺寸。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import numpy as np
from detector import BASE
from quality import parse, iou

OUT = BASE / "experiment/v14"
DATA = BASE / "runs/extra14/expanded"


def audit(source):
    if (OUT/"audit.json").exists():
        raise FileExistsError("请在独立副本中另存原实验再训练")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, DATA, ignore=shutil.ignore_patterns("*.cache"))
    result = {}
    hashes = set()
    for split, count in [("val", 96), ("train", 2864)]:
        boxes, invalid, negative, overlaps, repeats = [], 0, 0, 0, 0
        digest = hashlib.sha256()
        for p in sorted((DATA/"images"/split).glob("*.jpg")):
            raw = p.read_bytes()
            h = hashlib.sha256(raw).digest()
            if h in hashes:
                repeats += 1
            if split == "train":
                assert h not in val, "跨集重复"
            else:
                assert raw == (BASE/"experiment/val"/p.name).read_bytes()
            hashes.add(h)
            label = (DATA/"labels"/split/(p.stem+".txt")).read_text(encoding="utf-8")
            digest.update(p.name.encode()+h+label.encode())
            b, errors = parse(label, 3)
            invalid += bool(errors)
            negative += not b
            overlaps += sum(iou(x,y) > .9 for i,x in enumerate(b) for y in b[:i])
            boxes.extend(b)
        if split == "val":
            val = hashes.copy()
        assert len(list((DATA/"images"/split).glob("*.jpg"))) == count and invalid == 0
        areas = np.array([x[3]*x[4] for x in boxes])
        result[split] = dict(images=count, boxes=len(boxes), invalid=invalid, empty=negative,
                             overlap90=overlaps, duplicates=repeats, sha256=digest.hexdigest(),
                             classes=np.bincount([x[0] for x in boxes]).tolist(),
                             area_q25_50_75=np.quantile(areas,[.25,.5,.75]).tolist(),
                             small32=int(sum(areas*416**2 < 32**2)))
    log = list(csv.DictReader((BASE/"experiment/strong/results.csv").open()))
    result["curve"] = [{k: x[k] for k in ["epoch","metrics/mAP50(B)","train/box_loss","val/box_loss"]}
                       for x in log if x["epoch"] in ["1","12","20","23","24"]]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


def saved_result(size):
    """只读取既有记录。不加载 PyTorch，也不假定当前目录仍保留全部训练检查点。"""
    path = OUT / f"s{size}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_bytes())
    if record["config"]["imgsz"] != size:
        raise ValueError(f"{path.name} 与记录中的训练尺寸不符，请核对实验目录")
    return (f"训练 {size} · {record['config']['epochs']} 轮 · "
            f"416 输入 mAP50 {record['416']['map50']:.2%} · "
            f"512 输入 mAP50 {record['512']['map50']:.2%}")


def train(size):
    if size not in (416, 512):
        raise ValueError("仅支持 416 和 512 两组对照")
    previous = saved_result(size)
    if previous:
        print("已归档，跳过训练。", previous)
        return
    root = DATA.parent / f"s{size}"
    if root.exists() or (OUT / f"s{size}.csv").exists():
        raise FileExistsError("存在未完成或未归档的实验，请先核查已有记录")
    if not (OUT / "audit.json").is_file() or not (DATA / "data.yaml").is_file():
        raise FileNotFoundError("请先在独立副本执行 train14.py audit expanded 并核查数据")
    # 仅在用户明确指定尺寸、无历史结果且已有数据审计时才初始化训练依赖。
    import torch
    from ultralytics import YOLO
    from ultralytics.data import utils
    if not torch.cuda.is_available():
        raise RuntimeError("可选续训需要 CUDA。查看历史结果可直接执行 python train14.py")
    utils.check_font = lambda *args, **kwargs: None
    free = torch.cuda.mem_get_info()[0] / 2**30
    # 两组按同一显存预算选批量。重跑时使用新目录，不覆盖结果。
    budget = DATA.parent/"batch.txt"
    if not budget.exists():
        budget.write_text(str(8 if free >= 3.6 else 4))
    config = dict(epochs=6, patience=6, imgsz=size, batch=int(budget.read_text()), workers=0,
                  seed=2027, device=0, optimizer="AdamW", lr0=.00015, warmup_epochs=1.,
                  cos_lr=True, weight_decay=.0005, mosaic=.3, close_mosaic=6, scale=.25,
                  translate=.08, amp=True, cache="ram", plots=False, verbose=False)
    initial = BASE/"models/rail_s.pt"
    YOLO(str(initial)).train(data=str(DATA/"data.yaml"), project=str(root.parent),
                             name=root.name, **config)
    best = root/"weights/best.pt"
    # 每个检查点同时按 416 与 512 验证，分离训练尺寸与推理尺寸的影响。
    record = dict(config=config, free_gib=free, initial=hashlib.sha256(initial.read_bytes()).hexdigest(),
                  gpu=torch.cuda.get_device_name(0), best=hashlib.sha256(best.read_bytes()).hexdigest())
    for res in (416,512):
        m = YOLO(str(best)).val(data=str(DATA/"data.yaml"), imgsz=res, batch=8, device=0,
             workers=0, conf=.001, iou=.7, half=False, plots=False, verbose=False,
             project=str(root), name=f"val{res}")
        record[str(res)] = dict(map50=float(m.box.map50), map=float(m.box.map))
    shutil.copyfile(root/"results.csv",OUT/f"s{size}.csv")
    (OUT/f"s{size}.json").write_text(json.dumps(record,indent=2))
    print(record)


def main(args=None):
    parser = argparse.ArgumentParser(description="默认查看已有实验。仅指定尺寸时才尝试续训。")
    parser.add_argument("action", nargs="?", choices=["summary", "audit", "416", "512"],
                        default="summary")
    parser.add_argument("dataset", nargs="?", type=Path, help="仅 audit 使用")
    opts = parser.parse_args(args)
    if (opts.action == "audit") != (opts.dataset is not None):
        parser.error("仅 audit 模式需要指定数据目录")
    if opts.action == "summary":
        print("只读模式 · 本次未训练模型")
        for size in (416, 512):
            print(saved_result(size) or f"{size} 暂无归档结果")
    elif opts.action == "audit":
        audit(opts.dataset)
    else:
        train(int(opts.action))


if __name__ == "__main__":
    main()
