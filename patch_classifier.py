"""试验性质的局部分类器。训练用训练集参考框，运行时必须用检测器的候选框。"""

from pathlib import Path
import random
import json
import hashlib

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

from quality import parse
from store import decode


def patch(img, b, aug=False):
    h, w = img.shape[:2]
    _, x, y, bw, bh = b[:5]
    d = max(4, bw * w, bh * h)
    x, y = x * w, y * h
    if aug:
        x += random.uniform(-0.10, 0.10) * d
        y += random.uniform(-0.10, 0.10) * d
    side = round(d * (random.uniform(1.3, 1.9) if aug else 1.6))
    chip = cv2.getRectSubPix(img, (side, side), (float(x), float(y)))
    chip = cv2.resize(chip, (128, 128))
    if aug:
        if random.random() < 0.5:
            chip = cv2.flip(chip, 1)
        chip = cv2.convertScaleAbs(
            chip, alpha=random.uniform(0.85, 1.15), beta=random.uniform(-12, 12)
        )
    return cv2.cvtColor(chip, cv2.COLOR_BGR2RGB)


def tensor(crops, device):
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(device).float() / 255
    return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]


def network(device, initial=None):
    net = resnet18(weights=None)
    if initial:
        path = Path(initial)
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == "f37072fd47e89c5e827621c5baFFA7500819f7896bbacec160b1a16c560e07ec".lower()
        )
        net.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    net.fc = torch.nn.Linear(512, 3)
    return net.to(device)


def samples(split):
    out = []
    for file in sorted(Path("expanded/images", split).glob("*.jpg")):
        txt = (Path("expanded/labels", split) / file.with_suffix(".txt").name).read_text()
        b, errors = parse(txt, 3)
        assert len(b) == 1 and not errors
        out.append((decode(file.read_bytes()), b[0]))
    return out


def train(initial):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cv2.setNumThreads(1)
    random.seed(2027)
    torch.manual_seed(2027)
    net = network(device, initial)
    trainset, val = samples("train"), samples("val")
    optimizer = torch.optim.AdamW(
        [
            dict(
                params=[v for k, v in net.named_parameters() if not k.startswith("fc.")], lr=0.00012
            ),
            dict(params=net.fc.parameters(), lr=0.0012),
        ],
        weight_decay=0.001,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    records = []
    best = -1
    for epoch in range(10):
        random.shuffle(trainset)
        net.train()
        total = 0
        for start in range(0, len(trainset), 48):
            part = trainset[start : start + 48]
            x = tensor([patch(img, b, True) for img, b in part], device)
            y = torch.tensor([b[0] for img, b in part], device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(part)
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            logits = net(tensor([patch(img, b) for img, b in val], device))
            y = torch.tensor([b[0] for img, b in val], device=device)
            acc = (logits.argmax(1) == y).float().mean().item()
            records.append(dict(epoch=epoch + 1, loss=total / len(trainset), crop_acc=acc))
            print(records[-1], flush=True)
            if acc > best:
                best = acc
                torch.save(net.state_dict(), "runs/patch.pth")
    Path("experiment/strong/crop_history.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    import sys

    train(sys.argv[1])
