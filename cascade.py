"""用检测框抽取局部图，推理只读图像与 YOLO 预测，不接触参考标签。"""

from pathlib import Path
import hashlib
import torch
from patch_classifier import network, patch, tensor
from quality import iou


class LocalReview:
    def __init__(self, device, file="models/rail_patch.pth"):
        self.device = device
        self.sha = hashlib.sha256(Path(file).read_bytes()).hexdigest()
        self.net = network(device)
        self.net.load_state_dict(torch.load(file, map_location=device, weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def predict(self, image, pred):
        probs = []
        for i in range(0, len(pred), 32):
            x = tensor([patch(image, b) for b in pred[i : i + 32]], self.device)
            # 原图与水平镜像分类证据求均值
            scores = (self.net(x) + self.net(x.flip(3))) * 0.5
            probs.extend(scores.softmax(1).tolist())
        return probs


def apply_review(pred, probs, threshold=0.60):
    """不同类别的重叠框共用一个位置，保留定位分数高者。YOLO 分数与分类器分数分开留档。"""
    assert len(pred) == len(probs)
    result = []
    trace = []
    for b, p in sorted(zip(pred, probs), key=lambda item: -item[0][5]):
        if any(iou(b, other) >= 0.65 for other in result):
            continue
        cls = p.index(max(p)) if max(p) >= threshold else b[0]
        result.append([cls, *b[1:]])
        trace.append(dict(yolo=b[0], local=p.index(max(p)), prob=max(p)))
    return result, trace
