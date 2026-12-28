"""仅在零预测待复核时重看低分组。与正式预测、人工确认相互独立。"""
import json
from pathlib import Path

from consensus import explain
from detector import BASE
from quality import pair
from replay import METHOD
from triage import mandatory
from preannotation import FLOOR, DIGESTS


def suggestions(row, nc, floor=FLOOR):
    run = row["run"]
    views = run.get("views", [])
    if not mandatory(row) or run.get("conf", 0) <= floor:
        return []
    if run.get("sha256") in DIGESTS:
        return [p for p in run.get("weak_candidates", []) if floor <= p[5] < run["conf"]]
    if len(views) != 4:
        return []
    # 只使用视图，不读取人工框、样例参考或其它图片的标签。
    return [t["box"] for t in explain(views, nc) if floor <= t["box"][5] < run["conf"]]


def describe_origins(row, nc, origins, count):
    """浏览器只报告被选中的提示编号。由服务端从同一版本重建原始坐标与分数。"""
    if origins is None:
        return []
    if not isinstance(origins, list) or len(origins) != count:
        raise ValueError("补框提示记录与草稿不一致")
    hints = suggestions(row, nc)
    result, used = [], set()
    for i, k in enumerate(origins):
        if k is None:
            continue
        if type(k) is not int or not 0 <= k < len(hints) or k in used:
            raise ValueError("补框提示编号无效或重复")
        result.append(dict(work_index=i, hint_index=k, before_edit=hints[k]))
        used.add(k)
    return result


def replay_review(path=BASE / "experiment/v14/predictions.json"):
    """离线回看固定的 0.30 零预测子集。GT 只在提示生成后用于计数。"""
    data = json.loads(Path(path).read_bytes())[METHOD]
    empty = [c for c in data["cases"] if not any(b[5] >= .30 for b in c["pred"])]
    report = dict(method=METHOD, images=len(data["cases"]), threshold=.30, match=.50,
                  zero=len(empty), references=sum(len(c["gt"]) for c in empty), floors=[])
    for floor in (.25, .22, .20, .15, .10):
        table = []
        for case in empty:
            row = dict(run=dict(views=case["views"], conf=.30), pred=[], state="已预标注")
            hints = suggestions(row, len(data["names"]), floor)
            matches = list(pair(hints, case["gt"], .50, same=True))
            table.append(dict(name=case["name"], candidates=len(hints), matched=len(matches),
                              best_iou=max((v for _, _, v in matches), default=None)))
        count = sum(t["candidates"] for t in table)
        hit = sum(t["matched"] for t in table)
        report["floors"].append(dict(floor=floor, with_hints=sum(bool(t["candidates"]) for t in table),
                                     candidates=count, matched=hit, unmatched=count-hit,
                                     missed=report["references"]-hit, cases=table))
    return report


if __name__ == "__main__":
    print(json.dumps(replay_review(), ensure_ascii=False, indent=2))
