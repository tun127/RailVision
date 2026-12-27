"""推理、审核和补标是独立维度。兼容旧库的 run={} 和已有确认记录。"""
from collections import Counter


def phase(row):
    run = row["run"]
    if not run:
        return "尚未推理"
    if run.get("failed"):
        return "推理失败"
    return "成功有框" if row["pred"] else "成功无框"


def mandatory(row):
    return phase(row) == "成功无框" and row["state"] != "已确认"


def review_label(row):
    if row["state"] == "已确认":
        if not row["boxes"]:
            return "人工确认负样本"
        return "人工补充漏检目标" if row.get("added") else "已完成审核"
    return "强制复核" if mandatory(row) else row["state"]


def totals(rows):
    counts = Counter(map(phase, rows))
    valid = counts["成功有框"] + counts["成功无框"]
    return dict(success=valid, zero=counts["成功无框"], failed=counts["推理失败"],
                ratio=counts["成功无框"]/valid if valid else None,
                pending=sum(map(mandatory, rows)),
                negatives=sum(review_label(r)=="人工确认负样本" for r in rows),
                added=sum(r.get("added",0) for r in rows if r["state"]=="已确认"))


def select_cases(rows, k, distance=5):
    """优先补齐零预测/缺失证据，其次按分数排序。去重后不足 K 不回填。"""
    out = []
    for r in sorted(rows, key=lambda x: (not mandatory(x), not x["unknown"], -x["score"], x["id"])):
        if len(out) >= k:
            break
        f = r["info"]
        if distance is not None and f["width"] and any(
            q["info"]["width"] and (f["ph"] ^ q["info"]["ph"]).bit_count() <= distance for q in out
        ):
            continue
        out.append(r)
    return out
