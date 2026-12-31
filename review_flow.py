"""审核工作台的导航与保存规则。浏览器只发出动作，不指定下一张图片的 ID。"""

import math


def neighbors(items, pos, skip_confirmed):
    def seek(indices):
        for i in indices:
            r = items[i]
            if not skip_confirmed or r["state"] != "已确认":
                return r["id"]
        return None

    return seek(range(pos - 1, -1, -1)), seek(range(pos + 1, len(items)))


def apply_action(lib, context, event):
    """重新读取数据库版本，再由 Library.update 在同一个事务内写入样本和历史。"""
    sample_id, rev = context["id"], context["rev"]
    if (event.get("id"), event.get("rev")) != (sample_id, rev):
        raise ValueError("图片已切换，本次操作未写入")
    action = event.get("action")
    if action in ("prev", "next"):
        return context[action] or sample_id, ""
    if action not in ("save", "confirm"):
        raise ValueError("无法识别的审核操作")
    boxes = event.get("boxes")
    if not isinstance(boxes, list) or any(
        not isinstance(b, list) or len(b) != 5
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in b)
        for b in boxes
    ):
        raise ValueError("请检查框的坐标和类别")
    if action == "confirm" and not boxes and event.get("negative") is not True:
        raise ValueError("无标注框时，请先勾选“确认为无目标”")
    r = lib.sample(context["sid"], sample_id)
    if r["rev"] != rev:
        raise ValueError("另一个窗口已保存这张图。本次未覆盖，请核对最新版本")
    dest = context["next"] if context["advance"] else None
    # 已确认且未编辑时只切图，避免重复写入历史。
    from annotations import attributes
    if event.get("shapes",attributes(r)) == attributes(r) and action == "confirm" and r["state"] == "已确认" and boxes == r["boxes"]:
        return dest or sample_id, f"#{sample_id} 已确认，无修改"
    lib.update(r, boxes, confirm=action == "confirm", origins=event.get("origins"), shapes=event.get("shapes"))
    note = "已确认" if action == "confirm" else "已保存待复核"
    return dest or sample_id, f"#{sample_id} {note}"
