"""将一条已确认记录导出为单文件 HTML，交给本地浏览器按 A4 打印。"""

import base64
from html import escape
from pathlib import Path

import cv2
from quality import corners, audit_pairs, yolo


def graphic(img, boxes, names, color):
    h, w = img.shape[:2]
    enc = base64.b64encode(cv2.imencode(".png", img)[1]).decode("ascii")
    layers = [
        f'<svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" href="data:image/png;base64,{enc}"/>'
    ]
    em = max(w, h) * 0.035
    for i, b in enumerate(boxes, 1):
        x, y, r, t = corners(b)
        x, y, r, t = x * w, y * h, r * w, t * h
        tx, ty = min(w - 3.3 * em, x), max(0, y - 1.6 * em)
        layers.append(
            f'<rect x="{x}" y="{y}" width="{r-x}" height="{t-y}" stroke="white" stroke-width="{em*.3}" fill="none"/>'
        )
        layers.append(
            f'<rect x="{x}" y="{y}" width="{r-x}" height="{t-y}" stroke="{color}" stroke-width="{em*.16}" fill="none"/>'
        )
        layers.append(
            f'<rect x="{tx}" y="{ty}" width="{2.6*em}" height="{1.45*em}" fill="{color}"/>'
        )
        layers.append(
            f'<text x="{tx+.3*em}" y="{ty+em*1.09}" font-size="{em}" font-weight="700" fill="white">#{i}</text>'
        )
    return "".join(layers) + "</svg>"


def printable(row, names, image):
    if row["state"] != "已确认" or not row["run"] or row["run"].get("failed"):
        raise ValueError("请先运行推理并确认工作标注")
    pred, boxes = row["pred"], row["boxes"]
    run = row["run"]
    matches = {i: (j, v) for i, j, v in audit_pairs(pred, boxes, 0.5)}
    paired = {j for j, v in matches.values()}
    lines = []
    for i, b in enumerate(pred):
        before = f"#{i+1}　{escape(names[b[0]])}　{b[5]:.3f}"
        if i not in matches:
            lines.append((before, "—", "—", "预测未匹配"))
        else:
            j, v = matches[i]
            after = boxes[j]
            change = "类别不同" if after[0] != b[0] else "坐标调整" if v < 0.99999 else "一致"
            lines.append((before, f"#{j+1}　{escape(names[after[0]])}", f"{v:.3f}", change))
    for j, b in enumerate(boxes):
        if j not in paired:
            lines.append(("—", f"#{j+1}　{escape(names[b[0]])}", "—", "人工框未匹配"))
    details = "".join(
        "<tr>" + "".join(f"<td>{t}</td>" for t in values) + "</tr>" for values in lines[:6]
    )
    if len(lines) > 6:
        details += (
            f'<tr><td colspan="4">仅列出前 6 条，共 {len(lines)} 条。完整数据见导出包。</td></tr>'
        )
    if not details:
        details = '<tr><td colspan="4">模型无候选，人工确认为无目标。</td></tr>'
    txt = yolo(boxes[:5]) if boxes else "已确认无目标，导出的 TXT 为空。"
    if len(boxes) > 5:
        txt += "仅展示前 5 行，完整标注见导出包。"
    footer = "已通过基础导出检查" if not row["blocked"] else "存在阻断问题，请重新检查"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>RailVision 复核单 {row['id']}</title>
<style>
@page{{size:A4;margin:14mm}}*{{box-sizing:border-box}}body{{font:10.5pt/1.55 "Microsoft YaHei",sans-serif;color:#102d44;max-width:180mm;margin:0 auto}}
header,footer{{display:flex;justify-content:space-between;border-bottom:1pt solid #91a7b6;padding:2mm 0}}
header b,strong{{color:#006f70}}h1{{font-size:23pt;margin:6mm 0 1mm}}p{{margin:1mm 0;color:#385568}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:5mm;margin-top:5mm}}svg{{width:100%;height:80mm;display:block;background:#f1f5f6}}
h3{{font-size:12pt;margin:4mm 0 2mm}}table{{width:100%;border-collapse:collapse;text-align:left}}
td,th{{border-bottom:1px solid #cad6dc;padding:1.7mm 1mm;max-width:70mm;overflow-wrap:anywhere;font-size:10pt}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:9pt;border-left:3px solid #138889;padding:1mm 3mm;line-height:1.5}}
footer{{border-top:1px solid #91a7b6;border-bottom:none;margin-top:6mm;font-size:9pt;color:#435e73}}
@media screen{{body{{padding:10mm 0}}}}@media print{{button{{display:none}}}}
</style>
<header><b>RailVision　/　钢轨视觉数据质检</b><span>审核记录　#{row['id']:06}　·　版本 {row['rev']}</span></header>
<h1>目标检测与人工复核单</h1>
<p>{escape(Path(row['source']).name[:56])}　·　{image.shape[1]} × {image.shape[0]} px　·　已确认</p>
<p>{'历史预测回放　 /　' if run.get('replay') else ''}{escape(run['model'])}　 /　输入 {run['size']} px　 /　分数阈值 {run['conf']:.2f}　 /　NMS IoU {run['iou']:.2f}</p>
<div class="grid"><div><b>模型候选　{len(pred)} 个</b>{graphic(image,pred,names,'#ac4713')}</div>
<div><strong>人工确认　{len(boxes)} 个</strong>{graphic(image,boxes,names,'#007771')}</div></div>
<h3>逐框核对</h3><table><tr><th>预测类别与分数</th><th>确认类别</th><th>IoU</th><th>对照结果</th></tr>{details}</table>
<p>同图按 IoU ≥ 0.50 一对一匹配。未匹配只表示两版有分歧，仍需人工判断。</p>
<h3>YOLO 标签　 /　类别编号、中心坐标、宽、高</h3><pre>{escape(txt)}</pre>
<footer><span>{footer}</span><span>图像 SHA-256　{row['info']['sha'][:20]}…</span></footer>
<button onclick="window.print()">打印或另存 PDF</button></html>""".encode(
        "utf-8"
    )
