"""与 Ultralytics 标准 AP 分开计算的固定工作点分析。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quality import pair
from store import decode


def metrics(report, conf, match_iou=0.5):
    n = len(report["names"])
    # 行为真值，列为预测；最后一行是多报，最后一列是漏检。
    cm = np.zeros((n + 1, n + 1), dtype=int)
    cases = []
    for item in report["cases"]:
        ps = [b for b in item["pred"] if b[5] >= conf]
        gt = item["gt"]
        matched_p, matched_g = set(), set()
        # 同类优先做一对一配对，剩余异类匹配用来显示混淆
        for same in (True, False):
            pids = [i for i in range(len(ps)) if i not in matched_p]
            gids = [i for i in range(len(gt)) if i not in matched_g]
            for a, b, _ in pair([ps[i] for i in pids], [gt[j] for j in gids], match_iou, same):
                i, j = pids[a], gids[b]
                cm[gt[j][0], ps[i][0]] += 1
                matched_p.add(i)
                matched_g.add(j)
        fp, fn = len(ps) - len(matched_p), len(gt) - len(matched_g)
        for i, p in enumerate(ps):
            if i not in matched_p:
                cm[n, p[0]] += 1
        for j, g in enumerate(gt):
            if j not in matched_g:
                cm[g[0], n] += 1
        correct = sum(1 for _ in pair(ps, gt, match_iou, True))
        wrong = len(matched_p) - correct
        cases.append(dict(item, pred=ps, fp=fp + wrong, fn=fn + wrong, wrong=wrong))
    tp = int(cm.trace())
    fp = int(cm[:, :n].sum()) - tp
    fn = int(cm[:n].sum()) - tp
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return (
        dict(Precision=p, Recall=r, F1=2 * p * r / max(1e-12, p + r), TP=tp, FP=fp, FN=fn),
        cm,
        cases,
    )


def panel(show, draw):
    folder = Path("experiment")
    if not (folder / "report.json").exists():
        st.info("尚无实验记录，请完成 train.py 和 evaluate.py。")
        return
    image_dir = folder / "val"
    reports = {
        "双模型复核": "strong/both.json",
        "YOLOv8s": "strong/report.json",
        "继续微调": "refined/report.json",
        "首轮训练": "report.json",
    }
    stage = st.radio(
        "对比同一批验证图",
        [s for s, p in reports.items() if (folder / p).is_file()],
        horizontal=True,
    )
    source = folder / reports[stage]
    folder = source.parent
    rep = json.loads(source.read_text(encoding="utf-8"))
    combo = stage == "双模型复核"
    df = pd.read_csv(folder / "results.csv")
    names = rep["names"]
    if combo:
        st.caption(
            "双模型与水平镜像，共四次预测。融合分数随类别一致性变化。下方为固定 96 张验证图的离线结果。"
        )
    else:
        st.caption(
            f'{stage} · RSD 验证子集 {len(rep["cases"])} 张　/　本阶段 {len(df)} 轮　/　权重 SHA-256 {rep["sha256"][:16]}…'
        )
    conf = st.slider(
        "分析融合阈值" if combo else "分析置信度阈值", 0.01, 0.95, 0.30 if combo else 0.25, 0.01
    )
    stats, cm, items = metrics(rep, conf)
    extra = (
        [("误报 FP", stats["FP"]), ("漏检 FN", stats["FN"])]
        if combo
        else [("mAP@0.5", rep["map50"]), ("mAP@0.5:0.95", rep["map"])]
    )
    for col, (label, val) in zip(st.columns(5), list(stats.items())[:3] + extra):
        col.metric(label, val if isinstance(val, int) else f"{val:.2%}")
    st.caption(
        f'TP {stats["TP"]}　 FP {stats["FP"]}　 FN {stats["FN"]}　·　前三项为 IoU ≥ 0.5 的微平均，NMS IoU 0.5。'
        + ("融合方案仅统计固定工作点。" if combo else "两项 mAP 由 Ultralytics 单独验证。")
    )
    t1, t2, t3 = st.tabs(["阈值与混淆矩阵", "训练过程", "误检与漏检"])
    with t1:
        a, b = st.columns(2)
        with a:
            axes = names + ["背景"]
            fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=axes,
                    y=axes,
                    colorscale=["#172944", "#1b728a", "#3ce1cc"],
                    texttemplate="%{z}",
                    showscale=False,
                )
            )
            fig.update_layout(
                xaxis_title="预测类别",
                yaxis_title="真实类别",
                yaxis_autorange="reversed",
                margin=dict(t=10, b=60, l=100, r=12),
                height=345,
            )
            st.plotly_chart(fig, use_container_width=True)
        with b:
            chart = pd.DataFrame(
                [{"阈值": c, **metrics(rep, c)[0]} for c in [i / 100 for i in range(5, 100, 5)]]
            )
            st.line_chart(chart, x="阈值", y=["Precision", "Recall", "F1"], height=345)
        if combo:
            st.dataframe(
                pd.DataFrame(
                    {"类别": names, "正确匹配": cm.diagonal()[:-1], "参考总数": cm.sum(axis=1)[:-1]}
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "补充检查 · 排除相似图后仅 10 张留出图，固定 0.30 时命中 6 个、误报 7 个。不能据此推断线路表现。"
            )
        else:
            st.dataframe(
                pd.DataFrame({"类别": names, "AP@0.5:0.95": rep["per_class"]}),
                hide_index=True,
                width="stretch",
            )
    with t2:
        if combo:
            st.caption("融合不额外训练。这里显示 YOLOv8s 训练记录，另一分支见「继续微调」。")
        a, b = st.columns(2)
        for col, part in [(a, "train"), (b, "val")]:
            col.subheader("训练损失" if part == "train" else "验证损失")
            col.line_chart(df, x="epoch", y=[f"{part}/{x}_loss" for x in ["box", "cls", "dfl"]])
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("下载逐轮记录", (folder / "results.csv").read_bytes(), "results.csv")
    with t3:
        kind = st.radio("案例", ["误检", "漏检", "类别混淆", "全部"], horizontal=True)
        key = {"误检": "fp", "漏检": "fn", "类别混淆": "wrong"}.get(kind)
        pool = [x for x in items if not key or x[key]]
        if not pool:
            st.info("当前阈值下无此类案例")
        else:
            case = st.selectbox(
                "选择验证图",
                pool,
                format_func=lambda x: f'{x["name"]} · FP {x["fp"]} / FN {x["fn"]}',
            )
            img = decode((image_dir / case["name"]).read_bytes())
            a, b = st.columns(2)
            with a:
                show(draw(img, case["gt"], names), "数据集参考标签")
            with b:
                show(draw(img, case["pred"], names), "微调模型预测")
