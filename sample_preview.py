"""钢轨缺陷样例。历史示例只显示，不参与现场推理或评分。"""
import base64
from pathlib import Path

import streamlit as st

# 本机同图复测归档中每张样例的最高分预测，预览前校验图片内容。
EXAMPLES = (
    ('val_0002.jpg', '716e8844208c263c0ffab2132d8402066ba59fb502e9eb2ad8e1cfb9e4a395f1', [0, 0.49843379855155945, 0.6261621713638306, 0.12429971247911453, 0.10131480544805527, 0.6907968521118164]),
    ('val_0006.jpg', '68935e904dc9af51cc2fc4d89ab7e3cf2eca3bcaa59b55c03c19391b98fdd066', [1, 0.3732381761074066, 0.6085911393165588, 0.10928044468164444, 0.13514262437820435, 0.6154370903968811]),
    ('val_0001.jpg', 'c729ddbe5b250d7d8ebd75cae195ffe9d6f0e8a98d9c61925996b733bc9a3b1a', [2, 0.5471442341804504, 0.49390536546707153, 0.05198332294821739, 0.07885903865098953, 0.44380661845207214]),
)


def previews(lib, rows):
    from hashlib import sha256

    lookup = {Path(r["source"]).name: r for r in rows if Path(r["source"]).parent == Path("sample/images")}
    labels = ("剥落", "轮轨烧伤", "压溃")
    cards = []
    for name, digest, (category,x,y,w,h,score) in EXAMPLES:
        row = lookup[name]
        raw = (lib.root / row["asset"]).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("图片与历史记录不一致")
        img = base64.b64encode(raw).decode("ascii")
        # 归一化坐标相对完整原图。缩短窗口时等比展示，防止框错位。
        cards.append(f"""<article>
        <div class="rv-photo"><img src="data:image/jpeg;base64,{img}" alt="{labels[category]}检测示例">
        <span style="left:{(x-w/2)*100}%;top:{(y-h/2)*100}%;width:{w*100}%;height:{h*100}%"></span></div>
        <div class="rv-result"><strong>{labels[category]}</strong><small>{name}</small>
        <b>置信度 {score:.2f}</b></div></article>""")
    st.markdown("""<style>
    .rv-deck{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:10px}
    .rv-deck article{background:#102034;border:1px solid #263951;overflow:hidden;border-radius:12px}
    .rv-photo{position:relative;margin:auto;width:min(100%,40vh);aspect-ratio:1}
    .rv-photo img{display:block;width:100%;height:100%}
    .rv-photo span{position:absolute;border:2px solid #3dffda;box-shadow:0 0 0 1px #062825,0 0 10px #0019}
    .rv-result{display:flex;gap:10px;align-items:center;padding:12px 14px;border-top:1px solid #263951}
    .rv-result b{margin-left:auto;color:#6aead9;font:600 14px 'Microsoft YaHei',sans-serif}
    .rv-result small{font:12px monospace}
    @media(max-height:850px){
      .rv-photo{width:min(100%,32vh)}
      [data-testid="stSidebar"] button{height:32px}
      [data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:0}
      [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.16rem}
      [data-testid="stSidebar"] hr{margin:8px 0}
    }
    @media(max-width:1300px){.rv-result small{display:none}}
    @media(max-width:850px){.rv-deck{grid-template-columns:1fr}}
    </style><div class="rv-deck">"""+"".join(cards).replace("\n","")+"</div>",unsafe_allow_html=True)
