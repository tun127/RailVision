"""验证设置、质量回查、二次复核、多格式下载、版本快照、评估和困难样本。"""
from pathlib import Path
import json
import zipfile
import sqlite3
from contextlib import closing
import browser_smoke as runner


def verify(page,url,output,root):
    page.set_default_timeout(30000)
    page.goto(url)
    side=page.locator("[data-testid=stSidebar]")
    def click(label,scope=page):
        scope.get_by_role("button",name=label).first.click()
        page.wait_for_timeout(600)
    def see(label):
        page.get_by_text(label,exact=False).first.wait_for()
        assert not page.locator("[data-testid=stException]").count()
    def text(label):
        page.get_by_text(label,exact=True).first.click()
        page.wait_for_timeout(650)
    def fill(label,value):
        t=page.get_by_role("textbox",name=label,exact=True)
        t.fill(str(value))
        t.press("Tab")
        page.wait_for_timeout(650)
    def checkdownload(label):
        with page.expect_download() as pending:
            click(label)
        return pending.value.path()
    click("模型评估",side)
    see("对比同一批验证图")
    text("YOLOv8s")
    see("分析置信度阈值")
    page.get_by_role("slider").first.press("ArrowRight")
    page.get_by_role("tab",name="训练过程").click()
    page.get_by_role("tab",name="误检与漏检").click()
    text("漏检")
    click("误差分析")
    see("固定验证集")
    text("FP")
    click("模型对比")
    text("各自验证 F1 最优")
    see("部署延迟")
    print("Historical evaluation, sensitivity, errors and deployment charts OK",flush=True)
    click("系统设置",side)
    see("创建并切换")
    fill("数据集名称","质检练习")
    click("创建并切换")
    see("图库与导出")
    click("系统设置",side)
    text("当前数据集 · 标注规范与告警类别")
    fill("标注规范","标记可见区域")
    fill("逐类置信度 JSON",'{"squat":0.4}')
    click("保存业务规则")
    see("规则已保存")
    click("应用并重算")
    see("规则已应用")
    click("数据管理",side)
    see("导入当前数据集")
    folder=root/"photos"
    folder.mkdir()
    source=Path(__file__).resolve().parents[1]/"sample/images/val_0001.jpg"
    # 解码后加白边，隔离测试图库用于核对导入/导出和分组，不参加训练。
    import subprocess,os
    subprocess.run([os.environ.get("RV_TEST_PY",os.sys.executable),"-c",
        "import cv2,sys; from pathlib import Path; import numpy as np; im=cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),1); cv2.imencode('.png',cv2.copyMakeBorder(im,10,10,10,10,0,value=(255,255,255)))[1].tofile(sys.argv[2])",
        str(source),str(folder/"frame.png")],check=True)
    (folder/"frame.txt").write_text("0 0.5 0.5 0.25 0.25\n7 0.9 0.5 0.1 0.1",encoding="utf8")
    fill("本机路径",folder)
    click("导入当前数据集")
    see("已导入 1 张")
    click("数据质检")
    see("类别异常")
    assert "类别异常" in checkdownload("导出筛选结果 CSV").read_text(encoding="utf-8-sig")
    click("进入标注审核")
    ed=page.frame_locator("iframe[title*=rail_editor]")
    ed.locator('body[data-ready="21"]').wait_for()
    see("标记可见区域")
    ed.locator("#confirm").click()
    see("二次复核")
    text("二次复核")
    fill("复核人","测试")
    click("复核通过")
    page.wait_for_timeout(950)
    click("数据管理",side)
    see("导出已确认 YOLO · 1 张")
    text("多格式导出与数据版本")
    fill("版本名称","复核完成")
    click("冻结当前确认结果并划分")
    see("已冻结 1 张")
    click("生成交换包 · 1 张")
    with zipfile.ZipFile(checkdownload("下载交换包")) as z:
        data=json.loads(z.read("manifest.json"))[0]
        assert data["info"]["second_review"]["reviewer"]=="测试"
        assert len(data["boxes"])==1
    print("Dataset settings, file import, CSV, review, second pass, snapshot and ZIP OK",flush=True)
    text("分布与批量修正")
    widget=page.locator('[data-testid="stSelectbox"]').filter(has_text="替换为")
    widget.locator('[data-baseweb="select"]').click()
    page.get_by_role("option",name="squat").click()
    click("修改 1 张并退回待复核")
    with closing(sqlite3.connect(root/"library/rail.db")) as c:
        state,info,boxes=c.execute("select state,info,boxes from samples where id=21").fetchone()
        assert state=="待复核" and "second_review" not in json.loads(info) and json.loads(boxes)[0][0]==2
        assert json.loads(c.execute("select manifest from versions").fetchone()[0])[0]["boxes"][0][0]==0
    click("困难样本")
    see("困难类型")
    with zipfile.ZipFile(checkdownload("导出困难样本及标签 ZIP")) as z:
        assert json.loads(z.read("review.json"))["review_only"]
    click("按当前排序批量复核")
    ed.locator('body[data-ready="21"]').wait_for()
    print("Bulk edit, immutable snapshot, hard sample export & review OK",flush=True)


if __name__=="__main__":
    runner.main(check=verify)
