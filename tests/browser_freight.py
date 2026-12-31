"""隔离图库，使用现有图片作为画布测试载体，不评测任何货运能力。"""
from pathlib import Path
import json
import sqlite3
from contextlib import closing
import browser_smoke as runner


def verify(page,url,output,root):
    page.set_viewport_size(dict(width=1366,height=768))
    page.set_default_timeout(25000)
    page.goto(url)
    side = page.locator("[data-testid=stSidebar]")
    def click(label,area=page):
        area.get_by_role("button",name=label).first.click()
    click("系统设置",side)
    page.get_by_text("钢轨表面缺陷",exact=True).first.click()
    page.get_by_role("option",name="铁路货运").click()
    page.get_by_text("尚未训练 · 可按具体任务",exact=False).wait_for()
    title = page.get_by_role("textbox",name="数据集名称")
    title.fill("货运画布测试")
    title.press("Tab")
    page.wait_for_timeout(750)
    click("创建并切换")
    page.get_by_text("视频抽帧与多格式导入").first.wait_for()
    click("批量检测",side)
    page.get_by_text("自定义任务",exact=False).first.wait_for()
    click("进入手动标注")
    page.get_by_role("button",name="开始手动标注 · 0 张").wait_for()
    name = page.get_by_role("textbox",name="项目名",exact=True)
    name.fill("几何复核")
    name.press("Tab")
    page.wait_for_timeout(750)
    paths = sorted((Path(__file__).resolve().parents[1]/"sample/images").glob("*.jpg"))
    page.locator('input[type=file]').first.set_input_files([str(p) for p in paths[:3]])
    click("开始手动标注 · 3 张")
    ed = page.frame_locator("iframe[title*=rail_editor]")
    def ready(i):
        ed.locator(f'body[data-ready="{i}"]').wait_for()
        page.wait_for_timeout(500)
    for i,kind in enumerate(["polygon","pose","classify"],21):
        ready(i)
        ed.locator("#"+kind).click()
        if i!=23:
            rect = ed.locator("#board").bounding_box()
            for dx,dy in [(-65,-56),(55,-47),(17,35)]:
                page.mouse.click(rect["x"]+rect["width"]/2+dx,rect["y"]+rect["height"]/2+dy)
            ed.locator("#done").click()
        if i==21:
            ed.locator("#more").click()
            ed.locator("#track").fill("7")
            ed.locator("#track").press("Tab")
            ed.locator("#occluded").click()
            ed.locator("#copy").click()
            ed.locator("#undo").click()
            page.screenshot(path=output/"polygon.png")
        ed.locator("#confirm").click()
    page.wait_for_timeout(1400)
    with closing(sqlite3.connect(root/"library/rail.db")) as c:
        values = [(json.loads(v)["shapes"][0],s) for v,s in c.execute("select info,state from samples where sid=2 order by id")]
    assert len(values)==3 and all(s=="已确认" for m,s in values),values
    assert values[0][0]["track"]==7 and values[0][0]["occluded"]
    assert all(k in m for (m,s),k in zip(values,["polygon","pose","classify"]))
    page.reload()
    click("标注审核",side)
    click("几何复核")
    ready(23)
    print("Freight template, polygon, pose, classification, attributes, undo, reload OK")


if __name__=="__main__":
    runner.main(check=verify)
