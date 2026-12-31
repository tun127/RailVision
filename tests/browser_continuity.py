"""真实浏览器回归。覆盖视频抽帧、轨迹插值和跨页面绘图恢复。"""
import os
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import browser_smoke as runner


def verify(page,url,output,root):
    page.set_default_timeout(18000)
    page.set_viewport_size({"width":1366,"height":768})
    page.goto(url)
    side=page.locator("[data-testid=stSidebar]")
    ed=page.frame_locator('iframe[title*=rail_editor]')

    def button(label,area=page):
        return area.get_by_role("button",name=label).first

    def field(label,value,role="textbox"):
        t=page.get_by_role(role,name=label,exact=True)
        t.fill(str(value))
        t.press("Tab")
        page.wait_for_timeout(500)

    def ready(i):
        ed.locator(f'body[data-ready="{i}"]').wait_for()
        page.wait_for_timeout(350)
        assert not page.locator('[data-testid=stException]').count()

    def action(id):
        ed.locator("#"+id).click()

    def point(dx,dy):
        r=ed.locator("#board").bounding_box()
        return r["x"]+r["width"]/2+dx,r["y"]+r["height"]/2+dy

    def data(expr):
        return ed.locator("#board").evaluate("()=>"+expr)

    button("数据管理",side).click()
    page.get_by_text("视频抽帧与多格式导入",exact=True).click()
    field("本机视频路径或数据目录",os.environ["RV_TEST_VIDEO"])
    field("新项目名称","帧间复核")
    field("抽帧间隔（秒）",.4,"spinbutton")
    field("相似帧过滤距离（-1 关闭）",-1,"spinbutton")
    field("最多保留帧数（0 不限）",5,"spinbutton")
    button("导入并检查").click()
    ready(21)
    print("Video frame import OK",flush=True)
    for i in (21,23):
        if i==23:
            action("next")
            ready(23)
        page.mouse.move(*point(-77+8*(i-21),-46))
        page.mouse.down()
        page.mouse.move(*point(6+8*(i-21),32),steps=6)
        page.mouse.up()
        if not ed.locator("#track").is_visible():
            action("more")
        ed.locator("#track").fill("11")
        ed.locator("#track").press("Tab")
        action("confirm")
        ready(i+1)
    action("prev")
    ready(23)
    page.get_by_text("视频轨迹 · 关键帧插值").click()
    field("起始图片编号",21,"spinbutton")
    field("跟踪 ID",11,"spinbutton")
    button("插值至当前图").click()
    page.get_by_text("新增 1 张",exact=False).wait_for()
    action("prev")
    ready(22)
    assert data("boxes[0][5].track")==11
    print("Two keyframes and midpoint OK",flush=True)
    action("next")
    ready(23)
    action("next")
    ready(24)
    action("polygon")
    for a,b in [(-52,-60),(44,-46),(28,33)]:
        page.mouse.click(*point(a,b))
    before=data("JSON.stringify(sketch)")
    page.screenshot(path=output/"drawing.png")
    button("数据管理",side).click()
    page.get_by_text("多格式导出与数据版本").wait_for()
    button("标注审核",side).click()
    button("帧间复核").click()
    ready(24)
    assert before==data("JSON.stringify(sketch)"), "Unfinished polygon lost across pages"
    action("done")
    action("confirm")
    ready(25)
    with closing(sqlite3.connect(root/"library/rail.db")) as db:
        result=db.execute("select info from samples where id=24").fetchone()
        assert len(json.loads(result[0])["shapes"][0]["polygon"])==3
    print("Unfinished polygon recovery and commit OK",flush=True)


if __name__=="__main__":
    runner.main(check=verify)
