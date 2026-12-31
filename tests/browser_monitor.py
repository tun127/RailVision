"""文件回放、停止、重开、录像、告警回流和改名去重。使用独立测试图库。"""
import os
import re
import json
import sqlite3
from contextlib import closing
import browser_smoke as runner


def verify(page,url,output,root):
    page.set_viewport_size(dict(width=1366,height=768))
    page.set_default_timeout(35000)
    def click(label):
        page.get_by_role("button",name=label).first.click()

    def wait(label):
        page.get_by_text(label,exact=False).first.wait_for()
        assert not page.locator("[data-testid=stException]").count()

    def source(path):
        t=page.get_by_role("textbox",name="视频文件路径或摄像头编号")
        t.fill(path)
        t.press("Tab")
        page.wait_for_timeout(750)

    page.goto(url)
    click("视频与设备")
    wait("验证帧数上限")
    sample=page.get_by_text("使用钢轨样例回放",exact=False)
    if sample.count():
        sample.first.click()
    source(str(root/"missing.mp4"))
    click("开始本机验证")
    wait("找不到本机视频")
    source(os.environ["RV_TEST_VIDEO"])
    page.get_by_text("保存带框视频",exact=True).first.click()
    page.wait_for_timeout(550)
    click("开始本机验证")
    page.get_by_text(re.compile(r"已处理 [1-9]\d* 帧.*FPS")).first.wait_for()
    preview=page.get_by_alt_text("实时检测预览")
    preview.wait_for()
    assert preview.evaluate("im => im.naturalWidth>0 && im.naturalHeight>0")
    page.screenshot(path=output/"live.png")
    click("停止监控")
    wait("已停止 · 已处理")
    directory=root/"library/events"
    one,=list(directory.iterdir())
    stats=json.loads((one/"metrics.json").read_bytes())
    assert 0<stats["frames"]<80 and (one/"result.mp4").stat().st_size>1000,stats
    print("Bad path, stop, partial recording",stats["frames"],flush=True)
    page.get_by_text("按原速度回放文件",exact=True).first.click()
    page.wait_for_timeout(550)
    click("开始本机验证")
    wait("检测完成 · 已处理 80 帧")
    second,=[p for p in directory.iterdir() if p!=one]
    assert json.loads((second/"metrics.json").read_bytes())["frames"]==80
    assert (second/"result.mp4").stat().st_size>1000
    page.get_by_text("事件回流",exact=False).first.click()
    wait("导入告警原图及预测")
    page.screenshot(path=output/"events.png")
    click("导入告警原图及预测")
    wait("已加入标注审核项目")
    db=root/"library/rail.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("select count(*) from event_imports").fetchone()[0]==1
        conn.execute("update projects set name='新项目名'")
        conn.commit()
    page.reload()
    click("视频与设备")
    page.get_by_text("事件回流",exact=False).first.click()
    click("打开本批标注审核")
    page.frame_locator('iframe[title*=rail_editor]').locator('body[data-ready="21"]').wait_for()
    wait("新项目名")
    with closing(sqlite3.connect(db)) as c:
        assert c.execute("select count(*) from projects").fetchone()[0]==1
    print("Restart, playback, event import, renamed project and direct review OK",flush=True)


if __name__=="__main__":
    runner.main(check=verify)
