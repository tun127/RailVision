"""使用本机已经生成的设备包运行界面回流测试，运行时明确指定隔离输出目录。"""
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import browser_smoke as runner


def verify(page,url,output,root):
    page.set_default_timeout(35000)
    page.goto(url)
    def click(label):
        page.get_by_role("button",name=label).first.click()
    click("视频与设备")
    page.get_by_text("验证帧数上限").first.wait_for()
    sample = page.get_by_text("使用钢轨样例回放",exact=False)
    if sample.count():
        sample.first.click()
    box = page.get_by_role("textbox",name="视频文件路径或摄像头编号")
    box.fill(os.environ["RV_TEST_VIDEO"])
    box.press("Tab")
    page.wait_for_timeout(650)
    click("开始本机验证")
    label = page.get_by_text("事件回流",exact=False).first
    label.wait_for()
    label.click()
    click("导入告警原图及预测")
    page.get_by_text("已加入标注审核项目").wait_for()
    with closing(sqlite3.connect(root/"library/rail.db")) as db:
        count, = db.execute("select count(*) from samples where id>20 and state='已预标注' and human=0").fetchone()
        assert count and db.execute("select count(*) from projects").fetchone()[0]==1
    print("Video playback and alert review OK",count,flush=True)


if __name__=="__main__":
    if not os.environ.get("RV_TEST_VIDEO") or not os.environ.get("RV_TEST_DEVICE"):
        raise SystemExit("需设置 RV_TEST_VIDEO 和 RV_TEST_DEVICE（含设备包的父目录）")
    runner.main(check=verify)
