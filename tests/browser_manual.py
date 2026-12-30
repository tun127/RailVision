"""在同一个窗口交替操作手标和两批 AI 项目，核对位置、草稿和实际导出。"""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import zipfile

import browser_smoke as runner


def verify(page, url, output, root):
    page.set_default_timeout(35000)
    page.set_viewport_size({"width": 1366, "height": 768})
    page.goto(url)
    side = page.locator("[data-testid=stSidebar]")
    ed = page.frame_locator("iframe[title*=rail_editor]")
    sample = Path(__file__).resolve().parents[1] / "sample/images"

    def button(text, area=page):
        return area.get_by_role("button", name=text).first

    def enter(i):
        ed.locator(f'body[data-ready="{i}"]').wait_for()
        page.wait_for_timeout(320)
        assert not page.locator("[data-testid=stException]").count()

    def upload(name, indices, manual=False):
        field = page.get_by_role("textbox", name="项目名", exact=True)
        field.fill(name)
        field.press("Tab")
        page.wait_for_timeout(420)
        page.locator('input[type=file]').first.set_input_files(
            [str(sample / f"val_{i:04}.jpg") for i in indices])
        action = "开始手动标注" if manual else "开始检测"
        button(f"{action} · {len(indices)} 张").click()

    def draw():
        rect = ed.locator("#board").bounding_box()
        x, y = rect["x"] + rect["width"]/2, rect["y"] + rect["height"]/2
        page.mouse.move(x-36, y-22)
        page.mouse.down()
        page.mouse.move(x+45, y+31, steps=6)
        page.mouse.up()
        ed.locator("#draft").filter(has_text="草稿已暂存").wait_for()
        return ed.locator("#board").evaluate("()=>JSON.stringify(boxes)")

    button("标注审核", side).click()
    button("开始手动标注 · 0 张").wait_for()
    assert not page.locator("iframe[title*=rail_editor]").count()
    page.screenshot(path=output/"empty.png")
    upload("人工检查甲", [1, 2], manual=True)
    enter(21)
    assert ed.locator("#annotate").is_hidden()
    assert ed.locator("#add").get_attribute("class") == "on"
    draw()
    ed.locator("#confirm").click()
    enter(22)
    draft = draw()
    button("批量检测", side).click()
    button("开始检测 · 10 张").wait_for()
    upload("检测乙", [1, 2])
    enter(23)
    ed.locator("#confirm").click()
    enter(24)
    button("批量检测", side).click()
    button("开始检测 · 10 张").wait_for()
    upload("检测丙", [1])
    enter(25)
    button("返回项目").click()
    button("人工检查甲").wait_for()
    page.wait_for_timeout(500)
    page.screenshot(path=output/"projects.png")
    button("检测乙").click()
    enter(24)
    button("返回项目").click()
    button("人工检查甲").click()
    enter(22)
    assert draft == ed.locator("#board").evaluate("()=>JSON.stringify(boxes)")
    ed.locator("#confirm").click()
    button("查看并导出已确认图片").click()
    with page.expect_download() as download:
        button("导出已确认 YOLO · 2 张").click()
    with zipfile.ZipFile(download.value.path()) as z:
        review = json.loads(z.read("review.json"))
        assert [x["key"] for x in review["samples"]] == ["rv_000021", "rv_000022"]
        assert all(not x["run"] and not x["pred"] for x in review["samples"])
    db = root / "library/rail.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("select name,current_image from projects order by id").fetchall() == [
            ("人工检查甲",22), ("检测乙",24), ("检测丙",25)]
    print("Manual drawing, two AI batches, same files, separate drafts, cursors and export OK", flush=True)
    page.reload()
    button("标注审核", side).click()
    assert all(label not in side.inner_text() for label in ["项目库", "临时", "演示"])
    button("人工检查甲").click()
    enter(22)
    button("返回项目").click()
    page.get_by_text("修改项目名", exact=True).click()
    page.locator('[data-testid=stSelectbox]').filter(has_text="选择项目").locator('[data-baseweb=select]').click()
    page.get_by_role("option", name="人工检查甲").click()
    page.wait_for_timeout(350)
    page.get_by_role("textbox", name="新项目名").fill("新名称")
    button("保存项目名").click()
    button("新名称").wait_for()
    with closing(sqlite3.connect(root / "library/rail.db")) as conn:
        assert conn.execute("select name,current_image from projects where id=1").fetchone() == ("新名称",22)
        assert conn.execute("select state from samples where id=21").fetchone()[0] == "已确认"
    print("Persistent projects, reload and rename OK",flush=True)


if __name__ == "__main__":
    os.environ["RV_DESKTOP"] = "1"
    runner.main(check=verify)
