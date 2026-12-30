"""用独立测试库检查单图、批次和统一数据管理入口。"""
import os
from pathlib import Path
from shutil import copyfile
import sqlite3
from contextlib import closing

import browser_smoke as runner


def verify(page, url, output, root):
    page.set_default_timeout(25000)
    page.set_viewport_size({"width": 1366, "height": 768})
    page.goto(url)
    side = page.locator('[data-testid=stSidebar]')
    editor = page.frame_locator('iframe[title*=rail_editor]')

    def button(name, container=page):
        return container.get_by_role("button", name=name).first

    def ready(i):
        editor.locator(f'body[data-ready="{i}"]').wait_for(timeout=55000)
        page.wait_for_timeout(300)
        assert not page.locator('[data-testid=stException]').count()

    def revision(i):
        db = root / "library/rail.db"
        with closing(sqlite3.connect(db)) as conn:
            return conn.execute("SELECT rev FROM samples WHERE id=?", (i,)).fetchone()[0]

    def shot(name):
        page.mouse.move(0, 0)
        page.wait_for_timeout(500)
        page.screenshot(path=output / f"{name}.png")

    sample = Path(__file__).resolve().parents[1] / "sample/images"
    button("开始检测 · 10 张").wait_for()
    assert all(s not in side.inner_text() for s in ["演示首页", "智能检测", "融合溯源", "零预测复核"])
    assert "仅运行推理" not in page.locator("body").inner_text()
    shot("home")
    page.locator('input[type="file"]').first.set_input_files([
        str(sample / "val_0001.jpg"), str(sample / "val_0002.jpg"), str(sample / "val_0003.jpg")])
    button("开始检测 · 3 张").wait_for()
    shot("import")
    button("开始检测 · 3 张").click()
    ready(21)
    assert revision(1) == 0 and revision(21) == revision(22) == revision(23) == 1
    assert button("上一张").is_disabled()
    editor.locator("#compare").click()
    editor.locator("#ghost").check()
    editor.locator("#ghost").uncheck()
    editor.locator("#compare").click()
    assert editor.locator("#overlays").is_hidden()
    editor.locator("#confirm").click()
    ready(22)
    editor.locator("#prev").click()
    ready(21)
    assert "下一张" in editor.locator("#confirm").inner_text()
    editor.locator("#confirm").click()
    ready(22)
    assert revision(21) == 2
    button("数据管理", side).click()
    button("导出已确认 YOLO").wait_for()
    shot("data")
    for name in ["数据质检", "未检出图片", "困难样本", "图库与导出"]:
        button(name).click()
        page.wait_for_timeout(650)
        assert button(name).get_attribute("kind") == "primary", name
        assert not page.locator('[data-testid=stException]').count()
    button("标注审核", side).click()
    button("AI 检测").click()
    ready(22)
    shot("review")
    editor.locator("#confirm").click()
    ready(23)
    assert button("下一张").is_disabled()
    editor.locator("#emptyOK").check()
    editor.locator("#confirm").click()
    button("查看并导出已确认图片").wait_for()
    assert revision(23) == 2 and revision(11) == 0
    button("查看并导出已确认图片").click()
    button("导出已确认 YOLO · 3 张").wait_for()
    assert "AI 检测" in page.locator('[data-testid=stSelectbox]').filter(has_text="项目范围").inner_text()
    print("uploads, recent batch, resume and empty review OK", flush=True)
    button("批量检测", side).click()
    button("开始检测 · 10 张").wait_for()
    folder = root / "folder"
    folder.mkdir()
    copyfile(sample / "val_0001.jpg", folder / "sample.jpg")
    (folder / "broken.jpg").write_bytes(b"broken")
    page.get_by_text("整个文件夹", exact=True).click()
    page.locator("input[webkitdirectory]").set_input_files(str(folder))
    button("开始检测 · 2 张").click()
    ready(25)
    assert revision(24) == 0 and revision(25) == 1 and revision(1) == 0
    button("查看全部图片 · 退出批次").click()
    button("查看全部图片 · 退出批次").wait_for(state="hidden")
    page.wait_for_timeout(350)
    assert button("上一张").is_enabled()
    assert not (root / "demos").exists()
    print("folder import, corrupt image and single result OK", flush=True)


if __name__ == "__main__":
    os.environ["RV_DESKTOP"] = "1"
    runner.main(check=verify)
