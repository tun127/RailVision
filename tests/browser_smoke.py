"""可选离线演练。需要 Playwright 和 Edge，在临时副本中回放，不加载模型。"""
import argparse
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen
import zipfile

from playwright.sync_api import sync_playwright


def verify(page, url, output, root):
    def wait():
        page.wait_for_timeout(500)
        assert not page.locator('[data-testid=stException]').count()
        assert not page.get_by_text("操作未完成，请检查").count()

    def button(text, side=False):
        scope = page.locator('[data-testid=stSidebar]') if side else page
        scope.get_by_role("button", name=text).first.click()
        wait()

    def ready(i):
        editor.locator(f'body[data-ready="{i}"]').wait_for()
        wait()

    def check_layout():
        footer = el("#confirm").bounding_box()
        canvas = el("#board").bounding_box()
        print("viewport", page.viewport_size, "canvas", canvas, "footer", footer, flush=True)
        assert footer["y"] + footer["height"] <= page.viewport_size["height"]
        assert canvas["height"] >= 220 and canvas["width"] >= 500

    def check_thumbnails(count):
        page.wait_for_function("""n=>{
            const images=[...document.querySelectorAll('img[alt="标注缩略图"]')];
            return images.length===n && images.every(i=>i.complete && i.naturalWidth>0 &&
                Math.max(i.naturalWidth, i.naturalHeight)<=640);
        }""", arg=count)

    page.goto(url)
    page.get_by_text("样本预览").first.wait_for()
    check_thumbnails(4)
    button("回放验证记录")
    page.get_by_text("已回放 20 张").wait_for()
    assert "无候选 6 / 20" in page.locator("body").inner_text()
    button("智能检测", True)
    page.get_by_text("历史预测回放").first.wait_for()
    button("融合溯源", True)
    page.get_by_text("从验证记录重建投票").wait_for()
    button("零预测复核", True)
    button("开始按队列复核")
    editor = page.frame_locator('iframe[title*=rail_editor]')
    el = editor.locator
    press = page.keyboard.press
    ready(1)
    assert not el("#preview").is_checked()
    assert el("#counter").inner_text() == "0 个框"
    el("#confirm").click()
    assert "勾选" in el("#notice").inner_text()
    el("#preview").check()
    wait()
    assert el("#counter").inner_text() == "0 个框"
    assert "0.231" in el("#weak").inner_text()
    check_layout()
    page.mouse.move(0, 0)
    page.screenshot(path=output/"preview.png")
    el("#adopt").click()
    assert el("#adopt").is_disabled()
    assert el("#negative").is_hidden()
    press("Control+z")
    el("#negative").wait_for()
    el("#counter").filter(has_text="0 个框").wait_for()
    assert el("#counter").inner_text().startswith("0 ")
    press("Control+y")
    press("ArrowRight")
    assert el("#adopt").is_disabled()
    # 切图后返回，未提交草稿应能恢复并保留提示来源。
    press("d")
    ready(4)
    assert not el("#preview").is_checked()
    press("a")
    ready(1)
    assert el("#counter").inner_text().startswith("1 ")
    el("#preview").check()
    assert el("#adopt").is_disabled()
    page.set_viewport_size({"width": 1366, "height": 768})
    wait()
    check_layout()
    page.screenshot(path=output/"laptop.png")
    press("Enter")
    ready(4)
    assert not el("#preview").is_checked()
    for i in (7, 13, 14, 18):
        press("d")
        ready(i)
    el("#preview").check()
    el("#weak").select_option("1")
    assert "0.216" in el("#weak").inner_text()
    el("#adopt").click()
    press("Control+s")
    editor.get_by_text("已保存待复核", exact=False).first.wait_for()
    page.set_viewport_size({"width": 1920, "height": 1080})
    button("数据集管理", True)
    check_thumbnails(12)
    with page.expect_download() as downloaded:
        button("导出已确认 YOLO")
    downloaded.value.save_as(output/"reviewed.zip")
    with zipfile.ZipFile(output/"reviewed.zip") as z:
        review = json.loads(z.read("review.json"))
        assert review["demo_only"] and "演示验证图请勿回训.txt" in z.namelist()
        sample, = review["samples"]
        assert sample["pred"] == [] and sample["run"]["replay"] and sample["added"] == 1
        assert len(z.read("labels/rv_000001.txt").split()) == 5
    db, = (root/"demos").glob("*/rail.db")
    conn = sqlite3.connect(db)
    try:
        data = [json.loads(r[0]) for r in conn.execute(
            "SELECT payload FROM history WHERE event IN ('已确认','待复核') ORDER BY id")]
        assert len(data) == 2
        assert [d["adopted_hints"][0]["hint_index"] for d in data] == [0, 1]
        assert data[0]["adopted_hints"][0]["before_edit"][1] != data[0]["boxes"][0][1]
        assert data[1]["state"] == "待复核"
    finally:
        conn.close()
    button("恢复演示初始状态")
    page.get_by_text("回放验证记录 · 20 张").first.wait_for()
    assert not (root/"library").exists()
    print("OK: replay, zero queue, explicit negative, undo/redo, draft, resize, auto-next,"
          " second hint, history, reviewed ZIP, reset, user isolation")


def main(check=verify, demo=True):
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable, help="项目环境的 Python")
    parser.add_argument("--out", type=Path, help="可选截图和本次验证导出目录")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        output = args.out or root
        output.mkdir(parents=True, exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "RV_START_DEMO": "1" if demo else "0", "RV_HOME": str(root/"library"),
               "RV_DEMO_ROOT": str(root/"demos")}
        proc = subprocess.Popen([args.python, "-m", "streamlit", "run", "app.py",
            "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true"],
            cwd=base, env=env)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("演示服务退出")
                try:
                    with urlopen(url+"/_stcore/health", timeout=.5):
                        break
                except OSError:
                    time.sleep(.25)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="msedge", headless=True,
                                             args=["--disable-background-networking", "--disable-gpu"])
                page = browser.new_page(viewport={"width":1920, "height":1080}, device_scale_factor=1)
                page.set_default_timeout(15000)
                page.route("**/*", lambda route: route.continue_() if
                           route.request.url.startswith(url+"/") else route.abort())
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                try:
                    check(page, url, output, root)
                    assert not errors, errors
                except Exception:
                    print(page.locator("body").inner_text()[-700:], errors, flush=True)
                    page.screenshot(path=output/"failure.png")
                    raise
                finally:
                    browser.close()
        finally:
            proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main()
