"""仅供 Windows 桌面快捷方式启动。桌面与普通启动共用同一个持久图库。"""
import ctypes
import json
import msvcrt
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from urllib.request import build_opener, ProxyHandler

BASE = Path(__file__).resolve().parent
# 新版独立保存启动锁与浏览器配置，避免旧演示窗口接管项目版的快捷方式。
HOME = BASE / "runtime" / "desktop" / "workbench"
STATE = HOME / "active.json"
HOST = "127.0.0.1"
TITLE = "RailVision · 视觉工作台"
GRACE_SECONDS = 300
http = build_opener(ProxyHandler({}))


def browser(address):
    # 独立浏览器配置，避免带出日常账号、扩展程序与浏览记录。
    for folder, app in (("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
                        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
                        ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
                        ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe")):
        exe = Path(os.environ.get(folder, "")) / app
        if exe.is_file():
            try:
                subprocess.Popen([str(exe), "--app="+address, "--start-maximized",
                    "--user-data-dir="+str(HOME / "browser"), "--no-first-run",
                    "--no-default-browser-check", "--disable-background-networking",
                    "--disable-sync", "--disable-default-apps", "--disable-background-mode"],
                    creationflags=subprocess.CREATE_NO_WINDOW)
                if sys.stdout is not None:
                    print("Browser:", exe.name, flush=True)
                return
            except OSError:
                traceback.print_exc()
    if not webbrowser.open(address):
        raise OSError("无法打开本机浏览器")


def report_error(reason):
    text = f"RailVision 启动失败。{reason}\n\n请查看 {HOME / 'launch.log'}"
    ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x10010)


def restore_window():
    # 窗口最小化时再次双击会恢复窗口，优先保留当前审核进度。
    user = ctypes.windll.user32
    found = []
    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def find(hwnd, _):
        hwnd = ctypes.c_void_p(hwnd)
        buf = ctypes.create_unicode_buffer(512)
        user.GetWindowTextW(hwnd, buf, 512)
        if user.IsWindowVisible(hwnd) and TITLE in buf.value:
            found.append(hwnd)
            return False
        return True
    user.EnumWindows(find, None)
    if found:
        if user.IsIconic(found[0]):
            user.ShowWindow(found[0], 9)
        user.SetForegroundWindow(found[0])
        return True
    return False



def write_state(port, status):
    data = dict(pid=os.getpid(), port=port, status=status, updated=time.time())
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(data), encoding="ascii")
    temp.replace(STATE)


def ready(url):
    try:
        with http.open(url + "_stcore/health", timeout=.8) as response:
            return response.status == 200 and response.read().strip() == b"ok"
    except OSError:
        return False


def activate_existing():
    # 冷启动时等待首个进程打开窗口，断开后则立即复用仍在线的服务。
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if restore_window():
            return True
        try:
            info = json.loads(STATE.read_bytes())
            if info["status"] in ("connected", "idle") or time.time() - info["updated"] > 10:
                url = f"http://{HOST}:{int(info['port'])}/"
                if ready(url):
                    browser(url)
                    return True
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(.3)
    return False


def monitor(port):
    from streamlit.runtime import Runtime
    url = f"http://{HOST}:{port}/"
    deadline = time.monotonic() + 60
    try:
        while not (Runtime.exists() and ready(url)):
            if time.monotonic() >= deadline:
                raise TimeoutError("本机服务未就绪")
            time.sleep(.15)
        write_state(port, "opening")
        browser(url)
        runtime = Runtime.instance()
        status = "opening"
        last = time.monotonic()
        while runtime.state.name not in ("STOPPED", "STOPPING"):
            elapsed = time.monotonic() - last
            if runtime.state.name == "ONE_OR_MORE_SESSIONS_CONNECTED":
                if status != "connected":
                    status = "connected"
                    write_state(port, status)
                    print("Window connected", flush=True)
                last = time.monotonic()
            elif status == "connected":
                status = "idle"
                write_state(port, status)
                print("Window disconnected", flush=True)
            elif status == "opening" and elapsed > 14:
                # Chrome 进程启动不代表窗口真的打开。未连接时用系统默认浏览器重试。
                print("No connection yet, opening local address", flush=True)
                webbrowser.open(url)
                status = "retry"
            elif status == "retry" and elapsed > 45:
                raise TimeoutError("浏览器未连接，请关闭旧窗口后重新打开。")
            elif status == "idle" and elapsed > GRACE_SECONDS:
                print("No active windows, closing", flush=True)
                runtime.stop()
                return
            time.sleep(.4)
    except Exception as exc:
        traceback.print_exc()
        report_error(str(exc))
        if Runtime.exists():
            Runtime.instance().stop()


def offline_only(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        if args[1][0] not in (HOST, "::1", "localhost"):
            raise OSError("工作台只允许本机连接")


def run():
    from check_env import check_workbench_imports
    from streamlit.web import cli

    # Streamlit 健康检查只代表服务在线。首屏模块必须也能在当前环境导入。
    check_workbench_imports()
    with socket.socket() as s:
        # 浏览器草稿按来源隔离，优先使用固定回环端口。
        try:
            s.bind((HOST, 18746))
        except OSError:
            s.bind((HOST, 0))
        port = s.getsockname()[1]
    write_state(port, "starting")
    os.environ.update(RV_DESKTOP="1", RV_HOME=str(BASE / "runtime/library"),
                      YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_PROXY="localhost,127.0.0.1")
    threading.Thread(target=monitor, args=(port,), daemon=True).start()
    sys.argv = ["streamlit", "run", "app.py", "--server.address", HOST,
                "--server.port", str(port), "--server.headless", "true",
                "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"]
    cli.main()


def main():
    os.chdir(BASE)
    HOME.mkdir(parents=True, exist_ok=True)
    sys.addaudithook(offline_only)
    with (HOME/"launch.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            if activate_existing():
                return
            # 旧服务恰好退出时接管锁，避免把用户留在无反馈状态。
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        sys.stdout = sys.stderr = (HOME/"launch.log").open("a", encoding="utf8", buffering=1)
        print(time.strftime("\n%Y-%m-%d %H:%M:%S"), "Starting RailVision", os.getpid())
        try:
            run()
        except SystemExit as exc:
            if exc.code:
                raise RuntimeError(f"本地服务退出，错误码 {exc.code}") from exc
        finally:
            STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if sys.stderr is not None:
            traceback.print_exc()
        report_error(str(exc))
