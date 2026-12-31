"""Windows 本地入口。只监听回环地址，等待服务就绪后再打开浏览器。"""

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path
from streamlit.web import cli

os.chdir(Path(__file__).resolve().parent)
host = "127.0.0.1"
with socket.socket() as sock:
    try:
        sock.bind((host, 18501))
    except OSError:
        sock.bind((host, 0))
    port = sock.getsockname()[1]


def open_browser():
    for _ in range(90):
        try:
            with socket.create_connection((host, port), 0.5):
                webbrowser.open(f"http://{host}:{port}")
            return
        except OSError:
            time.sleep(0.3)


if __name__ == "__main__":
    from check_env import check_workbench_imports
    check_workbench_imports()
    if not os.environ.get("RV_NO_BROWSER"):
        threading.Thread(target=open_browser, daemon=True).start()
    sys.argv = ["streamlit", "run", "app.py", "--server.port", str(port), "--server.address", host]
    cli.main()
