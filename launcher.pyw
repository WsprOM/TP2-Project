"""Double-click launcher: opens the dashboard as its own desktop app window.

Starts the Streamlit server in the background (no console window), shows it
inside a native window (pywebview), and shuts the server down when the
window is closed.
"""
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import webview

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW

LOADING = """
<html><body style="margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;
justify-content:center;background:#0f1419;font-family:Segoe UI,sans-serif">
<div style="font-size:28px;color:#f59e0b;font-weight:600">🛢 Well Predictive Maintenance</div>
<div style="margin-top:12px;color:#94a3b8">Starting… loading models and well data</div>
<div style="margin-top:28px;width:240px;height:4px;background:#1a2129;border-radius:2px;overflow:hidden">
<div style="width:40%;height:100%;background:#38bdf8;animation:a 1.2s infinite ease-in-out"></div></div>
<style>@keyframes a{0%{margin-left:-40%}100%{margin-left:100%}}</style>
</body></html>"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port):
    log = open(ROOT / "launcher.log", "w")
    return subprocess.Popen(
        [str(PYTHON), "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)


def stop_server(server):
    # Kill the whole process tree (the venv python starts a child interpreter)
    subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"],
                   capture_output=True, creationflags=NO_WINDOW)


def wait_then_load(window, url, server):
    end = time.time() + 120
    while time.time() < end and server.poll() is None:
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            window.load_url(url)
            return
        except Exception:
            time.sleep(0.4)
    window.load_html(f"<body style='background:#0f1419;color:#ef4444;font-family:Segoe UI;padding:40px'>"
                     f"<h2>The dashboard failed to start.</h2><p>Details: {ROOT / 'launcher.log'}</p></body>")


def main():
    port = free_port()
    url = f"http://localhost:{port}"
    server = start_server(port)
    try:
        window = webview.create_window("Well Predictive Maintenance – Offshore Oil Wells", html=LOADING,
                                       width=1500, height=950, min_size=(1000, 650), background_color="#0f1419")
        threading.Thread(target=wait_then_load, args=(window, url, server), daemon=True).start()
        webview.start(icon=str(ROOT / "app.ico"))
    finally:
        stop_server(server)


if __name__ == "__main__":
    if not PYTHON.exists():
        sys.exit("Virtual environment not found: run  python -m venv .venv  and install requirements.txt")
    main()
