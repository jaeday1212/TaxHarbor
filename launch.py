"""TaxHarbor launcher.

Starts Ollama (if not running), the Streamlit chat (port 8501), and the
Dash telemetry dashboard (port 8050) in separate background processes,
then opens both URLs in the default browser.

Usage from project root:
    python launch.py
or on Windows:
    .\\venv\\Scripts\\python.exe launch.py
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

CHAT_URL = "http://localhost:8501"
DASH_URL = "http://localhost:8050"
OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        try:
            s.connect((host, port))
            return True
        except OSError:
            return False


def _spawn(cmd: list[str], label: str) -> subprocess.Popen | None:
    print(f"[launch] starting {label}: {' '.join(cmd)}")
    try:
        if os.name == "nt":
            # Open each long-running service in its own window so the user
            # can see logs and Ctrl+C them independently.
            return subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
        return subprocess.Popen(cmd, cwd=PROJECT_ROOT)
    except FileNotFoundError as exc:
        print(f"[launch] could not start {label}: {exc}")
        return None


def main() -> None:
    # ---- Ollama ----
    if _port_in_use(OLLAMA_HOST, OLLAMA_PORT):
        print(f"[launch] Ollama already running on {OLLAMA_PORT}.")
    else:
        _spawn(["ollama", "serve"], "Ollama")
        # Give Ollama a moment to bind its port before Streamlit warms it.
        for _ in range(20):
            if _port_in_use(OLLAMA_HOST, OLLAMA_PORT):
                break
            time.sleep(0.3)

    # ---- Streamlit chat ----
    if _port_in_use("127.0.0.1", 8501):
        print("[launch] Streamlit already running on 8501.")
    else:
        _spawn([PYTHON, "-m", "streamlit", "run", "app.py"], "Streamlit chat")

    # ---- Dash dashboard ----
    if _port_in_use("127.0.0.1", 8050):
        print("[launch] Dash already running on 8050.")
    else:
        _spawn([PYTHON, "-m", "src.v3_0_dashboard"], "Dash dashboard")

    # ---- Wait for HTTP, then open browsers ----
    for url, host, port in [(CHAT_URL, "127.0.0.1", 8501), (DASH_URL, "127.0.0.1", 8050)]:
        for _ in range(40):
            if _port_in_use(host, port):
                break
            time.sleep(0.3)
        webbrowser.open(url)
        print(f"[launch] opened {url}")

    print("\n[launch] All services started. Close the spawned terminal windows "
          "(or Ctrl+C in each) to shut down.")


if __name__ == "__main__":
    main()
