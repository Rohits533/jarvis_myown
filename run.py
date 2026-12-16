"""
J.A.R.V.I.S. Single Entry Point.
Starts the FastAPI backend in a background thread, then launches
a frameless pywebview desktop window pointing at the local UI.
"""

import threading
import time
import sys
import os
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def start_backend():
    """Run uvicorn server in a daemon thread."""
    import uvicorn
    from backend.main import app

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="warning",
        access_log=False,
    )


def wait_for_server(url: str = "http://127.0.0.1:8000", timeout: float = 120.0) -> bool:
    """Poll until the backend responds or timeout."""
    import requests
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(url, timeout=1)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def main():
    print("=" * 60)
    print("  J.A.R.V.I.S. — Local Offline Voice Assistant")
    print("=" * 60)

    # Start backend thread
    backend_thread = threading.Thread(target=start_backend, daemon=True)
    backend_thread.start()

    print("[JARVIS] Waiting for backend to start...")
    if not wait_for_server():
        print("[JARVIS] ERROR: Backend failed to start within 30 seconds.")
        print("[JARVIS] Check that port 8000 is free and all dependencies are installed.")
        sys.exit(1)

    print("[JARVIS] Backend ready. Launching HUD window...")

    # Launch frameless pywebview window
    import webview

    window = webview.create_window(
        title="J.A.R.V.I.S.",
        url="http://127.0.0.1:8000",
        width=1280,
        height=800,
        frameless=True,
        easy_drag=True,
        resizable=True,
        background_color="#0a0e17",
        on_top=False,
    )

    webview.start(debug=False)

    # Cleanup on window close
    print("[JARVIS] Window closed. Shutting down...")
    os._exit(0)


if __name__ == "__main__":
    main()