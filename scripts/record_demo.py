"""Records a demo of the web interface: starts app.py, uploads the sample video,
clicks Analyze and waits for the report. Saves docs/demo.webm.

Run: python scripts/record_demo.py   (needs OPENAI_API_KEY in .env; one real analysis)
"""

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "samples" / "sample.webm"
OUT_DIR = ROOT / "docs"


def free_port() -> int:
    """A port nobody is using, so the recording never connects to an app that is already open."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = free_port()
URL = f"http://127.0.0.1:{PORT}"


def wait_for_port(port: int, timeout: float = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise RuntimeError("The app did not start in time")


def main() -> int:
    if not VIDEO.exists():
        print("Missing samples/sample.webm; run samples/make_sample_video.py first", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    raw_dir = OUT_DIR / "_raw"
    shutil.rmtree(raw_dir, ignore_errors=True)

    env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_SERVER_PORT": str(PORT)}
    server = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env)
    try:
        wait_for_port(PORT)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            context = browser.new_context(
                viewport={"width": 1280, "height": 860},
                record_video_dir=str(raw_dir),
                record_video_size={"width": 1280, "height": 860},
            )
            page = context.new_page()
            page.goto(URL)
            page.get_by_role("button", name="Analyze", exact=True).wait_for()
            page.wait_for_timeout(1500)

            page.locator("input[type=file]").first.set_input_files(str(VIDEO))
            page.wait_for_timeout(3000)  # let the video preview load

            # Report in English, so the demo reads well on GitHub.
            page.get_by_label("Report language").click()
            page.get_by_role("option", name="English").click()
            page.wait_for_timeout(1000)

            page.get_by_role("button", name="Analyze", exact=True).click()
            # The summary box fills in when the analysis is done.
            page.wait_for_function(
                "() => [...document.querySelectorAll('textarea')].some(t => t.value.trim().length > 0)",
                timeout=180_000,
            )
            page.wait_for_timeout(3000)
            page.mouse.wheel(0, 600)  # scroll down to the key frames and the JSON report
            page.wait_for_timeout(3500)
            page.mouse.wheel(0, 900)
            page.wait_for_timeout(3500)

            video_path = page.video.path()
            context.close()
            browser.close()
        final = OUT_DIR / "demo.webm"
        shutil.move(video_path, final)
        shutil.rmtree(raw_dir, ignore_errors=True)
        print(f"Saved {final}")
    finally:
        server.terminate()
        server.wait(timeout=15)
    return 0


if __name__ == "__main__":
    sys.exit(main())
