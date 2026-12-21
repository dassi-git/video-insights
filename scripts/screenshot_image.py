"""Takes a screenshot of the Image tab: starts app.py, uploads samples/shelf.png,
clicks "Analyze image" and saves docs/image_demo.png once the report is shown.

Run: python scripts/screenshot_image.py   (needs OPENAI_API_KEY in .env; one real analysis)
"""

import os
import subprocess
import sys

from playwright.sync_api import sync_playwright

from record_demo import OUT_DIR, PORT, ROOT, URL, wait_for_port

IMAGE = ROOT / "samples" / "shelf.png"


def main() -> int:
    if not IMAGE.exists():
        print("Missing samples/shelf.png; run samples/make_sample_image.py first", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_SERVER_PORT": str(PORT)}
    server = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env)
    try:
        wait_for_port(PORT)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 1000})
            page.goto(URL)
            page.get_by_role("tab", name="Image").click()
            button = page.get_by_role("button", name="Analyze image")
            button.wait_for()

            page.locator("input[type=file]").last.set_input_files(str(IMAGE))
            page.wait_for_timeout(2000)
            page.get_by_label("Report language").last.click()
            page.get_by_role("option", name="English").click()
            button.click()
            page.wait_for_function(
                "() => [...document.querySelectorAll('textarea')].some(t => t.value.trim().length > 0)",
                timeout=180_000,
            )
            page.wait_for_timeout(2000)
            out = OUT_DIR / "image_demo.png"
            page.screenshot(path=str(out), full_page=True)
            browser.close()
        print(f"Saved {out}")
    finally:
        server.terminate()
        server.wait(timeout=15)
    return 0


if __name__ == "__main__":
    sys.exit(main())
