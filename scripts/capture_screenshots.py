"""Capture screenshots of the RAG Retrieval Evaluator web UI for README.

Usage: python scripts/capture_screenshots.py
"""
import subprocess
import time
import sys
from playwright.sync_api import sync_playwright

APP_PORT = 9001
BASE_URL = f"http://localhost:{APP_PORT}"
OUT_DIR = "docs"

# Test data
NO_LLM_EXAMPLE = {
    "query": "怎么申请退款？",
    "expected_answer": "在订单详情页点击申请退款按钮，选择退款原因，提交后1-3个工作日处理完成。",
}

LLM_EXAMPLE = {
    "query": "质量有问题能换吗？",
    "expected_answer": "签收7天内质量问题可换货，需提供问题照片，运费由商家承担。",
}

def start_app():
    """Start FastAPI app in background."""
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=".",
    )
    # Wait for app to be ready
    for _ in range(30):
        try:
            import urllib.request
            urllib.request.urlopen(f"{BASE_URL}/", timeout=1)
            break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("App did not start in time")
    return proc


def main():
    import os
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print("Starting app...")
    proc = start_app()
    print(f"App running at {BASE_URL}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 960, "height": 1080})

            # ── No-LLM screenshot ──
            print("Capturing No-LLM evaluation...")
            page.goto(BASE_URL)

            # Fill the form
            page.fill("#question", NO_LLM_EXAMPLE["query"])
            page.fill("#expected", NO_LLM_EXAMPLE["expected_answer"])

            # Click no-LLM button
            page.click("button.btn-nollm")

            # Wait for result to appear
            page.wait_for_selector(".badge", timeout=30000)
            page.wait_for_timeout(1000)

            page.screenshot(
                path=f"{OUT_DIR}/screenshot_no_llm.png",
                full_page=True,
            )
            print(f"Saved {OUT_DIR}/screenshot_no_llm.png")

            # ── LLM screenshot ──
            print("Capturing LLM evaluation...")

            # Refresh and fill again
            page.goto(BASE_URL)
            page.fill("#question", LLM_EXAMPLE["query"])
            page.fill("#expected", LLM_EXAMPLE["expected_answer"])

            # Click LLM button
            page.click("button.btn-llm")

            # Wait for result
            page.wait_for_selector(".badge", timeout=60000)
            page.wait_for_timeout(1000)

            page.screenshot(
                path=f"{OUT_DIR}/screenshot_llm.png",
                full_page=True,
            )
            print(f"Saved {OUT_DIR}/screenshot_llm.png")

            browser.close()
    finally:
        proc.terminate()
        proc.wait()

    print("Done!")


if __name__ == "__main__":
    main()
