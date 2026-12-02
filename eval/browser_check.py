"""Browser acceptance for a running stage-one app. Install Playwright and Chromium first."""

import argparse
from contextlib import contextmanager
import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

from PIL import Image, ImageChops
from playwright.sync_api import TimeoutError as BrowserTimeout, sync_playwright


@contextmanager
def sample_gpu(index: int):
    command = ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]

    def read_mib():
        return int(subprocess.check_output(command, text=True, timeout=3).strip())

    samples = [read_mib()]
    stopped = Event()

    def collect():
        while not stopped.wait(0.15):
            samples.append(read_mib())

    thread = Thread(target=collect, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stopped.set()
        thread.join()


def pixels(png: bytes) -> Image.Image:
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGB")


def canvas_content(png: bytes) -> Image.Image:
    image = pixels(png)
    return image.crop((8, 36, image.width - 8, image.height - 8)).resize((128, 128))


def varied(png: bytes) -> bool:
    image = canvas_content(png)
    histogram = image.getcolors(image.width * image.height)
    _, background = max(histogram)
    colored = sum(count for count, rgb in histogram if sum(abs(a - b) for a, b in zip(rgb, background)) > 24)
    return colored > image.width * image.height * 0.01


def drag_view(page, canvas, previous: bytes) -> None:
    bounds = canvas.bounding_box()
    x = bounds["x"] + bounds["width"] / 2
    y = bounds["y"] + bounds["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 65, y + 23, steps=12)
    page.mouse.up()
    changed = canvas_content(canvas.screenshot(timeout=10_000))
    difference = ImageChops.difference(canvas_content(previous), changed).convert("L")
    if sum(difference.histogram()[16:]) < difference.width * difference.height * 0.01:
        raise AssertionError("Dragging did not change the visible point cloud")


def run_case(page, url: str, case: dict, output: Path, commit_screenshots: bool = True) -> dict:
    page.goto(url, wait_until="domcontentloaded", timeout=25_000)
    page.locator("#photo input[type=file]").set_input_files(case["image"])
    page.locator("#photo img").first.wait_for(timeout=20_000)
    page.locator("#instruction textarea").fill(case["prompt"])
    button = page.get_by_role("button", name="生成点云", exact=True)
    button.wait_for(timeout=10_000)
    started = perf_counter()
    button.click()
    status = page.wait_for_function(
        """() => document.querySelector('#result-status textarea, #result-status input')?.value.trim()""",
        timeout=45_000,
    ).json_value()
    if "目标：" not in status:
        raise AssertionError(status)
    canvas = page.locator("#scene-cloud canvas").first
    canvas.wait_for(timeout=45_000)
    preview = canvas.screenshot(timeout=10_000)
    while not varied(preview) and perf_counter() - started < 45:
        page.wait_for_timeout(80)
        preview = canvas.screenshot(timeout=10_000)
    elapsed = perf_counter() - started
    if not varied(preview):
        raise AssertionError("The canvas is blank")
    case_id = case["case_id"]
    if commit_screenshots:
        page.screenshot(path=output / f"{case_id}.png")
    drag_view(page, canvas, preview)
    if commit_screenshots:
        page.screenshot(path=output / f"{case_id}-rotated.png")
    return {"case_id": case_id, "display_s": round(elapsed, 3), "rotated": True, "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--cases", type=Path, default=Path("eval/stage1_cases.csv"))
    parser.add_argument("--output", type=Path, default=Path("eval/screenshots"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--chromium", type=Path, help="Use an existing Chromium executable.")
    parser.add_argument("--max-display-s", type=float, help="Fail a case above this browser display time.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.cases.open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.chromium,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        context = browser.new_context(viewport={"width": 1560, "height": 850})
        warm_page = context.new_page()
        try:
            run_case(warm_page, args.url, cases[0], args.output, commit_screenshots=False)
        except (AssertionError, BrowserTimeout) as error:
            print(json.dumps({"warmup_error": str(error)}, ensure_ascii=False), flush=True)
        warm_page.close()
        failures = 0
        for case in cases:
            page = context.new_page()
            with sample_gpu(args.gpu) as memory:
                try:
                    result = run_case(page, args.url, case, args.output)
                    if args.max_display_s is not None:
                        result["within_deadline"] = result["display_s"] <= args.max_display_s
                        failures += not result["within_deadline"]
                except (AssertionError, BrowserTimeout) as error:
                    failures += 1
                    result = {"case_id": case["case_id"], "error": str(error), "rotated": False}
                    page.screenshot(path=args.output / f"{case['case_id']}-failure.png")
            print(json.dumps({**result, "before_mib": memory[0], "peak_mib": max(memory)}, ensure_ascii=False), flush=True)
            page.close()
        browser.close()
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
