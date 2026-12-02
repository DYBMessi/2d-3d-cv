"""Measure browser microphone-to-text latency with fixed Mandarin recordings."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import quote, urlsplit
import wave

from playwright.sync_api import sync_playwright


CASES = (
    ("apple-left", "找黄色梨左边的红苹果", ("左边",)),
    ("coffee-upper-right", "请选择白盘子右上方的咖啡杯", ("右上方",)),
    ("tea-nearest", "选离镜头最近的玻璃茶杯", ("最近",)),
    ("pear-right", "选择红苹果右边的黄色梨", ("右边",)),
    ("tea-behind", "选择前面那只杯子后方的茶杯", ("前面", "后方")),
)
SAMPLES = Path(__file__).with_name("voice_samples")
HOLD = "#voice-hold"
PROMPT = "#instruction textarea"
FEEDBACK = "#voice-feedback"


def open_browser(chromium, executable: Path | None, wav: Path, allow: bool = True):
    args = [
        "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-features=AudioServiceSandbox",
        "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={wav.resolve()}%noloop",
    ]
    if allow:
        args.append("--use-fake-ui-for-media-stream")
    return chromium.launch(executable_path=executable, channel=None if executable else "chromium", args=args)


def origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def load(page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=25_000)
    page.locator(HOLD).wait_for()
    page.locator("#voice-audio .record-button").wait_for(state="attached")


def duration(wav: Path) -> float:
    with wave.open(str(wav), "rb") as file:
        return file.getnframes() / file.getframerate()


def state(page, expected: str, timeout: int = 7_000) -> None:
    page.wait_for_function(
        "state => document.querySelector('#voice-hold')?.dataset.state === state", arg=expected, timeout=timeout,
    )


def begin(page) -> None:
    page.locator(HOLD).hover()
    page.mouse.down()
    state(page, "recording")


def record(page, seconds: float) -> None:
    begin(page)
    page.wait_for_timeout(round((seconds + .12) * 1000))
    page.mouse.up()
    state(page, "idle")


def measure(page, seconds: float) -> dict:
    page.evaluate("""() => {
        window.voiceMeasurement = null;
        const instruction = document.querySelector('#instruction textarea');
        const before = instruction.value;
        document.querySelector('#voice-hold').addEventListener('pointerup', () => {
            const released = performance.now();
            function observe() {
                if (instruction.value !== before) {
                    window.voiceMeasurement = {text: instruction.value, seconds: (performance.now() - released) / 1000};
                } else if (performance.now() - released < 10_000) {
                    requestAnimationFrame(observe);
                }
            }
            requestAnimationFrame(observe);
        }, {capture: true, once: true});
    }""")
    with page.expect_response(lambda response: response.ok and response.request.method == "POST" and
                              urlsplit(response.url).path.endswith("/gradio_api/upload")) as upload:
        record(page, seconds)
    page.wait_for_function("window.voiceMeasurement !== null", timeout=3_000)
    result = page.evaluate("window.voiceMeasurement")
    response = upload.value
    path = response.json()[0]
    server_api = response.url.rsplit("/upload", 1)[0]
    wav = page.request.get(f"{server_api}/file={quote(path)}")
    assert wav.ok, "Could not retrieve the captured WAV"
    with wave.open(BytesIO(wav.body()), "rb") as clip:
        result["captured_s"] = clip.getnframes() / clip.getframerate()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--output", type=Path, default=Path("eval/voice.csv"))
    parser.add_argument("--repetitions", type=int, default=2)
    options = parser.parse_args()
    columns = ("case_id", "repeat", "input_wav", "expected", "transcript", "recording_source_s", "recording_captured_s",
               "release_to_text_s", "expected_direction", "direction_match", "within_2_s")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright, options.output.open("w", encoding="utf-8", newline="") as file:
        output = csv.DictWriter(file, fieldnames=columns)
        output.writeheader()
        failures = 0
        for identifier, expected, directions in CASES:
            wav = SAMPLES / f"{identifier}.wav"
            seconds = duration(wav)
            assert 2 <= seconds <= 5, f"Invalid source length: {wav}"
            browser = open_browser(playwright.chromium, options.chromium, wav)
            page = browser.new_page()
            load(page, options.url)
            for repetition in range(1, options.repetitions + 1):
                page.locator(PROMPT).fill("")
                result = measure(page, seconds)
                row = {
                    "case_id": identifier, "repeat": repetition, "input_wav": f"voice_samples/{wav.name}",
                    "expected": expected, "transcript": result["text"], "recording_source_s": round(seconds, 3),
                    "recording_captured_s": round(result["captured_s"], 3),
                    "release_to_text_s": round(result["seconds"], 3), "expected_direction": "|".join(directions),
                    "direction_match": all(word in result["text"] for word in directions),
                    "within_2_s": result["seconds"] <= 2,
                }
                output.writerow(row)
                file.flush()
                print(json.dumps(row, ensure_ascii=False), flush=True)
                failures += not row["within_2_s"]
            browser.close()
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
