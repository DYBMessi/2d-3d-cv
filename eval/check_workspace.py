"""Browser regression for examples, target-only preview, scene planning and photo changes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def run(page, url, artifacts):
    page.goto(url, wait_until="domcontentloaded")
    thumbnails = page.locator("#sample-strip button img")
    expect(thumbnails).to_have_count(6)
    page.wait_for_function(
        """() => Array.from(document.querySelectorAll("#sample-strip button img"))
            .every(image => image.complete && image.naturalWidth > 0)"""
    )
    for width in (320, 390, 1440):
        page.set_viewport_size({"width": width, "height": 900})
        for name in ("目标点云", "点云分层预览", "单图生成 3D 场景"):
            tab = page.get_by_role("tab", name=name, exact=True)
            expect(tab).to_be_in_viewport()
            tab.click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, name)
    page.get_by_role("tab", name="目标点云").click()
    page.get_by_role("button", name="苹果与梨").click()
    expect(page.locator("#instruction textarea")).to_have_value("找黄色梨左边的红苹果")
    page.locator("#submit-cloud").click()
    page.wait_for_function("document.querySelector('#result-status textarea')?.value.includes('苹果')")
    canvas = page.locator("#scene-cloud canvas").first
    expect(canvas).to_be_visible()
    with page.expect_response(lambda r: r.ok and r.url.split("?")[0].endswith("/target.ply")) as target_view:
        page.get_by_text("仅目标", exact=True).click()
    with page.expect_download() as target_file:
        page.get_by_text("下载目标点云", exact=True).click()
    original = target_file.value.path().read_bytes()
    assert target_view.value.body() == original
    with page.expect_response(lambda res: res.ok and
                              res.url.split("?")[0].endswith("/target-edge-repaired.ply")) as repaired_view:
        page.get_by_text("仅目标 · 修正边缘", exact=True).click()
    with page.expect_download() as repaired_file:
        page.get_by_text("下载边缘修正版 PLY", exact=True).click()
    repaired = repaired_file.value.path().read_bytes()
    assert repaired_view.value.body() == repaired
    assert repaired.partition(b"end_header")[0] == original.partition(b"end_header")[0]
    page.get_by_text("仅目标", exact=True).click()
    with page.expect_download() as restored_file:
        page.get_by_text("下载目标点云", exact=True).click()
    assert restored_file.value.path().read_bytes() == original
    page.get_by_role("tab", name="点云分层预览").click()
    page.locator("#scene-instructions textarea").fill("红苹果右边的黄色梨")
    page.locator("#build-point-scene").click()
    page.wait_for_function("document.querySelector('#point-scene-status textarea')?.value.includes('黄色梨')")
    page.get_by_role("tab", name="六向正交视图").click()
    projections = [page.locator(f"#point-ortho-{i} img") for i in range(6)]
    for image in projections:
        expect(image).to_be_visible()
    assert len({image.get_attribute("src") for image in projections}) == 6
    if artifacts:
        artifacts.mkdir(exist_ok=True, parents=True)
        page.locator("#studio-layout").screenshot(path=artifacts / "six-views-apple.png")
    page.get_by_role("tab", name="单图生成 3D 场景").click()
    page.get_by_text("场景类型与文件导入", exact=True).click()
    page.locator("#world-plan-input input[type=file]").set_input_files("assets/examples/room-plan.json")
    expect(page.get_by_text("room-plan.json", exact=True)).to_be_visible()
    page.locator("#world-supplement textarea").fill("这是旧照片的说明")
    page.get_by_role("button", name="咖啡杯").click()
    expect(page.locator("#world-supplement textarea")).to_have_value("")
    expect(page.get_by_text("room-plan.json", exact=True)).to_have_count(0)
    page.get_by_role("tab", name="点云分层预览").click()
    expect(page.locator("#point-scene-status textarea")).to_have_value("")
    for image in projections:
        expect(image).to_have_count(0)
    page.get_by_role("tab", name="目标点云").click()
    expect(page.locator("#result-status textarea")).to_have_value("")
    expect(page.locator("#instruction textarea")).to_have_value("请选择白盘子右上方的咖啡杯")
    page.get_by_role("tab", name="单图生成 3D 场景").click()
    page.locator("#photo button[aria-label='Remove Image']").first.click()
    expect(page.locator("#photo img")).to_have_count(0)
    page.locator("#world-plan-input input[type=file]").set_input_files("assets/examples/room-plan.json")
    expect(page.get_by_text("room-plan.json", exact=True)).to_be_visible()
    page.locator("#photo input[type=file]").set_input_files("assets/holdout_followup/photos/M34-000000319935.jpg")
    expect(page.locator("#photo img").first).to_be_visible()
    page.locator("#world-create").click()
    ready = page.locator("[data-world-view][data-ready=true]")
    expect(ready).to_be_visible(timeout=45_000)
    assert "导入规划" in page.locator("#world-status textarea").input_value()
    with page.expect_download() as exported:
        page.get_by_text("下载 3D 场景 GLB", exact=True).click()
    with TemporaryDirectory() as directory:
        model = Path(directory) / "room.glb"
        exported.value.save_as(model)
        page.locator("#world-file input[type=file]").set_input_files(model)
        expect(page.get_by_text("room.glb", exact=True)).to_be_visible()
        page.locator("#world-load").click()
        page.wait_for_function("document.querySelector('#world-status textarea')?.value.startsWith('已打开')")
        expect(ready).to_be_visible()
        page.locator("[data-world-camera=left]").click()
        expect(ready).to_have_attribute("data-pose", "left")
    page.get_by_role("button", name="玻璃茶杯").click()
    expect(ready).to_have_count(0)
    expect(page.locator("#world-status textarea")).to_have_value("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium,
                    args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        run(page, args.url, args.screenshots)
        assert not errors, errors
        browser.close()
    print("PASS · responsive tabs, examples, target PLY, six views, photo reset, GLB import and reopen")


if __name__ == "__main__":
    main()
