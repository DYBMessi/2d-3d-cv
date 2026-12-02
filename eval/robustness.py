"""Run the stage-three evaluation through the normal Gradio application."""

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from pipeline.config import PROFILES, load_profile
from pipeline.pointcloud import PREVIEW_MODES
from pipeline.run import Pipeline, Result
from pipeline.segmentation import REGION_MODES
from pipeline.vlm import ClarificationNeeded, LocalizationError


def cases_at(path: Path, selection: list[str] | None = None) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        cases = list(csv.DictReader(stream))
    if selection is None:
        return cases
    by_id = {case["case_id"]: case for case in cases}
    return [by_id[case_id] for case_id in selection]


def box_iou(box: tuple, reference: np.ndarray) -> float:
    ys, xs = np.nonzero(reference)
    height, width = reference.shape
    x0, y0, x1, y1 = box
    a0, b0, a1, b1 = xs.min() / width, ys.min() / height, (xs.max() + 1) / width, (ys.max() + 1) / height
    intersection = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    return intersection / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - intersection)


def target_metrics(result: Result, reference_path: str) -> dict:
    height, width = result.target_mask.shape
    with Image.open(reference_path) as image:
        reference = np.asarray(image.resize((width, height), Image.Resampling.NEAREST), dtype=bool)
    x, y = result.target.point
    distance = distance_transform_edt(~reference)[round(y * (height - 1)), round(x * (width - 1))]
    iou = box_iou(result.target.box, reference) if result.target.box else 0.0
    overlap = int(np.count_nonzero(result.target_mask & reference))
    return {
        "localized": bool(distance <= 0.02 * min(width, height) or iou >= 0.50),
        "reference_box_iou": round(iou, 5),
        "precision": round(overlap / np.count_nonzero(result.target_mask), 5),
        "coverage": round(overlap / np.count_nonzero(reference), 5),
    }


def cloud_span(path: Path) -> tuple[float, str]:
    data = path.read_bytes()
    _, binary = data.split(b"end_header\n", 1)
    layout = np.dtype({"names": ["position"], "formats": [("<f4", 3)], "offsets": [0], "itemsize": 15})
    points = np.frombuffer(binary, dtype=layout)["position"]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("点云没有有限的 XYZ 顶点。")
    return float(np.ptp(points, axis=0).max()), sha256(data).hexdigest()


class EvaluationPipeline(Pipeline):
    def __init__(self, profile, mode: str, cases: list[dict], output: Path, context_depth_ratio: float | None):
        super().__init__(profile, region_mode=mode, context_depth_ratio=context_depth_ratio)
        self.cases = {(Path(case["image"]).name, case["prompt"]): case for case in cases}
        self.output = output

    def run(self, path: str | Path | None, instruction: str | None, directory: Path) -> Result:
        case = self.cases.get((Path(path).name, instruction)) if path else None
        if case is None:
            return super().run(path, instruction, directory)
        case_id = case["case_id"]
        started = perf_counter()
        record = {}
        try:
            result = super().run(path, instruction, directory)
            record = {"action": "locate", "target": result.target.label, "point": result.target.point,
                      "box": result.target.box, "scene_points": result.scene_points, "target_points": result.target_points,
                      "region_method": result.region_method, **result.timing}
            scene_span, _ = cloud_span(result.scene_path)
            target_span, target_digest = cloud_span(result.target_path)
            record["target_view_span_ratio"] = round(target_span / scene_span, 5) if scene_span else None
            record["target_ply_sha256"] = target_digest
            if case["reference_mask"]:
                record.update(target_metrics(result, case["reference_mask"]))
            Image.fromarray(result.target_mask.astype(np.uint8) * 255).save(self.output / f"{case_id}-mask.png")
            return result
        except (ValueError, LocalizationError) as error:
            record = {"action": "clarify" if isinstance(error, ClarificationNeeded) else "error",
                      "backend_s": perf_counter() - started, "message": str(error)}
            raise
        finally:
            (self.output / f"{case_id}.json").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


def grade(case: dict, record: dict, rotated: bool) -> tuple[str, str, str]:
    if case["expected_action"] == "clarify":
        if record.get("action") == "clarify":
            return "success", "none", "提示补充描述"
        return "failure", "high", "无唯一指代时未请求澄清"
    if record.get("action") != "locate":
        return "failure", "high", record.get("message", "无推理结果")
    if not record["localized"]:
        return "failure", "high", "定位点及预测框均未匹配参考实例"
    if not rotated:
        return "failure", "high", "缺少可旋转点云"
    precision, coverage = record["precision"], record["coverage"]
    if precision >= 0.76 and coverage >= 0.55:
        return "success", "none", "实例已定位，投影范围通过"
    if precision >= 0.35 and coverage >= 0.18:
        return "partial", "medium", "背景漏入较多或目标覆盖不足"
    return "failure", "high", "目标覆盖或精确率低于可用下限"


def serve(args) -> None:
    from app import build_app
    import torch

    metrics = args.output / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    if args.depth_memory_gib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(args.depth_memory_gib * 1024**3 / total, device=0)
    profile = load_profile(args.profile)
    profile = replace(
        profile, preview_mode=args.preview or profile.preview_mode,
        automatic_mask=profile.automatic_mask if args.automatic_mask is None else args.automatic_mask,
    )
    pipeline = EvaluationPipeline(profile, args.region, cases_at(args.cases), metrics, args.context_depth_ratio)
    pipeline.load()
    with TemporaryDirectory(prefix="visual-demo-robustness-") as workspace:
        build_app(pipeline, Path(workspace)).launch(server_name="127.0.0.1", server_port=args.port, share=False)


def observe(page, case: dict, url: str, output: Path, save_view: bool) -> tuple[float, str, bool]:
    from eval.browser_check import drag_view, varied

    page.goto(url, wait_until="domcontentloaded", timeout=25_000)
    page.locator("#photo input[type=file]").set_input_files(case["image"])
    page.locator("#photo img").first.wait_for(timeout=15_000)
    page.locator("#instruction textarea").fill(case["prompt"])
    status = page.locator("#result-status textarea, #result-status input").first
    started = perf_counter()
    page.get_by_role("button", name="生成点云", exact=True).click()
    page.wait_for_function(
        "() => document.querySelector('#result-status textarea, #result-status input')?.value.trim()", timeout=55_000,
    )
    text = status.input_value()
    rotated = False
    if text.startswith("目标："):
        canvas = page.locator("#scene-cloud canvas").first
        canvas.wait_for(timeout=15_000)
        preview = canvas.screenshot()
        while not varied(preview) and perf_counter() - started < 18:
            page.wait_for_timeout(75)
            preview = canvas.screenshot()
        elapsed = perf_counter() - started
        if save_view:
            page.screenshot(path=output / f"{case['case_id']}.jpg", type="jpeg", quality=88)
        if varied(preview):
            if save_view:
                drag_view(page, canvas, preview)
                page.screenshot(path=output / f"{case['case_id']}-rotated.jpg", type="jpeg", quality=88)
            rotated = True
    else:
        elapsed = perf_counter() - started
        if save_view:
            page.screenshot(path=output / f"{case['case_id']}.jpg", type="jpeg", quality=88)
    return round(elapsed, 3), text, rotated


def browser(args) -> None:
    from playwright.sync_api import sync_playwright, TimeoutError as BrowserTimeout

    from eval.browser_check import sample_gpu

    view_dir = args.output / "views"
    view_dir.mkdir(parents=True, exist_ok=True)
    cases = cases_at(args.cases, args.select)
    profile = load_profile(args.profile)
    fields = ["profile", "region_requested", "context_depth_ratio", "preview_mode", "automatic_mask",
              "case_id", "category", "expected_target", "action", "target", "point",
              "box", "localized", "precision", "coverage", "reference_box_iou", "region_method", "scene_points",
              "target_points", "target_view_span_ratio", "target_ply_sha256", "outcome", "severity", "reason", "localization_s", "depth_s", "segmentation_s",
              "pointcloud_s", "backend_s", "browser_s", "browser_event", "rotated", "gpu_index", "gpu_peak_mib",
              "screenshot", "rotated_screenshot"]
    with sync_playwright() as playwright, (args.output / "browser.csv").open("w", newline="", encoding="utf-8") as report:
        chrome = playwright.chromium.launch(executable_path=args.chromium,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        context = chrome.new_context(viewport={"width": 1450, "height": 760})
        page = context.new_page()
        observe(page, cases_at(args.cases)[0], args.url, view_dir, save_view=False)
        page.close()
        writer = csv.DictWriter(report, fields, extrasaction="ignore")
        writer.writeheader()
        for case in cases:
            case_id = case["case_id"]
            page = context.new_page()
            with sample_gpu(args.gpu) as memory:
                try:
                    elapsed, status, rotated = observe(page, case, args.url, view_dir, save_view=True)
                except (AssertionError, BrowserTimeout) as error:
                    elapsed, status, rotated = None, str(error), False
                    page.screenshot(path=view_dir / f"{case_id}.jpg", type="jpeg", quality=88)
            metric_file = args.output / "metrics" / f"{case_id}.json"
            record = json.loads(metric_file.read_text()) if metric_file.exists() else {"action": "error", "message": status}
            outcome, severity, reason = grade(case, record, rotated)
            row = {**case, **record, "profile": args.profile, "region_requested": args.region,
                   "context_depth_ratio": args.context_depth_ratio, "preview_mode": args.preview or profile.preview_mode,
                   "automatic_mask": profile.automatic_mask if args.automatic_mask is None else args.automatic_mask,
                   "outcome": outcome,
                   "severity": severity, "reason": reason, "browser_s": elapsed,
                   "browser_event": "render" if rotated else "feedback", "rotated": rotated, "gpu_index": args.gpu,
                   "gpu_peak_mib": max(memory), "screenshot": view_dir / f"{case_id}.jpg",
                   "rotated_screenshot": view_dir / f"{case_id}-rotated.jpg" if rotated else ""}
            writer.writerow(row)
            report.flush()
            print(case_id, outcome, status, elapsed, flush=True)
            page.close()
        chrome.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "browser"))
    parser.add_argument("--profile", choices=PROFILES, default="lab96")
    parser.add_argument("--region", choices=REGION_MODES, default="depth")
    parser.add_argument("--cases", type=Path, default=Path("eval/cases.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=17865)
    parser.add_argument("--depth-memory-gib", type=float)
    parser.add_argument("--context-depth-ratio", type=float)
    parser.add_argument("--preview", choices=PREVIEW_MODES)
    parser.add_argument("--automatic-mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--url", default="http://127.0.0.1:17865")
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--select", nargs="+")
    args = parser.parse_args()
    if args.context_depth_ratio is not None and not 1 <= args.context_depth_ratio < float("inf"):
        parser.error("--context-depth-ratio must be finite and at least 1")
    (serve if args.action == "serve" else browser)(args)


if __name__ == "__main__":
    main()
