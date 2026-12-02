"""Compare depth backbones and mask prompts with frozen stage-three VLM coordinates."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from pipeline.config import load_profile
from pipeline.depth import DepthEstimator
from pipeline.pointcloud import PointCloud, build_cloud, export_cloud
from pipeline.run import read_image
from pipeline.segmentation import SAM2Masker
from pipeline.vlm import Target


DEPTH_CASES = ("R18", "R20", "D01", "R01", "R06", "C02")
MASK_CASES = ("R11", "R19", "R01", "R06", "C02")


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(shape[::-1], Image.Resampling.NEAREST), dtype=bool)


def scores(mask: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    overlap = np.count_nonzero(mask & reference)
    return round(overlap / max(np.count_nonzero(mask), 1), 5), round(overlap / np.count_nonzero(reference), 5)


def compare_masks(masker, cases, targets, output):
    fields = ("case_id", "prompt_mode", "precision", "coverage", "sam_score", "mask_pixels")
    with (output / "mask.csv").open("w", encoding="utf-8", newline="") as file, torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for case_id in MASK_CASES:
            case, target = cases[case_id], targets[case_id]
            image, _ = read_image(case["image"])
            reference = np.asarray(Image.open(case["reference_mask"]), dtype=bool)
            width, height = image.size
            box = np.asarray(target.box, dtype=np.float32)
            extent = box[2:] - box[:2]
            expanded = np.clip(box + np.r_[-extent, extent] * 0.1, 0, 1)
            scale = np.array([width - 1, height - 1] * 2, dtype=np.float32)
            point = np.array([target.point], dtype=np.float32) * scale[:2]
            anchor = {"point_coords": point, "point_labels": np.array([1])}
            masker.predictor.set_image(np.array(image))
            try:
                for name, bounds, extra in (("box", box, {}), ("expanded_box", expanded, {}),
                                             ("box_and_point", box, anchor), ("expanded_box_and_point", expanded, anchor)):
                    masks, confidence, _ = masker.predictor.predict(box=bounds * scale, multimask_output=False, **extra)
                    mask = masks[0].astype(bool)
                    precision, coverage = scores(mask, reference)
                    writer.writerow(dict(case_id=case_id, prompt_mode=name, precision=precision, coverage=coverage,
                                         sam_score=round(float(confidence[0]), 5), mask_pixels=np.count_nonzero(mask)))
                    Image.fromarray(mask.astype(np.uint8) * 255).save(output / f"{case_id}-{name}.png")
            finally:
                masker.predictor.reset_predictor()


def compare_depth(masker, cases, targets, output):
    profile = load_profile("lab96")
    lite = load_profile("gpu16")
    fields = ("case_id", "depth", "resolution", "mask_precision", "mask_coverage", "depth_s", "depth_median",
              "depth_p95_over_median", "depth_max_over_median", "preview")
    with (output / "depth.csv").open("w", encoding="utf-8", newline="") as file, \
            (output / "preview_trim.csv").open("w", encoding="utf-8", newline="") as trim:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        preview_rows = csv.writer(trim)
        preview_rows.writerow(("case_id", "resolution", "original_target_vertices", "excluded_preview_vertices", "ratio"))
        for name, settings in (("metric_large", profile), ("small", lite)):
            estimator = DepthEstimator(settings)
            estimator.load()
            for case_id in DEPTH_CASES:
                case = cases[case_id]
                image, focal = read_image(case["image"])
                target = targets[case_id]
                full_mask = masker.mask(image, target, (image.height, image.width))
                reference = np.asarray(Image.open(case["reference_mask"]), dtype=bool)
                for resolution in (756, 504):
                    started = perf_counter()
                    depth = estimator.predict(image, focal, resolution=resolution)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - started
                    region = resize_mask(full_mask, depth.depth.shape) & depth.valid
                    precision, coverage = scores(region, resize_mask(reference, depth.depth.shape))
                    values = depth.depth[region]
                    median = float(np.median(values))
                    folder = output / f"{case_id}-{name}-{resolution}"
                    folder.mkdir(exist_ok=True)
                    cloud = build_cloud(depth, region, profile.max_points, profile.context_depth_ratio)
                    scene, _ = export_cloud(cloud, folder)
                    if name == "metric_large" and resolution == 756:
                        keep = ~cloud.target | (cloud.xyz[:, 2] <= 3 * median)
                        preview_folder = output / f"{case_id}-metric_large-{resolution}-trim"
                        preview_folder.mkdir(exist_ok=True)
                        preview = PointCloud(cloud.xyz[keep], cloud.rgb[keep], cloud.target[keep])
                        export_cloud(preview, preview_folder)
                        preview_rows.writerow((case_id, resolution, int(cloud.target.sum()), int((~keep).sum()), 3))
                    writer.writerow(dict(case_id=case_id, depth=name, resolution=resolution, mask_precision=precision,
                                         mask_coverage=coverage, depth_s=round(elapsed, 5), depth_median=round(median, 5),
                                         depth_p95_over_median=round(float(np.percentile(values, 95))/median, 5),
                                         depth_max_over_median=round(float(np.max(values))/median, 5), preview=scene))
                    file.flush()
                print(name, case_id, flush=True)
            del estimator
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = {row["case_id"]: row for row in read_rows("eval/cases.csv")}
    targets = {row["case_id"]: Target(row["target"], tuple(json.loads(row["point"])), tuple(json.loads(row["box"])))
               for row in read_rows("eval/results_final.csv") if row["profile"] == "lab96" and row["case_id"] in DEPTH_CASES + MASK_CASES}
    masker = SAM2Masker("cuda")
    masker.load()
    compare_depth(masker, cases, targets, args.output)
    compare_masks(masker, cases, targets, args.output)


if __name__ == "__main__":
    main()
