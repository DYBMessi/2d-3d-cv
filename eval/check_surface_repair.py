"""Compare a repaired mesh to the original dense DA3 point cloud on a frozen TUM split."""

import argparse
import json
from pathlib import Path
from statistics import mean
import numpy as np

from eval.check_rgbd_orbit import coordinates
from eval.check_tsdf_real import REGIONS, _evaluate, _load_da3, _tum


def score(scene, source, baseline, candidate, *, compare_backbones=False):
    paths, views, holdout = _tum(source, scene)
    indices = [index for index in range(len(views)) if index not in holdout]
    inputs = [paths[index] for index in indices]
    poses = np.stack([views[index].world_to_camera for index in indices])
    points, _, original_transform, original_details = _load_da3(baseline, inputs, poses)
    _, mesh, transform, details = _load_da3(candidate, inputs, poses)
    source_keys = ("model", "revision", "resolution")
    if not compare_backbones and any(details[key] != original_details[key] for key in source_keys):
        raise ValueError("Re-use the same DA3 profile and depth resolution as the dense baseline.")
    points = coordinates(points, transform @ np.linalg.inv(original_transform))
    frames = _evaluate(points, mesh, transform, views, holdout, None, REGIONS[scene], None)
    coverage = mean(frame["coverage_radius2_delta_pp"] for frame in frames)
    foreground = mean(frame["false_foreground_radius2_delta_pp"] for frame in frames)
    nearest = mean(frame["median_nearest_delta_mm"] for frame in frames)
    return {
        "scene": scene, "input_views": len(inputs), "heldout": list(holdout), "method": details, "frames": frames,
        "dense_baseline": {key: original_details[key] for key in source_keys},
        "coverage_delta_pp": coverage, "false_foreground_delta_pp": foreground, "nearest_delta_mm": nearest,
        "strict_pass": coverage >= 10 and foreground <= 5 and nearest <= 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=REGIONS)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-backbones", action="store_true", help="Compare a different depth model or resolution on the same inputs.")
    args = parser.parse_args()
    result = score(args.scene, args.sequence, args.baseline, args.candidate, compare_backbones=args.compare_backbones)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(args.scene, result["strict_pass"], *(round(result[key], 4) for key in
          ("coverage_delta_pp", "false_foreground_delta_pp", "nearest_delta_mm")), flush=True)


if __name__ == "__main__":
    main()
