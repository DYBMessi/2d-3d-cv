"""Measure the same photo at two DA3 resolutions before choosing a preset."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from pipeline.config import PROFILES, load_profile
from pipeline.depth import DepthEstimator
from pipeline.run import read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="lab96")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[504, 756])
    parser.add_argument("--output", type=Path, default=Path("eval/baseline/depth"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    image, focal = read_image(args.image)
    profile = load_profile(args.profile)
    estimator = DepthEstimator(profile)
    estimator.load()
    frames = []
    for resolution in args.resolutions:
        estimator.predict(image, focal, resolution=resolution)
        torch.cuda.synchronize()
        samples = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            started = perf_counter()
            frame = estimator.predict(image, focal, resolution=resolution)
            torch.cuda.synchronize()
            samples.append(perf_counter() - started)
        values = frame.depth[frame.valid]
        if not values.size:
            raise RuntimeError(f"No finite positive depth at {resolution}")
        frames.append((resolution, frame))
        print(json.dumps({
            "depth_model": profile.depth_model, "image": str(args.image), "resolution": resolution,
            "shape": list(frame.depth.shape), "valid_pixels": int(values.size), "median_s": round(median(samples), 4),
            "runs_s": [round(duration, 4) for duration in samples],
            "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        }), flush=True)
    reference = frames[0][1]
    low, high = np.percentile(reference.depth[reference.valid], [5, 95])
    for resolution, frame in frames:
        scaled = (frame.depth - low) / max(high - low, 1e-6)
        rendered = np.where(frame.valid, np.clip(1 - scaled, 0, 1) * 255, 0).astype(np.uint8)
        Image.fromarray(rendered).save(args.output / f"depth-{resolution}.png")


if __name__ == "__main__":
    main()
