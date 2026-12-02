"""Compare depth edge repair on fixed target boxes in public development photos."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pipeline.config import PROFILES, load_profile
from pipeline.depth_edges import repair_depth_edges
from pipeline.run import Pipeline, read_image
from pipeline.vlm import Target


CASES = ("M01", "M13", "M20", "M31", "M35", "M40", "D02", "T01", "T02", "M05", "M34")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="gpu16")
    parser.add_argument("--observations", type=Path, help="Optional output for RGB, masks and both depth arrays.")
    args = parser.parse_args()
    cases = {}
    for file in (Path("eval/cases.csv"), Path("eval/holdout_followup.csv")):
        with file.open(encoding="utf-8", newline="") as source:
            cases.update((row["case_id"], row) for row in csv.DictReader(source))
    # Both depth models use the same frozen gpu16 target boxes, without querying the VLM again.
    with Path("eval/optimization/followup.csv").open(encoding="utf-8", newline="") as source:
        fixed = {r["case_id"]: r for r in csv.DictReader(source) if r["run"] == "followup-gpu16"}

    profile = load_profile(args.profile)
    pipeline = Pipeline(profile, region_mode=profile.region_mode)
    pipeline.load()
    if args.observations:
        args.observations.mkdir(parents=True, exist_ok=True)
    for case_id in CASES:
        case, prior = cases[case_id], fixed[case_id]
        image, focal = read_image(case["image"])
        frame = pipeline.depth.predict(image, focal)
        target = Target(prior["target"], tuple(json.loads(prior["point"])), tuple(json.loads(prior["box"])))
        mask = pipeline._mask(image, frame, target)[0] & frame.valid
        started = perf_counter()
        repaired = repair_depth_edges(frame, mask)
        elapsed = 1000 * (perf_counter() - started)
        changed = mask & (repaired.depth != frame.depth)
        assert mask.any() and np.array_equal(repaired.depth[~mask], frame.depth[~mask], equal_nan=True)
        samples = (frame.depth[mask], repaired.depth[mask])
        print(json.dumps({
            "case": case_id, "profile": args.profile, "image": case["image"], "label": target.label,
            "points": int(mask.sum()), "corrected": int(changed.sum()), "repair_ms": round(elapsed, 2),
            "p99_9": [round(float(np.quantile(depth, .999)), 5) for depth in samples],
            "max": [round(float(depth.max()), 5) for depth in samples],
        }, ensure_ascii=False), flush=True)
        if args.observations:
            np.savez_compressed(args.observations / f"{case_id}.npz", rgb=frame.rgb, depth=frame.depth,
                                repaired=repaired.depth, mask=mask, valid=frame.valid, intrinsics=frame.intrinsics)


if __name__ == "__main__":
    main()
