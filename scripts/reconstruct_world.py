"""Assemble a GLB from a photo and a DeepSeek or saved scene plan."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from pipeline.config import PROFILES, load_profile
from pipeline.run import Pipeline, read_image
from pipeline.instance_detector import detect
from pipeline.scene_instances import associate_tools
from pipeline.scene_plan import SCENE_TYPES, read_scene_plan, request_scene_plan
from pipeline.world import build_planned_world


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="gpu16")
    parser.add_argument("--plan", type=Path, help="Replay an existing scene JSON instead of requesting DeepSeek.")
    parser.add_argument("--scene-type", choices=("auto", *SCENE_TYPES), default="auto")
    parser.add_argument("--supplement", default="")
    parser.add_argument("--depth-memory-gib", type=float)
    args = parser.parse_args()
    image, focal = read_image(args.image)
    started = perf_counter()
    plan = (read_scene_plan(args.plan) if args.plan else
            request_scene_plan(image, args.supplement, args.scene_type))
    if args.scene_type != "auto" and args.scene_type != plan.scene_type:
        parser.error("--scene-type must match the scene plan.")
    if args.depth_memory_gib is not None:
        import torch

        fraction = args.depth_memory_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory
        if not 0 < fraction <= 1:
            parser.error("--depth-memory-gib must fit the selected GPU.")
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    settings = load_profile(args.profile)
    pipeline = Pipeline(settings, region_mode=settings.region_mode, context_depth_ratio=settings.context_depth_ratio)
    outlines = {}
    if not args.plan and plan.scene_type != "uncertain":
        plan,outlines = associate_tools(plan, detect(image, masker=pipeline.masker), allow_add=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"scene-plan.json").write_text(plan.model_dump_json(indent=2) + "\n", encoding="utf-8")
    planned = perf_counter()
    path, result = build_planned_world(pipeline, image, focal, plan, args.output, instance_outlines=outlines)
    print(json.dumps({"glb": str(path), "scene_type": plan.scene_type, "faces": result["mesh_faces"],
                      "warnings": result["warnings"], "plan_s": round(planned-started, 3),
                      "build_s": round(perf_counter()-planned, 3)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
