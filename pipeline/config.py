from dataclasses import dataclass, replace
import os
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("lab96", "gpu16")


@dataclass(frozen=True)
class Profile:
    vlm_model: str
    vlm_url: str
    vlm_dtype: str
    vlm_image_side: int
    vlm_context: int
    vlm_max_tokens: int
    vlm_gpu_fraction: float
    depth_model: str
    depth_resolution: int
    depth_is_metric: bool
    max_points: int
    vlm_quantization: str | None = None
    region_mode: str = "depth"
    context_depth_ratio: float | None = None
    vlm_revision: str | None = None
    depth_revision: str | None = None
    preview_mode: str = "scene"
    automatic_mask: bool = False
    rank_lateral_targets: bool = False


def load_profile(name: str) -> Profile:
    if name not in PROFILES:
        raise ValueError(f"未知配置 {name!r}，可用配置为 {', '.join(PROFILES)}。")
    with (ROOT / "configs" / f"{name}.toml").open("rb") as file:
        profile = Profile(**tomllib.load(file))
    if url := os.environ.get("VISUAL_DEMO_VLM_URL"):
        return replace(profile, vlm_url=url)
    return profile
