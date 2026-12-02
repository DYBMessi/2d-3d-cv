from dataclasses import dataclass
import math

import numpy as np
from PIL import Image

from .config import Profile


@dataclass(frozen=True)
class DepthMap:
    rgb: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    intrinsics: np.ndarray


def estimate_intrinsics(width: int, height: int, focal_35mm: float | None = None) -> np.ndarray:
    if focal_35mm:
        focal = focal_35mm * math.hypot(width, height) / math.hypot(36, 24)
    else:
        focal = max(width, height) / (2 * math.tan(math.pi / 6))
    return np.array([
        [focal, 0, (width - 1) / 2],
        [0, focal, (height - 1) / 2],
        [0, 0, 1],
    ], dtype=np.float32)


class DepthEstimator:
    def __init__(self, profile: Profile, device: str = "cuda"):
        self.profile = profile
        self.device = device
        self.model = None

    def load(self) -> None:
        if self.model is None:
            from depth_anything_3.api import DepthAnything3

            self.model = DepthAnything3.from_pretrained(
                self.profile.depth_model, revision=self.profile.depth_revision,
            ).to(self.device).eval()

    def predict(self, image: Image.Image, focal_35mm: float | None = None, *, resolution: int | None = None) -> DepthMap:
        self.load()
        prediction = self.model.inference(
            [np.asarray(image)],
            process_res=resolution or self.profile.depth_resolution,
            process_res_method="upper_bound_resize",
        )
        rgb = prediction.processed_images[0]
        depth = np.asarray(prediction.depth[0], dtype=np.float32)
        height, width = depth.shape
        intrinsics = estimate_intrinsics(width, height, focal_35mm)
        if self.profile.depth_is_metric:
            depth = depth * (intrinsics[0, 0] / 300)
        elif prediction.intrinsics is not None:
            estimated = np.asarray(prediction.intrinsics[0], dtype=np.float32)
            if estimated.shape == (3, 3) and np.isfinite(estimated).all() and min(estimated[0, 0], estimated[1, 1]) > 0:
                intrinsics = estimated

        valid = np.isfinite(depth) & (depth > 0)
        if prediction.sky is not None:
            valid &= ~np.asarray(prediction.sky[0], dtype=bool)
        return DepthMap(rgb, depth, valid, intrinsics)
